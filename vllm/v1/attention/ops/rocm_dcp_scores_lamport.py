# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused DCP8 one-shot Lamport AllGather + transpose + bound for DSA scores on gfx950.

Replaces the `all_gather(dcp_scores)` + `_transpose_and_bound_dcp_scores_kernel`
pair on 8x MI350X (`gfx950`) with a single CUDA-graph-safe FlyDSL kernel that
reads the replicated per-request global `seq_lens` directly on the GPU:

- `global_seq_len <= K` (2048): every valid token already belongs to the global
  top-K. Sends zero xGMI bytes, copies local scores into `dst[row, rank, :]`,
  fills peer slices with `-inf`, and sets `ends[row] = 0`.
- `K < global_seq_len <= 8 * K`: each row is split into 4 independent chunks of
  128 packs (512 float32s). Only chunks whose start offset is below the
  per-rank valid upper bound run the 1-shot Lamport all-gather; tail chunks
  fill `-inf` locally with zero xGMI traffic (4x less xGMI at 4K ctx, 2x at 8K).
- `global_seq_len > 8 * K` (up to 1M ctx): all 4 chunks run the 1-shot Lamport
  all-gather directly into transposed `[rows, 8 * K]` layout and write
  `ends[row] = 8 * K`, eliminating both the AITER barrier and the separate
  transpose kernel.

Every `(row, chunk)` workgroup maintains its own 3-buffer Lamport color and
advances it only when that chunk actually communicates (a pure function of
replicated `seq_lens`, strictly identical across all 8 DCP ranks).
"""

import atexit
import contextlib
import weakref
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed.parallel_state import get_dcp_group, in_the_same_node_as
from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
    PeerBuffer,
    tp_agree,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx950
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)

_WORLD_SIZE = 8
_WAVE_SIZE = 64
_PACK_ELEMS = 4  # 4 float32 elements per 16-byte pack
_CHUNKS_PER_ROW = 4
_CHUNK_SHIFT = 2
_MAX_ROWS = 256
_COARSE_GRAIN_BYTES = 2 << 20

# IEEE-754 float32 bit patterns (as signed int32).
# Sentinel is 0xFFFF_FFFF (-1, negative qNaN), which never occurs in finite
# scores or -inf (0xFF80_0000 = -8388608).
_SENTINEL_I32 = -1
_SIGN_BIT_I32 = -2147483648  # 0x8000_0000
_LOW31_MASK_I32 = 0x7FFFFFFF
_SENTINEL_TO_NEGINF_XOR_I32 = 0x007FFFFF  # 0xFFFF_FFFF ^ 0xFF80_0000
_NEG_INF_I32 = -8388608  # 0xFF80_0000


@lru_cache(maxsize=8)
def _compile_kernel(k: int, max_rows: int) -> tuple[Any, int]:
    """Build and JIT-compile the FlyDSL launcher; return `(launcher, inbox_bytes)`."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.comm.one_shot_allreduce import INBOX_BUFFERS
    from aiter.ops.flydsl.kernels.comm.transport import (
        _INBOX_POLICY,
        _RECV_POLICY,
        _buffer_load,
        _buffer_ptr,
        _color_io,
        _global_ptr,
        _poll_v4i32,
        _store_v4i32_peer,
        _to_sgpr_i64,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _preload_compiled
    from flydsl.expr import gpu, range_constexpr
    from flydsl.expr.typing import Int32, Int64, Stream, T

    packs_per_row = k // _PACK_ELEMS
    packs_per_chunk = packs_per_row // _CHUNKS_PER_ROW
    iters = packs_per_chunk // _WAVE_SIZE
    assert packs_per_row * _PACK_ELEMS == k
    assert packs_per_chunk * _CHUNKS_PER_ROW == packs_per_row
    assert iters * _WAVE_SIZE == packs_per_chunk and iters >= 1

    block = _WORLD_SIZE * _WAVE_SIZE
    row_stride_i32 = packs_per_row * 4
    slot_stride_i32 = max_rows * row_stride_i32
    buf_stride_i32 = _WORLD_SIZE * slot_stride_i32
    inbox_i32 = INBOX_BUFFERS * buf_stride_i32

    row_stride_bytes = row_stride_i32 * 4
    slot_stride_bytes = slot_stride_i32 * 4
    buf_stride_bytes = buf_stride_i32 * 4
    total_inbox_bytes = inbox_i32 * 4

    dst_row_stride_bytes = _WORLD_SIZE * row_stride_bytes
    payload_policy = _INBOX_POLICY["uncached"]["payload"]

    def _sentinel_mask_i32(atom_i32):
        # Bit 31 is 1 iff lane == 0xFFFF_FFFF (-1), else 0.
        x = atom_i32 ^ _SENTINEL_I32
        nonzero = ((x & _LOW31_MASK_I32) + _LOW31_MASK_I32) | x
        return (nonzero & _SIGN_BIT_I32) ^ _SIGN_BIT_I32

    def _canonicalize_f32(atom_i32):
        # Map 0xFFFF_FFFF -> 0xFF80_0000 (-inf); keep all other bit patterns intact.
        mask = _sentinel_mask_i32(atom_i32)
        return atom_i32 ^ ((mask >> 31) & _SENTINEL_TO_NEGINF_XOR_I32)

    def _has_sentinel_f32(vec_i32):
        mask = _sentinel_mask_i32(vec_i32)
        acc = mask[0]
        for i in range(1, vec_i32.numel):
            acc = acc | mask[i]
        return acc != 0

    @flyc.kernel(known_block_size=[block, 1, 1])
    def lamport_dcp_scores_ag(
        rank: fx.Int32,
        src_ptr: fx.Int64,
        dst_ptr: fx.Int64,
        ends_ptr: fx.Int64,
        req_ids_ptr: fx.Int64,
        seq_lens_ptr: fx.Int64,
        interleave: fx.Int32,
        peer_ptrs: fx.Int64,
        colors_ptr: fx.Int64,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        row = bid >> fx.Int32(_CHUNK_SHIFT)
        chunk = bid & fx.Int32(_CHUNKS_PER_ROW - 1)
        wave_id = tid >> fx.Int32(6)
        lane_id = tid & fx.Int32(63)
        peer = (rank + wave_id) & fx.Int32(_WORLD_SIZE - 1)

        req_id = fx.generic_load(
            _global_ptr(req_ids_ptr + fx.Int64(row) * fx.Int64(4), T.i32, 4),
            dtype=fx.Int32,
        )
        global_seq_len = fx.generic_load(
            _global_ptr(seq_lens_ptr + fx.Int64(req_id) * fx.Int64(4), T.i32, 4),
            dtype=fx.Int32,
        )

        is_short_row = global_seq_len <= fx.Int32(k)
        if chunk == fx.Int32(0) and tid == fx.Int32(0):
            end_val = fx.Int32(0) if is_short_row else fx.Int32(_WORLD_SIZE * k)
            fx.generic_store(
                _global_ptr(ends_ptr + fx.Int64(row) * fx.Int64(4), T.i32, 4),
                end_val,
            )

        neg_inf = fx.Vector.from_elements(
            [
                fx.Int32(_NEG_INF_I32),
                fx.Int32(_NEG_INF_I32),
                fx.Int32(_NEG_INF_I32),
                fx.Int32(_NEG_INF_I32),
            ],
            fx.Int32,
        )
        chunk_start_pack = chunk * fx.Int32(packs_per_chunk)
        src_row_base = fx.Int64(row) * fx.Int64(row_stride_bytes)
        dst_peer_base = (
            fx.Int64(row) * fx.Int64(dst_row_stride_bytes)
            + fx.Int64(peer) * fx.Int64(row_stride_bytes)
        )

        if is_short_row:
            if wave_id == fx.Int32(0):
                for it in range_constexpr(iters):
                    p_idx = chunk_start_pack + fx.Int32(it * _WAVE_SIZE) + lane_id
                    pack_off = fx.Int64(p_idx) * fx.Int64(16)
                    val = fx.generic_load(
                        _global_ptr(src_ptr + src_row_base + pack_off, T.i32, 16),
                        dtype=fx.Vector[fx.Int32, 4],
                    )
                    fx.generic_store(
                        _global_ptr(dst_ptr + dst_peer_base + pack_off, T.i32, 16),
                        val,
                    )
            else:
                for it in range_constexpr(iters):
                    p_idx = chunk_start_pack + fx.Int32(it * _WAVE_SIZE) + lane_id
                    pack_off = fx.Int64(p_idx) * fx.Int64(16)
                    fx.generic_store(
                        _global_ptr(dst_ptr + dst_peer_base + pack_off, T.i32, 16),
                        neg_inf,
                    )
        else:
            max_local = (global_seq_len + fx.Int32(7)) >> fx.Int32(3)
            if interleave != fx.Int32(1):
                group = interleave << fx.Int32(3)
                max_local = (
                    (global_seq_len + group - fx.Int32(1)) // group
                ) * interleave
            k_send_packs = (max_local + fx.Int32(3)) >> fx.Int32(2)

            if chunk_start_pack >= k_send_packs:
                for it in range_constexpr(iters):
                    p_idx = chunk_start_pack + fx.Int32(it * _WAVE_SIZE) + lane_id
                    pack_off = fx.Int64(p_idx) * fx.Int64(16)
                    fx.generic_store(
                        _global_ptr(dst_ptr + dst_peer_base + pack_off, T.i32, 16),
                        neg_inf,
                    )
            else:
                load_color, store_color = _color_io(colors_ptr, bid)
                rnd = load_color()
                rearm = rnd + fx.Int32(2)
                if rearm >= fx.Int32(3):
                    rearm = rearm - fx.Int32(3)

                peer_table = _buffer_ptr(peer_ptrs, T.i64, 8)
                self_inbox = _to_sgpr_i64(
                    _buffer_load(peer_table, rank, 1, fx.Int64)[0]
                )
                peer_inbox = _to_sgpr_i64(
                    _buffer_load(peer_table, peer, 1, fx.Int64)[0]
                )
                self_buf = _buffer_ptr(self_inbox, T.i32, 16)

                send_base = (
                    fx.Int64(rnd) * fx.Int64(buf_stride_bytes)
                    + fx.Int64(rank) * fx.Int64(slot_stride_bytes)
                    + src_row_base
                )
                recv_base_i32 = (
                    rnd * fx.Int32(buf_stride_i32)
                    + peer * fx.Int32(slot_stride_i32)
                    + row * fx.Int32(row_stride_i32)
                )
                rearm_base = (
                    fx.Int64(rearm) * fx.Int64(buf_stride_bytes)
                    + fx.Int64(peer) * fx.Int64(slot_stride_bytes)
                    + src_row_base
                )

                # Phase A: push all chunk packs to peer before polling so xGMI
                # writes pipeline in flight.
                for it in range_constexpr(iters):
                    p_idx = chunk_start_pack + fx.Int32(it * _WAVE_SIZE) + lane_id
                    pack_off = fx.Int64(p_idx) * fx.Int64(16)
                    val = fx.generic_load(
                        _global_ptr(src_ptr + src_row_base + pack_off, T.i32, 16),
                        dtype=fx.Vector[fx.Int32, 4],
                    )
                    val = _canonicalize_f32(val)
                    if wave_id == fx.Int32(0):
                        fx.generic_store(
                            _global_ptr(dst_ptr + dst_peer_base + pack_off, T.i32, 16),
                            val,
                        )
                    else:
                        _store_v4i32_peer(
                            peer_inbox + send_base + pack_off, val, payload_policy
                        )

                # Phase B: poll peer packs, write directly into transposed dst,
                # then re-arm slot (rnd + 2) % 3 with -1 sentinel.
                if wave_id != fx.Int32(0):
                    for it in range_constexpr(iters):
                        p_idx = chunk_start_pack + fx.Int32(it * _WAVE_SIZE) + lane_id
                        pack_off = fx.Int64(p_idx) * fx.Int64(16)
                        r_i32 = recv_base_i32 + p_idx * fx.Int32(4)
                        r_addr = self_inbox + fx.Int64(r_i32) * fx.Int64(4)
                        got = _buffer_load(self_buf, r_i32, 4, fx.Int32, _RECV_POLICY)
                        while _has_sentinel_f32(got):
                            got = _poll_v4i32(r_addr)
                        fx.generic_store(
                            _global_ptr(dst_ptr + dst_peer_base + pack_off, T.i32, 16),
                            got,
                        )

                    sent = fx.Vector.from_elements(
                        [
                            fx.Int32(_SENTINEL_I32),
                            fx.Int32(_SENTINEL_I32),
                            fx.Int32(_SENTINEL_I32),
                            fx.Int32(_SENTINEL_I32),
                        ],
                        fx.Int32,
                    )
                    for it in range_constexpr(iters):
                        p_idx = chunk_start_pack + fx.Int32(it * _WAVE_SIZE) + lane_id
                        pack_off = fx.Int64(p_idx) * fx.Int64(16)
                        _store_v4i32_peer(
                            self_inbox + rearm_base + pack_off, sent, payload_policy
                        )

                gpu.barrier()
                if tid == fx.Int32(0):
                    nxt = rnd + fx.Int32(1)
                    if nxt >= fx.Int32(3):
                        nxt = fx.Int32(0)
                    store_color(nxt)

    flat_wg = f"{block},{block}"

    @flyc.jit
    def launcher(
        rank: fx.Int32,
        src_ptr: fx.Int64,
        dst_ptr: fx.Int64,
        ends_ptr: fx.Int64,
        req_ids_ptr: fx.Int64,
        seq_lens_ptr: fx.Int64,
        interleave: fx.Int32,
        peer_ptrs: fx.Int64,
        colors_ptr: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        lamport_dcp_scores_ag(
            rank,
            src_ptr,
            dst_ptr,
            ends_ptr,
            req_ids_ptr,
            seq_lens_ptr,
            interleave,
            peer_ptrs,
            colors_ptr,
            value_attrs={"rocdl.flat_work_group_size": flat_wg},
        ).launch(grid=(grid_x, 1, 1), block=(block, 1, 1), stream=stream)

    launcher.func.__name__ = f"launch_lamport_dcp_scores_ag_k{k}_m{max_rows}"
    try:
        lamport_dcp_scores_ag.func.__name__ = f"lamport_dcp_scores_ag_k{k}_m{max_rows}"
    except AttributeError:
        pass
    _preload_compiled(
        launcher,
        Int32(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        Int64(0),
        Int64(0),
        Int32(1),
        Stream(0),
    )
    return launcher, total_inbox_bytes


def _aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


class LamportDCPScoresGather:
    """Owns the 3-buffer uncached peer inbox and per-(row, chunk) Lamport colors."""

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        rank: int,
        k: int,
        max_rows: int,
        device: torch.device,
        launcher: Any,
        inbox_bytes: int,
    ) -> None:
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
        from flydsl.expr.typing import Int32, Int64, Stream

        self._rank = rank
        self._k = k
        self._max_rows = max_rows
        self._device = device
        self._launcher = launcher
        self._run_compiled = _run_compiled
        self._Int32 = Int32
        self._Int64 = Int64
        self._Stream = Stream

        alloc_bytes = (
            (inbox_bytes + _COARSE_GRAIN_BYTES - 1)
            // _COARSE_GRAIN_BYTES
            * _COARSE_GRAIN_BYTES
        )
        self._peer = PeerBuffer(alloc_bytes, cpu_group, rank, _WORLD_SIZE, device)
        assert self._peer.bytes is not None
        self._peer.bytes.fill_(0xFF)
        self._colors = torch.zeros(
            (max_rows * _CHUNKS_PER_ROW,), dtype=torch.int32, device=device
        )
        torch.accelerator.synchronize(device)
        dist.barrier(group=cpu_group)

    def __call__(
        self,
        local_scores: torch.Tensor,
        req_id_per_token: torch.Tensor,
        seq_lens: torch.Tensor,
        interleave: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src = _aligned_contiguous(local_scores)
        req_ids = (
            req_id_per_token
            if req_id_per_token.is_contiguous()
            else req_id_per_token.contiguous()
        )
        sl = seq_lens if seq_lens.is_contiguous() else seq_lens.contiguous()
        rows = src.shape[0]
        dst = torch.empty(
            (rows, _WORLD_SIZE * self._k), dtype=torch.float32, device=self._device
        )
        ends = torch.empty((rows,), dtype=torch.int32, device=self._device)
        stream = torch.cuda.current_stream(self._device).cuda_stream
        self._run_compiled(
            self._launcher,
            self._Int32(self._rank),
            self._Int64(src.data_ptr()),
            self._Int64(dst.data_ptr()),
            self._Int64(ends.data_ptr()),
            self._Int64(req_ids.data_ptr()),
            self._Int64(sl.data_ptr()),
            self._Int32(interleave),
            self._Int64(self._peer.addresses.data_ptr()),
            self._Int64(self._colors.data_ptr()),
            self._Int32(rows * _CHUNKS_PER_ROW),
            self._Stream(stream),
        )
        return dst, ends

    def close(self) -> None:
        self._peer.close()


class _Disabled:
    pass


_DISABLED = _Disabled()
_CACHE: weakref.WeakKeyDictionary[
    Any, dict[tuple[int, int], LamportDCPScoresGather | _Disabled]
] = weakref.WeakKeyDictionary()


def close_lamport_dcp_scores() -> None:
    """Release all cached peer IPC mappings (safe to call multiple times)."""
    entries = list(_CACHE.values())
    _CACHE.clear()
    for per_key in entries:
        for state in per_key.values():
            if not isinstance(state, _Disabled):
                with contextlib.suppress(Exception):
                    state.close()


atexit.register(close_lamport_dcp_scores)


def _get_or_init(
    dcp_group: Any, channel_id: int, k: int, device: torch.device
) -> LamportDCPScoresGather | None:
    per_key = _CACHE.setdefault(dcp_group, {})
    key = (channel_id, k)
    cached = per_key.get(key)
    if cached is not None:
        return None if isinstance(cached, _Disabled) else cached
    if torch.cuda.is_current_stream_capturing():
        return None

    cpu_group = dcp_group.cpu_group
    same_node = False
    with contextlib.suppress(Exception):
        same_node = all(in_the_same_node_as(cpu_group, source_rank=0))
    if not tp_agree(same_node, cpu_group):
        per_key[key] = _DISABLED
        return None

    compiled: tuple[Any, int] | None = None
    try:
        compiled = _compile_kernel(k, _MAX_ROWS)
    except Exception as exc:
        logger.warning_once(
            "Lamport DCP scores gather unavailable (compile failed: %s); "
            "falling back to all_gather + transpose.",
            exc,
            scope="global",
        )
    if not tp_agree(compiled is not None, cpu_group) or compiled is None:
        per_key[key] = _DISABLED
        return None

    launcher, inbox_bytes = compiled
    try:
        state = LamportDCPScoresGather(
            cpu_group,
            dcp_group.rank_in_group,
            k,
            _MAX_ROWS,
            device,
            launcher,
            inbox_bytes,
        )
    except Exception as exc:
        logger.warning_once(
            "Lamport DCP scores gather init failed (%s); "
            "falling back to all_gather + transpose.",
            exc,
            scope="global",
        )
        per_key[key] = _DISABLED
        return None

    per_key[key] = state
    weakref.finalize(dcp_group, state.close)
    logger.info_once(
        "Enabled FlyDSL Lamport DCP scores gather+transpose (k=%d, max_rows=%d).",
        k,
        _MAX_ROWS,
        scope="global",
    )
    return state


def _resolve_lamport_dcp_scores_gather(
    local_scores: torch.Tensor,
    req_id_per_token: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    *,
    interleave: int,
    num_prefills: int,
) -> LamportDCPScoresGather | None:
    if (
        local_scores.dim() != 2
        or local_scores.dtype != torch.float32
        or not local_scores.is_cuda
        or envs.VLLM_BATCH_INVARIANT
        or not current_platform.is_rocm()
        or not on_gfx950()
        or not rocm_aiter_ops.is_enabled()
    ):
        return None

    rows, k = local_scores.shape
    if k <= 0 or k % (_CHUNKS_PER_ROW * _WAVE_SIZE * _PACK_ELEMS) != 0:
        return None

    try:
        dcp_group = get_dcp_group()
    except AssertionError:
        return None
    if dcp_group.world_size != _WORLD_SIZE or dcp_group.cpu_group is None:
        return None

    aiter_ar = rocm_aiter_ops.get_aiter_allreduce()
    if aiter_ar is None or not aiter_ar.lamport_enabled:
        return None

    state = _get_or_init(dcp_group, dbo_current_ubatch_id(), k, local_scores.device)
    if (
        state is None
        or num_prefills > 0
        or not (0 < rows <= _MAX_ROWS)
        or interleave <= 0
        or req_id_per_token is None
        or seq_lens is None
        or req_id_per_token.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or not req_id_per_token.is_cuda
        or not seq_lens.is_cuda
        or req_id_per_token.shape[0] < rows
    ):
        return None

    return state


def can_use_lamport_dcp_scores_gather(
    local_scores: torch.Tensor,
    req_id_per_token: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    *,
    interleave: int,
    num_prefills: int,
) -> bool:
    """Whether `maybe_lamport_dcp_scores_gather` will take the 1-shot Lamport
    fast path for these inputs."""
    return (
        _resolve_lamport_dcp_scores_gather(
            local_scores,
            req_id_per_token,
            seq_lens,
            interleave=interleave,
            num_prefills=num_prefills,
        )
        is not None
    )


def maybe_lamport_dcp_scores_gather(
    local_scores: torch.Tensor,
    req_id_per_token: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    *,
    interleave: int,
    num_prefills: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run fused DCP8 Lamport scores all-gather + transpose + bound when eligible.

    Lazily initializes the peer inbox on the first eager call (even on prefill
    or large-batch calls like `profile_run`) so the buffer is ready before CUDA
    graph capture. Returns `None` when the caller should fall back to
    `all_gather` + `transpose_and_bound_dcp_scores`.
    """
    state = _resolve_lamport_dcp_scores_gather(
        local_scores,
        req_id_per_token,
        seq_lens,
        interleave=interleave,
        num_prefills=num_prefills,
    )
    if state is None:
        return None
    assert req_id_per_token is not None and seq_lens is not None
    return state(local_scores, req_id_per_token, seq_lens, interleave)
