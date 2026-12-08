# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TP8 two-shot Lamport AllReduce + RMSNorm (no residual) for gfx950.

Fuses the latent-MoE tail's `norm(all_reduce(fused_output))` into a single
wave-split two-shot Lamport kernel on 8x MI350X (`gfx950`):

- One workgroup per token row (`512` threads = `8` waves of `64` lanes).
- Stage 1 (reduce-scatter): wave `w` pushes rank-`peer` (`(rank + w) & 7`)
  packs to `peer`'s uncached IPC inbox and polls its own inbox into LDS.
- Stage 2 (reduce + all-gather): each lane sums all 8 ranks in fp32 in fixed
  rank order `0..7`, rounds once to bf16, pushes its reduced chunk to peers,
  and re-arms slot `(round + 2) % 3` in parallel with Stage 3.
- Stage 3 (RMSNorm): each wave reduces sum-of-squares into `s_red[peer]`
  (chunk order `0..7`, guaranteeing bit-identical results across all 8 ranks)
  and computes `1.0 / sqrt(mean_sq + eps)` in fp32.

Produces strictly lossless BF16 output (`<= 1` BF16 ULP vs FP32 reference and
AITER Lamport + `rms_norm`, `0` cross-rank bit diff), requires no IPC input
registration, and is CUDA-graph safe.
"""

import atexit
import weakref
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
    PeerBuffer,
    tp_agree,
)
from vllm.platforms.rocm import on_gfx950

logger = init_logger(__name__)

_WORLD_SIZE = 8
_WAVE_SIZE = 64
_PACK_ELEMS = 8  # 8 bf16 elements per 16-byte pack
_MAX_ROWS = 256
_COARSE_GRAIN_BYTES = 2 << 20


@lru_cache(maxsize=8)
def _compile_kernel(hidden: int, max_rows: int) -> tuple[Any, int]:
    """Build and JIT-compile the FlyDSL launcher; return `(launcher, inbox_bytes)`."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.comm.one_shot_allreduce import (
        INBOX_BUFFERS,
        _canonicalize,
        _has_sentinel,
    )
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import wave_reduce_add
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
        atom_bf16_to_f32,
        atom_f32_to_bf16,
        make_pack_norm_storage,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _preload_compiled
    from flydsl.expr import gpu, range_constexpr
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Float32, Int32, Int64, Stream, T

    packs_per_row = hidden // _PACK_ELEMS
    packs_per_rank = packs_per_row // _WORLD_SIZE
    block = _WORLD_SIZE * _WAVE_SIZE

    slot_stride_i32 = max_rows * packs_per_rank * 4
    buf_stride_i32 = _WORLD_SIZE * slot_stride_i32
    inbox_i32 = INBOX_BUFFERS * buf_stride_i32
    slot_stride_bytes = slot_stride_i32 * 4
    buf_stride_bytes = buf_stride_i32 * 4
    inbox_bytes = inbox_i32 * 4
    total_inbox_bytes = 2 * inbox_bytes

    payload_policy = _INBOX_POLICY["uncached"]["payload"]
    storage_ty = make_pack_norm_storage(_WORLD_SIZE * _WAVE_SIZE * 4, _WORLD_SIZE)
    inv_hidden = 1.0 / float(hidden)

    @flyc.kernel(known_block_size=[block, 1, 1])
    def kernel_fn(
        rank: fx.Int32,
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        w_ptr: fx.Int64,
        eps: fx.Float32,
        peer_ptrs: fx.Int64,
        colors_ptr: fx.Int64,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        wave_id = tid >> fx.Int32(6)
        lane_id = tid & fx.Int32(63)
        peer = (rank + wave_id) & fx.Int32(_WORLD_SIZE - 1)
        is_active = lane_id < fx.Int32(packs_per_rank)

        lds = fx.SharedAllocator().allocate(storage_ty).peek()
        s_pack = lds.pack.ptr
        s_red = lds.red.ptr

        load_color, store_color = _color_io(colors_ptr, bid)
        rnd = load_color()
        rearm = rnd + fx.Int32(2)
        if rearm >= fx.Int32(3):
            rearm = rearm - fx.Int32(3)

        peer_table = _buffer_ptr(peer_ptrs, T.i64, 8)
        self_inbox = _to_sgpr_i64(_buffer_load(peer_table, rank, 1, fx.Int64)[0])
        peer_inbox = _to_sgpr_i64(_buffer_load(peer_table, peer, 1, fx.Int64)[0])
        self_buf = _buffer_ptr(self_inbox, T.i32, 16)

        col_pack = peer * fx.Int32(packs_per_rank) + lane_id
        w_vec = fx.Vector.from_elements(
            [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
        )
        if is_active:
            w_vec = fx.generic_load(
                _global_ptr(w_ptr + fx.Int64(col_pack) * fx.Int64(16), T.i32, 16),
                dtype=fx.Vector[fx.Int32, 4],
            )

        row_pack_i32 = bid * fx.Int32(packs_per_rank * 4) + lane_id * fx.Int32(4)
        row_pack_bytes = fx.Int64(row_pack_i32) * fx.Int64(4)
        send_off = (
            fx.Int64(rnd) * fx.Int64(buf_stride_bytes)
            + fx.Int64(rank) * fx.Int64(slot_stride_bytes)
            + row_pack_bytes
        )
        recv_i32 = (
            rnd * fx.Int32(buf_stride_i32)
            + peer * fx.Int32(slot_stride_i32)
            + row_pack_i32
        )
        recv_off = fx.Int64(recv_i32) * fx.Int64(4)

        if is_active:
            in_off = (
                fx.Int64(bid) * fx.Int64(packs_per_row * 16)
                + fx.Int64(col_pack) * fx.Int64(16)
            )
            val = fx.generic_load(
                _global_ptr(inp_ptr + in_off, T.i32, 16),
                dtype=fx.Vector[fx.Int32, 4],
            )
            val = _canonicalize(val)
            if wave_id != fx.Int32(0):
                _store_v4i32_peer(peer_inbox + send_off, val, payload_policy)
                rs_addr = self_inbox + recv_off
                got = _buffer_load(self_buf, recv_i32, 4, fx.Int32, _RECV_POLICY)
                while _has_sentinel(got):
                    got = _poll_v4i32(rs_addr)
                val = got
            lds_base = (peer * fx.Int32(_WAVE_SIZE) + lane_id) * fx.Int32(4)
            for e in range_constexpr(4):
                s_pack[lds_base + fx.Int32(e)] = fx.Int32(val[e])

        gpu.barrier()

        my_val = fx.Vector.from_elements(
            [fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)], fx.Int32
        )
        if is_active:
            acc = None
            for r in range_constexpr(_WORLD_SIZE):
                r_base = (fx.Int32(r * _WAVE_SIZE) + lane_id) * fx.Int32(4)
                r_vec = fx.Vector.from_elements(
                    [s_pack[r_base + fx.Int32(e)] for e in range_constexpr(4)],
                    fx.Int32,
                )
                v_f32 = atom_bf16_to_f32(r_vec)
                acc = v_f32 if acc is None else acc + v_f32
            sum_val = _canonicalize(atom_f32_to_bf16(acc))

            if wave_id == fx.Int32(0):
                my_val = sum_val
            else:
                ag_send_off = fx.Int64(inbox_bytes) + send_off
                ag_recv_i32 = fx.Int32(inbox_i32) + recv_i32
                ag_recv_off = fx.Int64(inbox_bytes) + recv_off
                _store_v4i32_peer(peer_inbox + ag_send_off, sum_val, payload_policy)
                ag_addr = self_inbox + ag_recv_off
                got2 = _buffer_load(self_buf, ag_recv_i32, 4, fx.Int32, _RECV_POLICY)
                while _has_sentinel(got2):
                    got2 = _poll_v4i32(ag_addr)
                my_val = got2

                sent = fx.Vector.from_elements(
                    [fx.Int32(-1), fx.Int32(-1), fx.Int32(-1), fx.Int32(-1)], fx.Int32
                )
                rearm_off = (
                    fx.Int64(rearm) * fx.Int64(buf_stride_bytes)
                    + fx.Int64(peer) * fx.Int64(slot_stride_bytes)
                    + row_pack_bytes
                )
                _store_v4i32_peer(self_inbox + rearm_off, sent, payload_policy)
                _store_v4i32_peer(
                    self_inbox + fx.Int64(inbox_bytes) + rearm_off, sent, payload_policy
                )

        x_f32 = atom_bf16_to_f32(my_val)
        sq = x_f32 * x_f32
        local_ss = fx.Float32(0.0)
        if is_active:
            local_ss = (
                fx.Float32(sq[0])
                + fx.Float32(sq[1])
                + fx.Float32(sq[2])
                + fx.Float32(sq[3])
                + fx.Float32(sq[4])
                + fx.Float32(sq[5])
                + fx.Float32(sq[6])
                + fx.Float32(sq[7])
            )
        wave_ss = wave_reduce_add([local_ss])[0]
        s_red[peer] = wave_ss
        gpu.barrier()

        total_ss = fx.Float32(s_red[fx.Int32(0)])
        for r in range_constexpr(1, _WORLD_SIZE):
            total_ss = total_ss + fx.Float32(s_red[fx.Int32(r)])
        inv_rms = fx.Float32(1.0) / fmath.sqrt(
            total_ss * fx.Float32(inv_hidden) + eps
        )

        if is_active:
            w_f32 = atom_bf16_to_f32(w_vec)
            y_vec = atom_f32_to_bf16(x_f32 * inv_rms * w_f32)
            out_off = (
                fx.Int64(bid) * fx.Int64(packs_per_row * 16)
                + fx.Int64(col_pack) * fx.Int64(16)
            )
            fx.generic_store(_global_ptr(out_ptr + out_off, T.i32, 16), y_vec)

        if tid == fx.Int32(0):
            nxt = rnd + fx.Int32(1)
            if nxt >= fx.Int32(3):
                nxt = fx.Int32(0)
            store_color(nxt)

    flat_wg = f"{block},{block}"

    @flyc.jit
    def launcher(
        rank: fx.Int32,
        inp_ptr: fx.Int64,
        out_ptr: fx.Int64,
        w_ptr: fx.Int64,
        eps: fx.Float32,
        peer_ptrs: fx.Int64,
        colors_ptr: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        kernel_fn(
            rank,
            inp_ptr,
            out_ptr,
            w_ptr,
            eps,
            peer_ptrs,
            colors_ptr,
            value_attrs={"rocdl.flat_work_group_size": flat_wg},
        ).launch(grid=(grid_x, 1, 1), block=(block, 1, 1), stream=stream)

    launcher.func.__name__ = f"launch_lamport2s_ar_rmsnorm_h{hidden}_m{max_rows}"
    try:
        kernel_fn.func.__name__ = f"lamport2s_ar_rmsnorm_h{hidden}_m{max_rows}"
    except AttributeError:
        pass
    _preload_compiled(
        launcher,
        Int32(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Float32(1e-5),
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


class LamportTwoShotARRMSNorm:
    """Owns the 3-buffer uncached peer inbox and per-row round counters."""

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        rank: int,
        hidden: int,
        max_rows: int,
        device: torch.device,
        launcher: Any,
        inbox_bytes: int,
    ) -> None:
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
        from flydsl.expr.typing import Float32, Int32, Int64, Stream

        self._rank = rank
        self._device = device
        self._launcher = launcher
        self._run_compiled = _run_compiled
        self._Int32 = Int32
        self._Int64 = Int64
        self._Float32 = Float32
        self._Stream = Stream

        alloc_bytes = (
            (inbox_bytes + _COARSE_GRAIN_BYTES - 1)
            // _COARSE_GRAIN_BYTES
            * _COARSE_GRAIN_BYTES
        )
        self._peer = PeerBuffer(alloc_bytes, cpu_group, rank, _WORLD_SIZE, device)
        assert self._peer.bytes is not None
        self._peer.bytes.fill_(0xFF)
        self._colors = torch.zeros((max_rows,), dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        inp = _aligned_contiguous(hidden_states)
        w = _aligned_contiguous(weight)
        out = torch.empty_like(inp)
        stream = torch.cuda.current_stream(self._device).cuda_stream
        self._run_compiled(
            self._launcher,
            self._Int32(self._rank),
            self._Int64(inp.data_ptr()),
            self._Int64(out.data_ptr()),
            self._Int64(w.data_ptr()),
            self._Float32(eps),
            self._Int64(self._peer.addresses.data_ptr()),
            self._Int64(self._colors.data_ptr()),
            self._Int32(inp.shape[0]),
            self._Stream(stream),
        )
        return out

    def close(self) -> None:
        self._peer.close()


class _Disabled:
    pass


_DISABLED = _Disabled()
_CACHE: weakref.WeakKeyDictionary[
    Any, dict[int, LamportTwoShotARRMSNorm | _Disabled]
] = weakref.WeakKeyDictionary()


def close_lamport_ar_rmsnorm() -> None:
    """Release all cached peer IPC mappings (safe to call multiple times)."""
    entries = list(_CACHE.values())
    _CACHE.clear()
    for per_hidden in entries:
        for state in per_hidden.values():
            if not isinstance(state, _Disabled):
                try:
                    state.close()
                except Exception:
                    pass


atexit.register(close_lamport_ar_rmsnorm)


def _get_or_init(
    tp_group: Any, hidden: int, device: torch.device
) -> LamportTwoShotARRMSNorm | None:
    per_hidden = _CACHE.setdefault(tp_group, {})
    cached = per_hidden.get(hidden)
    if cached is not None:
        return None if isinstance(cached, _Disabled) else cached
    if torch.cuda.is_current_stream_capturing():
        return None

    cpu_group = tp_group.cpu_group
    # Compile and agree across TP ranks before the PeerBuffer IPC handshake so
    # a build/JIT failure on one rank never strands peers in the collective.
    compiled: tuple[Any, int] | None = None
    try:
        compiled = _compile_kernel(hidden, _MAX_ROWS)
    except Exception as exc:
        logger.warning_once(
            "Lamport fused AR+RMSNorm unavailable (compile failed: %s); "
            "falling back to unfused all-reduce + RMSNorm.",
            exc,
            scope="global",
        )
    if not tp_agree(compiled is not None, cpu_group) or compiled is None:
        per_hidden[hidden] = _DISABLED
        return None

    launcher, inbox_bytes = compiled
    try:
        state = LamportTwoShotARRMSNorm(
            cpu_group,
            tp_group.rank_in_group,
            hidden,
            _MAX_ROWS,
            device,
            launcher,
            inbox_bytes,
        )
    except Exception as exc:
        logger.warning_once(
            "Lamport fused AR+RMSNorm init failed (%s); "
            "falling back to unfused all-reduce + RMSNorm.",
            exc,
            scope="global",
        )
        per_hidden[hidden] = _DISABLED
        return None

    per_hidden[hidden] = state
    weakref.finalize(tp_group, state.close)
    logger.info_once(
        "Enabled FlyDSL two-shot Lamport fused AR+RMSNorm (hidden=%d, max_rows=%d).",
        hidden,
        _MAX_ROWS,
        scope="global",
    )
    return state


def maybe_lamport_ar_rmsnorm(
    hidden_states: torch.Tensor,
    norm: RMSNorm,
) -> torch.Tensor | None:
    """Run fused TP8 two-shot Lamport AR + RMSNorm (no residual) when eligible.

    Lazily initializes the peer inbox on the first eager call (even when
    `num_tokens > _MAX_ROWS`, e.g. during `profile_run`) so the buffer is ready
    before CUDA graph capture without touching `vllm preload`. Returns `None`
    when the caller should fall back to `norm(all_reduce(hidden_states))`.
    """
    if (
        hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or not norm.has_weight
        or norm.variance_size_override is not None
        or norm.weight.dtype != torch.bfloat16
        or envs.VLLM_BATCH_INVARIANT
        or not on_gfx950()
        or not rocm_aiter_ops.is_enabled()
    ):
        return None

    num_tokens, hidden = hidden_states.shape
    packs_per_rank, rem = divmod(hidden, _WORLD_SIZE * _PACK_ELEMS)
    if (
        rem != 0
        or not (0 < packs_per_rank <= _WAVE_SIZE)
        or norm.weight.shape != (hidden,)
    ):
        return None

    tp_group = get_tp_group()
    if tp_group.world_size != _WORLD_SIZE:
        return None

    aiter_ar = rocm_aiter_ops.get_aiter_allreduce()
    if aiter_ar is None or not aiter_ar.lamport_enabled:
        return None

    state = _get_or_init(tp_group, hidden, hidden_states.device)
    if state is None or not (0 < num_tokens <= _MAX_ROWS):
        return None

    return state(hidden_states, norm.weight, norm.variance_epsilon)
