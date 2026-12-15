# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-kernel SM direct PCIe-IPC P2P vocab all-to-all with fused transpose.

Replaces NCCL `all_to_all_single` (`ncclDevKernel_SendRecv` on `grid=[2,1,1]`,
~218 us/call on 8x RTX PRO 6000 PCIe Gen5) + separate transpose (`~4.5 us`)
in `--enable-batch-sharded-sampling` (Target + Draft).

Design:
- Uses `flashinfer.comm.cuda_ipc.create_shared_buffer` for 2-slot double-buffered
  IPC slabs per rank (default 16 MiB/slot -> covers up to 64 local rows = 512
  tokens at vocab shard 16160 BF16; 32 MiB/GPU VRAM).
- Grid = `(tp_size * ctas_per_peer, 1, 1)` (`32` CTAs at TP8, `ctas_per_peer=4`),
  256 threads/CTA, rotated peer schedule `dst = (my_rank + peer_step) % tp_size`
  to eliminate PCIe switch incast.
- Each remote CTA pushes its slice with coalesced 128-bit `st.global.wt.v4.u32`
  directly into peer `dst`'s transposed `[num_local_rows, tp_size, shard_width]`
  layout, signals `peer_done` (`fence.acq_rel.sys` + `st.release.sys.global.u32`),
  waits locally on `local_done` (`ld.acquire.sys.global.u32` + `nanosleep(64)`),
  copies from local HBM slab into caller-owned `out`, and signals `peer_ready`.
- Per-CTA monotonic `uint32` `cta_gen` with wraparound-safe modular comparison
  and scalar `Int32` `split0..split7` kernel args -> 0 H2D metadata copies,
  0 host-node patching, 100% deadlock-free & FULL CUDA-graph capture/replay safe.
"""

from __future__ import annotations

import ctypes
import os
from functools import cache
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_SUPPORTED_TP_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_CTAS_PER_PEER = 4
_THREADS = 256
_FLAG_STRIDE_BYTES = 128  # 1 cache line / sector per flag -> zero false sharing
_DEFAULT_SLOT_MB = 16


def _asm(result, operands, text, constraints, side_effects, loc, ip):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v4_nc(address: Int64, *, loc=None, ip=None) -> list:
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),  # type: ignore[attr-defined]
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        False,
        loc,
        ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), loaded, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def _ld_v4_global(address: Int64, *, loc=None, ip=None) -> list:
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),  # type: ignore[attr-defined]
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc,
        ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), loaded, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def _st_v4_wt(address: Int64, words: list, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            *(Uint32(w).ir_value(loc=loc, ip=ip) for w in words),
        ],
        "st.global.wt.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _st_v4_global(address: Int64, words: list, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            *(Uint32(w).ir_value(loc=loc, ip=ip) for w in words),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _fence_sys(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.sys;", "", True, loc, ip)


@dsl_user_op
def _st_release_sys_i32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.release.sys.global.u32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _wait_sys_ge_i32(address: Int64, target: Int32, *, loc=None, ip=None) -> None:
    """Wraparound-safe system-scope acquire spin-wait until `int32(seen - target) >= 0`."""
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int32(target).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        ".reg .u32 seen, diff;\n"
        ".reg .s32 sdiff;\n"
        ".reg .pred p_done;\n"
        "D20_WAIT_LOOP:\n"
        "  ld.acquire.sys.global.u32 seen, [$0];\n"
        "  sub.u32 diff, seen, $1;\n"
        "  mov.b32 sdiff, diff;\n"
        "  setp.ge.s32 p_done, sdiff, 0;\n"
        "  @p_done bra.uni D20_WAIT_DONE;\n"
        "  nanosleep.u32 64;\n"
        "  bra.uni D20_WAIT_LOOP;\n"
        "D20_WAIT_DONE:\n"
        "}",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _ld_i32(address: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_i32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


def compute_slab_layout(
    tp_size: int, slot_bytes: int, ctas_per_peer: int = _CTAS_PER_PEER
) -> tuple[int, int, int]:
    """Return `(done_flags_off, ready_flags_off, total_bytes)` for a 2-slot IPC slab."""
    assert slot_bytes > 0 and slot_bytes % 256 == 0
    flag_entries = 2 * tp_size * ctas_per_peer
    flag_region = flag_entries * _FLAG_STRIDE_BYTES
    done_off = 2 * slot_bytes
    ready_off = done_off + flag_region
    total_bytes = ready_off + flag_region
    return done_off, ready_off, total_bytes


class VocabAllToAllKernel:
    """Single-kernel SM direct PCIe-IPC all-to-all + fused transpose."""

    def __init__(
        self,
        tp_size: int,
        slot_bytes: int,
        ctas_per_peer: int = _CTAS_PER_PEER,
    ):
        assert tp_size in _SUPPORTED_TP_SIZES
        self.tp_size = tp_size
        self.slot_bytes = slot_bytes
        self.ctas_per_peer = ctas_per_peer
        self.done_off, self.ready_off, _ = compute_slab_layout(
            tp_size, slot_bytes, ctas_per_peer
        )

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        out_ptr: Int64,
        cta_gen_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        p4: Int64,
        p5: Int64,
        p6: Int64,
        p7: Int64,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        s4: Int32,
        s5: Int32,
        s6: Int32,
        s7: Int32,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            src_ptr,
            out_ptr,
            cta_gen_ptr,
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            num_local_rows,
            vec4_per_row,
            my_rank,
        ).launch(
            grid=(self.tp_size * self.ctas_per_peer, 1, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        out_ptr: Int64,
        cta_gen_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        p4: Int64,
        p5: Int64,
        p6: Int64,
        p7: Int64,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        s4: Int32,
        s5: Int32,
        s6: Int32,
        s7: Int32,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()
        peer_step = cta_id // self.ctas_per_peer
        sub = cta_id % self.ctas_per_peer
        # Latin-square rotation eliminates PCIe switch / root-complex incast.
        dst = (my_rank + peer_step) % self.tp_size

        splits = (s0, s1, s2, s3, s4, s5, s6, s7)
        peers = (p0, p1, p2, p3, p4, p5, p6, p7)
        send_off = Int32(0)
        send_cnt = Int32(0)
        peer_base = Int64(0)
        local_base = Int64(0)
        for k in cutlass.range_constexpr(self.tp_size):
            if k < dst:
                send_off = send_off + splits[k]
            if k == dst:
                send_cnt = splits[k]
                peer_base = peers[k]
            if k == my_rank:
                local_base = peers[k]

        row_bytes = Int64(vec4_per_row) * 16
        full_row_bytes = Int64(self.tp_size) * row_bytes
        v_stride = self.ctas_per_peer * _THREADS
        v_init = sub * _THREADS + tid
        n_v_iters = (vec4_per_row + v_stride - 1) // v_stride

        if dst == my_rank:
            # Self-shard: direct local HBM copy into transposed output, zero IPC traffic.
            for row in cutlass.range(num_local_rows, unroll=1):
                src_row = src_ptr + Int64(send_off + row) * row_bytes
                dst_row = (
                    out_ptr + Int64(row) * full_row_bytes + Int64(my_rank) * row_bytes
                )
                for it in cutlass.range(n_v_iters, unroll=1):
                    v = it * v_stride + v_init
                    if v < vec4_per_row:
                        words = _ld_v4_nc(src_row + Int64(v) * 16)
                        _st_v4_global(dst_row + Int64(v) * 16, words)
        else:
            gen_addr = cta_gen_ptr + Int64(cta_id) * 4
            gen = _ld_i32(gen_addr)
            gen_next = gen + Int32(1)
            slot = gen & Int32(1)
            need_ready = gen_next - Int32(2)

            local_ready_addr = (
                local_base
                + Int64(self.ready_off)
                + Int64((slot * self.tp_size + dst) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )
            local_done_addr = (
                local_base
                + Int64(self.done_off)
                + Int64((slot * self.tp_size + dst) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )
            peer_done_addr = (
                peer_base
                + Int64(self.done_off)
                + Int64((slot * self.tp_size + my_rank) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )
            peer_ready_addr = (
                peer_base
                + Int64(self.ready_off)
                + Int64((slot * self.tp_size + my_rank) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )

            # Phase 1: Wait until peer `dst` has finished reading `slot` from gen_next - 2.
            if tid == 0:
                _wait_sys_ge_i32(local_ready_addr, need_ready)
            cute.arch.barrier()

            # Phase 2: Coalesced 128-bit P2P write-through push directly into peer's
            # transposed `[num_local_rows, tp_size, shard_width]` slot layout.
            peer_slot_base = peer_base + Int64(slot) * Int64(self.slot_bytes)
            for row in cutlass.range(send_cnt, unroll=1):
                src_row = src_ptr + Int64(send_off + row) * row_bytes
                dst_row = (
                    peer_slot_base
                    + Int64(row) * full_row_bytes
                    + Int64(my_rank) * row_bytes
                )
                for it in cutlass.range(n_v_iters, unroll=1):
                    v = it * v_stride + v_init
                    if v < vec4_per_row:
                        words = _ld_v4_nc(src_row + Int64(v) * 16)
                        _st_v4_wt(dst_row + Int64(v) * 16, words)

            cute.arch.barrier()
            if tid == 0:
                _fence_sys()
                _st_release_sys_i32(peer_done_addr, gen_next)

            # Phase 3: Spin locally on peer `dst`'s completion flag, then copy peer's
            # shard from our local HBM slab into caller-owned `out`.
            if tid == 0:
                _wait_sys_ge_i32(local_done_addr, gen_next)
            cute.arch.barrier()

            local_slot_base = local_base + Int64(slot) * Int64(self.slot_bytes)
            for row in cutlass.range(num_local_rows, unroll=1):
                src_row = (
                    local_slot_base
                    + Int64(row) * full_row_bytes
                    + Int64(dst) * row_bytes
                )
                dst_row = out_ptr + Int64(row) * full_row_bytes + Int64(dst) * row_bytes
                for it in cutlass.range(n_v_iters, unroll=1):
                    v = it * v_stride + v_init
                    if v < vec4_per_row:
                        words = _ld_v4_global(src_row + Int64(v) * 16)
                        _st_v4_global(dst_row + Int64(v) * 16, words)

            cute.arch.barrier()
            if tid == 0:
                _fence_sys()
                _st_release_sys_i32(peer_ready_addr, gen_next)
                _st_i32(gen_addr, gen_next)


@cache
def _compiled_kernel(
    device_index: int, tp_size: int, slot_bytes: int, ctas_per_peer: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            VocabAllToAllKernel(tp_size, slot_bytes, ctas_per_peer=ctas_per_peer),
            *(Int64(0),) * 11,
            *(Int32(0),) * 11,
            make_fake_stream(),
        )


def _configured_slot_bytes() -> int:
    raw = os.environ.get("VLLM_D20_SHARDED_COMM_SLOT_MB", str(_DEFAULT_SLOT_MB)).strip()
    mb = max(1, int(raw)) if raw else _DEFAULT_SLOT_MB
    return mb * 1024 * 1024


class PcieIpcVocabAllToAll:
    """Per-TP-group PCIe-IPC workspace for batch-sharded vocab all-to-all."""

    def __init__(
        self,
        tp_group: Any,
        *,
        slot_bytes: int | None = None,
        ctas_per_peer: int = _CTAS_PER_PEER,
    ) -> None:
        self.disabled = True
        self.tp_group = tp_group
        self.tp_size = int(tp_group.world_size)
        self.rank = int(tp_group.rank_in_group)
        self.slot_bytes = _configured_slot_bytes() if slot_bytes is None else slot_bytes
        self.ctas_per_peer = ctas_per_peer
        self._peer_ptrs: list[int] = []
        self._cta_gen: torch.Tensor | None = None
        self._device_index: int = -1

        if self.tp_size not in _SUPPORTED_TP_SIZES:
            return
        if not torch.cuda.is_available():
            return

        from vllm.distributed.device_communicators.custom_all_reduce import (
            _all_ranks_true,
            _can_p2p,
        )
        from vllm.distributed.parallel_state import in_the_same_node_as

        cpu_group = tp_group.cpu_group
        same_node = all(in_the_same_node_as(cpu_group, source_rank=0))
        if not same_node:
            return
        if not _all_ranks_true(cpu_group, _can_p2p(self.rank, self.tp_size)):
            return

        try:
            from flashinfer.comm import cuda_ipc
            from flashinfer.comm.cuda_ipc import create_shared_buffer, cudart

            ipc_barrier = cuda_ipc.barrier  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning_once(
                "D20 PCIe-IPC vocab all-to-all unavailable (flashinfer.comm.cuda_ipc): %s",
                exc,
            )
            return

        _, _, total_bytes = compute_slab_layout(
            self.tp_size, self.slot_bytes, self.ctas_per_peer
        )
        device_index = torch.cuda.current_device()
        self._device_index = device_index
        self._peer_ptrs = create_shared_buffer(total_bytes, group=cpu_group)
        # Zero local IPC slab (especially done/ready flags) before global barrier.
        cudart.cudaMemset(ctypes.c_void_p(self._peer_ptrs[self.rank]), 0, total_bytes)
        cudart.cudaDeviceSynchronize()
        ipc_barrier(cpu_group)

        self._cta_gen = torch.zeros(
            self.tp_size * self.ctas_per_peer,
            dtype=torch.int32,
            device=torch.device("cuda", device_index),
        )
        # Precompile CuTe-DSL kernel before CUDA Graph capture.
        _compiled_kernel(
            device_index, self.tp_size, self.slot_bytes, self.ctas_per_peer
        )
        self.disabled = False
        logger.info_once(
            "D20 PCIe-IPC vocab all-to-all initialized: tp=%d slot=%d MiB ctas=%d",
            self.tp_size,
            self.slot_bytes // (1024 * 1024),
            self.tp_size * self.ctas_per_peer,
        )

    def supports(
        self,
        logits_shard: torch.Tensor,
        send_splits: list[int],
        num_local_rows: int,
    ) -> bool:
        if self.disabled or self._cta_gen is None:
            return False
        if len(send_splits) != self.tp_size:
            return False
        if (
            not logits_shard.is_cuda
            or logits_shard.dtype not in _SUPPORTED_DTYPES
            or logits_shard.dim() != 2
            or logits_shard.device.index != self._device_index
        ):
            return False
        shard_width = int(logits_shard.shape[-1])
        row_bytes = shard_width * logits_shard.element_size()
        if row_bytes == 0 or row_bytes % 16 != 0:
            return False
        max_rows = max(max(send_splits, default=0), int(num_local_rows))
        if max_rows * self.tp_size * row_bytes > self.slot_bytes:
            return False
        return True

    def all_to_all_vocab_shards(
        self,
        logits_shard: torch.Tensor,
        send_splits: list[int],
        num_local_rows: int,
    ) -> torch.Tensor:
        src = logits_shard.contiguous()
        shard_width = int(src.shape[-1])
        row_bytes = shard_width * src.element_size()
        assert row_bytes % 16 == 0 and src.data_ptr() % 16 == 0
        out = src.new_empty(num_local_rows, self.tp_size * shard_width)
        assert out.data_ptr() % 16 == 0

        padded_peers = [Int64(p) for p in self._peer_ptrs] + [Int64(0)] * (
            8 - self.tp_size
        )
        padded_splits = [Int32(int(s)) for s in send_splits] + [Int32(0)] * (
            8 - self.tp_size
        )
        assert self._cta_gen is not None
        cu_stream = cuda.CUstream(torch.cuda.current_stream(src.device).cuda_stream)
        _compiled_kernel(
            self._device_index, self.tp_size, self.slot_bytes, self.ctas_per_peer
        )(
            Int64(src.data_ptr()),
            Int64(out.data_ptr()),
            Int64(self._cta_gen.data_ptr()),
            *padded_peers,
            *padded_splits,
            Int32(int(num_local_rows)),
            Int32(row_bytes // 16),
            Int32(self.rank),
            cu_stream,
        )
        return out

    def close(self) -> None:
        if not self._peer_ptrs:
            return
        try:
            from flashinfer.comm.cuda_ipc import free_shared_buffer

            free_shared_buffer(self._peer_ptrs, group=self.tp_group.cpu_group)
        finally:
            self._peer_ptrs = []
            self.disabled = True


_WORKSPACES: dict[int, PcieIpcVocabAllToAll] = {}


def _d20_sharded_comm_pcie_ipc_enabled() -> bool:
    return bool(
        getattr(
            envs,
            "VLLM_D20_SHARDED_COMM_PCIE_IPC",
            os.environ.get("VLLM_D20_SHARDED_COMM_PCIE_IPC", "0").strip().lower()
            in ("1", "true", "yes", "on"),
        )
    )


def warmup_pcie_ipc_vocab_all_to_all(tp_group: Any) -> PcieIpcVocabAllToAll | None:
    """Eagerly allocate & compile the PCIe-IPC vocab all-to-all workspace before
    CUDA Graph capture when `VLLM_D20_SHARDED_COMM_PCIE_IPC=1`."""
    if not _d20_sharded_comm_pcie_ipc_enabled():
        return None
    if tp_group is None or getattr(tp_group, "world_size", 1) <= 1:
        return None
    key = id(tp_group)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = PcieIpcVocabAllToAll(tp_group)
        _WORKSPACES[key] = ws
    return ws


def maybe_pcie_ipc_all_to_all_vocab_shards(
    tp_group: Any,
    logits_shard: torch.Tensor,
    send_splits: list[int],
    num_local_rows: int,
) -> torch.Tensor | None:
    """Run direct PCIe-IPC vocab all-to-all + fused transpose when enabled and
    eligible; returns `None` to fall back cleanly to PyNCCL."""
    if not _d20_sharded_comm_pcie_ipc_enabled():
        return None
    key = id(tp_group)
    ws = _WORKSPACES.get(key)
    if ws is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        ws = PcieIpcVocabAllToAll(tp_group)
        _WORKSPACES[key] = ws
    if not ws.supports(logits_shard, send_splits, num_local_rows):
        return None
    return ws.all_to_all_vocab_shards(logits_shard, send_splits, num_local_rows)
