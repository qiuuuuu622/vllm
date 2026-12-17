# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCIe-IPC vocab all-to-all with fused transpose (flat & 4+4 hierarchical).

Replaces NCCL `all_to_all_single` (`ncclDevKernel_SendRecv`) + separate transpose
in `--enable-batch-sharded-sampling` (Target + Draft).

Modes:
- `flat` (TP2/TP4, or verified single-socket TP8 with zero `SYS` links):
  Single-kernel SM direct PCIe-IPC P2P push into 2-slot double-buffered slabs
  with Latin-square peer rotation.
- `hier_4plus4` (dual-socket TP8 with verified ordered `4+4 SYS` islands
  `{0..3}` + `{4..7}`):
  1. Cross-socket `r <-> r^4` transfer runs on a dedicated high-priority
     `copy_stream` via `cudaMemcpyAsync` (Copy Engine DMA -> ~20-24 GB/s across
     `SYS` instead of SM direct P2P ~2-3 GB/s), into a single fixed per-rank
     `ce_stage` guarded by 1-to-1 monotonic `ce_consumed`/`ce_arrived` flags.
  2. Stage 1 (`HierStage1IntraIslandKernel`) overlaps 100% with the Copy Engine
     transfer: copies self shard into `out` and pushes intra-island peers via
     coalesced 128-bit SM P2P (`st.global.wt.v4.u32`) into double-buffered
     `island_slab[slot]`, then exits without waiting on `partner`.
  3. Early stream join (`main_stream.wait_event(_copy_done)`) guarantees
     `copy_stream` completion before Stage 2 launches (deadlock-free even under
     `CUDA_DEVICE_MAX_CONNECTIONS=1`).
  4. Stage 2 (`HierStage2RelayAndLandKernel`) waits `local.ce_arrived`, relays
     `partner`'s shard intra-island into `dst.island_slab[slot]`, releases
     `partner.ce_consumed` from the last CTA via `atom.acq_rel.gpu.global.add`,
     performs a single combined intra-island `island_done` sync covering both
     `col r` and `col partner`, lands local HBM slab into `out`, and retires
     `island_ready`.
- `disabled` (scrambled dual-socket `SYS` or unprobeable TP8 topology):
  Hard-disabled to prevent SM direct P2P across `SYS`; caller falls back to
  PyNCCL cleanly.
"""

from __future__ import annotations

import ctypes
from functools import cache
from typing import Any, Literal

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
_ISLAND_SIZE = 4

VocabAllToAllMode = Literal["flat", "hier_4plus4", "disabled"]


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
    """Wraparound-safe system-scope acquire spin-wait until
    `int32(seen - target) >= 0`."""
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
def _atom_add_acq_rel_gpu_i32(
    address: Int64, value: Int32, *, loc=None, ip=None
) -> Int32:
    """GPU-scope acquire-release atomic add returning the previous uint32 value."""
    return Int32(
        _asm(
            T.i32(),
            [
                Int64(address).ir_value(loc=loc, ip=ip),
                Int32(value).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            True,
            loc,
            ip,
        )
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
    """Return `(done_flags_off, ready_flags_off, total_bytes)` for a 2-slot
    flat slab."""
    assert slot_bytes > 0 and slot_bytes % 256 == 0
    flag_entries = 2 * tp_size * ctas_per_peer
    flag_region = flag_entries * _FLAG_STRIDE_BYTES
    done_off = 2 * slot_bytes
    ready_off = done_off + flag_region
    total_bytes = ready_off + flag_region
    return done_off, ready_off, total_bytes


def compute_hier_slab_layout(
    slot_bytes: int,
    ce_stage_bytes: int | None = None,
    ctas_per_peer: int = _CTAS_PER_PEER,
) -> tuple[int, int, int, int, int, int, int]:
    """Return `(ce_stage_off, island_done_off, island_ready_off, ce_arrived_off,
    ce_consumed_off, ce_read_cnt_off, total_bytes)` for a 4+4 hierarchical slab.

    Layout (all data buffers 256B-aligned; each flag owns a 128B cache line):
    - `[0, slot_bytes)`: `island_slab[0]`
    - `[slot_bytes, 2*slot_bytes)`: `island_slab[1]`
    - `[ce_stage_off, ce_stage_off + ce_stage_bytes)`: single fixed `ce_stage`
      (static destination pointer required for CUDA-Graph-captured `cudaMemcpyAsync`)
    - `island_done[2][4][ctas_per_peer]`, `island_ready[2][4][ctas_per_peer]`
    - `ce_arrived_flag`, `ce_consumed_flag`, `ce_read_cnt`
    """
    stage_bytes = slot_bytes if ce_stage_bytes is None else ce_stage_bytes
    assert slot_bytes > 0 and slot_bytes % 256 == 0
    assert stage_bytes > 0 and stage_bytes % 256 == 0
    assert ctas_per_peer > 0 and (ctas_per_peer & (ctas_per_peer - 1)) == 0
    ce_stage_off = 2 * slot_bytes
    island_flag_region = 2 * _ISLAND_SIZE * ctas_per_peer * _FLAG_STRIDE_BYTES
    island_done_off = ce_stage_off + stage_bytes
    island_ready_off = island_done_off + island_flag_region
    ce_arrived_off = island_ready_off + island_flag_region
    ce_consumed_off = ce_arrived_off + _FLAG_STRIDE_BYTES
    ce_read_cnt_off = ce_consumed_off + _FLAG_STRIDE_BYTES
    total_bytes = ce_read_cnt_off + _FLAG_STRIDE_BYTES
    return (
        ce_stage_off,
        island_done_off,
        island_ready_off,
        ce_arrived_off,
        ce_consumed_off,
        ce_read_cnt_off,
        total_bytes,
    )


class VocabAllToAllKernel:
    """Single-kernel SM direct PCIe-IPC all-to-all + fused transpose (flat mode)."""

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
            # Self-shard: direct local HBM copy into transposed output, zero IPC.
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

            # Phase 1: Wait until peer `dst` finishes reading `slot` (gen_next - 2).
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


class CeWaitPartnerReadyKernel:
    """1-thread pre-send gate on `copy_stream`: waits until partner finished reading
    its single fixed `ce_stage` from the previous generation."""

    @cute.jit
    def __call__(
        self,
        local_ce_consumed_addr: Int64,
        ce_wait_gen_ptr: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(local_ce_consumed_addr, ce_wait_gen_ptr).launch(
            grid=(1, 1, 1),
            block=[1, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, local_ce_consumed_addr: Int64, ce_wait_gen_ptr: Int64):
        gen = _ld_i32(ce_wait_gen_ptr)
        _wait_sys_ge_i32(local_ce_consumed_addr, gen)
        _st_i32(ce_wait_gen_ptr, gen + Int32(1))


class CeSignalPartnerArrivedKernel:
    """1-thread post-send release on `copy_stream`: signals `partner.ce_arrived`
    after `cudaMemcpyAsync` has populated `partner.ce_stage`."""

    @cute.jit
    def __call__(
        self,
        partner_ce_arrived_addr: Int64,
        ce_send_gen_ptr: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(partner_ce_arrived_addr, ce_send_gen_ptr).launch(
            grid=(1, 1, 1),
            block=[1, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, partner_ce_arrived_addr: Int64, ce_send_gen_ptr: Int64):
        gen_next = _ld_i32(ce_send_gen_ptr) + Int32(1)
        _fence_sys()
        _st_release_sys_i32(partner_ce_arrived_addr, gen_next)
        _st_i32(ce_send_gen_ptr, gen_next)


class HierStage1IntraIslandKernel:
    """Stage 1 of 4+4 hierarchical all-to-all (overlaps with cross-socket CE):
    copies self shard -> `out` and pushes intra-island shards into peers'
    double-buffered `island_slab[slot]`. Exits without waiting on `partner`."""

    def __init__(
        self,
        slot_bytes: int,
        ce_stage_bytes: int,
        ctas_per_peer: int = _CTAS_PER_PEER,
    ):
        self.slot_bytes = slot_bytes
        self.ce_stage_bytes = ce_stage_bytes
        self.ctas_per_peer = ctas_per_peer
        (
            _,
            _,
            self.island_ready_off,
            _,
            _,
            _,
            _,
        ) = compute_hier_slab_layout(slot_bytes, ce_stage_bytes, ctas_per_peer)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        out_ptr: Int64,
        cta_gen_ptr: Int64,
        ip0: Int64,
        ip1: Int64,
        ip2: Int64,
        ip3: Int64,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        island_src_base_row: Int32,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            src_ptr,
            out_ptr,
            cta_gen_ptr,
            ip0,
            ip1,
            ip2,
            ip3,
            s0,
            s1,
            s2,
            s3,
            island_src_base_row,
            num_local_rows,
            vec4_per_row,
            my_rank,
        ).launch(
            grid=(_ISLAND_SIZE * self.ctas_per_peer, 1, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        out_ptr: Int64,
        cta_gen_ptr: Int64,
        ip0: Int64,
        ip1: Int64,
        ip2: Int64,
        ip3: Int64,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        island_src_base_row: Int32,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()
        peer_step = cta_id // self.ctas_per_peer
        sub = cta_id % self.ctas_per_peer
        local_rank = my_rank & Int32(3)
        dst_local = (local_rank + peer_step) & Int32(3)

        splits = (s0, s1, s2, s3)
        island_peers = (ip0, ip1, ip2, ip3)
        send_off = island_src_base_row
        send_cnt = Int32(0)
        peer_base = Int64(0)
        local_base = Int64(0)
        for k in cutlass.range_constexpr(_ISLAND_SIZE):
            if k < dst_local:
                send_off = send_off + splits[k]
            if k == dst_local:
                send_cnt = splits[k]
                peer_base = island_peers[k]
            if k == local_rank:
                local_base = island_peers[k]

        row_bytes = Int64(vec4_per_row) * 16
        full_row_bytes = Int64(8) * row_bytes
        v_stride = self.ctas_per_peer * _THREADS
        v_init = sub * _THREADS + tid
        n_v_iters = (vec4_per_row + v_stride - 1) // v_stride

        if peer_step == 0:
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
            gen = _ld_i32(cta_gen_ptr + Int64(cta_id) * 4)
            gen_next = gen + Int32(1)
            slot = gen & Int32(1)
            need_ready = gen_next - Int32(2)

            local_ready_addr = (
                local_base
                + Int64(self.island_ready_off)
                + Int64((slot * _ISLAND_SIZE + dst_local) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )
            if tid == 0:
                _wait_sys_ge_i32(local_ready_addr, need_ready)
            cute.arch.barrier()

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


class HierStage2RelayAndLandKernel:
    """Stage 2 of 4+4 hierarchical all-to-all (launched after `wait_event(_copy_done)`):
    relays `partner`'s received `ce_stage` intra-island, releases `partner.ce_consumed`,
    syncs intra-island once (covering both `col r` and `col partner`), lands both into
    `out`, retires `island_ready`, and advances `cta_gen`."""

    def __init__(
        self,
        slot_bytes: int,
        ce_stage_bytes: int,
        ctas_per_peer: int = _CTAS_PER_PEER,
    ):
        self.slot_bytes = slot_bytes
        self.ce_stage_bytes = ce_stage_bytes
        self.ctas_per_peer = ctas_per_peer
        self.total_ctas = _ISLAND_SIZE * ctas_per_peer
        (
            self.ce_stage_off,
            self.island_done_off,
            self.island_ready_off,
            self.ce_arrived_off,
            self.ce_consumed_off,
            self.ce_read_cnt_off,
            _,
        ) = compute_hier_slab_layout(slot_bytes, ce_stage_bytes, ctas_per_peer)

    @cute.jit
    def __call__(
        self,
        out_ptr: Int64,
        cta_gen_ptr: Int64,
        partner_base: Int64,
        ip0: Int64,
        ip1: Int64,
        ip2: Int64,
        ip3: Int64,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            out_ptr,
            cta_gen_ptr,
            partner_base,
            ip0,
            ip1,
            ip2,
            ip3,
            s0,
            s1,
            s2,
            s3,
            num_local_rows,
            vec4_per_row,
            my_rank,
        ).launch(
            grid=(self.total_ctas, 1, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        out_ptr: Int64,
        cta_gen_ptr: Int64,
        partner_base: Int64,
        ip0: Int64,
        ip1: Int64,
        ip2: Int64,
        ip3: Int64,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()
        peer_step = cta_id // self.ctas_per_peer
        sub = cta_id % self.ctas_per_peer
        local_rank = my_rank & Int32(3)
        island_base = my_rank & Int32(4)
        partner = my_rank ^ Int32(4)
        dst_local = (local_rank + peer_step) & Int32(3)
        dst = island_base + dst_local
        dst_partner = dst ^ Int32(4)

        splits = (s0, s1, s2, s3)
        island_peers = (ip0, ip1, ip2, ip3)
        relay_off = Int32(0)
        send_cnt = Int32(0)
        peer_base = Int64(0)
        local_base = Int64(0)
        for k in cutlass.range_constexpr(_ISLAND_SIZE):
            if k < dst_local:
                relay_off = relay_off + splits[k]
            if k == dst_local:
                send_cnt = splits[k]
                peer_base = island_peers[k]
            if k == local_rank:
                local_base = island_peers[k]

        gen_addr = cta_gen_ptr + Int64(cta_id) * 4
        gen = _ld_i32(gen_addr)
        gen_next = gen + Int32(1)
        slot = gen & Int32(1)

        local_ce_arrived_addr = local_base + Int64(self.ce_arrived_off)
        if tid == 0:
            _wait_sys_ge_i32(local_ce_arrived_addr, gen_next)
        cute.arch.barrier()

        row_bytes = Int64(vec4_per_row) * 16
        full_row_bytes = Int64(8) * row_bytes
        v_stride = self.ctas_per_peer * _THREADS
        v_init = sub * _THREADS + tid
        n_v_iters = (vec4_per_row + v_stride - 1) // v_stride
        local_ce_stage_base = local_base + Int64(self.ce_stage_off)

        if peer_step == 0:
            for row in cutlass.range(num_local_rows, unroll=1):
                src_row = local_ce_stage_base + Int64(relay_off + row) * row_bytes
                dst_row = (
                    out_ptr + Int64(row) * full_row_bytes + Int64(partner) * row_bytes
                )
                for it in cutlass.range(n_v_iters, unroll=1):
                    v = it * v_stride + v_init
                    if v < vec4_per_row:
                        words = _ld_v4_global(src_row + Int64(v) * 16)
                        _st_v4_global(dst_row + Int64(v) * 16, words)
        else:
            peer_slot_base = peer_base + Int64(slot) * Int64(self.slot_bytes)
            for row in cutlass.range(send_cnt, unroll=1):
                src_row = local_ce_stage_base + Int64(relay_off + row) * row_bytes
                dst_row = (
                    peer_slot_base
                    + Int64(row) * full_row_bytes
                    + Int64(partner) * row_bytes
                )
                for it in cutlass.range(n_v_iters, unroll=1):
                    v = it * v_stride + v_init
                    if v < vec4_per_row:
                        words = _ld_v4_global(src_row + Int64(v) * 16)
                        _st_v4_wt(dst_row + Int64(v) * 16, words)

        cute.arch.barrier()
        if tid == 0:
            prev = _atom_add_acq_rel_gpu_i32(
                local_base + Int64(self.ce_read_cnt_off), Int32(1)
            )
            if ((prev + Int32(1)) & Int32(self.total_ctas - 1)) == Int32(0):
                _fence_sys()
                _st_release_sys_i32(
                    partner_base + Int64(self.ce_consumed_off), gen_next
                )

        if peer_step != 0:
            peer_done_addr = (
                peer_base
                + Int64(self.island_done_off)
                + Int64((slot * _ISLAND_SIZE + local_rank) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )
            local_done_addr = (
                local_base
                + Int64(self.island_done_off)
                + Int64((slot * _ISLAND_SIZE + dst_local) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )
            peer_ready_addr = (
                peer_base
                + Int64(self.island_ready_off)
                + Int64((slot * _ISLAND_SIZE + local_rank) * self.ctas_per_peer + sub)
                * _FLAG_STRIDE_BYTES
            )
            if tid == 0:
                _fence_sys()
                _st_release_sys_i32(peer_done_addr, gen_next)
                _wait_sys_ge_i32(local_done_addr, gen_next)
            cute.arch.barrier()

            local_slot_base = local_base + Int64(slot) * Int64(self.slot_bytes)
            for row in cutlass.range(num_local_rows, unroll=1):
                src_row_local = (
                    local_slot_base
                    + Int64(row) * full_row_bytes
                    + Int64(dst) * row_bytes
                )
                dst_row_local = (
                    out_ptr + Int64(row) * full_row_bytes + Int64(dst) * row_bytes
                )
                src_row_remote = (
                    local_slot_base
                    + Int64(row) * full_row_bytes
                    + Int64(dst_partner) * row_bytes
                )
                dst_row_remote = (
                    out_ptr
                    + Int64(row) * full_row_bytes
                    + Int64(dst_partner) * row_bytes
                )
                for it in cutlass.range(n_v_iters, unroll=1):
                    v = it * v_stride + v_init
                    if v < vec4_per_row:
                        words_l = _ld_v4_global(src_row_local + Int64(v) * 16)
                        _st_v4_global(dst_row_local + Int64(v) * 16, words_l)
                        words_r = _ld_v4_global(src_row_remote + Int64(v) * 16)
                        _st_v4_global(dst_row_remote + Int64(v) * 16, words_r)

            cute.arch.barrier()
            if tid == 0:
                _fence_sys()
                _st_release_sys_i32(peer_ready_addr, gen_next)

        if tid == 0:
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


@cache
def _compiled_hier_kernels(
    device_index: int, slot_bytes: int, ce_stage_bytes: int, ctas_per_peer: int
):
    with torch.accelerator.device_index(device_index):
        ce_wait = cute.compile(
            CeWaitPartnerReadyKernel(),
            Int64(0),
            Int64(0),
            make_fake_stream(),
        )
        ce_signal = cute.compile(
            CeSignalPartnerArrivedKernel(),
            Int64(0),
            Int64(0),
            make_fake_stream(),
        )
        stage1 = cute.compile(
            HierStage1IntraIslandKernel(
                slot_bytes, ce_stage_bytes, ctas_per_peer=ctas_per_peer
            ),
            *(Int64(0),) * 7,
            *(Int32(0),) * 8,
            make_fake_stream(),
        )
        stage2 = cute.compile(
            HierStage2RelayAndLandKernel(
                slot_bytes, ce_stage_bytes, ctas_per_peer=ctas_per_peer
            ),
            *(Int64(0),) * 7,
            *(Int32(0),) * 7,
            make_fake_stream(),
        )
        return ce_wait, ce_signal, stage1, stage2


def _configured_slot_bytes() -> int:
    mb = envs.VLLM_VOCAB_ALL_TO_ALL_SLOT_MB
    return max(1, _DEFAULT_SLOT_MB if mb is None else mb) * 1024 * 1024


def decide_vocab_all_to_all_mode(
    tp_size: int, topologies: list[Any] | None
) -> tuple[VocabAllToAllMode, str]:
    """Select `flat`, `hier_4plus4`, or `disabled` from pure NVML link evidence.

    Enforces the SM120 dual-socket SYS veto: for TP8, flat direct-SM P2P is
    permitted only when all 8 ranks report complete, symmetric evidence with
    zero `SYS` links (single-socket). Ordered `4+4 SYS` islands select
    `hier_4plus4`; scrambled dual-socket or unprobeable topologies disable the
    IPC path cleanly so callers fall back to PyNCCL.
    """
    if tp_size in (2, 4):
        return "flat", f"tp={tp_size} single-island flat P2P"
    if tp_size != 8:
        return "disabled", f"unsupported tp_size={tp_size}"
    if not topologies or len(topologies) != 8:
        return "disabled", "tp=8 topology evidence missing or incomplete"

    by_rank = {int(t.rank): t for t in topologies}
    if set(by_rank) != set(range(8)):
        return "disabled", "tp=8 topology ranks must cover 0..7"

    failed = [int(t.rank) for t in topologies if getattr(t, "probe_error", None)]
    if failed:
        return "disabled", f"topology probe failed on ranks {failed}"

    hosts = {str(getattr(t, "hostname", "")) for t in topologies}
    uuids = [str(getattr(by_rank[r], "device_uuid", "")) for r in range(8)]
    if len(hosts) != 1 or any(not u for u in uuids) or len(set(uuids)) != 8:
        return "disabled", "tp=8 topology host/UUID evidence invalid"

    all_sys_false = True
    matches_ordered_4plus4 = True
    for left in range(8):
        for right in range(left + 1, 8):
            l_uuid, r_uuid = uuids[left], uuids[right]
            l_links, r_links = by_rank[left], by_rank[right]
            l_errs = getattr(l_links, "pair_errors", {}) or {}
            r_errs = getattr(r_links, "pair_errors", {}) or {}
            if r_uuid in l_errs or l_uuid in r_errs:
                return (
                    "disabled",
                    f"rank pair ({left}, {right}) was not probeable",
                )
            fwd = (getattr(l_links, "peer_system", {}) or {}).get(r_uuid)
            rev = (getattr(r_links, "peer_system", {}) or {}).get(l_uuid)
            if fwd is None or rev is None or fwd != rev:
                return (
                    "disabled",
                    f"rank pair ({left}, {right}) has incomplete/asymmetric SYS",
                )
            if fwd:
                all_sys_false = False
            expected_4plus4 = (left < 4) != (right < 4)
            if fwd != expected_4plus4:
                matches_ordered_4plus4 = False

    if matches_ordered_4plus4:
        return "hier_4plus4", "logical ranks 0..3 and 4..7 form ordered 4+4 SYS islands"
    if all_sys_false:
        return "flat", "single-socket tp=8 with zero SYS links"
    return (
        "disabled",
        "non-ordered dual-socket SYS topology (SM direct P2P across SYS vetoed)",
    )


def _resolve_vocab_all_to_all_mode(
    tp_size: int, cpu_group: Any, device_index: int
) -> tuple[VocabAllToAllMode, str]:
    if tp_size in (2, 4):
        return decide_vocab_all_to_all_mode(tp_size, None)
    if tp_size != 8:
        return "disabled", f"unsupported tp_size={tp_size}"
    try:
        from flashinfer.comm.pcie_ipc_collectives._ag_rs_topology import _rank_links
        from flashinfer.comm.pcie_ipc_collectives._topology import (
            collect_pcie_ipc_topology,
        )

        gathered = collect_pcie_ipc_topology(
            cpu_group, torch.device("cuda", device_index), probe_links=True
        )
        return decide_vocab_all_to_all_mode(
            tp_size, [_rank_links(item) for item in gathered]
        )
    except Exception as exc:
        return "disabled", f"topology probe unavailable ({type(exc).__name__}: {exc})"


class PcieIpcVocabAllToAll:
    """Per-TP-group PCIe-IPC workspace for batch-sharded vocab all-to-all."""

    def __init__(
        self,
        tp_group: Any,
        *,
        slot_bytes: int | None = None,
        ce_stage_bytes: int | None = None,
        ctas_per_peer: int = _CTAS_PER_PEER,
    ) -> None:
        self.disabled = True
        self.tp_group = tp_group
        self.tp_size = int(tp_group.world_size)
        self.rank = int(tp_group.rank_in_group)
        self.slot_bytes = _configured_slot_bytes() if slot_bytes is None else slot_bytes
        self.ce_stage_bytes = (
            self.slot_bytes if ce_stage_bytes is None else ce_stage_bytes
        )
        self.ctas_per_peer = ctas_per_peer
        self._mode: VocabAllToAllMode = "disabled"
        self._peer_ptrs: list[int] = []
        self._cta_gen: torch.Tensor | None = None
        self._ce_wait_gen: torch.Tensor | None = None
        self._ce_send_gen: torch.Tensor | None = None
        self._copy_stream: torch.cuda.Stream | None = None
        self._input_ready: torch.cuda.Event | None = None
        self._copy_done: torch.cuda.Event | None = None
        self._cudart: Any = None
        self._hier_offsets: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
        self._device_index: int = -1

        if self.tp_size not in _SUPPORTED_TP_SIZES:
            return
        if ctas_per_peer <= 0 or (ctas_per_peer & (ctas_per_peer - 1)) != 0:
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

        device_index = torch.accelerator.current_device_index()
        mode, mode_reason = _resolve_vocab_all_to_all_mode(
            self.tp_size, cpu_group, device_index
        )
        if mode == "disabled":
            logger.warning_once(
                "D20 PCIe-IPC vocab all-to-all disabled (%s); falling back to PyNCCL.",
                mode_reason,
            )
            return

        try:
            from flashinfer.comm import cuda_ipc
            from flashinfer.comm.cuda_ipc import create_shared_buffer, cudart

            ipc_barrier = cuda_ipc.barrier  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning_once(
                "D20 PCIe-IPC vocab all-to-all unavailable "
                "(flashinfer.comm.cuda_ipc): %s",
                exc,
            )
            return

        if mode == "hier_4plus4":
            from vllm.distributed.device_communicators.cuda_wrapper import (
                CudaRTLibrary,
            )

            self._cudart = CudaRTLibrary()
            (
                ce_stage_off,
                island_done_off,
                island_ready_off,
                ce_arrived_off,
                ce_consumed_off,
                ce_read_cnt_off,
                total_bytes,
            ) = compute_hier_slab_layout(
                self.slot_bytes, self.ce_stage_bytes, self.ctas_per_peer
            )
            self._hier_offsets = (
                ce_stage_off,
                island_done_off,
                island_ready_off,
                ce_arrived_off,
                ce_consumed_off,
                ce_read_cnt_off,
            )
        else:
            _, _, total_bytes = compute_slab_layout(
                self.tp_size, self.slot_bytes, self.ctas_per_peer
            )

        self._device_index = device_index
        self._mode = mode
        self._peer_ptrs = create_shared_buffer(total_bytes, group=cpu_group)
        # Zero local IPC slab (especially flags & read counter) before global barrier.
        cudart.cudaMemset(ctypes.c_void_p(self._peer_ptrs[self.rank]), 0, total_bytes)
        cudart.cudaDeviceSynchronize()
        ipc_barrier(cpu_group)

        dev = torch.device("cuda", device_index)
        if mode == "hier_4plus4":
            self._cta_gen = torch.zeros(
                _ISLAND_SIZE * self.ctas_per_peer, dtype=torch.int32, device=dev
            )
            self._ce_wait_gen = torch.zeros(1, dtype=torch.int32, device=dev)
            self._ce_send_gen = torch.zeros(1, dtype=torch.int32, device=dev)
            self._copy_stream = torch.cuda.Stream(device=dev, priority=-1)
            self._input_ready = torch.cuda.Event()
            self._copy_done = torch.cuda.Event()
            _compiled_hier_kernels(
                device_index,
                self.slot_bytes,
                self.ce_stage_bytes,
                self.ctas_per_peer,
            )
        else:
            self._cta_gen = torch.zeros(
                self.tp_size * self.ctas_per_peer, dtype=torch.int32, device=dev
            )
            _compiled_kernel(
                device_index, self.tp_size, self.slot_bytes, self.ctas_per_peer
            )

        self.disabled = False
        logger.info_once(
            "D20 PCIe-IPC vocab all-to-all initialized: mode=%s tp=%d slot=%d MiB "
            "ce_stage=%d MiB ctas=%d (%s)",
            self._mode,
            self.tp_size,
            self.slot_bytes // (1024 * 1024),
            self.ce_stage_bytes // (1024 * 1024),
            (_ISLAND_SIZE if self._mode == "hier_4plus4" else self.tp_size)
            * self.ctas_per_peer,
            mode_reason,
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
        if any(int(s) < 0 for s in send_splits):
            return False
        if int(num_local_rows) != int(send_splits[self.rank]):
            return False
        if (
            not logits_shard.is_cuda
            or logits_shard.dtype not in _SUPPORTED_DTYPES
            or logits_shard.dim() != 2
            or logits_shard.device.index != self._device_index
        ):
            return False
        total_rows = sum(int(s) for s in send_splits)
        if int(logits_shard.shape[0]) < total_rows:
            return False
        shard_width = int(logits_shard.shape[-1])
        row_bytes = shard_width * logits_shard.element_size()
        if row_bytes == 0 or row_bytes % 16 != 0:
            return False
        # Collective-safe bounds: pure function of send_splits (same on all ranks).
        max_rows = max((int(s) for s in send_splits), default=0)
        if max_rows * self.tp_size * row_bytes > self.slot_bytes:
            return False
        if self._mode == "hier_4plus4":
            island0_rows = sum(int(s) for s in send_splits[:_ISLAND_SIZE])
            island1_rows = sum(int(s) for s in send_splits[_ISLAND_SIZE:])
            if max(island0_rows, island1_rows) * row_bytes > self.ce_stage_bytes:
                return False
        return True

    def _all_to_all_hier_4plus4(
        self,
        src: torch.Tensor,
        out: torch.Tensor,
        send_splits: list[int],
        num_local_rows: int,
        row_bytes: int,
    ) -> torch.Tensor:
        assert self._cta_gen is not None
        assert self._ce_wait_gen is not None
        assert self._ce_send_gen is not None
        assert self._copy_stream is not None
        assert self._input_ready is not None
        assert self._copy_done is not None
        assert self._cudart is not None

        my_island = self.rank // _ISLAND_SIZE
        island_base = my_island * _ISLAND_SIZE
        partner = self.rank ^ _ISLAND_SIZE
        island0_rows = sum(int(s) for s in send_splits[:_ISLAND_SIZE])
        island1_rows = sum(int(s) for s in send_splits[_ISLAND_SIZE:])
        if my_island == 0:
            island_src_base_row = 0
            remote_start_row = island0_rows
            remote_rows = island1_rows
        else:
            island_src_base_row = island0_rows
            remote_start_row = 0
            remote_rows = island0_rows

        ce_stage_off, _, _, ce_arrived_off, ce_consumed_off, _ = self._hier_offsets
        local_base = self._peer_ptrs[self.rank]
        partner_base = self._peer_ptrs[partner]
        island_peers = [
            Int64(self._peer_ptrs[island_base + k]) for k in range(_ISLAND_SIZE)
        ]
        island_splits = [
            Int32(int(send_splits[island_base + k])) for k in range(_ISLAND_SIZE)
        ]

        main_stream = torch.cuda.current_stream(src.device)
        copy_stream = self._copy_stream
        cu_main = cuda.CUstream(main_stream.cuda_stream)
        cu_copy = cuda.CUstream(copy_stream.cuda_stream)

        ce_wait_fn, ce_signal_fn, stage1_fn, stage2_fn = _compiled_hier_kernels(
            self._device_index,
            self.slot_bytes,
            self.ce_stage_bytes,
            self.ctas_per_peer,
        )

        # Fork `copy_stream` after `src` is ready on `main_stream`.
        self._input_ready.record(main_stream)
        copy_stream.wait_event(self._input_ready)

        # copy_stream: 1) wait until partner finished reading its fixed ce_stage;
        #              2) Copy-Engine DMA across SYS (`r -> r^4`);
        #              3) release `partner.ce_arrived`.
        ce_wait_fn(
            Int64(local_base + ce_consumed_off),
            Int64(self._ce_wait_gen.data_ptr()),
            cu_copy,
        )
        remote_bytes = remote_rows * row_bytes
        if remote_bytes > 0:
            self._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(partner_base + ce_stage_off),
                ctypes.c_void_p(src.data_ptr() + remote_start_row * row_bytes),
                remote_bytes,
                ctypes.c_void_p(copy_stream.cuda_stream),
            )
        ce_signal_fn(
            Int64(partner_base + ce_arrived_off),
            Int64(self._ce_send_gen.data_ptr()),
            cu_copy,
        )
        self._copy_done.record(copy_stream)

        # main_stream Stage 1 (100% overlapped with cross-socket Copy Engine DMA).
        vec4_per_row = Int32(row_bytes // 16)
        stage1_fn(
            Int64(src.data_ptr()),
            Int64(out.data_ptr()),
            Int64(self._cta_gen.data_ptr()),
            *island_peers,
            *island_splits,
            Int32(island_src_base_row),
            Int32(int(num_local_rows)),
            vec4_per_row,
            Int32(self.rank),
            cu_main,
        )

        # Early join before Stage 2 prevents SM starvation / MAX_CONNECTIONS=1 deadlock.
        main_stream.wait_event(self._copy_done)

        # main_stream Stage 2: wait local.ce_arrived, relay intra-island, land & retire.
        stage2_fn(
            Int64(out.data_ptr()),
            Int64(self._cta_gen.data_ptr()),
            Int64(partner_base),
            *island_peers,
            *island_splits,
            Int32(int(num_local_rows)),
            vec4_per_row,
            Int32(self.rank),
            cu_main,
        )
        return out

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

        if self._mode == "hier_4plus4":
            return self._all_to_all_hier_4plus4(
                src, out, send_splits, num_local_rows, row_bytes
            )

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
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
            if torch.cuda.is_available() and self._device_index >= 0:
                torch.accelerator.synchronize(self._device_index)
            from flashinfer.comm.cuda_ipc import free_shared_buffer

            free_shared_buffer(self._peer_ptrs, group=self.tp_group.cpu_group)
        finally:
            self._peer_ptrs = []
            self._copy_stream = None
            self._input_ready = None
            self._copy_done = None
            self.disabled = True


_WORKSPACES: dict[int, PcieIpcVocabAllToAll] = {}


def _vocab_all_to_all_pcie_ipc_enabled() -> bool:
    return envs.VLLM_VOCAB_ALL_TO_ALL_PCIE_IPC


def warmup_pcie_ipc_vocab_all_to_all(tp_group: Any) -> PcieIpcVocabAllToAll | None:
    """Eagerly allocate & compile the PCIe-IPC vocab all-to-all workspace before
    CUDA Graph capture when `VLLM_VOCAB_ALL_TO_ALL_PCIE_IPC=1`."""
    if not _vocab_all_to_all_pcie_ipc_enabled():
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
    """Run PCIe-IPC vocab all-to-all + fused transpose when enabled and eligible;
    returns `None` to fall back cleanly to PyNCCL."""
    if not _vocab_all_to_all_pcie_ipc_enabled():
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
