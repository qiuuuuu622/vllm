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
     `ce_stage` guarded by hardware CUDA stream memory operations
     (`cuStreamWaitValue32` / `cuStreamWriteValue32` binary wait-and-clear flags,
     with automatic collective fallback to 1-thread monotonic SM sync kernels if
     stream memops are unavailable or `B12X_PCIE_DMA_STREAM_MEMOPS=0`).
  2. Stage 1 (`HierStage1IntraIslandKernel`) overlaps 100% with the Copy Engine
     transfer: copies self shard into `out` and pushes intra-island peers via
     coalesced 128-bit SM P2P (`st.global.wt.v4.u32`) into double-buffered
     `island_slab[slot]`, then exits without waiting on `partner`.
  3. Early stream join (`main_stream.wait_event(_copy_done)`) guarantees
     `copy_stream` completion before Stage 2 launches (deadlock-free even under
     `CUDA_DEVICE_MAX_CONNECTIONS=1` or single-PBDMA CUDA Graph linearization).
  4. Stage 2 splits into a compact P2P relay (`HierStage2RelayKernel`, 16 CTAs)
     that relays `partner`'s shard intra-island, releases `partner.ce_consumed`
     via `atom.acq_rel.gpu.global.add`, and performs a single combined
     intra-island `island_done` sync covering both `col r` and `col partner`,
     followed by a wide local-HBM landing kernel (`HierStage2LandKernel`,
     default `3 * 32 = 96` CTAs) that copies all 6 non-local columns from
     `island_slab[slot]` into `out` at full SM120 HBM bandwidth and retires
     `island_ready`.
- `disabled` (scrambled dual-socket `SYS` or unprobeable TP8 topology):
  Hard-disabled to prevent SM direct P2P across `SYS`; caller falls back to
  PyNCCL cleanly.
"""

from __future__ import annotations

import ctypes
import os
from contextlib import suppress
from functools import cache
from typing import Any, Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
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
_LANDING_CTAS_PER_PEER = 32  # 3 * 32 = 96 CTAs: single wave on 188-SM SM120
_LANDING_V_CTAS = 4
_THREADS = 256
_FLAG_STRIDE_BYTES = 128  # 1 cache line / sector per flag -> zero false sharing
_DEFAULT_SLOT_MB = 16
_ISLAND_SIZE = 4

VocabAllToAllMode = Literal["flat", "hier_4plus4", "disabled"]


def _vocab_stream_memops_requested() -> bool:
    """Whether hardware CUDA stream memops are requested for `copy_stream` CE sync.

    Enabled by default (with live local + remote-IPC CUDA Graph probing and
    automatic collective fallback to SM sync kernels); explicitly disabled when
    `B12X_PCIE_DMA_STREAM_MEMOPS` is set to 0/false/off/no.
    """
    raw = os.getenv("B12X_PCIE_DMA_STREAM_MEMOPS", "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _vocab_stream_memops_flush_requested() -> bool:
    raw = os.getenv("B12X_PCIE_DMA_STREAM_MEMOPS_FLUSH", "0").strip().lower()
    return raw not in ("", "0", "false", "off", "no")


def _stream_write_value32(stream: cuda.CUstream, addr: int, value: int) -> None:
    """Stream-ordered 32-bit release write (`CU_STREAM_WRITE_VALUE_DEFAULT`)."""
    flags = int(cuda.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT)
    (err,) = cuda.cuStreamWriteValue32(
        stream, cuda.CUdeviceptr(int(addr)), int(value), flags
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuStreamWriteValue32 failed: {err}")


def _stream_wait_value32(
    stream: cuda.CUstream, addr: int, value: int, *, flush: bool = False
) -> None:
    """Stream-ordered 32-bit cyclic `>=` wait (`CU_STREAM_WAIT_VALUE_GEQ`)."""
    flags = int(cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)
    if flush:
        flags |= int(
            getattr(cuda.CUstreamWaitValue_flags, "CU_STREAM_WAIT_VALUE_FLUSH", 0)
        )
    (err,) = cuda.cuStreamWaitValue32(
        stream, cuda.CUdeviceptr(int(addr)), int(value), flags
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuStreamWaitValue32 failed: {err}")


def _probe_local_stream_memops(device_index: int) -> tuple[bool, bool]:
    """Probe local driver support for v2 32-bit stream memops, including
    2-stream CUDA Graph capture and 2x replay."""
    try:
        if not (
            hasattr(cuda, "cuStreamWriteValue32")
            and hasattr(cuda, "cuStreamWaitValue32")
        ):
            return False, False
        err, cu_dev = cuda.cuDeviceGet(device_index)
        if err != cuda.CUresult.CUDA_SUCCESS:
            return False, False
        can_flush = False
        if _vocab_stream_memops_flush_requested():
            flush_attr = getattr(
                cuda.CUdevice_attribute,
                "CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES",
                None,
            )
            if flush_attr is not None:
                f_err, val = cuda.cuDeviceGetAttribute(flush_attr, cu_dev)
                can_flush = f_err == cuda.CUresult.CUDA_SUCCESS and bool(val)

        dev = torch.device("cuda", device_index)
        with torch.accelerator.device_index(device_index):
            probe = torch.zeros(1, dtype=torch.int32, device=dev)
            main_stream = torch.cuda.Stream(device=dev)
            side_stream = torch.cuda.Stream(device=dev)
            cu_main = cuda.CUstream(main_stream.cuda_stream)
            cu_side = cuda.CUstream(side_stream.cuda_stream)
            addr = probe.data_ptr()

            _stream_write_value32(cu_side, addr, 1)
            side_stream.synchronize()
            if int(probe.item()) != 1:
                return False, False

            if can_flush:
                try:
                    _stream_wait_value32(cu_main, addr, 1, flush=True)
                except RuntimeError:
                    can_flush = False
                    _stream_wait_value32(cu_main, addr, 1, flush=False)
            else:
                _stream_wait_value32(cu_main, addr, 1, flush=False)
            _stream_write_value32(cu_main, addr, 0)
            main_stream.synchronize()
            if int(probe.item()) != 0:
                return False, False

            ev_fork = torch.cuda.Event()
            ev_sent = torch.cuda.Event()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=main_stream):
                ev_fork.record(main_stream)
                side_stream.wait_event(ev_fork)
                _stream_write_value32(cu_side, addr, 1)
                ev_sent.record(side_stream)
                main_stream.wait_event(ev_sent)
                _stream_wait_value32(cu_main, addr, 1, flush=can_flush)
                _stream_write_value32(cu_main, addr, 0)
                main_stream.wait_stream(side_stream)
            for _ in range(2):
                with torch.cuda.stream(main_stream):
                    graph.replay()
                main_stream.synchronize()
                if int(probe.item()) != 0:
                    return False, False
            return True, can_flush
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Vocab all-to-all local stream memops probe failed on cuda:%d: %s",
            device_index,
            exc,
        )
        return False, False


def _probe_remote_ipc_stream_memops(
    cpu_group: Any,
    device_index: int,
    cudart_lib: Any,
    partner_flag_ptr: int,
    local_flag_ptr: int,
    *,
    use_flush: bool,
) -> bool:
    """Two-phase deadlock-free cross-SYS CUDA-IPC CUDA Graph probe.

    Phase 1 captures+replays `cuStreamWriteValue32(partner_flag_ptr, 1)` and
    collectively confirms all ranks succeeded. Phase 2 verifies visibility via
    4-byte D2H `cudaMemcpy` before issuing any `cuStreamWaitValue32`, then
    captures+replays wait+clear back to `0` and confirms the flag is cleared.
    """
    world_size = dist.get_world_size(group=cpu_group)
    dev = torch.device("cuda", device_index)
    local_write_ok = False
    try:
        with torch.accelerator.device_index(device_index):
            stream = torch.cuda.Stream(device=dev)
            cu_stream = cuda.CUstream(stream.cuda_stream)
            write_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(write_graph, stream=stream):
                _stream_write_value32(cu_stream, partner_flag_ptr, 1)
            with torch.cuda.stream(stream):
                write_graph.replay()
            stream.synchronize()
            local_write_ok = True
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Vocab all-to-all remote IPC graph write probe failed on cuda:%d: %s",
            device_index,
            exc,
        )
        local_write_ok = False

    write_results: list[bool | None] = [None] * world_size
    dist.all_gather_object(write_results, local_write_ok, group=cpu_group)
    if not all(bool(ok) for ok in write_results):
        with suppress(Exception):
            cudart_lib.cudaMemset(ctypes.c_void_p(local_flag_ptr), 0, 4)
            torch.accelerator.synchronize(device_index)
        return False

    local_recv_ok = False
    try:
        with torch.accelerator.device_index(device_index):
            host_buf = torch.zeros(1, dtype=torch.int32, device="cpu")
            cudart_lib.cudaMemcpy(
                ctypes.c_void_p(host_buf.data_ptr()),
                ctypes.c_void_p(local_flag_ptr),
                4,
            )
            if int(host_buf.item()) == 1:
                stream = torch.cuda.Stream(device=dev)
                cu_stream = cuda.CUstream(stream.cuda_stream)
                clear_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(clear_graph, stream=stream):
                    _stream_wait_value32(cu_stream, local_flag_ptr, 1, flush=use_flush)
                    _stream_write_value32(cu_stream, local_flag_ptr, 0)
                with torch.cuda.stream(stream):
                    clear_graph.replay()
                stream.synchronize()
                cudart_lib.cudaMemcpy(
                    ctypes.c_void_p(host_buf.data_ptr()),
                    ctypes.c_void_p(local_flag_ptr),
                    4,
                )
                local_recv_ok = int(host_buf.item()) == 0
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Vocab all-to-all remote IPC graph wait probe failed on cuda:%d: %s",
            device_index,
            exc,
        )
        local_recv_ok = False

    recv_results: list[bool | None] = [None] * world_size
    dist.all_gather_object(recv_results, local_recv_ok, group=cpu_group)
    if not all(bool(ok) for ok in recv_results):
        with suppress(Exception):
            cudart_lib.cudaMemset(ctypes.c_void_p(local_flag_ptr), 0, 4)
            torch.accelerator.synchronize(device_index)
        return False
    return True


def _resolve_vocab_stream_memops(
    cpu_group: Any,
    device_index: int,
    cudart_lib: Any,
    partner_flag_ptr: int,
    local_flag_ptr: int,
) -> tuple[bool, bool]:
    """Collectively decide `(use_stream_memops, use_flush)` across `cpu_group`."""
    if not _vocab_stream_memops_requested():
        return False, False
    local_ok, local_flush = _probe_local_stream_memops(device_index)
    world_size = dist.get_world_size(group=cpu_group)
    gathered: list[tuple[bool, bool] | None] = [None] * world_size
    dist.all_gather_object(gathered, (local_ok, local_flush), group=cpu_group)
    if not all(item is not None and item[0] for item in gathered):
        return False, False
    use_flush = all(item is not None and item[1] for item in gathered)
    remote_ok = _probe_remote_ipc_stream_memops(
        cpu_group,
        device_index,
        cudart_lib,
        partner_flag_ptr,
        local_flag_ptr,
        use_flush=use_flush,
    )
    if not remote_ok:
        return False, False
    return True, use_flush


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
def _st_release_sys_i32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    """System-scope release store (`st.release.sys.global.u32`).

    Orders all prior thread/CTA/GPU-synchronized global and P2P accesses at
    system scope on SM80+/SM120 without a redundant preceding `fence.acq_rel.sys`
    (matching FlashInfer `pcie_ipc_all_reduce_int8.cuh`).
    """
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


class HierStage2RelayKernel:
    """Stage 2a of 4+4 hierarchical all-to-all (after `wait_event(_copy_done)`):
    relays `partner`'s received `ce_stage` intra-island, releases `partner.ce_consumed`,
    performs a single combined intra-island `island_done` sync covering both `col r`
    and `col partner`, and advances `cta_gen`.

    When `use_stream_memops=True`, `main_stream` has already executed hardware
    `cuStreamWaitValue32` + `cuStreamWriteValue32(0)` on `local.ce_arrived`, so
    this kernel skips SM spinning on `local.ce_arrived` and releases
    `partner.ce_consumed` with binary `1` (CUDA-Graph replay-safe).
    """

    def __init__(
        self,
        slot_bytes: int,
        ce_stage_bytes: int,
        ctas_per_peer: int = _CTAS_PER_PEER,
        *,
        use_stream_memops: bool = False,
    ):
        self.slot_bytes = slot_bytes
        self.ce_stage_bytes = ce_stage_bytes
        self.ctas_per_peer = ctas_per_peer
        self.total_ctas = _ISLAND_SIZE * ctas_per_peer
        self.use_stream_memops = bool(use_stream_memops)
        (
            self.ce_stage_off,
            self.island_done_off,
            _,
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
        partner = my_rank ^ Int32(4)
        dst_local = (local_rank + peer_step) & Int32(3)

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

        if not self.use_stream_memops:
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
                consumed_val = Int32(1) if self.use_stream_memops else gen_next
                _st_release_sys_i32(
                    partner_base + Int64(self.ce_consumed_off), consumed_val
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
            if tid == 0:
                _st_release_sys_i32(peer_done_addr, gen_next)
                _wait_sys_ge_i32(local_done_addr, gen_next)

        if tid == 0:
            _st_i32(gen_addr, gen_next)


class HierStage2LandKernel:
    """Stage 2b of 4+4 hierarchical all-to-all: wide local-HBM landing kernel.

    Launched immediately after `HierStage2RelayKernel` on `main_stream` (when
    all 6 non-local columns in `local.island_slab[slot]` are 100% populated),
    using `3 * landing_ctas_per_peer` CTAs (default 96 CTAs -> single wave on
    188-SM SM120) tiled across `(rows, vec4)` to copy `6/8` of the full logits
    buffer into `out` at full HBM bandwidth, then retiring `island_ready` from
    the last CTA of each intra-island peer via a local GPU-scope atomic counter.
    """

    def __init__(
        self,
        slot_bytes: int,
        ce_stage_bytes: int,
        ctas_per_peer: int = _CTAS_PER_PEER,
        landing_ctas_per_peer: int = _LANDING_CTAS_PER_PEER,
    ):
        assert (
            landing_ctas_per_peer > 0
            and (landing_ctas_per_peer & (landing_ctas_per_peer - 1)) == 0
        )
        self.slot_bytes = slot_bytes
        self.ctas_per_peer = ctas_per_peer
        self.landing_ctas_per_peer = landing_ctas_per_peer
        self.v_ctas = min(_LANDING_V_CTAS, landing_ctas_per_peer)
        self.r_ctas = landing_ctas_per_peer // self.v_ctas
        self.total_ctas = (_ISLAND_SIZE - 1) * landing_ctas_per_peer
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
        out_ptr: Int64,
        cta_gen_ptr: Int64,
        land_cnt_ptr: Int64,
        ip0: Int64,
        ip1: Int64,
        ip2: Int64,
        ip3: Int64,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            out_ptr,
            cta_gen_ptr,
            land_cnt_ptr,
            ip0,
            ip1,
            ip2,
            ip3,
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
        land_cnt_ptr: Int64,
        ip0: Int64,
        ip1: Int64,
        ip2: Int64,
        ip3: Int64,
        num_local_rows: Int32,
        vec4_per_row: Int32,
        my_rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta_id, _, _ = cute.arch.block_idx()
        peer_step = Int32(1) + cta_id // self.landing_ctas_per_peer
        lsub = cta_id % self.landing_ctas_per_peer
        v_sub = lsub & Int32(self.v_ctas - 1)
        r_sub = lsub // self.v_ctas

        local_rank = my_rank & Int32(3)
        island_base = my_rank & Int32(4)
        dst_local = (local_rank + peer_step) & Int32(3)
        dst = island_base + dst_local
        dst_partner = dst ^ Int32(4)

        island_peers = (ip0, ip1, ip2, ip3)
        peer_base = Int64(0)
        local_base = Int64(0)
        for k in cutlass.range_constexpr(_ISLAND_SIZE):
            if k == dst_local:
                peer_base = island_peers[k]
            if k == local_rank:
                local_base = island_peers[k]

        gen_next = _ld_i32(cta_gen_ptr)
        slot = (gen_next - Int32(1)) & Int32(1)

        row_bytes = Int64(vec4_per_row) * 16
        full_row_bytes = Int64(8) * row_bytes
        v_stride = self.v_ctas * _THREADS
        v_init = v_sub * _THREADS + tid
        n_v_iters = (vec4_per_row + v_stride - 1) // v_stride
        n_r_iters = (num_local_rows + self.r_ctas - 1) // self.r_ctas

        local_slot_base = local_base + Int64(slot) * Int64(self.slot_bytes)
        for r_it in cutlass.range(n_r_iters, unroll=1):
            row = r_it * self.r_ctas + r_sub
            if row < num_local_rows:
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
                        words_r = _ld_v4_global(src_row_remote + Int64(v) * 16)
                        _st_v4_global(dst_row_local + Int64(v) * 16, words_l)
                        _st_v4_global(dst_row_remote + Int64(v) * 16, words_r)

        cute.arch.barrier()
        if tid == 0:
            prev = _atom_add_acq_rel_gpu_i32(
                land_cnt_ptr + Int64(dst_local) * _FLAG_STRIDE_BYTES, Int32(1)
            )
            if ((prev + Int32(1)) & Int32(self.landing_ctas_per_peer - 1)) == Int32(0):
                for s in cutlass.range_constexpr(self.ctas_per_peer):
                    peer_ready_addr = (
                        peer_base
                        + Int64(self.island_ready_off)
                        + Int64(
                            (slot * _ISLAND_SIZE + local_rank) * self.ctas_per_peer + s
                        )
                        * _FLAG_STRIDE_BYTES
                    )
                    _st_release_sys_i32(peer_ready_addr, gen_next)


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
    device_index: int,
    slot_bytes: int,
    ce_stage_bytes: int,
    ctas_per_peer: int,
    landing_ctas_per_peer: int,
    use_stream_memops: bool,
):
    with torch.accelerator.device_index(device_index):
        ce_wait = None
        ce_signal = None
        if not use_stream_memops:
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
        stage2_relay = cute.compile(
            HierStage2RelayKernel(
                slot_bytes,
                ce_stage_bytes,
                ctas_per_peer=ctas_per_peer,
                use_stream_memops=use_stream_memops,
            ),
            *(Int64(0),) * 7,
            *(Int32(0),) * 7,
            make_fake_stream(),
        )
        stage2_land = cute.compile(
            HierStage2LandKernel(
                slot_bytes,
                ce_stage_bytes,
                ctas_per_peer=ctas_per_peer,
                landing_ctas_per_peer=landing_ctas_per_peer,
            ),
            *(Int64(0),) * 7,
            *(Int32(0),) * 3,
            make_fake_stream(),
        )
        return ce_wait, ce_signal, stage1, stage2_relay, stage2_land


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
        landing_ctas_per_peer: int = _LANDING_CTAS_PER_PEER,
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
        self.landing_ctas_per_peer = landing_ctas_per_peer
        self._mode: VocabAllToAllMode = "disabled"
        self._peer_ptrs: list[int] = []
        self._cta_gen: torch.Tensor | None = None
        self._land_cnt: torch.Tensor | None = None
        self._ce_wait_gen: torch.Tensor | None = None
        self._ce_send_gen: torch.Tensor | None = None
        self._use_stream_memops: bool = False
        self._stream_memops_flush: bool = False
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
        if (
            landing_ctas_per_peer <= 0
            or (landing_ctas_per_peer & (landing_ctas_per_peer - 1)) != 0
        ):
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
            assert self._cudart is not None
            _, _, _, ce_arrived_off, ce_consumed_off, _ = self._hier_offsets
            partner = self.rank ^ _ISLAND_SIZE
            local_base = self._peer_ptrs[self.rank]
            partner_base = self._peer_ptrs[partner]
            self._use_stream_memops, self._stream_memops_flush = (
                _resolve_vocab_stream_memops(
                    cpu_group,
                    device_index,
                    self._cudart,
                    partner_base + ce_arrived_off,
                    local_base + ce_arrived_off,
                )
            )
            if self._use_stream_memops:
                # Binary CE token starts owned by sender: ce_consumed=1, ce_arrived=0.
                one = torch.ones(1, dtype=torch.int32, device="cpu")
                self._cudart.cudaMemcpy(
                    ctypes.c_void_p(local_base + ce_consumed_off),
                    ctypes.c_void_p(one.data_ptr()),
                    4,
                )
                cudart.cudaDeviceSynchronize()
                ipc_barrier(cpu_group)
            else:
                self._ce_wait_gen = torch.zeros(1, dtype=torch.int32, device=dev)
                self._ce_send_gen = torch.zeros(1, dtype=torch.int32, device=dev)
            self._cta_gen = torch.zeros(
                _ISLAND_SIZE * self.ctas_per_peer, dtype=torch.int32, device=dev
            )
            self._land_cnt = torch.zeros(
                _ISLAND_SIZE * (_FLAG_STRIDE_BYTES // 4), dtype=torch.int32, device=dev
            )
            self._copy_stream = torch.cuda.Stream(device=dev, priority=-1)
            self._input_ready = torch.cuda.Event()
            self._copy_done = torch.cuda.Event()
            _compiled_hier_kernels(
                device_index,
                self.slot_bytes,
                self.ce_stage_bytes,
                self.ctas_per_peer,
                self.landing_ctas_per_peer,
                self._use_stream_memops,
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
            "ce_stage=%d MiB ctas=%d land_ctas=%d stream_memops=%s (%s)",
            self._mode,
            self.tp_size,
            self.slot_bytes // (1024 * 1024),
            self.ce_stage_bytes // (1024 * 1024),
            (_ISLAND_SIZE if self._mode == "hier_4plus4" else self.tp_size)
            * self.ctas_per_peer,
            (_ISLAND_SIZE - 1) * self.landing_ctas_per_peer
            if self._mode == "hier_4plus4"
            else 0,
            "on" if self._use_stream_memops else "off",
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
        assert self._land_cnt is not None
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

        ce_wait_fn, ce_signal_fn, stage1_fn, stage2_relay_fn, stage2_land_fn = (
            _compiled_hier_kernels(
                self._device_index,
                self.slot_bytes,
                self.ce_stage_bytes,
                self.ctas_per_peer,
                self.landing_ctas_per_peer,
                self._use_stream_memops,
            )
        )

        # Fork `copy_stream` after `src` is ready on `main_stream`.
        self._input_ready.record(main_stream)
        copy_stream.wait_event(self._input_ready)

        # copy_stream: 1) wait until partner finished reading its fixed ce_stage;
        #              2) Copy-Engine DMA across SYS (`r -> r^4`);
        #              3) release `partner.ce_arrived`.
        remote_bytes = remote_rows * row_bytes
        if self._use_stream_memops:
            _stream_wait_value32(
                cu_copy,
                local_base + ce_consumed_off,
                1,
                flush=self._stream_memops_flush,
            )
            _stream_write_value32(cu_copy, local_base + ce_consumed_off, 0)
            if remote_bytes > 0:
                self._cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(partner_base + ce_stage_off),
                    ctypes.c_void_p(src.data_ptr() + remote_start_row * row_bytes),
                    remote_bytes,
                    ctypes.c_void_p(copy_stream.cuda_stream),
                )
            _stream_write_value32(cu_copy, partner_base + ce_arrived_off, 1)
        else:
            assert self._ce_wait_gen is not None
            assert self._ce_send_gen is not None
            assert ce_wait_fn is not None and ce_signal_fn is not None
            ce_wait_fn(
                Int64(local_base + ce_consumed_off),
                Int64(self._ce_wait_gen.data_ptr()),
                cu_copy,
            )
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

        # Early join before Stage 2 creates a CUDA-visible edge from outbound
        # copy+signal to inbound wait (deadlock-free under CUDA Graph & MAX_CONN=1).
        main_stream.wait_event(self._copy_done)

        if self._use_stream_memops:
            _stream_wait_value32(
                cu_main,
                local_base + ce_arrived_off,
                1,
                flush=self._stream_memops_flush,
            )
            _stream_write_value32(cu_main, local_base + ce_arrived_off, 0)

        # main_stream Stage 2a: relay partner ce_stage intra-island & sync island_done.
        stage2_relay_fn(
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
        # main_stream Stage 2b: wide local-HBM landing into out & retire island_ready.
        stage2_land_fn(
            Int64(out.data_ptr()),
            Int64(self._cta_gen.data_ptr()),
            Int64(self._land_cnt.data_ptr()),
            *island_peers,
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
            self._land_cnt = None
            self._use_stream_memops = False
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
