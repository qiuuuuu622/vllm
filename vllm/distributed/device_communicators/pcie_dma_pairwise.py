# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node PCIe Copy-Engine 1-to-1 pairwise exchange over CUDA IPC."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.cuda_wrapper import (
    CudaRTLibrary,
    cudaIpcMemHandle_t,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Fits R=16384, K=2048, 4B compact Stage-0 half (64 MiB/slot -> 128 MiB/channel).
DEFAULT_SLOT_BYTES = 64 << 20
_ALIGN = 256
_TOPOLOGY_CACHE: dict[str, bool] = {}
_EXCHANGE_CACHE: dict[tuple[str, int], PCIeDmaPairwiseExchange | None] = {}
_WAIT_ASM = (
    "{ .reg .u32 t; .reg .pred p,w; .reg .u64 e,o; mov.u32 t,%tid.x;"
    " setp.eq.u32 p,t,0; @!p bra d; ld.global.u64 e,[$2]; add.u64 e,e,1;"
    " st.global.u64 [$2],e; l: ld.acquire.sys.global.u64 o,[$1];"
    " setp.lt.u64 w,o,e; @w bra l; d: mov.u32 $0,0; }"
)
_SIG_ASM = (
    "{ .reg .u32 t; .reg .pred p; .reg .u64 v; mov.u32 t,%tid.x;"
    " setp.eq.u32 p,t,0; @!p bra d; ld.global.u64 v,[$2]; add.u64 v,v,1;"
    " st.global.u64 [$2],v; fence.sc.sys;"
    " st.release.sys.global.u64 [$1],v; d: mov.u32 $0,0; }"
)


def dcp_topk_recursive_halving_enabled() -> bool:
    """Whether recursive-halving PCIe DMA is enabled for DCP top-k merge."""
    val = os.environ.get("VLLM_DCP_TOPK_RECURSIVE_HALVING", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


@triton.jit(do_not_specialize=["slot_idx"])
def _flag_sys_kernel(flag_ptrs, counters, slot_idx, ASM: tl.constexpr):
    fa = tl.load(flag_ptrs + slot_idx).to(tl.uint64)
    ca = (counters + slot_idx).to(tl.uint64)
    tl.inline_asm_elementwise(
        ASM, "=r,l,l", [fa, ca], dtype=tl.int32, is_pure=False, pack=1
    )


def _dev_idx(d: torch.device) -> int:
    return d.index if d.index is not None else torch.accelerator.current_device_index()


def _wrap_bytes(ptr: int, nbytes: int, dev: torch.device) -> torch.Tensor:
    cai = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device=dev)


def close_cuda_ipc_slab(
    cudart: CudaRTLibrary,
    device: torch.device,
    local_ptr: int,
    opened_peers: list[int],
) -> None:
    """Close peer CUDA IPC mappings and free `local_ptr`."""
    with contextlib.suppress(Exception):
        torch.accelerator.synchronize(device)
    ops = [(cudart.cudaIpcCloseMemHandle, p) for p in opened_peers]
    if local_ptr:
        ops.append((cudart.cudaFree, local_ptr))
    for fn, ptr in ops:
        with contextlib.suppress(Exception):
            fn(ctypes.c_void_p(ptr))
    opened_peers.clear()


def open_cuda_ipc_slab(
    cudart: CudaRTLibrary,
    cpu_group: Any,
    device: torch.device,
    rank: int,
    world_size: int,
    total_bytes: int,
    label: str = "PCIe IPC",
) -> tuple[int, list[int], list[int]]:
    """Allocate a zeroed local CUDA slab and open peer IPC handles collectively."""
    local_ptr = 0
    opened_peers: list[int] = []
    hb_local = None
    with contextlib.suppress(Exception):
        cudart.cudaSetDevice(_dev_idx(device))
        ptr = cudart.cudaMalloc(total_bytes)
        local_ptr = int(ptr.value)  # type: ignore[arg-type]
        cudart.cudaMemset(ptr, 0, total_bytes)
        hb_local = bytes(cudart.cudaIpcGetMemHandle(ptr))
    handles: list[Any] = [None] * world_size
    dist.all_gather_object(handles, hb_local, group=cpu_group)
    if not all(handles):
        close_cuda_ipc_slab(cudart, device, local_ptr, opened_peers)
        raise RuntimeError(f"{label} alloc failed")
    bases, ok = [], False
    with contextlib.suppress(Exception):
        for peer, hb in enumerate(handles):
            if peer == rank:
                bases.append(local_ptr)
            else:
                p = cudart.cudaIpcOpenMemHandle(cudaIpcMemHandle_t.from_buffer_copy(hb))
                val = int(p.value)  # type: ignore[arg-type]
                opened_peers.append(val)
                bases.append(val)
        ok = True
    results: list[Any] = [None] * world_size
    dist.all_gather_object(results, ok, group=cpu_group)
    if not all(results):
        close_cuda_ipc_slab(cudart, device, local_ptr, opened_peers)
        raise RuntimeError(f"{label} IPC open failed")
    return local_ptr, opened_peers, bases


class PCIeDmaPairwiseExchange:
    """Double-buffered CUDA IPC Copy-Engine 1-to-1 pairwise exchange."""

    def __init__(
        self, group: Any, device: torch.device, slot_bytes: int = DEFAULT_SLOT_BYTES
    ) -> None:
        if slot_bytes <= 0:
            raise ValueError(f"slot_bytes must be positive, got {slot_bytes}")
        self.rank, self.world_size = int(group.rank_in_group), int(group.world_size)
        self.device = device
        self.slot_bytes = (slot_bytes + _ALIGN - 1) & -_ALIGN
        self._closed, self._local_ptr = False, 0
        self._cudart = CudaRTLibrary()
        self._opened_peers: list[int] = []

        w, s = self.world_size, self.slot_bytes
        off = (2 * w * 8 + _ALIGN - 1) & -_ALIGN
        self._local_ptr, self._opened_peers, bases = open_cuda_ipc_slab(
            self._cudart,
            group.cpu_group,
            device,
            self.rank,
            w,
            off + 2 * s,
            label="PCIe DMA",
        )
        self._peer_slots = [(b + off, b + off + s) for b in bases]
        lp = self._local_ptr
        self._local_slots = (
            _wrap_bytes(lp + off, s, device),
            _wrap_bytes(lp + off + s, s, device),
        )
        # 4*W flag slots: [peer_cts, local_cts, peer_ready, local_ready].
        r = self.rank
        addrs = (
            [b + r * 8 for b in bases]
            + [lp + p * 8 for p in range(w)]
            + [b + (w + r) * 8 for b in bases]
            + [lp + (w + p) * 8 for p in range(w)]
        )
        self._flag_ptrs = torch.tensor(addrs, dtype=torch.int64, device=device)
        self._counters = torch.zeros(4 * w, dtype=torch.int64, device=device)
        self._next_slot, self._in_use = 0, [False, False]
        self._events = [torch.cuda.Event(), torch.cuda.Event()]
        self._streams: list[int | None] = [None, None]
        self._flag(r, False)
        self._flag(w + r, True)

    def _flag(self, idx: int, wait: bool) -> None:
        asm = _WAIT_ASM if wait else _SIG_ASM
        _flag_sys_kernel[(1,)](self._flag_ptrs, self._counters, idx, asm, num_warps=1)

    def exchange(
        self, send_buf: torch.Tensor, partner: int
    ) -> tuple[torch.Tensor, Callable[[], None]]:
        """Exchange `send_buf` with `partner` -> `(recv_view, mark_consumed)`."""
        slot, nbytes, w = self._next_slot, send_buf.nbytes, self.world_size
        if self._closed or self._in_use[slot]:
            raise RuntimeError("Exchange closed or receive slot still in use")
        ok_buf = (
            send_buf.device == self.device
            and send_buf.is_contiguous()
            and nbytes <= self.slot_bytes
        )
        if not (0 <= partner < w) or partner == self.rank or not ok_buf:
            raise ValueError(f"Invalid exchange args ({partner=}, {nbytes=})")
        self._next_slot, self._in_use[slot] = slot ^ 1, True
        stream = torch.cuda.current_stream(self.device)
        capturing = torch.cuda.is_current_stream_capturing()
        if self._streams[slot] not in (None, stream.cuda_stream) and not capturing:
            stream.wait_event(self._events[slot])
        self._flag(partner, False)
        self._flag(w + partner, True)
        if nbytes > 0:
            vp, dst = ctypes.c_void_p, self._peer_slots[partner][slot]
            self._cudart.cudaMemcpyAsync(
                vp(dst), vp(send_buf.data_ptr()), nbytes, vp(stream.cuda_stream)
            )
        self._flag(2 * w + partner, False)
        self._flag(3 * w + partner, True)
        recv = self._local_slots[slot][:nbytes].view(send_buf.dtype)
        recv = recv.view(send_buf.shape)

        def mark_consumed() -> None:
            if not self._closed and self._in_use[slot]:
                self._in_use[slot] = False
                if not torch.cuda.is_current_stream_capturing():
                    cur = torch.cuda.current_stream(self.device)
                    self._events[slot].record(cur)
                    self._streams[slot] = cur.cuda_stream

        return recv, mark_consumed

    def close(self) -> None:
        """Close peer IPC mappings and free the local slab."""
        if self._closed:
            return
        self._closed = True
        close_cuda_ipc_slab(
            self._cudart, self.device, self._local_ptr, self._opened_peers
        )
        self._local_ptr = 0


def is_pcie_pairwise_topology(group: Any, device: torch.device) -> bool:
    """Whether `group` is a single-node PCIe CUDA group of power-of-2 size >= 4."""
    w = getattr(group, "world_size", 0)
    cpu, name = getattr(group, "cpu_group", None), getattr(group, "unique_name", "")
    ok_basic = w >= 4 and (w & (w - 1)) == 0 and cpu is not None and bool(name)
    if not (current_platform.is_cuda() and device.type == "cuda" and ok_basic):
        return False
    if name in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[name]
    ring = getattr(getattr(group, "device_communicator", None), "pcie_dma_ring", None)
    if ring is not None and not getattr(ring, "disabled", True):
        _TOPOLOGY_CACHE[name] = True
        return True
    ok = False
    with contextlib.suppress(Exception):
        if all(in_the_same_node_as(cpu, source_rank=0)):
            d = _dev_idx(device)
            phys = current_platform.visible_device_id_to_physical_device_id(d)
            ids: list[int] = [0] * w
            dist.all_gather_object(ids, phys, group=cpu)
            ok = len(set(ids)) == w and not current_platform.is_fully_connected(ids)
    _TOPOLOGY_CACHE[name] = ok
    return ok


def get_pcie_dma_pairwise_exchange(
    group: Any,
    device: torch.device,
    channel_id: int = 0,
    slot_bytes: int = DEFAULT_SLOT_BYTES,
) -> PCIeDmaPairwiseExchange | None:
    """Return a cached `PCIeDmaPairwiseExchange` for `(group, channel_id)`, or None."""
    if not dcp_topk_recursive_halving_enabled() or not is_pcie_pairwise_topology(
        group, device
    ):
        return None
    key = (group.unique_name, channel_id)
    if key not in _EXCHANGE_CACHE:
        try:
            _EXCHANGE_CACHE[key] = PCIeDmaPairwiseExchange(group, device, slot_bytes)
        except Exception as exc:
            logger.warning_once("PCIe DMA pairwise unavailable (%s): %s", key[0], exc)
            _EXCHANGE_CACHE[key] = None
    return _EXCHANGE_CACHE[key]


def close_pcie_dma_pairwise_exchanges(group_name: str | None = None) -> None:
    """Close and evict cached pairwise exchanges."""
    for key in [k for k in _EXCHANGE_CACHE if group_name in (None, k[0])]:
        if (ex := _EXCHANGE_CACHE.pop(key, None)) is not None:
            ex.close()
    for name in [n for n in _TOPOLOGY_CACHE if group_name in (None, n)]:
        _TOPOLOGY_CACHE.pop(name, None)


atexit.register(close_pcie_dma_pairwise_exchanges)
