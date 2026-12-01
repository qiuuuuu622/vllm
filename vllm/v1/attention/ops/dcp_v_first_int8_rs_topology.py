# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Topology detection and feature gating for PCIe v_first INT8 ReduceScatter."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators.pcie_dma_pairwise import _dev_idx
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.platforms import current_platform

_TOPOLOGY_CACHE: dict[str, bool] = {}
_ORDERED_4PLUS4_CACHE: dict[str, bool] = {}
_SLAB_ALIGN = 256


def _align_slab(n: int) -> int:
    return (n + _SLAB_ALIGN - 1) & -_SLAB_ALIGN


@dataclass(frozen=True, slots=True)
class _Int8RSSlabLayout:
    """256-byte-aligned section offsets and byte sizes inside one CUDA IPC slab."""

    s1_peers: int
    s2_flag_off: int
    lse_flag_off: int
    lse_data_off: int
    lse_data_bytes: int
    s1_data_off: int
    s1_data_bytes: int
    s1_scale_off: int
    s1_scale_bytes: int
    s2_data_off: int
    s2_data_bytes: int
    s2_scale_off: int
    s2_scale_bytes: int
    total_bytes: int


def _compute_slab_layout(
    world_size: int,
    heads_per_rank: int,
    max_tokens: int,
    head_dim: int,
    ordered_4plus4: bool,
) -> _Int8RSSlabLayout:
    if (
        world_size < 2
        or max_tokens <= 0
        or heads_per_rank <= 0
        or head_dim < 16
        or (head_dim & (head_dim - 1)) != 0
    ):
        raise ValueError(
            f"Invalid INT8 RS args ({max_tokens=}, {heads_per_rank=}, "
            f"{head_dim=}, W={world_size})"
        )
    s1_peers = 4 if ordered_4plus4 else world_size
    s2_flag_off = _align_slab(s1_peers * 8)
    lse_flag_off = s2_flag_off + (_align_slab(8) if ordered_4plus4 else 0)
    lse_data_off = lse_flag_off + _align_slab(world_size * 8)
    lse_data_bytes = 2 * world_size * max_tokens * (world_size * heads_per_rank) * 4
    s1_data_off = lse_data_off + _align_slab(lse_data_bytes)
    s1_rows = (16 if ordered_4plus4 else 2 * world_size) * heads_per_rank * max_tokens
    s1_data_bytes, s1_scale_bytes = s1_rows * head_dim, s1_rows * 4
    s1_scale_off = s1_data_off + _align_slab(s1_data_bytes)
    s2_data_off = s1_scale_off + _align_slab(s1_scale_bytes)
    s2_rows = 2 * heads_per_rank * max_tokens if ordered_4plus4 else 0
    s2_data_bytes, s2_scale_bytes = s2_rows * head_dim, s2_rows * 4
    s2_scale_off = s2_data_off + _align_slab(s2_data_bytes)
    total_bytes = s2_scale_off + _align_slab(s2_scale_bytes)
    return _Int8RSSlabLayout(
        s1_peers=s1_peers,
        s2_flag_off=s2_flag_off,
        lse_flag_off=lse_flag_off,
        lse_data_off=lse_data_off,
        lse_data_bytes=lse_data_bytes,
        s1_data_off=s1_data_off,
        s1_data_bytes=s1_data_bytes,
        s1_scale_off=s1_scale_off,
        s1_scale_bytes=s1_scale_bytes,
        s2_data_off=s2_data_off,
        s2_data_bytes=s2_data_bytes,
        s2_scale_off=s2_scale_off,
        s2_scale_bytes=s2_scale_bytes,
        total_bytes=total_bytes,
    )


class _Int8RSSlabMixin:
    """Typed 256B-aligned IPC slab bindings for `PcieVFirstInt8RSWorkspace`."""

    write_seq: torch.Tensor
    lse_write_seq: torch.Tensor
    _s1_peers: int
    local_lse_flags: torch.Tensor
    peer_lse_flag_ptrs: torch.Tensor
    local_lse_data: torch.Tensor
    peer_lse_data_ptrs: torch.Tensor
    peer_s1_data_ptrs: torch.Tensor
    peer_s1_scale_ptrs: torch.Tensor
    local_s1_data: torch.Tensor
    local_s1_scale: torch.Tensor
    local_s1_flags: torch.Tensor
    peer_s1_flag_ptrs: torch.Tensor
    peer_s2_flag_ptrs: torch.Tensor
    local_s2_flags: torch.Tensor
    partner_s2_data_ptr: torch.Tensor
    partner_s2_scale_ptr: torch.Tensor
    local_s2_data: torch.Tensor
    local_s2_scale: torch.Tensor
    local_partial_fp32: torch.Tensor | None


def _bind_slab_buffers(
    ws: Any,
    lay: _Int8RSSlabLayout,
    bases: list[int],
    wrap_bytes: Any,
) -> None:
    """Attach 256B-aligned local views and peer pointer tables onto `ws`."""
    lp, dev, w = ws._local_ptr, ws.device, ws.world_size
    t, h, v = ws.max_tokens, ws.heads_per_rank, ws.head_dim

    def i64(vals: list[int]) -> torch.Tensor:
        return torch.tensor(vals, dtype=torch.int64, device=dev)

    def wrap(off: int, nb: int, dt: torch.dtype) -> torch.Tensor:
        return wrap_bytes(lp + off, nb, dev).view(dt)

    ws.write_seq = torch.zeros((1,), dtype=torch.int64, device=dev)
    ws.lse_write_seq = torch.zeros((1,), dtype=torch.int64, device=dev)
    ws._s1_peers = lay.s1_peers
    ws.local_lse_flags = wrap(lay.lse_flag_off, w * 8, torch.int64)
    ws.peer_lse_flag_ptrs = i64([b + lay.lse_flag_off + ws.rank * 8 for b in bases])
    ws.local_lse_data = wrap(lay.lse_data_off, lay.lse_data_bytes, torch.float32)
    ws.peer_lse_data_ptrs = i64([b + lay.lse_data_off for b in bases])
    ws.peer_s1_data_ptrs = i64([b + lay.s1_data_off for b in bases])
    ws.peer_s1_scale_ptrs = i64([b + lay.s1_scale_off for b in bases])
    ws.local_s1_data = wrap(lay.s1_data_off, lay.s1_data_bytes, torch.int8)
    ws.local_s1_scale = wrap(lay.s1_scale_off, lay.s1_scale_bytes, torch.float32)
    ws.local_s1_flags = wrap(0, lay.s1_peers * 8, torch.int64)
    if ws.ordered_4plus4:
        sb, ml, partner = ws.rank & ~3, ws.rank & 3, ws.rank ^ 4
        ws.peer_s1_flag_ptrs = i64([bases[sb + i] + ml * 8 for i in range(4)])
        ws.peer_s2_flag_ptrs = i64([bases[partner] + lay.s2_flag_off])
        ws.local_s2_flags = wrap(lay.s2_flag_off, 8, torch.int64)
        ws.partner_s2_data_ptr = i64([bases[partner] + lay.s2_data_off])
        ws.partner_s2_scale_ptr = i64([bases[partner] + lay.s2_scale_off])
        ws.local_s2_data = wrap(lay.s2_data_off, lay.s2_data_bytes, torch.int8)
        ws.local_s2_scale = wrap(lay.s2_scale_off, lay.s2_scale_bytes, torch.float32)
        ws.local_partial_fp32 = torch.empty((t, h, v), dtype=torch.float32, device=dev)
    else:
        ws.peer_s1_flag_ptrs = i64([b + ws.rank * 8 for b in bases])
        ws.local_partial_fp32 = None


def dcp_v_first_int8_rs_enabled() -> bool:
    """Whether fused LSE-weighted INT8 PCIe IPC ReduceScatter is enabled."""
    return bool(envs.VLLM_DCP_V_FIRST_INT8_RS and not envs.VLLM_BATCH_INVARIANT)


def is_pcie_v_first_int8_rs_topology(group: Any, device: torch.device) -> bool:
    """Whether `group` is a single-node PCIe CUDA group with `world_size >= 2`."""
    w = getattr(group, "world_size", 0)
    cpu, name = getattr(group, "cpu_group", None), getattr(group, "unique_name", "")
    if not (
        current_platform.is_cuda() and device.type == "cuda" and w >= 2 and cpu and name
    ):
        return False
    if name in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[name]
    dev_comm = getattr(group, "device_communicator", None)
    for attr in ("fi_pcie_ipc_ar_comm", "fi_pcie_ipc_ag_comm", "pcie_dma_ring"):
        comm = getattr(dev_comm, attr, None)
        if comm is not None and not getattr(comm, "disabled", True):
            _TOPOLOGY_CACHE[name] = True
            return True
    ok = False
    with contextlib.suppress(Exception):
        if all(in_the_same_node_as(cpu, source_rank=0)):
            phys = current_platform.visible_device_id_to_physical_device_id(
                _dev_idx(device)
            )
            ids: list[int] = [0] * w
            dist.all_gather_object(ids, phys, group=cpu)
            ok = len(set(ids)) == w and not current_platform.is_fully_connected(ids)
    _TOPOLOGY_CACHE[name] = ok
    return ok


def _detect_ordered_4plus4(group: Any, device: torch.device) -> bool:
    """Detect whether 8 ranks form ordered 4+4 socket-local PCIe islands."""
    if getattr(group, "world_size", 0) != 8:
        return False
    name = getattr(group, "unique_name", "")
    if name and name in _ORDERED_4PLUS4_CACHE:
        return _ORDERED_4PLUS4_CACHE[name]
    dev_comm = getattr(group, "device_communicator", None)
    for attr, ws_attrs in (
        ("fi_pcie_ipc_ar_comm", ("rs_workspace", "ag_workspace")),
        ("fi_pcie_ipc_ag_comm", ("workspace",)),
    ):
        comm = getattr(dev_comm, attr, None)
        for ws_attr in ws_attrs if comm is not None else ():
            ordered = getattr(getattr(comm, ws_attr, None), "ordered_4plus4", None)
            if isinstance(ordered, bool):
                if name:
                    _ORDERED_4PLUS4_CACHE[name] = ordered
                return ordered
    result = False
    pg = getattr(group, "device_group", None) or getattr(group, "cpu_group", None)
    if pg is not None:
        with contextlib.suppress(Exception):
            from flashinfer.comm.pcie_ipc_collectives._ag_rs_topology import (
                resolve_pcie_ipc_ag_rs_topology,
            )

            topo = resolve_pcie_ipc_ag_rs_topology(pg, device)
            result = bool(getattr(topo, "ordered_4plus4", False))
    if name:
        _ORDERED_4PLUS4_CACHE[name] = result
    return result


def clear_topology_caches(group_name: str | None = None) -> None:
    for cache in (_TOPOLOGY_CACHE, _ORDERED_4PLUS4_CACHE):
        for name in [n for n in cache if group_name in (None, n)]:
            cache.pop(name, None)


def register_v_first_int8_rs_warmup(
    vllm_config: Any,
    *,
    output_dtype: torch.dtype,
    heads_per_rank: int,
    head_dim: int,
    is_base_e: bool,
    my_rank: int,
    world_size: int,
    ordered_4plus4: bool,
) -> None:
    """Register JIT warmup for active 4+4 or direct INT8 RS Triton kernels."""
    from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import (
        _PCIE_SUBGROUP_BARRIER_KERNEL,
    )
    from vllm.v1.attention.ops.dcp_v_first_int8_rs_fp8_reduce import (
        _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_FP8_QUANT_KERNEL,
        _FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL,
    )
    from vllm.v1.attention.ops.dcp_v_first_int8_rs_kernels import (
        _FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL,
        _FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL,
    )
    from vllm.v1.attention.ops.dcp_v_first_int8_rs_lse import (
        _LSE_DIRECT_AG_SCATTER_KERNEL,
    )
    from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
        _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL,
        _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL,
        _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL,
    )

    kw = dict(
        output_dtype=output_dtype,
        heads_per_rank=heads_per_rank,
        head_dim=head_dim,
        world_size=world_size,
    )
    h4 = ordered_4plus4 and world_size == 8
    _LSE_DIRECT_AG_SCATTER_KERNEL.register_warmup(
        vllm_config,
        heads_per_rank=heads_per_rank,
        head_dim=head_dim,
        my_rank=my_rank,
        world_size=world_size,
    )
    scatter = (
        _FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL
        if h4
        else _FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL
    )
    scatter.register_warmup(
        vllm_config, **kw, is_base_e=is_base_e, use_ipc_lse=True, my_rank=my_rank
    )
    _PCIE_SUBGROUP_BARRIER_KERNEL.register_warmup(
        vllm_config, ordered_4plus4=h4, world_size=world_size
    )
    warm_fp8 = (
        current_platform.fp8_dtype() == torch.float8_e4m3fn
        and current_platform.has_device_capability(90)
        and (
            vllm_config is None
            or getattr(vllm_config, "quant_config", None) is not None
        )
    )
    if h4:
        _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL.register_warmup(
            vllm_config, heads_per_rank=heads_per_rank, head_dim=head_dim, world_size=8
        )
        _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL.register_warmup(vllm_config, **kw)
        if warm_fp8:
            _FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL.register_warmup(
                vllm_config, **kw
            )
    else:
        _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL.register_warmup(vllm_config, **kw)
        if warm_fp8:
            _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_FP8_QUANT_KERNEL.register_warmup(
                vllm_config, **kw
            )
