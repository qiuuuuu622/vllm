# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Topology detection and feature gating for PCIe v_first INT8 ReduceScatter."""

from __future__ import annotations

import contextlib
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators.pcie_dma_pairwise import _dev_idx
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.platforms import current_platform

_TOPOLOGY_CACHE: dict[str, bool] = {}
_ORDERED_4PLUS4_CACHE: dict[str, bool] = {}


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
    from vllm.v1.attention.ops.dcp_v_first_int8_rs_kernels import (
        _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL,
        _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL,
        _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL,
        _FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL,
        _FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL,
        _PCIE_SUBGROUP_BARRIER_KERNEL,
    )

    kw = dict(
        output_dtype=output_dtype,
        heads_per_rank=heads_per_rank,
        head_dim=head_dim,
        world_size=world_size,
    )
    h4 = ordered_4plus4 and world_size == 8
    scatter = (
        _FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL
        if h4
        else _FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL
    )
    scatter.register_warmup(vllm_config, **kw, is_base_e=is_base_e, my_rank=my_rank)
    _PCIE_SUBGROUP_BARRIER_KERNEL.register_warmup(vllm_config, ordered_4plus4=h4)
    if h4:
        _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL.register_warmup(
            vllm_config, heads_per_rank=heads_per_rank, head_dim=head_dim, world_size=8
        )
        _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL.register_warmup(vllm_config, **kw)
    else:
        _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL.register_warmup(vllm_config, **kw)
