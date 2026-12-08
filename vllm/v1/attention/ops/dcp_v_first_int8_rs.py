# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-Graph-safe persistent CUDA PCIe IPC LSE AG + INT8 DCP ReduceScatter."""

from __future__ import annotations

import atexit
import contextlib
from typing import Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators.pcie_dma_pairwise import _dev_idx
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

try:
    import flashinfer.comm as _fi_comm

    _FI_DCP_V_FIRST_WS_CLS: Any = getattr(
        _fi_comm, "PcieIpcDcpVFirstInt8RSWorkspace", None
    )
    MAX_FP8_REDUCE_ROW_DIM = int(
        getattr(_fi_comm, "DCP_V_FIRST_INT8_RS_MAX_FP8_ROW_DIM", 8192)
    )
    DCP_V_FIRST_INT8_RS_BLOCK_SIZE = int(
        getattr(_fi_comm, "DCP_V_FIRST_INT8_RS_BLOCK_SIZE", 128)
    )
except ImportError:
    _FI_DCP_V_FIRST_WS_CLS = None
    MAX_FP8_REDUCE_ROW_DIM = 8192
    DCP_V_FIRST_INT8_RS_BLOCK_SIZE = 128

logger = init_logger(__name__)

MAX_PCIE_V_FIRST_INT8_RS_TOKENS = 512
_TOPOLOGY_CACHE: dict[str, bool] = {}
_WORKSPACE_CACHE: dict[tuple[str, int, int, int], PcieVFirstInt8RSWorkspace | None] = {}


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


def clear_topology_caches(group_name: str | None = None) -> None:
    for name in [n for n in _TOPOLOGY_CACHE if group_name in (None, n)]:
        _TOPOLOGY_CACHE.pop(name, None)


class PcieVFirstInt8RSWorkspace:
    """vLLM lifecycle wrapper around FlashInfer's persistent CUDA INT8 DCP RS."""

    def __init__(
        self,
        group: Any,
        device: torch.device,
        max_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        *,
        ordered_4plus4: bool | None = None,
        topology_mode: Any | None = None,
    ) -> None:
        if _FI_DCP_V_FIRST_WS_CLS is None:
            raise RuntimeError(
                "FlashInfer build does not provide PcieIpcDcpVFirstInt8RSWorkspace"
            )
        w = int(group.world_size)
        h, t, v = int(heads_per_rank), int(max_tokens), int(head_dim)
        if (
            w < 2
            or t <= 0
            or h <= 0
            or v < DCP_V_FIRST_INT8_RS_BLOCK_SIZE
            or v % DCP_V_FIRST_INT8_RS_BLOCK_SIZE != 0
        ):
            raise ValueError(
                f"Invalid INT8 RS args ({max_tokens=}, {heads_per_rank=}, "
                f"{head_dim=}, W={w})"
            )
        pg = getattr(group, "cpu_group", None) or getattr(group, "device_group", None)
        if pg is None:
            raise RuntimeError("DCP group has no process group for CUDA IPC setup")

        self.group = group
        self.rank, self.world_size = int(group.rank_in_group), w
        self.device = torch.device(device)
        self.max_tokens, self.heads_per_rank, self.head_dim = t, h, v
        self._closed = False

        kwargs: dict[str, Any] = {}
        if topology_mode is not None:
            kwargs["topology_mode"] = topology_mode
        elif ordered_4plus4 is not None:
            kwargs["ordered_4plus4"] = bool(ordered_4plus4)

        dev_idx = (
            self.device.index
            if self.device.index is not None
            else torch.accelerator.current_device_index()
        )
        with torch.accelerator.device_index(dev_idx):
            self._ws = _FI_DCP_V_FIRST_WS_CLS(pg, t, h, v, **kwargs)

        self.topology_mode = getattr(self._ws, "topology_mode", 0)
        self.ordered_4plus4 = bool(getattr(self._ws, "ordered_4plus4", False))
        self.ordered_2plus2plus2plus2 = bool(
            getattr(self._ws, "ordered_2plus2plus2plus2", False)
        )

    def all_gather_lse_into_slot(self, lse_bh: torch.Tensor) -> None:
        """1-shot posted PCIe IPC LSE AllGather + in-kernel system barrier."""
        if self._closed:
            raise RuntimeError("PcieVFirstInt8RSWorkspace is closed")
        num_tokens, total_h = lse_bh.shape
        if num_tokens == 0:
            return
        assert total_h == self.world_size * self.heads_per_rank
        assert num_tokens <= self.max_tokens
        self._ws.all_gather_lse_into_slot(lse_bh)

    def reduce_scatter_lse_weighted(
        self,
        v_hbv: torch.Tensor,
        lses: torch.Tensor | None,
        out: torch.Tensor | None,
        *,
        is_lse_base_on_e: bool = True,
        out_fp8: torch.Tensor | None = None,
        out_fp8_scale: torch.Tensor | None = None,
        out_orig_dtype: torch.dtype | None = None,
    ) -> None:
        """Fused persistent LSE-weighted INT8 ReduceScatter with direct
        `[B, H_local, V]` or per-token FP8 `[B, H_local * V]` output."""
        if self._closed:
            raise RuntimeError("PcieVFirstInt8RSWorkspace is closed")
        total_h, num_tokens, head_dim = v_hbv.shape
        if num_tokens == 0:
            return
        assert total_h == self.world_size * self.heads_per_rank
        assert head_dim == self.head_dim and num_tokens <= self.max_tokens
        if out_fp8 is not None:
            assert out_fp8_scale is not None
            assert out_fp8.shape == (num_tokens, self.heads_per_rank * self.head_dim)
            assert out_fp8.stride(1) == 1 and out_fp8.dtype == torch.float8_e4m3fn
            assert out_fp8_scale.shape == (num_tokens, 1)
            assert (
                out_fp8_scale.is_contiguous() and out_fp8_scale.dtype == torch.float32
            )
            orig_dt = v_hbv.dtype if out_orig_dtype is None else out_orig_dtype
            assert orig_dt in (torch.bfloat16, torch.float16)
        else:
            assert out is not None
        self._ws.reduce_scatter_lse_weighted(
            v_hbv,
            lses,
            out,
            is_lse_base_on_e=is_lse_base_on_e,
            out_fp8=out_fp8,
            out_fp8_scale=out_fp8_scale,
            out_orig_dtype=out_orig_dtype,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        ws, self._ws = self._ws, None
        if ws is not None:
            ws.destroy()


def get_pcie_v_first_int8_rs_workspace(
    group: Any,
    device: torch.device,
    max_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    channel_id: int = 0,
) -> PcieVFirstInt8RSWorkspace | None:
    capped = min(int(max_tokens), MAX_PCIE_V_FIRST_INT8_RS_TOKENS)
    head_dim_i = int(head_dim)
    if (
        capped <= 0
        or head_dim_i < DCP_V_FIRST_INT8_RS_BLOCK_SIZE
        or head_dim_i % DCP_V_FIRST_INT8_RS_BLOCK_SIZE != 0
        or _FI_DCP_V_FIRST_WS_CLS is None
        or not dcp_v_first_int8_rs_enabled()
        or not is_pcie_v_first_int8_rs_topology(group, device)
    ):
        return None
    key = (group.unique_name, int(channel_id), int(heads_per_rank), head_dim_i)
    if key not in _WORKSPACE_CACHE:
        try:
            ws = PcieVFirstInt8RSWorkspace(
                group, device, capped, heads_per_rank, head_dim_i
            )
            _WORKSPACE_CACHE[key] = ws
            topo_name = (
                "2+2+2+2"
                if ws.ordered_2plus2plus2plus2
                else ("4+4" if ws.ordered_4plus4 else "direct")
            )
            logger.info_once(
                "PCIe v_first INT8 RS persistent CUDA (%s, max_t=%d, h=%d, V=%d, "
                "topology=%s).",
                key[0],
                ws.max_tokens,
                ws.heads_per_rank,
                ws.head_dim,
                topo_name,
            )
        except Exception as exc:
            logger.warning_once(
                "PCIe v_first INT8 RS unavailable (%s): %s", key[0], exc
            )
            _WORKSPACE_CACHE[key] = None
    return _WORKSPACE_CACHE[key]


def lookup_pcie_v_first_int8_rs_workspace(
    group: Any, heads_per_rank: int, head_dim: int, channel_id: int = 0
) -> PcieVFirstInt8RSWorkspace | None:
    name = getattr(group, "unique_name", "")
    if not name or not dcp_v_first_int8_rs_enabled():
        return None
    ws = _WORKSPACE_CACHE.get(
        (name, int(channel_id), int(heads_per_rank), int(head_dim))
    )
    return None if ws is None or ws._closed else ws


def close_pcie_v_first_int8_rs_workspaces(group_name: str | None = None) -> None:
    for key in [k for k in _WORKSPACE_CACHE if group_name in (None, k[0])]:
        if (ws := _WORKSPACE_CACHE.pop(key, None)) is not None:
            ws.close()
    clear_topology_caches(group_name)


def _atexit_close_workspaces() -> None:
    with contextlib.suppress(Exception):
        close_pcie_v_first_int8_rs_workspaces()


atexit.register(_atexit_close_workspaces)
