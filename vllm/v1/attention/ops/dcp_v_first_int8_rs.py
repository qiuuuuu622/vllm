# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-Graph-safe fused LSE-weighted INT8 PCIe IPC ReduceScatter workspace."""

from __future__ import annotations

import atexit
from typing import Any

import torch

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.distributed.device_communicators.pcie_dma_pairwise import (
    _wrap_bytes,
    close_cuda_ipc_slab,
    open_cuda_ipc_slab,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.attention.ops.dcp_v_first_int8_rs_kernels import (
    _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL,
    _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL,
    _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL,
    _FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL,
    _FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL,
    pcie_subgroup_barrier,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_topology import (
    _ORDERED_4PLUS4_CACHE as _ORDERED_4PLUS4_CACHE,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_topology import (
    _TOPOLOGY_CACHE as _TOPOLOGY_CACHE,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_topology import (
    _detect_ordered_4plus4,
    clear_topology_caches,
    dcp_v_first_int8_rs_enabled,
    is_pcie_v_first_int8_rs_topology,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_topology import (
    register_v_first_int8_rs_warmup as register_v_first_int8_rs_warmup,
)

logger = init_logger(__name__)

MAX_PCIE_V_FIRST_INT8_RS_TOKENS = 512
_ALIGN = 256
_WORKSPACE_CACHE: dict[tuple[str, int, int, int], PcieVFirstInt8RSWorkspace | None] = {}


def _align(n: int) -> int:
    return (n + _ALIGN - 1) & -_ALIGN


class PcieVFirstInt8RSWorkspace:
    """Double-buffered CUDA IPC workspace for fused LSE-weighted INT8 RS."""

    def __init__(
        self,
        group: Any,
        device: torch.device,
        max_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        *,
        ordered_4plus4: bool | None = None,
    ) -> None:
        self.group = group
        self.rank, self.world_size = int(group.rank_in_group), int(group.world_size)
        if (
            self.world_size < 2
            or max_tokens <= 0
            or heads_per_rank <= 0
            or head_dim < 16
            or (head_dim & (head_dim - 1)) != 0
        ):
            raise ValueError(
                f"Invalid INT8 RS args ({max_tokens=}, {heads_per_rank=}, "
                f"{head_dim=}, W={self.world_size})"
            )
        self.device = torch.device(device)
        w, h, t, v = self.world_size, heads_per_rank, max_tokens, head_dim
        self.max_tokens, self.heads_per_rank, self.head_dim = int(t), int(h), int(v)
        self.ordered_4plus4 = self.world_size == 8 and (
            _detect_ordered_4plus4(group, self.device)
            if ordered_4plus4 is None
            else bool(ordered_4plus4)
        )
        self.use_pdl = current_platform.is_arch_support_pdl()
        self._closed, self._cudart = False, CudaRTLibrary()

        s1_peers = 4 if self.ordered_4plus4 else w
        s2_flag_off = _align(s1_peers * 8)
        s1_data_off = s2_flag_off + (_align(8) if self.ordered_4plus4 else 0)
        s1_rows = (16 if self.ordered_4plus4 else 2 * w) * h * t
        s1_data_bytes, s1_scale_bytes = s1_rows * v, s1_rows * 4
        s1_scale_off = s1_data_off + _align(s1_data_bytes)
        s2_data_off = s1_scale_off + _align(s1_scale_bytes)
        s2_rows = 2 * h * t if self.ordered_4plus4 else 0
        s2_data_bytes, s2_scale_bytes = s2_rows * v, s2_rows * 4
        s2_scale_off = s2_data_off + _align(s2_data_bytes)
        total_bytes = s2_scale_off + _align(s2_scale_bytes)

        self._local_ptr, self._opened_peers, bases = open_cuda_ipc_slab(
            self._cudart,
            group.cpu_group,
            self.device,
            self.rank,
            w,
            total_bytes,
            label="PCIe v_first INT8 RS",
        )
        lp, dev = self._local_ptr, self.device

        def i64(vals: list[int]) -> torch.Tensor:
            return torch.tensor(vals, dtype=torch.int64, device=dev)

        def wrap(off: int, nb: int, dt: torch.dtype) -> torch.Tensor:
            return _wrap_bytes(lp + off, nb, dev).view(dt)

        self.write_seq = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._s1_peers = s1_peers
        self.peer_s1_data_ptrs = i64([b + s1_data_off for b in bases])
        self.peer_s1_scale_ptrs = i64([b + s1_scale_off for b in bases])
        self.local_s1_data = wrap(s1_data_off, s1_data_bytes, torch.int8)
        self.local_s1_scale = wrap(s1_scale_off, s1_scale_bytes, torch.float32)
        self.local_s1_flags = wrap(0, s1_peers * 8, torch.int64)
        if self.ordered_4plus4:
            sb, ml, partner = self.rank & ~3, self.rank & 3, self.rank ^ 4
            self.peer_s1_flag_ptrs = i64([bases[sb + i] + ml * 8 for i in range(4)])
            self.peer_s2_flag_ptrs = i64([bases[partner] + s2_flag_off])
            self.local_s2_flags = wrap(s2_flag_off, 8, torch.int64)
            self.partner_s2_data_ptr = i64([bases[partner] + s2_data_off])
            self.partner_s2_scale_ptr = i64([bases[partner] + s2_scale_off])
            self.local_s2_data = wrap(s2_data_off, s2_data_bytes, torch.int8)
            self.local_s2_scale = wrap(s2_scale_off, s2_scale_bytes, torch.float32)
            self.local_partial_fp32: torch.Tensor | None = torch.empty(
                (h, t, v), dtype=torch.float32, device=dev
            )
        else:
            self.peer_s1_flag_ptrs = i64([b + self.rank * 8 for b in bases])
            self.local_partial_fp32 = None

    def reduce_scatter_lse_weighted(
        self,
        v_hbv: torch.Tensor,
        lses: torch.Tensor,
        out: torch.Tensor,
        *,
        is_lse_base_on_e: bool = True,
    ) -> None:
        """Fused LSE-weighted INT8 ReduceScatter with direct `[B, H_local, V]` out."""
        if self._closed:
            raise RuntimeError("PcieVFirstInt8RSWorkspace is closed")
        total_h, num_tokens, head_dim = v_hbv.shape
        if num_tokens == 0:
            return
        assert total_h == self.world_size * self.heads_per_rank
        assert head_dim == self.head_dim and num_tokens <= self.max_tokens
        v_hbv = v_hbv if v_hbv.stride(2) == 1 else v_hbv.contiguous()
        lses = lses if lses.dtype == torch.float32 else lses.float()
        out_bhv = out.view(num_tokens, self.heads_per_rank, self.head_dim)
        assert out_bhv.stride(2) == 1
        kw = dict(
            max_tokens=self.max_tokens,
            h_local=self.heads_per_rank,
            head_dim=self.head_dim,
            launch_pdl=self.use_pdl,
        )
        scatter = (
            _FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL
            if self.ordered_4plus4
            else _FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL
        )
        scatter(
            v_hbv,
            lses,
            self.peer_s1_data_ptrs,
            self.peer_s1_scale_ptrs,
            self.write_seq,
            my_rank=self.rank,
            world_size=self.world_size,
            is_base_e=is_lse_base_on_e,
            **kw,
        )
        pcie_subgroup_barrier(
            self.peer_s1_flag_ptrs,
            self.local_s1_flags,
            self.write_seq,
            self._s1_peers,
            advance_seq=True,
            launch_pdl=self.use_pdl,
        )
        if self.ordered_4plus4:
            assert self.local_partial_fp32 is not None
            _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL(
                self.local_s1_data,
                self.local_s1_scale,
                self.local_partial_fp32,
                self.partner_s2_data_ptr,
                self.partner_s2_scale_ptr,
                self.write_seq,
                num_tokens=num_tokens,
                **kw,
            )
            pcie_subgroup_barrier(
                self.peer_s2_flag_ptrs,
                self.local_s2_flags,
                self.write_seq,
                1,
                advance_seq=False,
                launch_pdl=self.use_pdl,
            )
            _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL(
                self.local_partial_fp32,
                self.local_s2_data,
                self.local_s2_scale,
                out_bhv,
                self.write_seq,
                world_size=8,
                **kw,
            )
        else:
            _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL(
                self.local_s1_scale,
                self.local_s1_data,
                self.local_s1_scale,
                out_bhv,
                self.write_seq,
                world_size=self.world_size,
                **kw,
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed, lp = True, self._local_ptr
        self._local_ptr = 0
        close_cuda_ipc_slab(self._cudart, self.device, lp, self._opened_peers)


def get_pcie_v_first_int8_rs_workspace(
    group: Any,
    device: torch.device,
    max_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    channel_id: int = 0,
) -> PcieVFirstInt8RSWorkspace | None:
    capped = min(int(max_tokens), MAX_PCIE_V_FIRST_INT8_RS_TOKENS)
    if (
        capped <= 0
        or not dcp_v_first_int8_rs_enabled()
        or not is_pcie_v_first_int8_rs_topology(group, device)
    ):
        return None
    key = (group.unique_name, int(channel_id), int(heads_per_rank), int(head_dim))
    if key not in _WORKSPACE_CACHE:
        try:
            ws = PcieVFirstInt8RSWorkspace(
                group, device, capped, heads_per_rank, head_dim
            )
            _WORKSPACE_CACHE[key] = ws
            logger.info_once(
                "PCIe v_first INT8 RS (%s, max_t=%d, h=%d, V=%d, 4+4=%s).",
                key[0],
                ws.max_tokens,
                ws.heads_per_rank,
                ws.head_dim,
                ws.ordered_4plus4,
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


atexit.register(close_pcie_v_first_int8_rs_workspaces)
