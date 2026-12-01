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
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import pcie_subgroup_barrier
from vllm.v1.attention.ops.dcp_v_first_int8_rs_fp8_reduce import (
    _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_FP8_QUANT_KERNEL,
    _FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_kernels import (
    _FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL,
    _FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_lse import _LSE_DIRECT_AG_SCATTER_KERNEL
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL,
    _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL,
    _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_topology import (
    _bind_slab_buffers,
    _compute_slab_layout,
    _detect_ordered_4plus4,
    _Int8RSSlabMixin,
    clear_topology_caches,
    dcp_v_first_int8_rs_enabled,
    is_pcie_v_first_int8_rs_topology,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_topology import (
    register_v_first_int8_rs_warmup as register_v_first_int8_rs_warmup,
)

logger = init_logger(__name__)

MAX_PCIE_V_FIRST_INT8_RS_TOKENS = 512
_WORKSPACE_CACHE: dict[tuple[str, int, int, int], PcieVFirstInt8RSWorkspace | None] = {}


class PcieVFirstInt8RSWorkspace(_Int8RSSlabMixin):
    """Double-buffered CUDA IPC workspace for 1-shot LSE AG + fused INT8 RS."""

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
        self.device = torch.device(device)
        w, h, t, v = (
            self.world_size,
            int(heads_per_rank),
            int(max_tokens),
            int(head_dim),
        )
        self.max_tokens, self.heads_per_rank, self.head_dim = t, h, v
        self.ordered_4plus4 = w == 8 and (
            _detect_ordered_4plus4(group, self.device)
            if ordered_4plus4 is None
            else bool(ordered_4plus4)
        )
        lay = _compute_slab_layout(w, h, t, v, self.ordered_4plus4)
        self.use_pdl = current_platform.is_arch_support_pdl()
        self._closed, self._cudart = False, CudaRTLibrary()

        self._local_ptr, self._opened_peers, bases = open_cuda_ipc_slab(
            self._cudart,
            group.cpu_group,
            self.device,
            self.rank,
            w,
            lay.total_bytes,
            label="PCIe v_first INT8 RS",
        )
        _bind_slab_buffers(self, lay, bases, _wrap_bytes)

    def _barrier(
        self,
        peer_flags: torch.Tensor,
        local_flags: torch.Tensor,
        seq: torch.Tensor,
        num_peers: int,
        advance_seq: bool,
    ) -> None:
        pcie_subgroup_barrier(
            peer_flags,
            local_flags,
            seq,
            num_peers,
            advance_seq=advance_seq,
            launch_pdl=self.use_pdl,
        )

    def all_gather_lse_into_slot(self, lse_bh: torch.Tensor) -> None:
        """1-shot posted PCIe IPC LSE AllGather into the active double-buffer slot."""
        if self._closed:
            raise RuntimeError("PcieVFirstInt8RSWorkspace is closed")
        num_tokens, total_h = lse_bh.shape
        if num_tokens == 0:
            return
        assert total_h == self.world_size * self.heads_per_rank
        assert num_tokens <= self.max_tokens
        if lse_bh.dtype != torch.float32 or lse_bh.stride(1) != 1:
            lse_bh = lse_bh.to(dtype=torch.float32).contiguous()
        _LSE_DIRECT_AG_SCATTER_KERNEL(
            lse_bh,
            self.peer_lse_data_ptrs,
            self.lse_write_seq,
            max_tokens=self.max_tokens,
            my_rank=self.rank,
            world_size=self.world_size,
            total_h=total_h,
            launch_pdl=self.use_pdl,
        )
        self._barrier(
            self.peer_lse_flag_ptrs,
            self.local_lse_flags,
            self.lse_write_seq,
            self.world_size,
            True,
        )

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
        """Fused LSE-weighted INT8 ReduceScatter with direct `[B, H_local, V]`
        or per-token FP8 `[B, H_local * V]` output."""
        if self._closed:
            raise RuntimeError("PcieVFirstInt8RSWorkspace is closed")
        total_h, num_tokens, head_dim = v_hbv.shape
        if num_tokens == 0:
            return
        assert total_h == self.world_size * self.heads_per_rank
        assert head_dim == self.head_dim and num_tokens <= self.max_tokens
        if v_hbv.stride(2) != 1 or v_hbv.stride(1) % 4 != 0 or v_hbv.stride(0) % 4 != 0:
            v_hbv = v_hbv.contiguous()
        use_ipc_lse = lses is None
        lses_t = (
            self.local_lse_data
            if lses is None
            else (lses if lses.dtype == torch.float32 else lses.float())
        )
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
            out_bhv = None
        else:
            assert out is not None
            out_bhv = out.view(num_tokens, self.heads_per_rank, self.head_dim)
            assert out_bhv.stride(2) == 1
            orig_dt = out.dtype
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
            lses_t,
            self.peer_s1_data_ptrs,
            self.peer_s1_scale_ptrs,
            self.write_seq,
            self.lse_write_seq,
            my_rank=self.rank,
            world_size=self.world_size,
            is_base_e=is_lse_base_on_e,
            use_ipc_lse=use_ipc_lse,
            **kw,
        )
        self._barrier(
            self.peer_s1_flag_ptrs,
            self.local_s1_flags,
            self.write_seq,
            self._s1_peers,
            True,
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
            self._barrier(
                self.peer_s2_flag_ptrs, self.local_s2_flags, self.write_seq, 1, False
            )
            if out_fp8 is not None:
                assert out_fp8_scale is not None
                _FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL(
                    self.local_partial_fp32,
                    self.local_s2_data,
                    self.local_s2_scale,
                    out_fp8,
                    out_fp8_scale,
                    self.write_seq,
                    world_size=8,
                    orig_is_bf16=orig_dt == torch.bfloat16,
                    **kw,
                )
            else:
                assert out_bhv is not None
                _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL(
                    self.local_partial_fp32,
                    self.local_s2_data,
                    self.local_s2_scale,
                    out_bhv,
                    self.write_seq,
                    world_size=8,
                    **kw,
                )
        elif out_fp8 is not None:
            assert out_fp8_scale is not None
            _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_FP8_QUANT_KERNEL(
                self.local_s1_scale,
                self.local_s1_data,
                self.local_s1_scale,
                out_fp8,
                out_fp8_scale,
                self.write_seq,
                world_size=self.world_size,
                orig_is_bf16=orig_dt == torch.bfloat16,
                **kw,
            )
        else:
            assert out_bhv is not None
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
