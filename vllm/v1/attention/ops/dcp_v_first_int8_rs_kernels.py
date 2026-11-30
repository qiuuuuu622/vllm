# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for fused LSE-weighted INT8 PCIe IPC DCP ReduceScatter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import (
    _PCIE_SUBGROUP_BARRIER_KERNEL as _PCIE_SUBGROUP_BARRIER_KERNEL,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import (
    PcieSubgroupBarrierKernel as PcieSubgroupBarrierKernel,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import _resolve_mla_warmup_dims
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import (
    pcie_subgroup_barrier as pcie_subgroup_barrier,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    _DATA_NUM_WARPS,
    _quantize_row_int8,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL as _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL,  # noqa: E501
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL as _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL as _FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL,  # noqa: E501
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    FusedInt8DirectReduceTransposeKernel as FusedInt8DirectReduceTransposeKernel,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    FusedInt8FinalAddTransposeKernel as FusedInt8FinalAddTransposeKernel,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    FusedInt8IntraReduceCrossSendKernel as FusedInt8IntraReduceCrossSendKernel,
)


def _next_power_of_2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _current_dcp_rank() -> int:
    try:
        from vllm.distributed.parallel_state import get_dcp_group

        return int(get_dcp_group().rank_in_group)
    except Exception:
        return 0


@triton.jit
def _lse_weight_scalar(
    lses_ptr,
    lse_stride_w,
    lse_stride_b,
    lse_stride_h,
    b_i64,
    h_i64,
    MY_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    W_POW2: tl.constexpr,
    IS_BASE_E: tl.constexpr,
):
    w_offs = tl.arange(0, W_POW2)
    stride_w = lse_stride_w.to(tl.int64)
    base = b_i64 * lse_stride_b.to(tl.int64) + h_i64 * lse_stride_h.to(tl.int64)
    lse_w = tl.load(
        lses_ptr + w_offs.to(tl.int64) * stride_w + base,
        mask=w_offs < WORLD_SIZE,
        other=-float("inf"),
    ).to(tl.float32)
    lse_w = tl.where((lse_w != lse_w) | (lse_w == float("inf")), -float("inf"), lse_w)
    lse_max = tl.where(
        tl.max(lse_w, axis=0) == -float("inf"), 0.0, tl.max(lse_w, axis=0)
    )
    shifted = lse_w - lse_max
    if IS_BASE_E:
        global_lse = tl.log(tl.sum(tl.exp(shifted), axis=0)) + lse_max
    else:
        global_lse = tl.log2(tl.sum(tl.exp2(shifted), axis=0)) + lse_max
    lse_my = tl.load(lses_ptr + MY_RANK * stride_w + base).to(tl.float32)
    lse_my = tl.where(
        (lse_my != lse_my) | (lse_my == float("inf")), -float("inf"), lse_my
    )
    diff = lse_my - global_lse
    diff = tl.where((diff != diff) | (diff == float("inf")), -float("inf"), diff)
    factor = tl.exp(diff) if IS_BASE_E else tl.exp2(diff)
    return tl.where(lse_my == -float("inf"), 0.0, factor)


@triton.jit(
    do_not_specialize=[
        "v_stride_h",
        "v_stride_b",
        "lse_stride_w",
        "lse_stride_b",
        "lse_stride_h",
        "max_tokens",
    ]
)
def _fused_lse_int8_scatter_kernel(
    v_ptr,
    lses_ptr,
    peer_data_ptrs,
    peer_scale_ptrs,
    write_seq,
    v_stride_h,
    v_stride_b,
    lse_stride_w,
    lse_stride_b,
    lse_stride_h,
    max_tokens,
    MY_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    W_POW2: tl.constexpr,
    H_LOCAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_BASE_E: tl.constexpr,
    HIERARCHICAL: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    h_local = tl.program_id(0).to(tl.int64)
    owner = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    h = owner * H_LOCAL + h_local
    d = tl.arange(0, HEAD_DIM)
    slot = (tl.load(write_seq) & 1).to(tl.int64)
    factor = _lse_weight_scalar(
        lses_ptr,
        lse_stride_w,
        lse_stride_b,
        lse_stride_h,
        b,
        h,
        MY_RANK,
        WORLD_SIZE,
        W_POW2,
        IS_BASE_E,
    )
    v = tl.load(
        v_ptr + h * v_stride_h.to(tl.int64) + b * v_stride_b.to(tl.int64) + d
    ).to(tl.float32)
    q, scale = _quantize_row_int8(tl.where(factor == 0.0, 0.0, v * factor))
    max_t = max_tokens.to(tl.int64)
    if HIERARCHICAL:
        p_target = (MY_RANK & 4) + (owner & 3)
        half = ((owner >> 2) != (MY_RANK >> 2)).to(tl.int64)
        row = (((slot * 4 + (MY_RANK & 3)) * 2 + half) * H_LOCAL + h_local) * max_t + b
    else:
        p_target = owner
        row = ((slot * WORLD_SIZE + MY_RANK) * H_LOCAL + h_local) * max_t + b
    u64p = tl.pointer_type(tl.uint64)
    d_base = tl.load(peer_data_ptrs.to(u64p) + p_target).to(tl.pointer_type(tl.int8))
    s_base = tl.load(peer_scale_ptrs.to(u64p) + p_target).to(
        tl.pointer_type(tl.float32)
    )
    tl.store(d_base + row * HEAD_DIM + d, q)
    tl.store(s_base + row, scale)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


class _BaseLseInt8ScatterKernel(
    VllmTritonJitKernel["_BaseLseInt8ScatterKernel.CompileKey"]
):
    _HIERARCHICAL: ClassVar[bool]
    kernel = staticmethod(_fused_lse_int8_scatter_kernel)

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        dtype: torch.dtype
        my_rank: int
        world_size: int
        h_local: int
        head_dim: int
        is_base_e: bool
        launch_pdl: bool

    def dispatch(
        self, *, dtype: torch.dtype, is_base_e: bool, launch_pdl: bool, **fields: int
    ) -> CompileKey:
        return self.CompileKey(
            dtype=dtype, **fields, is_base_e=is_base_e, launch_pdl=launch_pdl
        )

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        output_dtype: torch.dtype | None = None,
        heads_per_rank: int | None = None,
        head_dim: int | None = None,
        is_base_e: bool | tuple[bool, ...] = (False, True),
        my_rank: int | None = None,
        world_size: int | None = None,
    ) -> list[CompileKey]:
        dims = _resolve_mla_warmup_dims(
            vllm_config,
            output_dtype=output_dtype,
            heads_per_rank=heads_per_rank,
            head_dim=head_dim,
            world_size=world_size,
        )
        if dims is None or (self._HIERARCHICAL and dims[0] != 8):
            return []
        w, h_local, v_dim, dt = dims
        return self._trace_dispatch(self.dispatch)(
            dtype=dt,
            my_rank=_current_dcp_rank() if my_rank is None else int(my_rank),
            world_size=w,
            h_local=h_local,
            head_dim=v_dim,
            is_base_e=is_base_e,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        total_h = key.world_size * key.h_local
        return dict(
            v=TritonWarmupTensor(key.dtype, shape=(total_h, 1, key.head_dim)),
            lses=TritonWarmupTensor(torch.float32, shape=(key.world_size, 1, total_h)),
            peer_data_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            peer_scale_ptrs=TritonWarmupTensor(torch.int64, shape=(key.world_size,)),
            write_seq=TritonWarmupTensor(torch.int64),
            max_tokens=1,
            my_rank=key.my_rank,
            world_size=key.world_size,
            h_local=key.h_local,
            head_dim=key.head_dim,
            is_base_e=key.is_base_e,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        v: torch.Tensor,
        lses: torch.Tensor,
        peer_data_ptrs: torch.Tensor,
        peer_scale_ptrs: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        max_tokens: int,
        my_rank: int,
        world_size: int,
        h_local: int,
        head_dim: int,
        is_base_e: bool,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        return (h_local, world_size, v.shape[1]), dict(
            v_stride_h=v.stride(0),
            v_stride_b=v.stride(1),
            lse_stride_w=lses.stride(0),
            lse_stride_b=lses.stride(1),
            lse_stride_h=lses.stride(2),
            MY_RANK=my_rank,
            WORLD_SIZE=world_size,
            W_POW2=_next_power_of_2(world_size),
            H_LOCAL=h_local,
            HEAD_DIM=head_dim,
            IS_BASE_E=is_base_e,
            HIERARCHICAL=self._HIERARCHICAL,
            launch_pdl=launch_pdl,
            num_warps=_DATA_NUM_WARPS,
        )


class FusedLseInt8ScatterStage1Kernel(_BaseLseInt8ScatterKernel):
    """4+4 Stage-1 fused LSE weighting + INT8 quant + intra-socket scatter."""

    _HIERARCHICAL = True


class FusedLseInt8DirectScatterKernel(_BaseLseInt8ScatterKernel):
    """Direct 1-stage fused LSE weighting + INT8 quant + owner scatter."""

    _HIERARCHICAL = False


_FUSED_LSE_INT8_SCATTER_STAGE1_KERNEL = FusedLseInt8ScatterStage1Kernel()
_FUSED_LSE_INT8_DIRECT_SCATTER_KERNEL = FusedLseInt8DirectScatterKernel()
