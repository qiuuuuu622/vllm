# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduce and transpose Triton kernels for fused INT8 PCIe IPC ReduceScatter."""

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
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import _resolve_mla_warmup_dims

_DATA_NUM_WARPS = 4


@triton.jit
def _quantize_row_int8(val):
    absmax = tl.max(tl.abs(val), axis=0)
    has_nz = (absmax > 1e-35) & (absmax < float("inf"))
    scale = tl.where(has_nz, absmax / 127.0, 0.0)
    inv_scale = tl.where(has_nz, 127.0 / absmax, 0.0)
    q = tl.clamp(tl.extra.cuda.libdevice.rint(val * inv_scale), -127.0, 127.0)
    return q.to(tl.int8), scale


@triton.jit(do_not_specialize=["out_stride_b", "out_stride_h", "max_tokens"])
def _fused_int8_reduce_transpose_kernel(
    local_partial_fp32,
    local_data,
    local_scale,
    out_ptr,
    write_seq,
    out_stride_b,
    out_stride_h,
    max_tokens,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HIERARCHICAL: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    h_local = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    max_t = max_tokens.to(tl.int64)
    slot = ((tl.load(write_seq) - 1) & 1).to(tl.int64)
    if HIERARCHICAL:
        partial = tl.load(local_partial_fp32 + (b * H_LOCAL + h_local) * HEAD_DIM + d)
        row = (slot * max_t + b) * H_LOCAL + h_local
        q2 = tl.load(local_data + row * HEAD_DIM + d).to(tl.float32)
        acc = partial + q2 * tl.load(local_scale + row)
    else:
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        for r in tl.static_range(WORLD_SIZE):
            row = ((slot * WORLD_SIZE + r) * max_t + b) * H_LOCAL + h_local
            q_r = tl.load(local_data + row * HEAD_DIM + d).to(tl.float32)
            acc += q_r * tl.load(local_scale + row)
    off = b * out_stride_b.to(tl.int64) + h_local * out_stride_h.to(tl.int64) + d
    tl.store(out_ptr + off, acc.to(out_ptr.dtype.element_ty))
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


class FusedInt8IntraReduceCrossSendKernel(
    VllmTritonJitKernel["FusedInt8IntraReduceCrossSendKernel.CompileKey"]
):
    """4+4 Stage-2 local 4-shard FP32 reduce + cross-socket INT8 partner send."""

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        h_local: int
        head_dim: int
        launch_pdl: bool

    @staticmethod
    @triton.jit(do_not_specialize=["max_tokens"])
    def kernel(
        local_s1_data,
        local_s1_scale,
        local_partial_fp32,
        partner_s2_data_ptr,
        partner_s2_scale_ptr,
        write_seq,
        max_tokens,
        H_LOCAL: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
        half = tl.program_id(0).to(tl.int64)
        h_local = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        d = tl.arange(0, HEAD_DIM)
        max_t = max_tokens.to(tl.int64)
        slot = ((tl.load(write_seq) - 1) & 1).to(tl.int64)
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        for r in tl.static_range(4):
            row = (((slot * 4 + r) * 2 + half) * max_t + b) * H_LOCAL + h_local
            q_r = tl.load(local_s1_data + row * HEAD_DIM + d).to(tl.float32)
            acc += q_r * tl.load(local_s1_scale + row)
        if half == 0:
            tl.store(local_partial_fp32 + (b * H_LOCAL + h_local) * HEAD_DIM + d, acc)
        else:
            q, scale = _quantize_row_int8(acc)
            dst = (slot * max_t + b) * H_LOCAL + h_local
            u64p = tl.pointer_type(tl.uint64)
            d_base = tl.load(partner_s2_data_ptr.to(u64p)).to(tl.pointer_type(tl.int8))
            s_base = tl.load(partner_s2_scale_ptr.to(u64p)).to(
                tl.pointer_type(tl.float32)
            )
            tl.store(tl.multiple_of(d_base + dst * HEAD_DIM + d, 16), q)
            tl.store(s_base + dst, scale)
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()

    def dispatch(self, *, launch_pdl: bool, **fields: int) -> CompileKey:
        return self.CompileKey(**fields, launch_pdl=launch_pdl)

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        heads_per_rank: int | None = None,
        head_dim: int | None = None,
        world_size: int | None = None,
    ) -> list[CompileKey]:
        dims = _resolve_mla_warmup_dims(
            vllm_config,
            heads_per_rank=heads_per_rank,
            head_dim=head_dim,
            world_size=world_size,
        )
        if dims is None or dims[0] != 8:
            return []
        return self._trace_dispatch(self.dispatch)(
            h_local=dims[1],
            head_dim=dims[2],
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            local_s1_data=TritonWarmupTensor(torch.int8),
            local_s1_scale=TritonWarmupTensor(torch.float32),
            local_partial_fp32=TritonWarmupTensor(torch.float32),
            partner_s2_data_ptr=TritonWarmupTensor(torch.int64),
            partner_s2_scale_ptr=TritonWarmupTensor(torch.int64),
            write_seq=TritonWarmupTensor(torch.int64),
            num_tokens=1,
            max_tokens=1,
            h_local=key.h_local,
            head_dim=key.head_dim,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        local_s1_data: torch.Tensor,
        local_s1_scale: torch.Tensor,
        local_partial_fp32: torch.Tensor,
        partner_s2_data_ptr: torch.Tensor,
        partner_s2_scale_ptr: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        num_tokens: int,
        max_tokens: int,
        h_local: int,
        head_dim: int,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        return (2, h_local, num_tokens), dict(
            H_LOCAL=h_local,
            HEAD_DIM=head_dim,
            launch_pdl=launch_pdl,
            num_warps=_DATA_NUM_WARPS,
        )


class _BaseInt8ReduceTransposeKernel(
    VllmTritonJitKernel["_BaseInt8ReduceTransposeKernel.CompileKey"]
):
    _HIERARCHICAL: ClassVar[bool]
    kernel = staticmethod(_fused_int8_reduce_transpose_kernel)

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        output_dtype: torch.dtype
        world_size: int
        h_local: int
        head_dim: int
        launch_pdl: bool

    def dispatch(
        self, *, output_dtype: torch.dtype, launch_pdl: bool, **fields: int
    ) -> CompileKey:
        return self.CompileKey(
            output_dtype=output_dtype, **fields, launch_pdl=launch_pdl
        )

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        output_dtype: torch.dtype | None = None,
        heads_per_rank: int | None = None,
        head_dim: int | None = None,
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
        return self._trace_dispatch(self.dispatch)(
            output_dtype=dims[3],
            world_size=dims[0],
            h_local=dims[1],
            head_dim=dims[2],
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            local_partial_fp32=TritonWarmupTensor(torch.float32),
            local_data=TritonWarmupTensor(torch.int8),
            local_scale=TritonWarmupTensor(torch.float32),
            out=TritonWarmupTensor(
                key.output_dtype, shape=(1, key.h_local, key.head_dim)
            ),
            write_seq=TritonWarmupTensor(torch.int64),
            max_tokens=1,
            world_size=key.world_size,
            h_local=key.h_local,
            head_dim=key.head_dim,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        local_partial_fp32: torch.Tensor,
        local_data: torch.Tensor,
        local_scale: torch.Tensor,
        out: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        max_tokens: int,
        world_size: int,
        h_local: int,
        head_dim: int,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        return (h_local, out.shape[0]), dict(
            out_stride_b=out.stride(0),
            out_stride_h=out.stride(1),
            WORLD_SIZE=world_size,
            H_LOCAL=h_local,
            HEAD_DIM=head_dim,
            HIERARCHICAL=self._HIERARCHICAL,
            launch_pdl=launch_pdl,
            num_warps=_DATA_NUM_WARPS,
        )


class FusedInt8FinalAddTransposeKernel(_BaseInt8ReduceTransposeKernel):
    """4+4 Stage-3 local FP32 add + cast + direct `[B, H_local, V]` output."""

    _HIERARCHICAL = True


class FusedInt8DirectReduceTransposeKernel(_BaseInt8ReduceTransposeKernel):
    """Direct 1-stage W-shard FP32 reduce + cast + `[B, H_local, V]` output."""

    _HIERARCHICAL = False


_FUSED_INT8_INTRA_REDUCE_CROSS_SEND_KERNEL = FusedInt8IntraReduceCrossSendKernel()
_FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL = FusedInt8FinalAddTransposeKernel()
_FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL = FusedInt8DirectReduceTransposeKernel()
