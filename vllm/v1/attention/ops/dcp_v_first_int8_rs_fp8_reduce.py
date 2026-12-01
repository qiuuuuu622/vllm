# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused INT8 reduce-transpose + dynamic per-token FP8 quantization kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    FP8_E4M3_MAX,
    FP8_E4M3_MIN_SCALE,
)
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.attention.ops.dcp_v_first_int8_rs_barrier import _resolve_mla_warmup_dims

_FP8_REDUCE_NUM_WARPS = 8
MAX_FP8_REDUCE_ROW_DIM = 8192


@triton.jit(do_not_specialize=["out_fp8_stride_b", "max_tokens"])
def _fused_int8_reduce_transpose_fp8_quant_kernel(
    local_partial_fp32,
    local_data,
    local_scale,
    out_fp8_ptr,
    out_scale_ptr,
    write_seq,
    out_fp8_stride_b,
    max_tokens,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    H_LOCAL_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HIERARCHICAL: tl.constexpr,
    ORIG_IS_BF16: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """Reduce all `H_LOCAL` heads for one token and quantize per token to FP8."""
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    b = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, H_LOCAL_PAD).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    h_mask = h < H_LOCAL
    hd_mask = (h[:, None] < H_LOCAL) & (d[None, :] < HEAD_DIM)
    max_t = max_tokens.to(tl.int64)
    slot = ((tl.load(write_seq) - 1) & 1).to(tl.int64)

    if HIERARCHICAL:
        partial_off = (b * H_LOCAL + h[:, None]) * HEAD_DIM + d[None, :]
        partial = tl.load(local_partial_fp32 + partial_off, mask=hd_mask, other=0.0)
        row = (slot * max_t + b) * H_LOCAL + h
        q2 = tl.load(
            local_data + row[:, None] * HEAD_DIM + d[None, :],
            mask=hd_mask,
            other=0,
        ).to(tl.float32)
        s2 = tl.load(local_scale + row, mask=h_mask, other=0.0)
        acc = partial + q2 * s2[:, None]
    else:
        acc = tl.zeros([H_LOCAL_PAD, HEAD_DIM], dtype=tl.float32)
        for r in tl.static_range(WORLD_SIZE):
            row = ((slot * WORLD_SIZE + r) * max_t + b) * H_LOCAL + h
            q_r = tl.load(
                local_data + row[:, None] * HEAD_DIM + d[None, :],
                mask=hd_mask,
                other=0,
            ).to(tl.float32)
            s_r = tl.load(local_scale + row, mask=h_mask, other=0.0)
            acc += q_r * s_r[:, None]

    # Round to activation dtype to match standalone reduce-transpose + FP8 quant.
    round_dtype = tl.bfloat16 if ORIG_IS_BF16 else tl.float16
    val = tl.where(hd_mask, acc.to(round_dtype).to(tl.float32), 0.0)
    amax = tl.max(tl.abs(val))
    token_scale = tl.maximum(tl.div_rn(amax, FP8_MAX), MIN_SCALE)
    q_fp8 = tl.clamp(tl.div_rn(val, token_scale), -FP8_MAX, FP8_MAX).to(
        out_fp8_ptr.dtype.element_ty
    )
    out_off = b * out_fp8_stride_b.to(tl.int64) + h[:, None] * HEAD_DIM + d[None, :]
    tl.store(out_fp8_ptr + out_off, q_fp8, mask=hd_mask)
    tl.store(out_scale_ptr + b, token_scale)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


class _BaseInt8ReduceTransposeFp8QuantKernel(
    VllmTritonJitKernel["_BaseInt8ReduceTransposeFp8QuantKernel.CompileKey"]
):
    _HIERARCHICAL: ClassVar[bool]
    kernel = staticmethod(_fused_int8_reduce_transpose_fp8_quant_kernel)

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        orig_is_bf16: bool
        world_size: int
        h_local: int
        head_dim: int
        launch_pdl: bool

    def dispatch(
        self, *, orig_is_bf16: bool, launch_pdl: bool, **fields: int
    ) -> CompileKey:
        return self.CompileKey(
            orig_is_bf16=orig_is_bf16, **fields, launch_pdl=launch_pdl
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
        w, h_local, v_dim, dt = dims
        if (
            dt not in (torch.bfloat16, torch.float16)
            or next_power_of_2(h_local) * v_dim > MAX_FP8_REDUCE_ROW_DIM
        ):
            return []
        return self._trace_dispatch(self.dispatch)(
            orig_is_bf16=dt == torch.bfloat16,
            world_size=w,
            h_local=h_local,
            head_dim=v_dim,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            local_partial_fp32=TritonWarmupTensor(torch.float32),
            local_data=TritonWarmupTensor(torch.int8),
            local_scale=TritonWarmupTensor(torch.float32),
            out_fp8=TritonWarmupTensor(
                torch.float8_e4m3fn, shape=(1, key.h_local * key.head_dim)
            ),
            out_scale=TritonWarmupTensor(torch.float32, shape=(1, 1)),
            write_seq=TritonWarmupTensor(torch.int64),
            max_tokens=1,
            world_size=key.world_size,
            h_local=key.h_local,
            head_dim=key.head_dim,
            orig_is_bf16=key.orig_is_bf16,
            launch_pdl=key.launch_pdl,
        )

    @kernel_launcher
    def __call__(
        self,
        local_partial_fp32: torch.Tensor,
        local_data: torch.Tensor,
        local_scale: torch.Tensor,
        out_fp8: torch.Tensor,
        out_scale: torch.Tensor,
        write_seq: torch.Tensor,
        *,
        max_tokens: int,
        world_size: int,
        h_local: int,
        head_dim: int,
        orig_is_bf16: bool = True,
        launch_pdl: bool = False,
    ) -> LaunchSpec:
        return (out_fp8.shape[0],), dict(
            out_fp8_stride_b=out_fp8.stride(0),
            WORLD_SIZE=world_size,
            H_LOCAL=h_local,
            H_LOCAL_PAD=next_power_of_2(h_local),
            HEAD_DIM=head_dim,
            HIERARCHICAL=self._HIERARCHICAL,
            ORIG_IS_BF16=orig_is_bf16,
            FP8_MAX=FP8_E4M3_MAX,
            MIN_SCALE=FP8_E4M3_MIN_SCALE,
            launch_pdl=launch_pdl,
            num_warps=_FP8_REDUCE_NUM_WARPS,
        )


class FusedInt8FinalAddTransposeFp8QuantKernel(_BaseInt8ReduceTransposeFp8QuantKernel):
    """4+4 Stage-3 local FP32 add + transpose + per-token FP8 quant."""

    _HIERARCHICAL = True


class FusedInt8DirectReduceTransposeFp8QuantKernel(
    _BaseInt8ReduceTransposeFp8QuantKernel
):
    """Direct 1-stage W-shard FP32 reduce + transpose + per-token FP8 quant."""

    _HIERARCHICAL = False


_FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL = (
    FusedInt8FinalAddTransposeFp8QuantKernel()
)
_FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_FP8_QUANT_KERNEL = (
    FusedInt8DirectReduceTransposeFp8QuantKernel()
)
