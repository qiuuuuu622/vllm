# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard RMSNorm (+ optional residual add) fused with per-token FP8 quant.

Replaces `fused_add_rms_norm` / `rms_norm` followed by standalone dynamic
per-token FP8 quantization (`dynamic_per_token_scaled_fp8_quant`) with a
single register-resident PDL Triton kernel.
"""

from __future__ import annotations

import torch

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    _can_use_flashinfer,
    flashinfer_trtllm_fused_allreduce_norm,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.models.common.ops.fp8_token_quant import (
    FP8_E4M3_MAX,
    FP8_E4M3_MIN_SCALE,
    can_pdl_fp8_token_quant,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2


@triton.jit
def _rms_norm_fp8_quant_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    q_ptr,
    sf_ptr,
    x_stride,
    res_stride,
    y_stride,
    q_stride,
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    WRITE_Y: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    USE_PDL: tl.constexpr,
    TRIGGER_EARLY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H

    # Gamma is static across steps; load before waiting on the preceding kernel.
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        if TRIGGER_EARLY:
            tl.extra.cuda.gdc_launch_dependents()

    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0)
    h = x.to(tl.float32)
    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * res_stride + cols, mask=mask, other=0.0)
        h += r.to(tl.float32)
        tl.store(
            res_ptr + row * res_stride + cols,
            h.to(res_ptr.dtype.element_ty),
            mask=mask,
        )

    var = tl.sum(h * h, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    # Preserve the activation-dtype rounding boundary before dynamic FP8 quant.
    y = (h * rstd * w).to(x_ptr.dtype.element_ty)
    if WRITE_Y:
        tl.store(y_ptr + row * y_stride + cols, y, mask=mask)

    y32 = tl.where(mask, y.to(tl.float32), 0.0)
    amax = tl.max(tl.abs(y32), axis=0)
    scale = tl.maximum(tl.div_rn(amax, FP8_MAX), MIN_SCALE)
    q = tl.clamp(tl.div_rn(y32, scale), -FP8_MAX, FP8_MAX).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + row * q_stride + cols, q, mask=mask)
    tl.store(sf_ptr + row, scale)

    if USE_PDL and not TRIGGER_EARLY:
        tl.extra.cuda.gdc_launch_dependents()


def can_fused_rms_norm_fp8_quant(
    consumer: torch.nn.Module,
    x: torch.Tensor,
    norm: RMSNorm,
    residual: torch.Tensor | None = None,
) -> bool:
    """Whether `fused_add_rms_norm_fp8_quant` applies to `(x, residual, norm)`
    for dynamic per-token FP8 `consumer`."""
    return (
        x.is_cuda
        and x.ndim == 2
        and x.stride(-1) == 1
        and x.dtype in (torch.bfloat16, torch.float16)
        and (
            residual is None
            or (
                residual.is_cuda
                and residual.shape == x.shape
                and residual.stride(-1) == 1
                and residual.dtype == x.dtype
            )
        )
        and norm.has_weight
        and norm.variance_size_override is None
        and current_platform.has_device_capability(90)
        and can_pdl_fp8_token_quant(consumer, x.shape[1])
    )


def fused_add_rms_norm_fp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    write_y: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, QuantizedActivation]:
    """Standard RMSNorm of `x (+ residual)` fused with dynamic per-token FP8 quant.

    When `residual` is provided, updates `residual` in place to `x + residual`
    and returns it as `residual_out`; when `residual` is None, returns `x` as
    `residual_out`. When `write_y` is True, also returns the normalized
    activation in `x.dtype`; otherwise returns None in the first slot.
    """
    assert x.ndim == 2 and x.stride(-1) == 1
    assert x.dtype in (torch.bfloat16, torch.float16)
    assert residual is None or (
        residual.shape == x.shape
        and residual.stride(-1) == 1
        and residual.dtype == x.dtype
    )
    assert weight.shape == (x.shape[1],) and weight.is_contiguous()

    rows, hidden = x.shape
    q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    y = torch.empty((rows, hidden), dtype=x.dtype, device=x.device) if write_y else None
    if rows > 0:
        block = max(16, next_power_of_2(hidden))
        if block >= 4096:
            num_warps = 16 if rows <= 384 else 8
        elif block >= 1024:
            num_warps = 8 if rows <= 384 else 4
        else:
            num_warps = 4
        use_pdl = current_platform.is_arch_support_pdl()
        pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
        _rms_norm_fp8_quant_kernel[(rows,)](
            x,
            residual if residual is not None else x,
            weight,
            y if y is not None else x,
            q,
            scale,
            x.stride(0),
            residual.stride(0) if residual is not None else x.stride(0),
            y.stride(0) if y is not None else 0,
            q.stride(0),
            eps,
            H=hidden,
            BLOCK=block,
            HAS_RESIDUAL=residual is not None,
            WRITE_Y=write_y,
            FP8_MAX=FP8_E4M3_MAX,
            MIN_SCALE=FP8_E4M3_MIN_SCALE,
            USE_PDL=use_pdl,
            TRIGGER_EARLY=rows <= 128,
            num_warps=num_warps,
            **pdl_kwargs,
        )

    qa = QuantizedActivation(
        data=q,
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8DynamicTokenSym,
    )
    residual_out = x if residual is None else residual
    return y, residual_out, qa


def fused_allreduce_rms_norm_fp8_quant(
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    norm: RMSNorm,
    write_y: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, QuantizedActivation] | None:
    """TP all-reduce + residual add + RMSNorm + dynamic per-token FP8 quant.

    Returns `(y_or_none, residual_out, qa)` when executed via explicit all-reduce
    (or TP=1) plus `fused_add_rms_norm_fp8_quant`, or None when a fused
    all-reduce + RMSNorm kernel (FlashInfer) handles this call instead.
    """
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size > 1:
        if (
            flashinfer_trtllm_fused_allreduce_norm is not None
            and _can_use_flashinfer(hidden_states, tp_size)[0]
        ):
            return None
        hidden_states = tensor_model_parallel_all_reduce(hidden_states)
    return fused_add_rms_norm_fp8_quant(
        hidden_states,
        residual,
        norm.weight,
        norm.variance_epsilon,
        write_y=write_y,
    )
