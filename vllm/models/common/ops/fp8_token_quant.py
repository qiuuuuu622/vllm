# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PDL-enabled Triton dynamic per-token FP8 quantization kernels.

Matches `_C.dynamic_per_token_scaled_fp8_quant` (`float8_e4m3fn`, max 448.0,
min scale `1 / (448 * 512)`, IEEE round-to-nearest-even division) in a single
register-resident pass with programmatic dependent launch (PDL).
"""

from __future__ import annotations

import torch

from vllm import envs
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.models.common.ops.sequence_parallel import (
    fp8_token_quant_runs_cuda_kernel,
    takes_fp8_token_rows,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import next_power_of_2

FP8_E4M3_MAX = 448.0
FP8_E4M3_MIN_SCALE = 1.0 / (448.0 * 512.0)
_MAX_REGISTER_ROW_DIM = 8192


def _consumer_quant_fp8_uses_cuda(consumer: torch.nn.Module) -> bool:
    """Whether `consumer`'s FP8 activation quantizer executes on CUDA.

    Safe both during model construction (when `current_vllm_config` is set) and
    during `forward()` (when `current_vllm_config` is unset and `QuantFP8` has
    already resolved its `_forward_method`).
    """
    if not current_platform.is_cuda():
        return False
    if get_current_vllm_config_or_none() is not None:
        return fp8_token_quant_runs_cuda_kernel()
    qm = getattr(consumer, "quant_method", None)
    for attr in ("quant_fp8", "fp8_linear", "w8a8_linear", "kernel"):
        obj = getattr(qm, attr, None)
        if obj is None:
            continue
        qop = (
            obj
            if hasattr(obj, "_forward_method") and hasattr(obj, "forward_native")
            else getattr(obj, "quant_fp8", None)
        )
        if (
            qop is not None
            and hasattr(qop, "_forward_method")
            and hasattr(qop, "forward_native")
        ):
            return qop._forward_method != qop.forward_native
    return True


def can_pdl_fp8_token_quant(
    consumer: torch.nn.Module,
    dim: int,
    *,
    max_dim: int = _MAX_REGISTER_ROW_DIM,
) -> bool:
    """Whether `consumer` accepts dynamic per-token E4M3 activations produced by
    our register-resident PDL Triton kernels."""
    return (
        HAS_TRITON
        and _consumer_quant_fp8_uses_cuda(consumer)
        and not envs.VLLM_BATCH_INVARIANT
        and current_platform.fp8_dtype() == torch.float8_e4m3fn
        and dim <= max_dim
        and takes_fp8_token_rows(consumer)
    )


@triton.jit
def _per_token_fp8_quant_pdl_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    x_stride,
    q_stride,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    x = tl.load(x_ptr + row * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(tl.math.div_rn(amax, FP8_MAX), MIN_SCALE)
    q = tl.clamp(tl.math.div_rn(x, scale), -FP8_MAX, FP8_MAX).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + row * q_stride + offs, q, mask=mask)
    tl.store(s_ptr + row, scale)


@triton.jit
def _dual_per_token_fp8_quant_pdl_kernel(
    a_ptr,
    b_ptr,
    qa_ptr,
    qb_ptr,
    sa_ptr,
    sb_ptr,
    a_stride,
    b_stride,
    qa_stride,
    qb_stride,
    DA: tl.constexpr,
    DB: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    oa = tl.arange(0, BLOCK_A)
    ob = tl.arange(0, BLOCK_B)
    ma = oa < DA
    mb = ob < DB
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    a = tl.load(a_ptr + row * a_stride + oa, mask=ma, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + row * b_stride + ob, mask=mb, other=0.0).to(tl.float32)

    amax_a = tl.max(tl.abs(a), axis=0)
    scale_a = tl.maximum(tl.math.div_rn(amax_a, FP8_MAX), MIN_SCALE)
    qa = tl.clamp(tl.math.div_rn(a, scale_a), -FP8_MAX, FP8_MAX).to(
        qa_ptr.dtype.element_ty
    )

    amax_b = tl.max(tl.abs(b), axis=0)
    scale_b = tl.maximum(tl.math.div_rn(amax_b, FP8_MAX), MIN_SCALE)
    qb = tl.clamp(tl.math.div_rn(b, scale_b), -FP8_MAX, FP8_MAX).to(
        qb_ptr.dtype.element_ty
    )

    tl.store(qa_ptr + row * qa_stride + oa, qa, mask=ma)
    tl.store(qb_ptr + row * qb_stride + ob, qb, mask=mb)
    tl.store(sa_ptr + row, scale_a)
    tl.store(sb_ptr + row, scale_b)


@triton.jit
def _unpack_sp_fp8_rows_pdl_kernel(
    packed_ptr,
    data_ptr,
    scale_ptr,
    packed_stride_i32,
    data_stride_i32,
    HIDDEN_I32: tl.constexpr,
    BLOCK: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < HIDDEN_I32
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    row_base = packed_ptr + row * packed_stride_i32
    row_data = tl.load(row_base + offs, mask=mask, other=0)
    tl.store(data_ptr + row * data_stride_i32 + offs, row_data, mask=mask)
    s_val = tl.load(row_base + HIDDEN_I32)
    tl.store(scale_ptr + row, s_val)


def per_token_fp8_quant_pdl(x: torch.Tensor) -> QuantizedActivation:
    """Single-pass register-resident PDL dynamic per-token FP8 quantization."""
    assert x.ndim == 2 and x.stride(1) == 1
    rows, dim = x.shape
    fp8_dtype = torch.float8_e4m3fn
    q = torch.empty((rows, dim), dtype=fp8_dtype, device=x.device)
    s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows > 0:
        block = max(16, next_power_of_2(dim))
        num_warps = 8 if block >= 2048 else (4 if block >= 512 else 2)
        _per_token_fp8_quant_pdl_kernel[(rows,)](
            x,
            q,
            s,
            x.stride(0),
            q.stride(0),
            K=dim,
            BLOCK=block,
            FP8_MAX=FP8_E4M3_MAX,
            MIN_SCALE=FP8_E4M3_MIN_SCALE,
            LAUNCH_PDL=current_platform.is_arch_support_pdl(),
            num_warps=num_warps,
        )
    return QuantizedActivation(
        data=q,
        scale=s,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8DynamicTokenSym,
    )


def dual_per_token_fp8_quant_pdl(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[QuantizedActivation, QuantizedActivation]:
    """Quantize two same-row-count 2-D slices in a single PDL kernel launch."""
    assert a.ndim == 2 and b.ndim == 2
    assert a.shape[0] == b.shape[0]
    assert a.stride(1) == 1 and b.stride(1) == 1
    rows, da = a.shape
    db = b.shape[1]
    fp8_dtype = torch.float8_e4m3fn
    qa = torch.empty((rows, da), dtype=fp8_dtype, device=a.device)
    qb = torch.empty((rows, db), dtype=fp8_dtype, device=b.device)
    sa = torch.empty((rows, 1), dtype=torch.float32, device=a.device)
    sb = torch.empty((rows, 1), dtype=torch.float32, device=b.device)
    if rows > 0:
        block_a = max(16, next_power_of_2(da))
        block_b = max(16, next_power_of_2(db))
        max_blk = max(block_a, block_b)
        num_warps = 8 if max_blk >= 2048 else (4 if max_blk >= 512 else 2)
        _dual_per_token_fp8_quant_pdl_kernel[(rows,)](
            a,
            b,
            qa,
            qb,
            sa,
            sb,
            a.stride(0),
            b.stride(0),
            qa.stride(0),
            qb.stride(0),
            DA=da,
            DB=db,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            FP8_MAX=FP8_E4M3_MAX,
            MIN_SCALE=FP8_E4M3_MIN_SCALE,
            LAUNCH_PDL=current_platform.is_arch_support_pdl(),
            num_warps=num_warps,
        )
    return (
        QuantizedActivation(
            data=qa,
            scale=sa,
            orig_dtype=a.dtype,
            orig_shape=a.shape,
            quant_key=kFp8DynamicTokenSym,
        ),
        QuantizedActivation(
            data=qb,
            scale=sb,
            orig_dtype=b.dtype,
            orig_shape=b.shape,
            quant_key=kFp8DynamicTokenSym,
        ),
    )


def unpack_sp_fp8_rows_pdl(
    gathered: torch.Tensor,
    hidden_size: int,
    orig_dtype: torch.dtype,
) -> QuantizedActivation:
    """Unpack `[M, hidden_size + pad]` uint8 FP8+scale rows in one PDL launch."""
    assert gathered.ndim == 2 and gathered.dtype == torch.uint8
    assert gathered.stride(1) == 1
    rows = gathered.shape[0]
    fp8_dtype = current_platform.fp8_dtype()
    data = torch.empty((rows, hidden_size), dtype=fp8_dtype, device=gathered.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=gathered.device)
    if rows > 0:
        if (
            hidden_size % 4 == 0
            and gathered.stride(0) % 4 == 0
            and hidden_size // 4 <= _MAX_REGISTER_ROW_DIM
        ):
            hidden_i32 = hidden_size // 4
            block = max(16, next_power_of_2(hidden_i32))
            num_warps = 8 if block >= 1024 else 4
            _unpack_sp_fp8_rows_pdl_kernel[(rows,)](
                gathered.view(torch.int32),
                data.view(torch.int32),
                scale.view(torch.int32),
                gathered.stride(0) // 4,
                data.stride(0) // 4,
                HIDDEN_I32=hidden_i32,
                BLOCK=block,
                LAUNCH_PDL=current_platform.is_arch_support_pdl(),
                num_warps=num_warps,
            )
        else:
            data.copy_(gathered[:, :hidden_size].view(fp8_dtype))
            scale.copy_(gathered[:, hidden_size : hidden_size + 4].view(torch.float32))
    return QuantizedActivation(
        data=data,
        scale=scale,
        orig_dtype=orig_dtype,
        orig_shape=torch.Size((rows, hidden_size)),
        quant_key=kFp8DynamicTokenSym,
    )
