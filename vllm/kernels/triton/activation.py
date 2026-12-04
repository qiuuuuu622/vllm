# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import Tensor
from torch.library import triton_op, wrap_triton

from vllm import ir
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

_MAX_INTERMEDIATE_SIZE = 32768
_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


@triton.jit
def _gelu_and_mul_sparse_kernel(
    x_ptr,
    output_ptr,
    d: tl.constexpr,
    std_multiplier,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < d
    row_start = row * 2 * d

    gate = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    # TODO: Investigate delaying this load to reduce spills for large reductions
    # without regressing smaller shapes.
    up = tl.load(x_ptr + row_start + d + offsets, mask=mask, other=0.0).to(tl.float32)

    input_dtype = x_ptr.dtype.element_ty
    mean = tl.sum(gate, axis=0) / d
    centered = tl.where(mask, gate - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / d
    # Match the input-dtype rounding at each native PyTorch op boundary.
    mean = mean.to(input_dtype).to(tl.float32)
    std = tl.sqrt(variance).to(input_dtype).to(tl.float32)
    scaled_std = (std * std_multiplier).to(input_dtype).to(tl.float32)
    cutoff = (mean + scaled_std).to(input_dtype).to(tl.float32)
    sparse_gate = (gate - cutoff).to(input_dtype).to(tl.float32)
    sparse_gate = tl.where(sparse_gate < 0.0, 0.0, sparse_gate)

    inner = 0.7978845608028654 * (
        sparse_gate + 0.044715 * sparse_gate * sparse_gate * sparse_gate
    )
    tanh = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    activated = 0.5 * sparse_gate * (1.0 + tanh)
    activated = activated.to(input_dtype).to(tl.float32)
    tl.store(output_ptr + row * d + offsets, activated * up, mask=mask)


def _supports_gelu_and_mul_sparse(
    x: Tensor, std_multiplier: float, approximate: str = "none"
) -> bool:
    del std_multiplier
    if (
        x.device.type != "cuda"
        or x.dtype not in _SUPPORTED_DTYPES
        or not x.is_contiguous()
        or x.ndim == 0
        or approximate != "tanh"
    ):
        return False
    last_dim = x.shape[-1]
    return (
        last_dim > 0 and last_dim % 2 == 0 and last_dim // 2 <= _MAX_INTERMEDIATE_SIZE
    )


@triton_op(
    "vllm::gelu_and_mul_sparse_triton",
    mutates_args=(),
)
def _gelu_and_mul_sparse_triton_op(x: Tensor, std_multiplier: float) -> Tensor:
    d = x.shape[-1] // 2
    output = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)
    if output.numel() == 0:
        return output

    n_rows = x.numel() // x.shape[-1]

    def grid(meta):
        return (n_rows,)

    block_size = triton.next_power_of_2(d)
    num_warps = min(max(block_size // 256, 1), 8)
    wrap_triton(_gelu_and_mul_sparse_kernel)[grid](
        x,
        output,
        d=d,
        std_multiplier=std_multiplier,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return output


@ir.ops.gelu_and_mul_sparse.register_impl(
    "triton",
    supported=HAS_TRITON and current_platform.is_cuda(),
    supports_args=_supports_gelu_and_mul_sparse,
)
def gelu_and_mul_sparse_triton(
    x: Tensor, std_multiplier: float, approximate: str = "none"
) -> Tensor:
    assert approximate == "tanh"
    return _gelu_and_mul_sparse_triton_op(x, std_multiplier)


# Rows up to which `silu_and_mul_with_clamp` takes the kernel below: decode
# steps, where the launch chain dominates the cost.
SILU_AND_MUL_CLAMP_PDL_MAX_ROWS = 64


@triton.jit
def _silu_and_mul_clamp_kernel(
    x_ptr,
    out_ptr,
    x_stride,
    out_stride,
    limit,
    alpha,
    beta,
    d: tl.constexpr,
    out_width: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """`(clamp(g, max=limit) * sigmoid(alpha * g)) * (clamp(u, +-limit) +
    beta)` per row, with the rounding of `_C.silu_and_mul_with_clamp`: the
    activation rounds to the input dtype before the product. Trailing columns
    in `[d, out_width)` are zero-filled in the same pass."""
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < d
    if launch_pdl:
        # The consumer may start (and fetch its weights) now; the producer's
        # output is read only after it completes.
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    gate = tl.load(x_ptr + row * x_stride + offsets, mask=mask, other=0.0)
    up = tl.load(x_ptr + row * x_stride + d + offsets, mask=mask, other=0.0)
    gate = tl.minimum(gate.to(tl.float32), limit)
    up = tl.maximum(tl.minimum(up.to(tl.float32), limit), -limit)
    sigmoid_denominator = 1.0 + tl.extra.cuda.libdevice.exp(-gate * alpha)
    activated = tl.math.div_rn(gate, sigmoid_denominator)
    activated = activated.to(out_ptr.dtype.element_ty).to(tl.float32)
    out = activated * (up + beta)
    if out_width > d:
        out = tl.where(mask, out, 0.0)
        tl.store(out_ptr + row * out_stride + offsets, out, mask=offsets < out_width)
    else:
        tl.store(out_ptr + row * out_stride + offsets, out, mask=mask)


def silu_and_mul_clamp_pdl(
    out: Tensor,
    x: Tensor,
    limit: float,
    alpha: float,
    beta: float,
    *,
    launch_pdl: bool = True,
) -> None:
    """`_C.silu_and_mul_with_clamp` for 2-D inputs, optionally zero-padding
    trailing columns up to `out.shape[1]` and chaining via PDL."""
    rows, out_width = out.shape
    d = x.shape[1] // 2
    assert out_width >= d and x.shape[0] == rows
    if rows == 0:
        return
    block = min(triton.next_power_of_2(out_width), 1024)
    _silu_and_mul_clamp_kernel[(rows, triton.cdiv(out_width, block))](
        x,
        out,
        x.stride(0),
        out.stride(0),
        limit,
        alpha,
        beta,
        d=d,
        out_width=out_width,
        BLOCK_SIZE=block,
        launch_pdl=launch_pdl,
        num_warps=max(1, min(8, block // 256)),
    )


@triton.jit
def _silu_and_mul_clamp_token_quant_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    x_stride,
    q_stride,
    limit,
    alpha,
    beta,
    d: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """Fused `silu_and_mul_with_clamp` + dynamic per-token FP8 quantization.

    Preserves the exact input-dtype rounding of `_silu_and_mul_clamp_kernel`
    before computing the per-token E4M3 scale and quantized output.
    """
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < d
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    input_dtype = x_ptr.dtype.element_ty
    gate = tl.load(x_ptr + row * x_stride + offsets, mask=mask, other=0.0)
    up = tl.load(x_ptr + row * x_stride + d + offsets, mask=mask, other=0.0)
    gate = tl.minimum(gate.to(tl.float32), limit)
    up = tl.maximum(tl.minimum(up.to(tl.float32), limit), -limit)
    sigmoid_denominator = 1.0 + tl.extra.cuda.libdevice.exp(-gate * alpha)
    activated = tl.math.div_rn(gate, sigmoid_denominator)
    activated = activated.to(input_dtype).to(tl.float32)
    out = (activated * (up + beta)).to(input_dtype).to(tl.float32)
    out_masked = tl.where(mask, out, 0.0)

    amax = tl.max(tl.abs(out_masked), axis=0)
    scale = tl.maximum(tl.math.div_rn(amax, FP8_MAX), MIN_SCALE)
    q = tl.clamp(tl.math.div_rn(out_masked, scale), -FP8_MAX, FP8_MAX).to(
        q_ptr.dtype.element_ty
    )
    tl.store(q_ptr + row * q_stride + offsets, q, mask=mask)
    tl.store(s_ptr + row, scale)


def silu_and_mul_clamp_token_quant(
    x: Tensor, limit: float, alpha: float = 1.0, beta: float = 0.0
) -> tuple[Tensor, Tensor]:
    """Fused `silu_and_mul_with_clamp` + dynamic per-token E4M3 quantization."""
    assert x.ndim == 2 and x.stride(1) == 1
    rows, two_d = x.shape
    d = two_d // 2
    q = torch.empty((rows, d), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows > 0:
        block = max(16, triton.next_power_of_2(d))
        _silu_and_mul_clamp_token_quant_kernel[(rows,)](
            x,
            q,
            s,
            x.stride(0),
            q.stride(0),
            limit,
            alpha,
            beta,
            d=d,
            BLOCK_SIZE=block,
            FP8_MAX=448.0,
            MIN_SCALE=1.0 / (448.0 * 512.0),
            launch_pdl=current_platform.is_arch_support_pdl(),
            num_warps=8 if block >= 2048 else (4 if block >= 512 else 2),
        )
    return q, s
