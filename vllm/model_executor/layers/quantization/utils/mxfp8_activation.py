# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic MXFP8 activation quantization by the rule of Humming's
`process_input` and b12x's activation quantizer.

Each group of 32 values takes the UE8M0 scale
`2^ceil(log2(max(max|x| / 448, 1e-30)))`, rounded up on the FP32 bits of the
correctly rounded quotient, and E4M3 codes `x / scale` rounded to nearest.
Every fork kernel that hands MXFP8 activations to Humming or b12x (the RDMA
dispatch, the token-parallel rows, the gated activations, the grouped o_proj)
quantizes through `mxfp8_quantize`. Upstream `mxfp8_utils` rounds the scale
through `log2` instead.
"""

import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_VALUE_DTYPE,
)
from vllm.triton_utils import tl, triton

_GROUPS_PER_TILE = 16


@triton.jit
def mxfp8_scale(amax):
    """UE8M0 exponent bytes and FP32 multipliers `1 / scale` of groups with
    maximum magnitude `amax`."""
    raw = tl.maximum(tl.math.div_rn(amax, 448.0), 1e-30)
    bits = (raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    multiplier = tl.math.div_rn(1.0, bits.to(tl.float32, bitcast=True))
    return (bits >> 23).to(tl.uint8), multiplier


@triton.jit
def mxfp8_encode(x, multiplier):
    """E4M3 codes (uint8) of `x` at its group's `multiplier`."""
    return (x * multiplier).to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def mxfp8_quantize(x):
    """E4M3 codes (uint8, `x`'s shape) and UE8M0 exponent bytes (`x`'s shape
    without the last axis) of FP32 `x`, one group per last-axis row."""
    exponent, multiplier = mxfp8_scale(tl.max(tl.abs(x), axis=-1))
    return mxfp8_encode(x, tl.expand_dims(multiplier, -1)), exponent


def mxfp8_quantize_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`mxfp8_quantize` in PyTorch: FP32 `x [..., 32]` to E4M3 codes
    (`float8_e4m3fn`, `x`'s shape) and UE8M0 exponent bytes (uint8, `[...]`)."""
    raw = torch.clamp_min(x.abs().amax(dim=-1) / 448.0, 1e-30)
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    codes = (x / bits.view(torch.float32)[..., None]).to(MXFP8_VALUE_DTYPE)
    return codes, (bits >> 23).to(torch.uint8)


@triton.jit
def _quantize_mxfp8_rows_kernel(
    x_ptr,
    codes_ptr,
    scales_ptr,
    stride_x,
    stride_codes,
    stride_scales,
    NUM_GROUPS: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1) * GROUPS_PER_TILE + tl.arange(0, GROUPS_PER_TILE)
    in_row = group < NUM_GROUPS
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(x_ptr + row * stride_x + cols, mask=in_row[:, None], other=0.0)
    codes, exponent = mxfp8_quantize(x.to(tl.float32))
    tl.store(codes_ptr + row * stride_codes + cols, codes, mask=in_row[:, None])
    tl.store(scales_ptr + row * stride_scales + group, exponent, mask=in_row)


def quantize_mxfp8_rows(
    x: torch.Tensor,
    codes: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `x [T, H]` (BF16) to E4M3 codes `[T, H]` and UE8M0 exponent
    bytes `[T, H / 32]` (uint8, row-major; four groups to an int32 low byte
    first as Humming's group scales), into `codes` and `scales` when given."""
    rows, hidden = x.shape
    assert x.stride(1) == 1 and hidden % MXFP8_BLOCK_SIZE == 0
    num_groups = hidden // MXFP8_BLOCK_SIZE
    if codes is None:
        codes = torch.empty((rows, hidden), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    if scales is None:
        scales = torch.empty((rows, num_groups), dtype=torch.uint8, device=x.device)
    assert codes.shape == (rows, hidden) and scales.shape == (rows, num_groups)
    assert scales.dtype == torch.uint8
    if rows == 0:
        return codes, scales
    if not x.is_cuda:
        groups = x.to(torch.float32).view(rows, num_groups, MXFP8_BLOCK_SIZE)
        group_codes, exponent = mxfp8_quantize_reference(groups)
        codes.copy_(group_codes.view(rows, hidden))
        scales.copy_(exponent)
        return codes, scales
    grid = (rows, triton.cdiv(num_groups, _GROUPS_PER_TILE))
    _quantize_mxfp8_rows_kernel[grid](
        x,
        codes.view(torch.uint8),
        scales,
        x.stride(0),
        codes.stride(0),
        scales.stride(0),
        NUM_GROUPS=num_groups,
        GROUPS_PER_TILE=_GROUPS_PER_TILE,
        num_warps=4,
    )
    return codes, scales
