# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated MoE activations on the batched (grouped-mask) layout, valid rows only.

Humming's `process_input` launches one CTA per row of the whole
`[experts, capacity, 2N]` buffer and exits the empty ones, so decode pays for
the capacity rather than the routed tokens (EP16 decode: 36864 CTAs for ~190
rows). This kernel strides over each expert's valid rows and repeats
`activation.py`'s expressions instruction for instruction (`ex2.approx.ftz`,
`div.approx`, BF16 round to nearest), so its output is bitwise Humming's.
"""

import math
from typing import Any

import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_LOG2E = tl.constexpr(1.4426950408889634)
_MXFP8_GROUP_SIZE = 32


@triton.jit
def _ex2_approx_ftz(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _div_approx(x, y):
    return tl.inline_asm_elementwise(
        "div.approx.f32 $0, $1, $2;",
        "=r,r,r",
        [x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _masked_gated_activation_kernel(
    x_ptr,
    out_ptr,
    expert_tokens_ptr,
    stride_xe,
    stride_xm,
    stride_oe,
    stride_om,
    N: tl.constexpr,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAIRED_GATE_UP: tl.constexpr = False,
):
    # D19_P1_D18_UNIFIED_GATES_V1
    expert = tl.program_id(0)
    first_row = tl.program_id(1)
    cols = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    rows = tl.load(expert_tokens_ptr + expert)
    x_base = x_ptr + expert.to(tl.int64) * stride_xe
    out_base = out_ptr + expert.to(tl.int64) * stride_oe
    for row in tl.range(first_row, rows, ROW_PROGRAMS):
        if PAIRED_GATE_UP:
            pair_ptr = x_base + row.to(tl.int64) * stride_xm + cols * 2
            a = tl.load(pair_ptr, mask=col_mask).to(tl.float32)
            b = tl.load(pair_ptr + 1, mask=col_mask).to(tl.float32)
        else:
            gate_ptr = x_base + row.to(tl.int64) * stride_xm + cols
            a = tl.load(gate_ptr, mask=col_mask).to(tl.float32)
            b = tl.load(gate_ptr + N, mask=col_mask).to(tl.float32)
        if CLAMPED:
            gate = tl.minimum(a, LIMIT)
            up = tl.maximum(tl.minimum(b, LIMIT), -LIMIT)
            exponent = _ex2_approx_ftz((-ALPHA * gate) * _LOG2E)
            out = _div_approx(gate, 1.0 + exponent) * (up + BETA)
        else:
            out = _div_approx(a, 1.0 + _ex2_approx_ftz(-a * _LOG2E)) * b
        out_ptr_row = out_base + row.to(tl.int64) * stride_om + cols
        tl.store(out_ptr_row, out.to(out_ptr.dtype.element_ty), mask=col_mask)


def masked_activation_params(
    activation: MoEActivation, config: ApplyMoEActivationConfig | None
) -> tuple[bool, float, float, float] | None:
    """`(clamped, limit, alpha, beta)` as `get_humming_activation` resolves
    them, or None when the activation is not a split gate/up SiLU."""
    config = config or ApplyMoEActivationConfig()
    if activation == MoEActivation.SILU:
        if config.clamp_limit is None:
            return False, 0.0, 1.0, 0.0
        return True, float(config.clamp_limit), 1.0, 0.0
    if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE and config.clamp_limit:
        return True, float(config.clamp_limit), float(config.alpha), float(config.beta)
    return None


def masked_gated_activation(
    x: torch.Tensor,
    out: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    params: tuple[bool, float, float, float],
    *,
    paired_gate_up: bool = False,
) -> torch.Tensor:
    """Apply the gated activation to the rows `[:expert_num_tokens[e]]` of each
    expert's slice of `x: [E * M, 2N]` (gate | up) into `out: [E * M, N]`;
    other rows are left untouched, as Humming leaves them."""
    num_experts = expert_num_tokens.numel()
    rows, width = x.shape
    n = width // 2
    assert rows % num_experts == 0 and out.shape == (rows, n)
    assert x.stride(1) == 1 and out.stride(1) == 1
    capacity = rows // num_experts
    clamped, limit, alpha, beta = params
    block_n = min(1024, triton.next_power_of_2(n))
    # 32 row programs per expert: 1.6 us at ~10 rows per expert, and within
    # 1.5% of Humming when every row of the capacity is valid.
    row_programs = 32
    grid = (num_experts, row_programs, triton.cdiv(n, block_n))
    _masked_gated_activation_kernel[grid](
        x,
        out,
        expert_num_tokens,
        capacity * x.stride(0),
        x.stride(0),
        capacity * out.stride(0),
        out.stride(0),
        N=n,
        CLAMPED=clamped,
        LIMIT=limit,
        ALPHA=alpha,
        BETA=beta,
        ROW_PROGRAMS=row_programs,
        BLOCK_N=block_n,
        PAIRED_GATE_UP=paired_gate_up,
        num_warps=4,
    )
    return out


@triton.jit
def _masked_gated_activation_mxfp8_kernel(
    x_ptr,
    out_ptr,
    scales_ptr,
    expert_tokens_ptr,
    stride_xe,
    stride_xm,
    stride_oe,
    stride_om,
    stride_se,
    stride_sm,
    N: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    ROW_PROGRAMS: tl.constexpr,
    PAIRED_GATE_UP: tl.constexpr = False,
):
    expert = tl.program_id(0)
    first_row = tl.program_id(1)
    tile = tl.program_id(2)
    rows = tl.load(expert_tokens_ptr + expert)
    if first_row >= rows:
        return

    group = tile * GROUPS_PER_TILE + tl.arange(0, GROUPS_PER_TILE)
    in_row = group < NUM_GROUPS
    in_scale_row = group < PADDED_GROUPS
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]

    x_base = x_ptr + expert.to(tl.int64) * stride_xe
    out_base = out_ptr + expert.to(tl.int64) * stride_oe
    scale_base = scales_ptr + expert.to(tl.int64) * stride_se

    for row in tl.range(first_row, rows, ROW_PROGRAMS):
        row_i64 = row.to(tl.int64)
        if PAIRED_GATE_UP:
            pair_ptr = x_base + row_i64 * stride_xm + cols * 2
            a = tl.load(pair_ptr, mask=in_row[:, None], other=0.0).to(tl.float32)
            b = tl.load(pair_ptr + 1, mask=in_row[:, None], other=0.0).to(
                tl.float32
            )
        else:
            gate_ptr = x_base + row_i64 * stride_xm + cols
            a = tl.load(gate_ptr, mask=in_row[:, None], other=0.0).to(tl.float32)
            b = tl.load(gate_ptr + N, mask=in_row[:, None], other=0.0).to(
                tl.float32
            )
        if CLAMPED:
            gate = tl.minimum(a, LIMIT)
            up = tl.maximum(tl.minimum(b, LIMIT), -LIMIT)
            exponent = _ex2_approx_ftz((-ALPHA * gate) * _LOG2E)
            val = _div_approx(gate, 1.0 + exponent) * (up + BETA)
        else:
            val = _div_approx(a, 1.0 + _ex2_approx_ftz(-a * _LOG2E)) * b

        codes, exponent = mxfp8_quantize(val)
        scale_u8 = tl.where(in_row, exponent, 0)

        tl.store(out_base + row_i64 * stride_om + cols, codes, mask=in_row[:, None])
        tl.store(
            scale_base + row_i64 * stride_sm + group,
            scale_u8,
            mask=in_scale_row,
        )


def masked_mxfp8_supported(config: Any, hidden_dim: int) -> bool:
    """Whether `config` is dynamic group-32 UE8M0 MXFP8 supported by
    `masked_gated_activation_mxfp8` (SM120 only)."""
    if (
        hidden_dim <= 0
        or hidden_dim % _MXFP8_GROUP_SIZE != 0
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return False
    mode = getattr(config, "input_quant_mode", None)
    if mode is None or not (
        getattr(mode, "should_quantize", False)
        and getattr(mode, "has_group_scale", False)
        and not getattr(mode, "has_secondary_scale", False)
    ):
        return False
    return (
        str(getattr(config, "a_dtype", "")) == "float8e4m3"
        and str(getattr(config, "as_dtype", "")) == "float8e8m0"
        and getattr(config, "input_scale_group_size", 0) == _MXFP8_GROUP_SIZE
    )


def masked_gated_activation_mxfp8(
    x: torch.Tensor,
    out: torch.Tensor,
    group_scales: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    params: tuple[bool, float, float, float],
    *,
    paired_gate_up: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply gated activation + Humming group-32 UE8M0 MXFP8 quantization to
    only `[:expert_num_tokens[e]]` of each expert's slice of `x: [E * M, 2N]`."""
    num_experts = expert_num_tokens.numel()
    rows, width = x.shape
    n = width // 2
    assert rows % num_experts == 0 and out.shape == (rows, n)
    assert n % _MXFP8_GROUP_SIZE == 0
    assert x.stride(1) == 1 and out.stride(1) == 1
    num_groups = n // _MXFP8_GROUP_SIZE
    packed_groups = math.ceil(num_groups / 4)
    padded_groups = packed_groups * 4
    assert group_scales.shape == (rows, packed_groups)
    assert group_scales.dtype == torch.int32 and group_scales.is_contiguous()
    if rows == 0:
        return out, group_scales

    capacity = rows // num_experts
    clamped, limit, alpha, beta = params
    groups_per_tile = max(4, min(16, triton.next_power_of_2(num_groups)))
    row_programs = 32
    scales_u8 = group_scales.view(torch.uint8)
    grid = (
        num_experts,
        row_programs,
        triton.cdiv(padded_groups, groups_per_tile),
    )
    _masked_gated_activation_mxfp8_kernel[grid](
        x,
        out.view(torch.uint8),
        scales_u8,
        expert_num_tokens,
        capacity * x.stride(0),
        x.stride(0),
        capacity * out.stride(0),
        out.stride(0),
        capacity * padded_groups,
        padded_groups,
        N=n,
        NUM_GROUPS=num_groups,
        PADDED_GROUPS=padded_groups,
        GROUPS_PER_TILE=groups_per_tile,
        CLAMPED=clamped,
        LIMIT=limit,
        ALPHA=alpha,
        BETA=beta,
        ROW_PROGRAMS=row_programs,
        PAIRED_GATE_UP=paired_gate_up,
        num_warps=4 if groups_per_tile >= 8 else 2,
    )
    return out, group_scales


@triton.jit
def _contiguous_paired_gated_activation_mxfp8_kernel(
    x_ptr,
    out_ptr,
    scales_ptr,
    num_valid_tokens_ptr,
    max_rows,
    stride_xm,
    stride_om,
    stride_sm,
    NUM_GROUPS: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    HAS_NUM_VALID: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    valid_rows = tl.load(num_valid_tokens_ptr) if HAS_NUM_VALID else max_rows
    if row >= valid_rows:
        return
    group = tile * GROUPS_PER_TILE + tl.arange(0, GROUPS_PER_TILE)
    in_row = group < NUM_GROUPS
    in_scale_row = group < PADDED_GROUPS
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    row_i64 = row.to(tl.int64)
    pair_ptr = x_ptr + row_i64 * stride_xm + cols * 2
    a = tl.load(pair_ptr, mask=in_row[:, None], other=0.0).to(tl.float32)
    b = tl.load(pair_ptr + 1, mask=in_row[:, None], other=0.0).to(tl.float32)
    if CLAMPED:
        gate = tl.minimum(a, LIMIT)
        up = tl.maximum(tl.minimum(b, LIMIT), -LIMIT)
        exponent = _ex2_approx_ftz((-ALPHA * gate) * _LOG2E)
        val = _div_approx(gate, 1.0 + exponent) * (up + BETA)
    else:
        val = _div_approx(a, 1.0 + _ex2_approx_ftz(-a * _LOG2E)) * b
    codes, exponent = mxfp8_quantize(val)
    scale_u8 = tl.where(in_row, exponent, 0)
    tl.store(out_ptr + row_i64 * stride_om + cols, codes, mask=in_row[:, None])
    tl.store(
        scales_ptr + row_i64 * stride_sm + group,
        scale_u8,
        mask=in_scale_row,
    )


def contiguous_paired_gated_activation_mxfp8(
    x: torch.Tensor,
    out: torch.Tensor,
    group_scales: torch.Tensor,
    params: tuple[bool, float, float, float],
    *,
    num_valid_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply gated SiLU*Mul + Group-32 UE8M0 MXFP8 on pair-interleaved [rows, 2N]."""
    rows, width = x.shape
    n = width // 2
    assert width == 2 * n and out.shape == (rows, n)
    assert n % _MXFP8_GROUP_SIZE == 0
    assert x.stride(1) == 1 and out.stride(1) == 1
    num_groups = n // _MXFP8_GROUP_SIZE
    packed_groups = math.ceil(num_groups / 4)
    padded_groups = packed_groups * 4
    assert group_scales.shape == (rows, packed_groups)
    assert group_scales.dtype == torch.int32 and group_scales.is_contiguous()
    if rows == 0:
        return out, group_scales
    clamped, limit, alpha, beta = params
    groups_per_tile = max(4, min(16, triton.next_power_of_2(num_groups)))
    scales_u8 = group_scales.view(torch.uint8)
    has_valid = num_valid_tokens is not None
    valid_arg = num_valid_tokens if has_valid else group_scales
    grid = (rows, triton.cdiv(padded_groups, groups_per_tile))
    _contiguous_paired_gated_activation_mxfp8_kernel[grid](
        x,
        out.view(torch.uint8),
        scales_u8,
        valid_arg,
        rows,
        x.stride(0),
        out.stride(0),
        padded_groups,
        NUM_GROUPS=num_groups,
        PADDED_GROUPS=padded_groups,
        GROUPS_PER_TILE=groups_per_tile,
        CLAMPED=clamped,
        LIMIT=limit,
        ALPHA=alpha,
        BETA=beta,
        HAS_NUM_VALID=has_valid,
        num_warps=4 if groups_per_tile >= 8 else 2,
    )
    return out, group_scales
