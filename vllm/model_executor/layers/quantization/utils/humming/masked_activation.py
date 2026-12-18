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
from typing import Any, NamedTuple

import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton

_LOG2E = tl.constexpr(1.4426950408889634)
_MXFP8_GROUP_SIZE = 32
_CONTIGUOUS_TARGET_CTAS = 1024
_CONTIGUOUS_MIN_ROW_PROGRAMS = 128


class MaskedActivationParams(NamedTuple):
    """Parameters for masked/contiguous gated activation kernels.

    For SiLU / SwiGLU-OAI (`is_situ=False`): `(clamped, limit, alpha, beta)`.
    For SiTU (`is_situ=True`): `beta=activation_situ_beta`,
    `clamped=(linear_beta > 0)`, `limit=linear_beta` (0.0 if unclamped),
    `alpha=0.0`.
    """

    clamped: bool
    limit: float
    alpha: float
    beta: float
    is_situ: bool = False


def _unpack_activation_params(
    params: MaskedActivationParams | tuple[bool, float, float, float],
) -> MaskedActivationParams:
    if isinstance(params, MaskedActivationParams):
        return params
    if len(params) == 4:
        clamped, limit, alpha, beta = params
        return MaskedActivationParams(clamped, limit, alpha, beta, False)
    return MaskedActivationParams(*params)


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
def _apply_gated_activation(
    a,
    b,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    IS_SITU: tl.constexpr,
):
    if IS_SITU:
        # Matches `humming/activation.py` (`tanhf` + `ex2.approx.ftz` +
        # `__fdividef`). `tldevice.tanh` compiles to libdevice `__nv_tanhf`
        # and saturates cleanly to +/-1 without FP32 overflow at large |x|.
        gate = BETA * tldevice.tanh(tl.math.div_rn(a, BETA))
        activated_gate = _div_approx(gate, 1.0 + _ex2_approx_ftz(-a * _LOG2E))
        if CLAMPED:  # noqa: SIM108
            up = LIMIT * tldevice.tanh(tl.math.div_rn(b, LIMIT))
        else:
            up = b
        return activated_gate * up
    if CLAMPED:
        gate = tl.minimum(a, LIMIT)
        up = tl.maximum(tl.minimum(b, LIMIT), -LIMIT)
        exponent = _ex2_approx_ftz((-ALPHA * gate) * _LOG2E)
        return _div_approx(gate, 1.0 + exponent) * (up + BETA)
    return _div_approx(a, 1.0 + _ex2_approx_ftz(-a * _LOG2E)) * b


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
    IS_SITU: tl.constexpr = False,
):
    # D19_P1_D18_UNIFIED_GATES_V1
    expert = tl.program_id(0)
    first_row = tl.program_id(1)
    rows = tl.load(expert_tokens_ptr + expert)
    if first_row >= rows:
        return
    cols = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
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
        out = _apply_gated_activation(a, b, CLAMPED, LIMIT, ALPHA, BETA, IS_SITU)
        out_ptr_row = out_base + row.to(tl.int64) * stride_om + cols
        tl.store(out_ptr_row, out.to(out_ptr.dtype.element_ty), mask=col_mask)


def masked_activation_params(
    activation: MoEActivation, config: ApplyMoEActivationConfig | None
) -> MaskedActivationParams | None:
    """Resolve activation parameters as `get_humming_activation` does, or None
    when the activation is not a supported split gate/up activation."""
    config = config or ApplyMoEActivationConfig()
    if activation == MoEActivation.SILU:
        if config.clamp_limit is None:
            return MaskedActivationParams(False, 0.0, 1.0, 0.0, False)
        return MaskedActivationParams(True, float(config.clamp_limit), 1.0, 0.0, False)
    if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE and config.clamp_limit:
        return MaskedActivationParams(
            True,
            float(config.clamp_limit),
            float(config.alpha),
            float(config.beta),
            False,
        )
    if (
        activation == MoEActivation.SITU
        and config.activation_situ_beta is not None
        and float(config.activation_situ_beta) > 0.0
    ):
        linear_beta = config.activation_situ_linear_beta
        clamped = linear_beta is not None and float(linear_beta) > 0.0
        return MaskedActivationParams(
            clamped=clamped,
            limit=float(linear_beta) if clamped else 0.0,
            alpha=0.0,
            beta=float(config.activation_situ_beta),
            is_situ=True,
        )
    return None


def masked_gated_activation(
    x: torch.Tensor,
    out: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    params: MaskedActivationParams | tuple[bool, float, float, float],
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
    clamped, limit, alpha, beta, is_situ = _unpack_activation_params(params)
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
        IS_SITU=is_situ,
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
    IS_SITU: tl.constexpr = False,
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
        val = _apply_gated_activation(a, b, CLAMPED, LIMIT, ALPHA, BETA, IS_SITU)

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
    params: MaskedActivationParams | tuple[bool, float, float, float],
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
    clamped, limit, alpha, beta, is_situ = _unpack_activation_params(params)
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
        IS_SITU=is_situ,
        num_warps=4 if groups_per_tile >= 8 else 2,
    )
    return out, group_scales


@triton.jit(do_not_specialize=["max_rows"])
def _contiguous_gated_activation_mxfp8_kernel(
    x_ptr,
    out_ptr,
    scales_ptr,
    num_valid_tokens_ptr,
    max_rows,
    stride_xm,
    stride_om,
    stride_sm,
    N: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    HAS_NUM_VALID: tl.constexpr,
    PAIRED_GATE_UP: tl.constexpr = False,
    IS_SITU: tl.constexpr = False,
):
    first_row = tl.program_id(0)
    row_stride = tl.num_programs(0)
    tile = tl.program_id(1)
    valid_rows = (
        tl.minimum(tl.load(num_valid_tokens_ptr).to(tl.int32), max_rows)
        if HAS_NUM_VALID
        else max_rows
    )
    if first_row >= valid_rows:
        return
    group = tile * GROUPS_PER_TILE + tl.arange(0, GROUPS_PER_TILE)
    in_row = group < NUM_GROUPS
    in_scale_row = group < PADDED_GROUPS
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    for row in tl.range(first_row, valid_rows, row_stride):
        row_i64 = row.to(tl.int64)
        if PAIRED_GATE_UP:
            pair_ptr = x_ptr + row_i64 * stride_xm + cols * 2
            a = tl.load(pair_ptr, mask=in_row[:, None], other=0.0).to(tl.float32)
            b = tl.load(pair_ptr + 1, mask=in_row[:, None], other=0.0).to(
                tl.float32
            )
        else:
            gate_ptr = x_ptr + row_i64 * stride_xm + cols
            a = tl.load(gate_ptr, mask=in_row[:, None], other=0.0).to(tl.float32)
            b = tl.load(gate_ptr + N, mask=in_row[:, None], other=0.0).to(
                tl.float32
            )
        val = _apply_gated_activation(a, b, CLAMPED, LIMIT, ALPHA, BETA, IS_SITU)
        codes, exponent = mxfp8_quantize(val)
        scale_u8 = tl.where(in_row, exponent, 0)
        tl.store(out_ptr + row_i64 * stride_om + cols, codes, mask=in_row[:, None])
        tl.store(
            scales_ptr + row_i64 * stride_sm + group,
            scale_u8,
            mask=in_scale_row,
        )


def contiguous_gated_activation_mxfp8(
    x: torch.Tensor,
    out: torch.Tensor,
    group_scales: torch.Tensor,
    params: MaskedActivationParams | tuple[bool, float, float, float],
    *,
    num_valid_tokens: torch.Tensor | None = None,
    paired_gate_up: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply gated activation + Group-32 UE8M0 MXFP8 on contiguous `[rows, 2N]`
    (split `[gate | up]` or pair-interleaved), using a persistent grid over
    `[0, num_valid_tokens)`."""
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
    clamped, limit, alpha, beta, is_situ = _unpack_activation_params(params)
    groups_per_tile = max(4, min(16, triton.next_power_of_2(num_groups)))
    num_tiles = triton.cdiv(padded_groups, groups_per_tile)
    max_row_programs = max(
        _CONTIGUOUS_MIN_ROW_PROGRAMS,
        triton.cdiv(_CONTIGUOUS_TARGET_CTAS, num_tiles),
    )
    grid_rows = min(rows, max_row_programs)
    scales_u8 = group_scales.view(torch.uint8)
    has_valid = num_valid_tokens is not None
    valid_arg = num_valid_tokens if has_valid else group_scales
    grid = (grid_rows, num_tiles)
    _contiguous_gated_activation_mxfp8_kernel[grid](
        x,
        out.view(torch.uint8),
        scales_u8,
        valid_arg,
        rows,
        x.stride(0),
        out.stride(0),
        padded_groups,
        N=n,
        NUM_GROUPS=num_groups,
        PADDED_GROUPS=padded_groups,
        GROUPS_PER_TILE=groups_per_tile,
        CLAMPED=clamped,
        LIMIT=limit,
        ALPHA=alpha,
        BETA=beta,
        HAS_NUM_VALID=has_valid,
        PAIRED_GATE_UP=paired_gate_up,
        IS_SITU=is_situ,
        num_warps=4 if groups_per_tile >= 8 else 2,
    )
    return out, group_scales


def contiguous_paired_gated_activation_mxfp8(
    x: torch.Tensor,
    out: torch.Tensor,
    group_scales: torch.Tensor,
    params: MaskedActivationParams | tuple[bool, float, float, float],
    *,
    num_valid_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply gated activation + Group-32 UE8M0 MXFP8 on pair-interleaved
    `[rows, 2N]`."""
    return contiguous_gated_activation_mxfp8(
        x,
        out,
        group_scales,
        params,
        num_valid_tokens=num_valid_tokens,
        paired_gate_up=True,
    )
