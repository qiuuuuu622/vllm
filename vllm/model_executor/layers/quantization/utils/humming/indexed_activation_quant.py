# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route-masked multi-row gated activation and MXFP8 quantization for Humming
indexed MoE experts on SM120.

Humming's `process_input_kernel` processes every `[M * topk, 2I]` row including
invalid `-1` / non-local routes and uses single-row small-CTA heuristics on
SM120 for narrow intermediate widths (e.g. `I=288`, 9 MXFP8 groups). This
module packs multiple rows per CTA, skips invalid routes up front, and matches
Humming's fast-SiLU and MXFP8 UE8M0 group-scale layout bit for bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (
    _div_approx,
    _ex2_approx_ftz,
    masked_activation_params,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

_LOG2E = tl.constexpr(1.4426950408889634)
_MXFP8_GROUP_SIZE = 32
INDEXED_ACTIVATION_ROWS_PER_CTA: tuple[int, ...] = (1, 2, 4)


def select_rows_per_cta(rows: int) -> int:
    """Pick multi-row CTA packing for indexed gated activation."""
    return 4 if rows >= 256 else (2 if rows >= 64 else 1)


@dataclass(frozen=True, slots=True)
class IndexedActivationQuantPlan:
    params: tuple[bool, float, float, float]
    quantize_mxfp8: bool


@triton.jit(do_not_specialize=["num_rows"])
def _indexed_gated_activation_mxfp8_kernel(
    x_ptr,
    out_ptr,
    scales_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    num_rows,
    stride_xm,
    stride_om,
    stride_sm,
    N: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
):
    base_row = tl.program_id(0) * ROWS_PER_CTA
    tile = tl.program_id(1)
    group = tile * GROUPS_PER_TILE + tl.arange(0, GROUPS_PER_TILE)
    in_row = group < NUM_GROUPS
    in_scale_row = group < PADDED_GROUPS
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]

    for r in tl.static_range(ROWS_PER_CTA):
        row = base_row + r
        if row < num_rows:
            row_i64 = row.to(tl.int64)
            eid = tl.load(topk_ids_ptr + row_i64)
            valid = eid >= 0
            if HAS_EXPERT_MAP:
                mapped = tl.load(
                    expert_map_ptr + tl.where(valid, eid, 0), mask=valid, other=-1
                )
                valid = valid & (mapped >= 0)
            if valid:
                gate_ptr = x_ptr + row_i64 * stride_xm + cols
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

                amax = tl.max(tl.abs(val), axis=1)
                raw = tl.maximum(tl.math.div_rn(amax, 448.0), 1e-30)
                bits = (raw.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
                multiplier = tl.math.div_rn(1.0, bits.to(tl.float32, bitcast=True))
                codes = (
                    (val * multiplier[:, None])
                    .to(tl.float8e4nv)
                    .to(tl.uint8, bitcast=True)
                )
                scale_u8 = tl.where(in_row, (bits >> 23).to(tl.uint8), 0)

                tl.store(
                    out_ptr + row_i64 * stride_om + cols, codes, mask=in_row[:, None]
                )
                tl.store(
                    scales_ptr + row_i64 * stride_sm + group,
                    scale_u8,
                    mask=in_scale_row,
                )


@triton.jit(do_not_specialize=["num_rows"])
def _indexed_gated_activation_bf16_kernel(
    x_ptr,
    out_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    num_rows,
    stride_xm,
    stride_om,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    CLAMPED: tl.constexpr,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
):
    base_row = tl.program_id(0) * ROWS_PER_CTA
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N

    for r in tl.static_range(ROWS_PER_CTA):
        row = base_row + r
        if row < num_rows:
            row_i64 = row.to(tl.int64)
            eid = tl.load(topk_ids_ptr + row_i64)
            valid = eid >= 0
            if HAS_EXPERT_MAP:
                mapped = tl.load(
                    expert_map_ptr + tl.where(valid, eid, 0), mask=valid, other=-1
                )
                valid = valid & (mapped >= 0)
            if valid:
                gate_ptr = x_ptr + row_i64 * stride_xm + cols
                a = tl.load(gate_ptr, mask=col_mask, other=0.0).to(tl.float32)
                b = tl.load(gate_ptr + N, mask=col_mask, other=0.0).to(tl.float32)
                if CLAMPED:
                    gate = tl.minimum(a, LIMIT)
                    up = tl.maximum(tl.minimum(b, LIMIT), -LIMIT)
                    exponent = _ex2_approx_ftz((-ALPHA * gate) * _LOG2E)
                    val = _div_approx(gate, 1.0 + exponent) * (up + BETA)
                else:
                    val = _div_approx(a, 1.0 + _ex2_approx_ftz(-a * _LOG2E)) * b
                tl.store(
                    out_ptr + row_i64 * stride_om + cols,
                    val.to(out_ptr.dtype.element_ty),
                    mask=col_mask,
                )


def resolve_indexed_activation_quant(
    config: Any,
    activation: MoEActivation | None,
    activation_config: ApplyMoEActivationConfig | None,
    *,
    hadamard_block_size: int | None,
    scatter_idx: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    hidden_dim: int,
) -> IndexedActivationQuantPlan | None:
    """Resolve whether indexed w2 input processing can run on the fused kernel."""
    if (
        not envs.VLLM_HUMMING_FUSED_INDEXED_INPUT
        or activation is None
        or scatter_idx is not None
        or num_valid_tokens is not None
        or (hadamard_block_size is not None and hadamard_block_size > 1)
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return None

    params = masked_activation_params(activation, activation_config)
    if params is None:
        return None

    from vllm.utils.humming import InputQuantizationMode, dtypes

    mode = config.input_quant_mode
    if (
        mode == InputQuantizationMode.DynamicGroup
        and config.a_dtype == dtypes.float8e4m3
        and config.as_dtype == dtypes.float8e8m0
        and config.input_scale_group_size == _MXFP8_GROUP_SIZE
        and hidden_dim % _MXFP8_GROUP_SIZE == 0
    ):
        return IndexedActivationQuantPlan(params=params, quantize_mxfp8=True)
    if not mode.should_quantize and config.a_dtype == dtypes.bfloat16:
        return IndexedActivationQuantPlan(params=params, quantize_mxfp8=False)
    return None


def indexed_gated_activation_quant(
    x: torch.Tensor,
    out: torch.Tensor,
    topk_ids: torch.Tensor,
    plan: IndexedActivationQuantPlan,
    *,
    group_scales: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply gated activation (+ optional MXFP8 dynamic quantization) on valid
    indexed routes only."""
    rows, width = x.shape
    n = width // 2
    assert width == 2 * n and out.shape == (rows, n)
    assert x.stride(1) == 1 and out.stride(1) == 1

    flat_ids = topk_ids.reshape(-1)
    assert flat_ids.numel() == rows
    if not flat_ids.is_contiguous():
        flat_ids = flat_ids.contiguous()
    has_expert_map = expert_map is not None
    expert_map_arg = expert_map if expert_map is not None else flat_ids

    clamped, limit, alpha, beta = plan.params
    rows_per_cta = select_rows_per_cta(rows)

    if plan.quantize_mxfp8:
        assert n % _MXFP8_GROUP_SIZE == 0
        num_groups = n // _MXFP8_GROUP_SIZE
        packed_groups = math.ceil(num_groups / 4)
        padded_groups = packed_groups * 4
        if group_scales is None:
            group_scales = torch.empty(
                (rows, packed_groups), dtype=torch.int32, device=x.device
            )
        assert group_scales.shape == (rows, packed_groups)
        assert group_scales.dtype == torch.int32 and group_scales.is_contiguous()
        if rows == 0:
            return out, group_scales

        groups_per_tile = max(4, min(16, triton.next_power_of_2(num_groups)))
        scales_u8 = group_scales.view(torch.uint8)
        grid = (
            triton.cdiv(rows, rows_per_cta),
            triton.cdiv(num_groups, groups_per_tile),
        )
        _indexed_gated_activation_mxfp8_kernel[grid](
            x,
            out.view(torch.uint8),
            scales_u8,
            flat_ids,
            expert_map_arg,
            rows,
            x.stride(0),
            out.stride(0),
            padded_groups,
            N=n,
            NUM_GROUPS=num_groups,
            PADDED_GROUPS=padded_groups,
            GROUPS_PER_TILE=groups_per_tile,
            ROWS_PER_CTA=rows_per_cta,
            CLAMPED=clamped,
            LIMIT=limit,
            ALPHA=alpha,
            BETA=beta,
            HAS_EXPERT_MAP=has_expert_map,
            num_warps=4 if groups_per_tile >= 8 else 2,
        )
        return out, group_scales

    if rows == 0:
        return out, None
    block_n = min(1024, max(32, triton.next_power_of_2(n)))
    grid = (triton.cdiv(rows, rows_per_cta), triton.cdiv(n, block_n))
    _indexed_gated_activation_bf16_kernel[grid](
        x,
        out,
        flat_ids,
        expert_map_arg,
        rows,
        x.stride(0),
        out.stride(0),
        N=n,
        BLOCK_N=block_n,
        ROWS_PER_CTA=rows_per_cta,
        CLAMPED=clamped,
        LIMIT=limit,
        ALPHA=alpha,
        BETA=beta,
        HAS_EXPERT_MAP=has_expert_map,
        num_warps=4,
    )
    return out, None
