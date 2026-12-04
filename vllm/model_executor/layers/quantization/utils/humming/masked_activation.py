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

import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.triton_utils import tl, triton

_LOG2E = tl.constexpr(1.4426950408889634)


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
):
    expert = tl.program_id(0)
    first_row = tl.program_id(1)
    cols = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = cols < N
    rows = tl.load(expert_tokens_ptr + expert)
    x_base = x_ptr + expert.to(tl.int64) * stride_xe
    out_base = out_ptr + expert.to(tl.int64) * stride_oe
    for row in tl.range(first_row, rows, ROW_PROGRAMS):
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
        num_warps=4,
    )
    return out
