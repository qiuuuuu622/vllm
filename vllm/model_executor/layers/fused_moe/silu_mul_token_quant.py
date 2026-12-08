# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SiLU-and-mul fused with dynamic per-token FP8 quantization.

Replaces `silu_and_mul` + `scaled_fp8_quant(use_per_token_if_dynamic=True)` in the
Triton MoE experts when the second GEMM takes per-token-quantized activations (for
example PTPC-FP8). Under expert parallelism the first GEMM only writes the rows whose
expert is local. This kernel reads the same `expert_map[topk_ids]` mask and skips the
other rows instead of activating and quantizing them. The second GEMM and the
finalize never read those rows.
"""

import torch

from vllm.model_executor.layers.fusion.quant_activation import fp8_min_scale
from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

# Scale floor matching `dynamic_per_token_scaled_fp8_quant`.
_FP8_MIN_SCALING_FACTOR = fp8_min_scale(get_fp8_min_max()[1])
_SINGLE_TILE_MAX_H = 8192
_TILED_BLOCK = 4096


@triton.jit
def _silu_mul_token_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    num_experts,
    H,
    stride_x,
    stride_q,
    fp8_max,
    min_scale,
    HAS_MASK: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
    TRIGGER_EARLY: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        if TRIGGER_EARLY:
            tl.extra.cuda.gdc_launch_dependents()
    if HAS_MASK:
        # Match `moe_align_block_size`: ids outside [0, num_experts) return early.
        expert = tl.load(topk_ids_ptr + row)
        if (expert < 0) | (expert >= num_experts):
            if USE_PDL and not TRIGGER_EARLY:
                tl.extra.cuda.gdc_launch_dependents()
            return
        if tl.load(expert_map_ptr + expert) < 0:
            if USE_PDL and not TRIGGER_EARLY:
                tl.extra.cuda.gdc_launch_dependents()
            return
    x_row = x_ptr + row * stride_x
    q_row = q_ptr + row * stride_q
    dt = x_ptr.dtype.element_ty
    q_dt = q_ptr.dtype.element_ty
    if SINGLE_TILE:
        offs = tl.arange(0, BLOCK)
        m = offs < H
        gate = tl.load(x_row + offs, mask=m, other=0.0).to(tl.float32)
        up = tl.load(x_row + H + offs, mask=m, other=0.0).to(tl.float32)
        # Round after SiLU and after the product to match `silu_and_mul` in bf16.
        silu = (gate * tl.sigmoid(gate)).to(dt).to(tl.float32)
        act = (silu * up).to(dt).to(tl.float32)
        amax = tl.max(tl.where(m, tl.abs(act), 0.0), axis=0)
        scale = tl.maximum(tl.div_rn(amax, fp8_max), min_scale)
        q = tl.clamp(tl.div_rn(act, scale), -fp8_max, fp8_max)
        tl.store(q_row + offs, q.to(q_dt), mask=m)
        tl.store(scale_ptr + row, scale)
    else:
        amax = 0.0
        for start in range(0, H, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < H
            gate = tl.load(x_row + offs, mask=m, other=0.0).to(tl.float32)
            up = tl.load(x_row + H + offs, mask=m, other=0.0).to(tl.float32)
            silu = (gate * tl.sigmoid(gate)).to(dt).to(tl.float32)
            act = (silu * up).to(dt).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.where(m, tl.abs(act), 0.0), axis=0))
        scale = tl.maximum(tl.div_rn(amax, fp8_max), min_scale)
        tl.store(scale_ptr + row, scale)
        for start in range(0, H, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            m = offs < H
            gate = tl.load(x_row + offs, mask=m, other=0.0).to(tl.float32)
            up = tl.load(x_row + H + offs, mask=m, other=0.0).to(tl.float32)
            silu = (gate * tl.sigmoid(gate)).to(dt).to(tl.float32)
            act = (silu * up).to(dt).to(tl.float32)
            q = tl.clamp(tl.div_rn(act, scale), -fp8_max, fp8_max)
            tl.store(q_row + offs, q.to(q_dt), mask=m)
    if USE_PDL and not TRIGGER_EARLY:
        tl.extra.cuda.gdc_launch_dependents()


def silu_mul_token_quant(
    x: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    num_experts: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SiLU-and-mul of `x` (`[rows, 2H]`, gate then up), quantized to FP8 per row.

    Returns the FP8 activation `[rows, H]` and float32 scales `[rows, 1]`. With
    `topk_ids` (`[rows]` once flattened) and `expert_map`, only rows routed to a
    local expert inside `[0, num_experts)` are written. `num_experts` defaults
    to `expert_map.numel()`. `out` optionally supplies the two output tensors.
    """
    assert x.dim() == 2 and x.stride(-1) == 1 and x.size(1) % 2 == 0
    rows, H = x.size(0), x.size(1) // 2
    _, fp8_max = get_fp8_min_max()
    if out is None:
        q = torch.empty((rows, H), dtype=current_platform.fp8_dtype(), device=x.device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    else:
        q, scale = out
        assert q.shape == (rows, H) and q.stride(-1) == 1
        assert q.dtype == current_platform.fp8_dtype()
        assert scale.shape == (rows, 1) and scale.dtype == torch.float32
        assert scale.is_contiguous()
    if rows == 0:
        return q, scale
    has_mask = False
    ids = emap = x
    if topk_ids is not None and expert_map is not None:
        has_mask = True
        ids, emap = topk_ids.reshape(-1), expert_map
        if num_experts is None:
            num_experts = expert_map.numel()
        assert num_experts <= expert_map.numel()
    single_tile = H <= _SINGLE_TILE_MAX_H
    block = max(16, triton.next_power_of_2(H)) if single_tile else _TILED_BLOCK
    use_pdl = current_platform.is_arch_support_pdl()
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _silu_mul_token_quant_kernel[(rows,)](
        x,
        q,
        scale,
        ids,
        emap,
        num_experts or 0,
        H,
        x.stride(0),
        q.stride(0),
        fp8_max,
        _FP8_MIN_SCALING_FACTOR,
        HAS_MASK=has_mask,
        SINGLE_TILE=single_tile,
        BLOCK=block,
        USE_PDL=use_pdl,
        TRIGGER_EARLY=rows <= 128,
        num_warps=4 if block <= 1024 else 8,
        **pdl_kwargs,
    )
    return q, scale


def _silu_and_mul_fp8_token_quant_op(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return silu_mul_token_quant(x)


def _silu_and_mul_fp8_token_quant_fake(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, two_h = x.shape
    return (
        torch.empty(
            (rows, two_h // 2), dtype=current_platform.fp8_dtype(), device=x.device
        ),
        torch.empty((rows, 1), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    op_name="silu_and_mul_fp8_token_quant",
    op_func=_silu_and_mul_fp8_token_quant_op,
    fake_impl=_silu_and_mul_fp8_token_quant_fake,
)
