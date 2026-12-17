# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSV4.1 output projection with a small-batch SM100/SM103 fusion."""

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV
from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
    _TP8_FUSED_WO_A_MAX_UNFUSED_ROWS,
    PackedGroupedMxfp8Weight,
    _run_grouped_dense_gemm,
    _run_single_group_dense_gemm,
    _single_group_inv_rope_target,
    apply_b12x_mxfp8_inv_rope,
)
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.pytorch import TorchMxFp8LinearKernel
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform
from vllm.utils.b12x import get_b12x_gemm, get_b12x_wo_mxfp8


def _fused_wo_a_max_tokens(layer: nn.Module) -> int:
    max_tokens = getattr(layer, "_fused_wo_a_token_limit", None)
    if max_tokens is None:
        # Additional token tiles only pay off for smaller grids.
        ctas_per_tile = layer.n_local_heads * (layer.o_lora_rank // 128)
        max_tokens = 96 if ctas_per_tile <= 128 else 32
        layer._fused_wo_a_token_limit = max_tokens
    return max_tokens


def _can_fuse_wo_a(layer: nn.Module) -> bool:
    """Whether the attention layer matches the fused WO-A kernel's layout."""
    # The fused kernel never materializes the BF16 input an adapter on wo_a
    # needs, so such a layer takes ``deep_gemm_fp8_o_proj`` instead.
    if getattr(layer.wo_a, "requires_unquantized_input", False):
        return False
    method = getattr(layer.wo_b, "scheme", layer.wo_b.quant_method)
    return (
        current_platform.is_device_capability_family(100)
        # WO-A is FP8 with per-32 scales, and WO-B takes MXFP8 input directly.
        and layer._einsum_recipe == (1, 1, 32)
        and get_input_quant_key(layer.wo_b) == kMxfp8Dynamic
        and isinstance(
            getattr(method, "kernel", None),
            (FlashInferCutedslMxfp8LinearKernel, TorchMxFp8LinearKernel),
        )
        # A group's heads form one portable (<= 8 CTA) cluster.
        and layer.n_local_heads // layer.n_local_groups <= 8
        and (layer.nope_head_dim, layer.rope_head_dim) == (448, 64)
        and layer.o_lora_rank % 128 == 0
    )


def _fused_wo_a_shape(layer: nn.Module) -> dict[str, int]:
    """The fused WO-A kernel's warmup arguments for `layer`."""
    return dict(
        max_tokens=_fused_wo_a_max_tokens(layer),
        n_groups=layer.n_local_groups,
        heads_per_group=layer.n_local_heads // layer.n_local_groups,
        o_lora_rank=layer.o_lora_rank,
    )


def precompile_dsv41_o_proj_early_trigger(layer: nn.Module, max_tokens: int) -> None:
    """Compile the fused WO-A variant `dsv41_o_proj` dispatches with
    `early_trigger`, for its token counts up to `max_tokens`."""
    if _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        shape = _fused_wo_a_shape(layer)
        shape["max_tokens"] = min(shape["max_tokens"], max_tokens)
        _FUSED_WO_A_KERNEL.warmup(**shape, early_trigger=True)


def register_dsv41_o_proj_warmup(layer: nn.Module) -> None:
    """Warm the fused WO-A token counts `dsv41_o_proj` can dispatch."""
    # Draft models load outside the warmup registry; their layers share the
    # target's attention shapes, so the target's registration covers them too.
    if _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        _FUSED_WO_A_KERNEL.register_warmup(**_fused_wo_a_shape(layer))


def _can_fuse_b12x_wo_a_to_wo_b(layer: nn.Module, num_tokens: int) -> bool:
    """Whether b12x MXFP8 `wo_a` (multi-group `PackedGroupedMxfp8Weight` or
    single-group Pure-TP8 `MXFP8LinearWeight`) can hand pre-swizzled MXFP8
    activations directly to `wo_b`, skipping BF16 materialization and `wo_b`'s
    separate MXFP8 row-quantization launch."""
    _B12X_WO_B_PREQUANT_MAX_UNFUSED_ROWS = max(SM12X_DECODE_GEMV.max_rows, 32)
    if num_tokens <= _B12X_WO_B_PREQUANT_MAX_UNFUSED_ROWS:
        return False
    if getattr(layer, "gemm_rs", None) is not None:
        return False
    wo_a = layer.wo_a
    wo_b = layer.wo_b
    packed_a = getattr(wo_a, "b12x_mxfp8_packed_weight", None)
    packed_b = getattr(wo_b, "b12x_mxfp8_packed_weight", None)
    if (
        packed_a is None
        or packed_b is None
        or getattr(wo_a, "bias", None) is not None
        or not getattr(wo_b, "prequantized_input", False)
        or getattr(wo_b, "requires_unquantized_input", False)
        or not getattr(wo_b, "input_is_parallel", True)
    ):
        return False
    if isinstance(packed_a, PackedGroupedMxfp8Weight):
        total_k = packed_a.num_groups * packed_a.out_features
        return (
            packed_a.num_groups > 1
            and packed_a.out_features % 128 == 0
            and getattr(packed_b, "in_features", None) == total_k
            and getattr(packed_b, "padded_in_features", None) == total_k
        )
    if (
        not envs.VLLM_TP8_FUSED_WO_A_MXFP8
        or num_tokens <= _TP8_FUSED_WO_A_MAX_UNFUSED_ROWS
        or getattr(layer, "n_local_groups", None) != 1
    ):
        return False
    in_a = getattr(packed_a, "in_features", None)
    padded_in_a = getattr(packed_a, "padded_in_features", None)
    out_a = getattr(packed_a, "out_features", None)
    return (
        isinstance(in_a, int)
        and isinstance(out_a, int)
        and in_a == padded_in_a
        and in_a % 128 == 0
        and out_a % 128 == 0
        and getattr(packed_b, "in_features", None) == out_a
        and getattr(packed_b, "padded_in_features", None) == out_a
    )


def _can_consume_b12x_grouped_mxfp8_wo_a(layer: nn.Module) -> bool:
    """Whether `layer.wo_a` can consume grouped `MXFP8Rows` (`8` groups of
    width `4096`) directly via `_run_grouped_dense_gemm` for any `M >= 1`.

    Unlike `_can_fuse_b12x_wo_a_to_wo_b`, this has no `M <= 32` floor: at
    `M <= 32`, `dsv41_o_proj` runs `wo_a` on the pre-quantized `MXFP8Rows`
    directly and emits BF16 `[M, G * N]` to `wo_b`, preserving `wo_b`'s
    `decode_gemv` (`M <= 24`) / low-M fast paths.
    """
    wo_a = getattr(layer, "wo_a", None)
    if wo_a is None:
        return False
    packed_a = getattr(wo_a, "b12x_mxfp8_packed_weight", None)
    if (
        not isinstance(packed_a, PackedGroupedMxfp8Weight)
        or getattr(wo_a, "bias", None) is not None
        or getattr(wo_a, "requires_unquantized_input", False)
    ):
        return False
    return (
        packed_a.num_groups == 8
        and packed_a.in_features == 4096
        and packed_a.out_features % 128 == 0
        and get_b12x_wo_mxfp8() is not None
        and get_b12x_gemm() is not None
    )


def _can_consume_b12x_single_mxfp8_wo_a(layer: nn.Module, num_tokens: int) -> bool:
    """Whether single-group (Pure-TP8, H=8) `layer.wo_a` can consume pre-quantized
    `MXFP8Rows` (`1` group of width `4096`) directly via `_run_single_group_dense_gemm`.

    Strictly requires `num_tokens > SM12X_DECODE_GEMV.max_rows` (24) so small-M
    Pure-TP8 decode keeps the fused inv-RoPE FP8 `_wo_a_decode_gemv` fast path.
    """
    if num_tokens <= SM12X_DECODE_GEMV.max_rows:
        return False
    if getattr(layer, "n_local_groups", None) != 1:
        return False
    wo_a = getattr(layer, "wo_a", None)
    if wo_a is None:
        return False
    packed_a = getattr(wo_a, "b12x_mxfp8_packed_weight", None)
    if (
        packed_a is None
        or isinstance(packed_a, PackedGroupedMxfp8Weight)
        or getattr(wo_a, "bias", None) is not None
        or getattr(wo_a, "requires_unquantized_input", False)
    ):
        return False
    if get_b12x_wo_mxfp8() is None:
        return False
    return (
        _single_group_inv_rope_target(
            packed_a,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
        )
        is not None
    )


def _is_b12x_mxfp8_rows(obj: Any) -> bool:
    """VLLM_CAKE_FUSED_MXFP8: fast check whether `obj` is a b12x `MXFP8Rows` bundle."""
    if isinstance(obj, torch.Tensor):
        return False
    wo = get_b12x_wo_mxfp8()
    rows_cls = getattr(wo, "MXFP8Rows", None) if wo is not None else None
    return rows_cls is not None and isinstance(obj, rows_cls)


def dsv41_o_proj(
    layer: nn.Module,
    attn_out: torch.Tensor | Any,
    positions: torch.Tensor,
    wo_b_proj: Callable[..., torch.Tensor] | None = None,
    early_trigger: bool = False,
) -> torch.Tensor:
    """`deep_gemm_fp8_o_proj` with WO-A fused for small SM100/SM103 batches;
    `wo_b_proj` replaces `layer._wo_b_proj`. With `early_trigger`, the
    fused WO-A launches `wo_b_proj` (PDL) right after its TMEM allocation,
    for a `wo_b_proj` that loads its weights before its grid wait."""
    use_default_wo_b = wo_b_proj is None
    wo_b_proj = wo_b_proj or layer._wo_b_proj
    if _is_b12x_mxfp8_rows(attn_out):
        # VLLM_CAKE_FUSED_MXFP8: fused CAKE epilogue already applied inv-RoPE and
        # quantized directly into grouped MXFP8Rows; skip
        # `_quantize_attention_inv_rope_to_tdg`.
        attn_layer: Any = layer
        mxfp8_rows: Any = attn_out
        rows_values: torch.Tensor = mxfp8_rows.values
        packed_a = attn_layer.wo_a.b12x_mxfp8_packed_weight
        # VLLM_MXFP8_CUBLAS_M16_ZEROPAD: recover logical token count when OPT14-B allocated
        # m_pad rows.
        tokens = int(getattr(rows_values, "_m16_logical_m", rows_values.shape[0]))
        if tokens == 0:
            out_width = (
                packed_a.num_groups * packed_a.out_features
                if isinstance(packed_a, PackedGroupedMxfp8Weight)
                else packed_a.out_features
            )
            z_empty = rows_values.new_empty(
                (0, out_width),
                dtype=torch.bfloat16,
            )
            return wo_b_proj(z_empty)
        use_mma_out = use_default_wo_b and _can_fuse_b12x_wo_a_to_wo_b(layer, tokens)
        if isinstance(packed_a, PackedGroupedMxfp8Weight):
            z_out = _run_grouped_dense_gemm(
                mxfp8_rows,
                packed_a,
                tokens=tokens,
                out_dtype=torch.bfloat16,
                return_mxfp8_mma=use_mma_out,
            )
        else:
            z_out = _run_single_group_dense_gemm(
                mxfp8_rows,
                packed_a,
                tokens=tokens,
                out_dtype=torch.bfloat16,
                return_mxfp8_mma=use_mma_out,
                scales_clean=bool(getattr(rows_values, "_m16_scales_clean", False)),
            )
        if isinstance(z_out, QuantizedActivation):
            return wo_b_proj(z_out)
        if isinstance(z_out, torch.Tensor) and z_out.ndim == 3:
            return wo_b_proj(z_out.flatten(1))
        return wo_b_proj(z_out)
    o = attn_out[:, : layer.n_local_heads, :]
    cos_sin_cache = layer.rotary_emb.cos_sin_cache
    if 1 <= o.shape[0] <= _fused_wo_a_max_tokens(layer) and _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        q, scales = _FUSED_WO_A_KERNEL(
            x=o,
            positions=positions,
            rope=cos_sin_cache,
            weight=layer.wo_a.weight,
            weight_scale=layer.wo_a.weight_scale,
            early_trigger=early_trigger,
        )
        return wo_b_proj(
            QuantizedActivation(q, scales, o.dtype, q.shape, kMxfp8Dynamic)
        )
    if use_default_wo_b and _can_fuse_b12x_wo_a_to_wo_b(layer, int(o.shape[0])):
        b12x_layer: Any = layer
        z_q = apply_b12x_mxfp8_inv_rope(
            b12x_layer.wo_a.b12x_mxfp8_packed_weight,
            o,
            positions,
            b12x_layer.rotary_emb.cos_sin_cache,
            heads_per_group=b12x_layer.n_local_heads // b12x_layer.n_local_groups,
            nope_dim=b12x_layer.nope_head_dim,
            rope_dim=b12x_layer.rope_head_dim,
            return_mxfp8_mma=True,
        )
        if z_q is not None:
            return wo_b_proj(z_q)
    z = layer.wo_a.grouped_forward(
        o,
        positions,
        cos_sin_cache,
        n_groups=layer.n_local_groups,
        heads_per_group=layer.n_local_heads // layer.n_local_groups,
        nope_dim=layer.nope_head_dim,
        rope_dim=layer.rope_head_dim,
        o_lora_rank=layer.o_lora_rank,
        einsum_recipe=layer._einsum_recipe,
        tma_aligned_scales=layer._tma_aligned_scales,
    )
    return wo_b_proj(z.flatten(1))
