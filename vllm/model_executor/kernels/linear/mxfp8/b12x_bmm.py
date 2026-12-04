# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-group MXFP8 batched projection (`[T, G, K] -> [T, G, N]`) on SM120
via native `b12x.gemm.mm` over `[M, K, L]` stacks (`L = G`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.utils import replace_parameter
from vllm.utils.b12x import (
    B12xWarmupUnit,
    get_b12x_gemm,
    get_b12x_wo_mxfp8,
    reuse_packed_weight_storage,
)
from vllm.utils.torch_utils import current_stream

from .b12x import B12xMxfp8LinearKernel
from .Mxfp8LinearKernel import Mxfp8LinearLayerConfig

_GROUPED_DENSE_ALIGN = 128
_GROUPED_PLAN_CACHE: dict[tuple[object, ...], Any] = {}


@dataclass(frozen=True)
class PackedGroupedMxfp8Weight:
    """Grouped MXFP8 weight laid out for batched `b12x.gemm.mm` (`L = num_groups`)."""

    values: torch.Tensor
    scale_mma: torch.Tensor
    num_groups: int
    out_features: int
    in_features: int


def is_grouped_b12x_mxfp8_supported() -> bool:
    """Whether the installed `b12x` exposes batched MXFP8 dense GEMM + packing."""
    gemm = get_b12x_gemm()
    wo = get_b12x_wo_mxfp8()
    return (
        gemm is not None
        and wo is not None
        and hasattr(gemm, "mm")
        and hasattr(gemm, "plan")
        and hasattr(gemm, "DenseGemmQuery")
        and hasattr(wo, "pack_mxfp8_scales_for_dense_gemm")
        and hasattr(wo, "quantize_wo_a_input_mxfp8")
    )


def _next_power_of_two(n: int) -> int:
    return 1 << max(0, (max(1, int(n)) - 1).bit_length())


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise ValueError(f"b12x grouped MXFP8 output must be bf16/fp16, got {dtype}")


def _get_grouped_dense_plan(
    device: torch.device,
    *,
    tokens: int,
    out_features: int,
    in_features: int,
    num_groups: int,
    output_dtype: torch.dtype,
) -> Any:
    bucket_m = _next_power_of_two(tokens)
    dtype_str = _dtype_name(output_dtype)
    device_index = (
        device.index
        if device.index is not None
        else (torch.accelerator.current_device_index() if device.type == "cuda" else 0)
    )
    key = (device_index, bucket_m, out_features, in_features, num_groups, dtype_str)
    plan = _GROUPED_PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    gemm = get_b12x_gemm()
    assert gemm is not None
    query = gemm.DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype=dtype_str,
        batch=num_groups,
        max_rows=bucket_m,
        in_features=in_features,
        out_features=out_features,
        output_mode="functional",
        alpha_mode="unit",
        workspace_form="owned",
        expected_m=bucket_m,
    )
    plan = gemm.plan(query)
    _GROUPED_PLAN_CACHE[key] = plan
    return plan


def pack_grouped_mxfp8_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    num_groups: int,
) -> PackedGroupedMxfp8Weight:
    """Pack `[G * N, K]` E4M3 weights and `[G * N, K / 32]` UE8M0 scales for
    batched `b12x.gemm.mm` without requantizing checkpoint values."""
    wo = get_b12x_wo_mxfp8()
    assert wo is not None
    total_out, in_features = map(int, weight.shape)
    assert total_out % num_groups == 0
    out_per_group = total_out // num_groups
    scale_k = in_features // MXFP8_BLOCK_SIZE

    values = (
        weight[:total_out, :in_features]
        .detach()
        .contiguous()
        .view(num_groups, out_per_group, in_features)
        .permute(1, 2, 0)
    )
    scale_rows = (
        weight_scale[:total_out, :scale_k]
        .detach()
        .contiguous()
        .view(num_groups, out_per_group, scale_k)
    )
    if scale_rows.dtype == torch.uint8:
        scale_rows = scale_rows.view(torch.float8_e8m0fnu)
    scale_mma = wo.pack_mxfp8_scales_for_dense_gemm(
        scale_rows,
        m=out_per_group,
        k=in_features,
        num_groups=num_groups,
    )
    return PackedGroupedMxfp8Weight(
        values=values,
        scale_mma=scale_mma,
        num_groups=num_groups,
        out_features=out_per_group,
        in_features=in_features,
    )


def _run_grouped_dense_gemm(
    x_q: Any,
    packed: PackedGroupedMxfp8Weight,
    *,
    tokens: int,
    out_dtype: torch.dtype,
    stream: Any = None,
) -> torch.Tensor:
    gemm = get_b12x_gemm()
    assert gemm is not None
    plan = _get_grouped_dense_plan(
        x_q.values.device,
        tokens=tokens,
        out_features=packed.out_features,
        in_features=packed.in_features,
        num_groups=packed.num_groups,
        output_dtype=out_dtype,
    )
    out_mng = gemm.mm(
        (x_q.values, x_q.scale_mma),
        (packed.values, packed.scale_mma),
        plan=plan,
        out_dtype=out_dtype,
        stream=stream,
    )
    # `[T, N_group, G]` -> `[T, G, N_group]`.
    return out_mng.transpose(1, 2).contiguous()


def apply_grouped_mxfp8_bmm(
    packed: PackedGroupedMxfp8Weight,
    x: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    stream: Any = None,
) -> torch.Tensor:
    """Run `[T, G, K]` BF16/FP16 activations through grouped MXFP8 dense GEMM."""
    assert x.ndim == 3 and x.shape[1] == packed.num_groups
    assert x.shape[2] == packed.in_features
    tokens = int(x.shape[0])
    if tokens == 0:
        return x.new_empty((0, packed.num_groups, packed.out_features))
    wo = get_b12x_wo_mxfp8()
    assert wo is not None
    x_q = wo.quantize_wo_a_input_mxfp8(x.contiguous())
    out = _run_grouped_dense_gemm(
        x_q, packed, tokens=tokens, out_dtype=x.dtype, stream=stream
    )
    if bias is not None:
        out = out + bias.view(1, packed.num_groups, packed.out_features)
    return out


def apply_grouped_mxfp8_inv_rope(
    packed: PackedGroupedMxfp8Weight,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    stream: Any = None,
) -> torch.Tensor | None:
    """Fused inverse-RoPE + MXFP8 quantization + grouped MXFP8 GEMM when `b12x`
    exposes `quantize_wo_a_input_inv_rope_mxfp8`; None to use unfused rotation."""
    wo = get_b12x_wo_mxfp8()
    if wo is None or not hasattr(wo, "quantize_wo_a_input_inv_rope_mxfp8"):
        return None
    tokens = int(o.shape[0])
    if tokens == 0:
        return o.new_empty((0, packed.num_groups, packed.out_features))
    x_q = wo.quantize_wo_a_input_inv_rope_mxfp8(
        o,
        positions,
        cos_sin_cache,
        groups=packed.num_groups,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    return _run_grouped_dense_gemm(
        x_q, packed, tokens=tokens, out_dtype=o.dtype, stream=stream
    )


class B12xMxfp8BmmLinearKernel(B12xMxfp8LinearKernel):
    """Grouped MXFP8 projection (`[T, G, K] -> [T, G, N]`) on SM120.

    Single-group layers (`G == 1`) run on the `b12x.gemm.mxfp8_linear` path
    with `decode_gemv` for low-batch decode. Multi-group layers (`G > 1`, such
    as token-parallel DeepSeek-V4.1 `wo_a`) pack weights into `[N, K, G]` and
    execute all groups in a single batched `b12x.gemm.mm` launch.
    """

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        if c.bmm_batch_size == 1:
            return True, None
        if c.bmm_batch_size is None or c.bmm_batch_size < 1:
            return False, "b12x MXFP8 BMM requires positive bmm_batch_size"
        if not is_grouped_b12x_mxfp8_supported():
            return False, "installed b12x lacks batched MXFP8 dense GEMM support"
        if c.weight_shape is not None:
            out_features, in_features = c.weight_shape
            if out_features % c.bmm_batch_size != 0:
                return False, "out_features must be divisible by bmm_batch_size"
            out_per_group = out_features // c.bmm_batch_size
            if in_features % _GROUPED_DENSE_ALIGN != 0:
                return False, "in_features must be a multiple of 128 for b12x BMM"
            if out_per_group % _GROUPED_DENSE_ALIGN != 0:
                return (
                    False,
                    "per-group out_features must be a multiple of 128 for b12x BMM",
                )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        num_groups = self.config.bmm_batch_size or 1
        if num_groups == 1:
            super().process_weights_after_loading(layer)
            return

        weight = layer.weight.data
        weight_scale = layer.weight_scale.data
        assert weight.dtype == MXFP8_VALUE_DTYPE
        assert weight.ndim == 2
        assert weight_scale.dtype in (MXFP8_SCALE_DTYPE, torch.uint8)
        assert weight_scale.ndim == 2

        packed = pack_grouped_mxfp8_weight(weight, weight_scale, num_groups=num_groups)
        packed = reuse_packed_weight_storage(
            getattr(layer, "b12x_mxfp8_packed_weight", None),
            packed,
        )
        layer.b12x_mxfp8_packed_weight = packed
        layer.register_buffer(
            "_b12x_grouped_mxfp8_values", packed.values, persistent=False
        )
        layer.register_buffer(
            "_b12x_grouped_mxfp8_scale_mma", packed.scale_mma, persistent=False
        )
        replace_parameter(layer, "weight", weight.new_empty((0,)))
        replace_parameter(layer, "weight_scale", weight_scale.new_empty((0,)))
        layer.b12x_warmup_provider = self

    def restore_pre_processed_weights(self, layer: torch.nn.Module) -> None:
        num_groups = self.config.bmm_batch_size or 1
        if num_groups == 1:
            super().restore_pre_processed_weights(layer)
            return
        values = getattr(layer, "_b12x_grouped_mxfp8_values", None)
        scale_mma = getattr(layer, "_b12x_grouped_mxfp8_scale_mma", None)
        if not isinstance(values, torch.Tensor) or not isinstance(
            scale_mma, torch.Tensor
        ):
            raise ValueError(
                "Pre-processed grouped b12x MXFP8 layer is missing "
                "_b12x_grouped_mxfp8_values or _b12x_grouped_mxfp8_scale_mma."
            )
        if values.ndim != 3 or int(values.shape[2]) != num_groups:
            raise ValueError(
                f"Expected grouped b12x values with shape (N, K, {num_groups}), "
                f"got {tuple(values.shape)}."
            )
        out_per_group, in_features, _ = map(int, values.shape)
        layer.b12x_mxfp8_packed_weight = PackedGroupedMxfp8Weight(
            values=values,
            scale_mma=scale_mma,
            num_groups=num_groups,
            out_features=out_per_group,
            in_features=in_features,
        )
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        packed = layer.b12x_mxfp8_packed_weight
        if not isinstance(packed, PackedGroupedMxfp8Weight):
            return super().get_b12x_warmup_unit(layer, token_counts, output_dtype)

        device = torch.device(packed.values.device)

        def compile() -> None:
            stream = current_stream().cuda_stream
            for tokens in token_counts:
                source = torch.zeros(
                    (tokens, packed.num_groups, packed.in_features),
                    dtype=output_dtype,
                    device=device,
                )
                apply_grouped_mxfp8_bmm(packed, source, stream=stream)

        return B12xWarmupUnit(
            name="MXFP8-BMM",
            key=(
                type(self),
                device,
                packed.num_groups,
                packed.in_features,
                packed.out_features,
                output_dtype,
            ),
            compile=compile,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        packed = getattr(layer, "b12x_mxfp8_packed_weight", None)
        if isinstance(packed, PackedGroupedMxfp8Weight):
            return apply_grouped_mxfp8_bmm(packed, x, bias=bias)
        return super().apply_weights(layer, x, bias)
