# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-group MXFP8 batched projection (`[T, G, K] -> [T, G, N]`) on SM120
via native `b12x.gemm.mm` over `[M, K, L]` stacks (`L = G`)."""

from __future__ import annotations

import contextlib
import inspect
import weakref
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
    get_b12x_mxfp8_linear,
    get_b12x_wo_mxfp8,
    reuse_packed_weight_storage,
)
from vllm.utils.torch_utils import current_stream

from .b12x import B12xMxfp8LinearKernel
from .Mxfp8LinearKernel import Mxfp8LinearLayerConfig

_GROUPED_DENSE_ALIGN = 128
_GROUPED_PLAN_CACHE: dict[tuple[object, ...], Any] = {}
_INIT_SCALES_KWARG_SUPPORT: weakref.WeakKeyDictionary[Any, bool] = (
    weakref.WeakKeyDictionary()
)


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


def _supports_initialize_scales(fn: Any) -> bool:
    """Whether `fn` accepts `_initialize_scales` to skip zero-fill launches."""
    try:
        cached = _INIT_SCALES_KWARG_SUPPORT.get(fn)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    try:
        supported = "_initialize_scales" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        supported = False
    with contextlib.suppress(TypeError):
        _INIT_SCALES_KWARG_SUPPORT[fn] = supported
    return supported


def _quantize_inv_rope_mxfp8(
    quant_fn: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    groups: int,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
) -> Any:
    if positions.stride(0) != 1:
        positions = positions.contiguous()
    if cos_sin_cache.stride(1) != 1:
        cos_sin_cache = cos_sin_cache.contiguous()
    kwargs: dict[str, Any] = {
        "groups": groups,
        "heads_per_group": heads_per_group,
        "nope_dim": nope_dim,
        "rope_dim": rope_dim,
    }
    if _supports_initialize_scales(quant_fn):
        kwargs["_initialize_scales"] = False
    return quant_fn(o, positions, cos_sin_cache, **kwargs)


def _single_group_inv_rope_target(
    packed: Any,
    *,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
) -> tuple[Any, int] | None:
    """Return `(mxfp8_linear, out_features)` when single-group `packed` can
    consume pre-swizzled 6D `scale_mma` directly from the inv-RoPE quantizer."""
    mxfp8 = get_b12x_mxfp8_linear()
    if mxfp8 is None or not hasattr(mxfp8, "mm"):
        return None
    in_features = getattr(packed, "in_features", None)
    padded_in_features = getattr(packed, "padded_in_features", None)
    out_features = getattr(packed, "out_features", None)
    if (
        not isinstance(in_features, int)
        or not isinstance(padded_in_features, int)
        or not isinstance(out_features, int)
        or in_features != padded_in_features
        or in_features % _GROUPED_DENSE_ALIGN != 0
        or heads_per_group * (nope_dim + rope_dim) != in_features
    ):
        return None
    return mxfp8, out_features


def apply_b12x_mxfp8_inv_rope(
    packed: Any,
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    heads_per_group: int,
    nope_dim: int,
    rope_dim: int,
    stream: Any = None,
) -> torch.Tensor | None:
    """Fused inverse-RoPE + MXFP8 quantization + b12x MXFP8 GEMM.

    Supports both multi-group `PackedGroupedMxfp8Weight` (`[T, G, N]`) and
    single-group `MXFP8LinearWeight` (`[T, N]`, skipping BF16 materialization
    and `mxfp8_linear`'s separate row-quantization pass). Returns None when
    `b12x` lacks the fused quantizer or the shape requires the unfused path.
    """
    wo = get_b12x_wo_mxfp8()
    quant_fn = (
        getattr(wo, "quantize_wo_a_input_inv_rope_mxfp8", None)
        if wo is not None
        else None
    )
    if (
        quant_fn is None
        or o.ndim != 3
        or o.dtype not in (torch.bfloat16, torch.float16)
        or positions.ndim != 1
        or int(positions.shape[0]) != int(o.shape[0])
        or int(o.shape[2]) != nope_dim + rope_dim
    ):
        return None

    tokens = int(o.shape[0])
    if isinstance(packed, PackedGroupedMxfp8Weight):
        if int(o.shape[1]) != packed.num_groups * heads_per_group:
            return None
        if tokens == 0:
            return o.new_empty((0, packed.num_groups, packed.out_features))
        x_q = _quantize_inv_rope_mxfp8(
            quant_fn,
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

    single = _single_group_inv_rope_target(
        packed,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    if single is None or int(o.shape[1]) != heads_per_group:
        return None
    mxfp8, out_features = single
    if tokens == 0:
        return o.new_empty((0, out_features))
    x_q = _quantize_inv_rope_mxfp8(
        quant_fn,
        o,
        positions,
        cos_sin_cache,
        groups=1,
        heads_per_group=heads_per_group,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
    )
    values = x_q.values[:, :, 0] if x_q.values.ndim == 3 else x_q.values
    return mxfp8.mm(
        (values, x_q.scale_mma),
        packed,
        expected_m=tokens,
        out_dtype=o.dtype,
        stream=stream,
    )


def _warm_inv_rope_mxfp8(
    packed: Any,
    *,
    groups: int,
    inv_rope_spec: tuple[int, int, int],
    token_counts: tuple[int, ...],
    output_dtype: torch.dtype,
    device: torch.device,
    stream: Any,
) -> None:
    heads_per_group, nope_dim, rope_dim = inv_rope_spec
    head_dim = nope_dim + rope_dim
    cos_sin_cache = torch.zeros((1, rope_dim), dtype=torch.float32, device=device)
    for tokens in token_counts:
        o = torch.zeros(
            (tokens, groups * heads_per_group, head_dim),
            dtype=output_dtype,
            device=device,
        )
        positions = torch.zeros((tokens,), dtype=torch.int64, device=device)
        apply_b12x_mxfp8_inv_rope(
            packed,
            o,
            positions,
            cos_sin_cache,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            stream=stream,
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
        packed: Any = layer.b12x_mxfp8_packed_weight
        inv_rope_spec: tuple[int, int, int] | None = getattr(
            layer, "wo_a_inv_rope_spec", None
        )
        if not isinstance(packed, PackedGroupedMxfp8Weight):
            base_unit = super().get_b12x_warmup_unit(layer, token_counts, output_dtype)
            if inv_rope_spec is None:
                return base_unit
            device = torch.device(packed.weight.values.device)

            def compile_single() -> None:
                base_unit.compile()
                _warm_inv_rope_mxfp8(
                    packed,
                    groups=1,
                    inv_rope_spec=inv_rope_spec,
                    token_counts=token_counts,
                    output_dtype=output_dtype,
                    device=device,
                    stream=current_stream().cuda_stream,
                )

            return B12xWarmupUnit(
                name=base_unit.name,
                key=(base_unit.key, inv_rope_spec),
                compile=compile_single,
            )

        device = torch.device(packed.values.device)

        def compile_grouped() -> None:
            stream = current_stream().cuda_stream
            for tokens in token_counts:
                source = torch.zeros(
                    (tokens, packed.num_groups, packed.in_features),
                    dtype=output_dtype,
                    device=device,
                )
                apply_grouped_mxfp8_bmm(packed, source, stream=stream)
            if inv_rope_spec is not None:
                _warm_inv_rope_mxfp8(
                    packed,
                    groups=packed.num_groups,
                    inv_rope_spec=inv_rope_spec,
                    token_counts=token_counts,
                    output_dtype=output_dtype,
                    device=device,
                    stream=stream,
                )

        return B12xWarmupUnit(
            name="MXFP8-BMM",
            key=(
                type(self),
                device,
                packed.num_groups,
                packed.in_features,
                packed.out_features,
                output_dtype,
                inv_rope_spec,
            ),
            compile=compile_grouped,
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
