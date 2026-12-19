# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configure, prepare weights for, and assemble Humming MoE kernels."""

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
import vllm.model_executor.layers.quantization.utils.humming.schema as humming_schema
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
    HummingGroupedExperts,
    HummingIndexedExperts,
)
from vllm.model_executor.layers.quantization.utils.humming.linear import (
    get_live_param,
    kernel_parameters,
    replace_layer_parameters,
    retire_unused_humming_params,
)
from vllm.model_executor.layers.quantization.utils.humming.schema import (
    humming_is_layer_skipped,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    FP8_DTYPE,
    GroupShape,
    QuantKey,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.utils.humming import LayerConfig

logger = init_logger(__name__)


@dataclass(kw_only=True)
class HummingMoEQuantConfig(FusedMoEQuantConfig):
    w1_humming_config: "LayerConfig"
    w2_humming_config: "LayerConfig"
    w1_hadamard_block_size: int = 1
    w2_hadamard_block_size: int = 1
    w1_input_scale: torch.Tensor | None = None
    w2_input_scale: torch.Tensor | None = None
    w1_input_scale_2: torch.Tensor | None = None
    w2_input_scale_2: torch.Tensor | None = None
    w13_paired_gate_up: bool = False


def make_humming_moe_quant_config(
    quant_dtype: torch.dtype | str | None,
    weight_dtype: torch.dtype | str | None,
    weight_group_shape: GroupShape | None = None,
    activation_group_shape: GroupShape | None = None,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    w1_zp: torch.Tensor | None = None,
    w2_zp: torch.Tensor | None = None,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    w1_gscale: torch.Tensor | None = None,
    w2_gscale: torch.Tensor | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
    humming_configs: dict[str, "LayerConfig"] | None = None,
    w13_paired_gate_up: bool = False,
) -> HummingMoEQuantConfig:
    assert humming_configs is not None
    if quant_dtype is None:
        a_quant_desc = FusedMoEQuantDesc(dtype=None)
    elif activation_group_shape is not None:
        # Pre-dispatch quantization.
        a_quant_desc = FusedMoEQuantDesc(
            dtype=quant_dtype, shape=activation_group_shape
        )
    else:
        # Deferred path: Humming quantizes the activation internally, so the
        # descriptor only needs a non-None dtype to mark it as quantized.
        shape = GroupShape(row=1, col=-1)
        a_quant_desc = FusedMoEQuantDesc(dtype=quant_dtype, shape=shape)

    w1_quant_desc = FusedMoEQuantDesc(
        dtype=weight_dtype,
        shape=weight_group_shape,
        scale=w1_scale,
        alpha_or_gscale=w1_gscale,
        zp=w1_zp,
        bias=w1_bias,
    )

    w2_quant_desc = FusedMoEQuantDesc(
        dtype=weight_dtype,
        shape=weight_group_shape,
        scale=w2_scale,
        alpha_or_gscale=w2_gscale,
        zp=w2_zp,
        bias=w2_bias,
    )

    return HummingMoEQuantConfig(
        _a1=a_quant_desc,
        _a2=a_quant_desc,
        _w1=w1_quant_desc,
        _w2=w2_quant_desc,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        w1_humming_config=humming_configs["w13"],
        w2_humming_config=humming_configs["w2"],
        w13_paired_gate_up=w13_paired_gate_up,
    )


def get_humming_moe_quant_config(
    layer: "RoutedExperts",
    humming_configs: dict[str, "LayerConfig"] | None = None,
    gemm1_alpha: float | None = None,
    gemm1_beta: float | None = None,
    gemm1_clamp_limit: float | None = None,
):
    if humming_configs is None:
        humming_configs = layer.humming_configs
    input_schema = layer.input_schemas["w13"]
    weight_schema = layer.weight_schemas["w13"]

    if input_schema.a_dtype is None or input_schema.a_dtype.num_bits == 16:
        q_dtype = None
    else:
        q_dtype = str(input_schema.a_dtype)

    # Block-FP8 (group-128) activations are quantized *before* the EP all-to-all
    # dispatch (so FP8 rather than BF16 crosses the interconnect) and consumed by
    # Humming as-is.
    activation_group_shape: GroupShape | None = None
    input_scale_group_size = getattr(input_schema, "input_scale_group_size", 0) or 0
    if (
        q_dtype is not None
        and q_dtype.startswith("float8")
        and input_scale_group_size == 128
        and weight_schema.hadamard_block_size <= 1
        and input_schema.input_quant_mode in (None, "dynamic_group")
    ):
        q_dtype = humming_schema._humming_to_quant_dtype().get(
            input_schema.a_dtype, FP8_DTYPE
        )
        activation_group_shape = GroupShape(row=1, col=input_scale_group_size)

    weight_scale_group_size = weight_schema.weight_scale_group_size
    weight_scale_group_size_n = weight_schema.weight_scale_group_size_n
    weight_group_shape: tuple[int, ...] = ()
    if weight_scale_group_size_n > 1:
        weight_group_shape = GroupShape(
            row=weight_scale_group_size,
            col=weight_scale_group_size_n,
        )
    elif weight_scale_group_size == 0:
        weight_group_shape = GroupShape(row=-1, col=1)
    else:
        weight_group_shape = GroupShape(row=weight_scale_group_size, col=1)

    config = make_humming_moe_quant_config(
        quant_dtype=q_dtype,
        weight_dtype=str(weight_schema.b_dtype),
        weight_group_shape=weight_group_shape,
        activation_group_shape=activation_group_shape,
        w1_scale=get_live_param(layer, "w13_weight_scale"),
        w1_gscale=get_live_param(layer, "w13_weight_scale_2"),
        w1_zp=get_live_param(layer, "w13_zero_point"),
        w1_bias=get_live_param(layer, "w13_bias"),
        w2_scale=get_live_param(layer, "w2_weight_scale"),
        w2_gscale=get_live_param(layer, "w2_weight_scale_2"),
        w2_zp=get_live_param(layer, "w2_zero_point"),
        w2_bias=get_live_param(layer, "w2_bias"),
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        humming_configs=humming_configs,
        w13_paired_gate_up=bool(
            getattr(layer, "_humming_w13_paired_gate_up", False)
        ),
    )
    for prefix, sublayer in (("w1", "w13"), ("w2", "w2")):
        setattr(
            config,
            f"{prefix}_hadamard_block_size",
            layer.weight_schemas[sublayer].hadamard_block_size,
        )
        for name in ("input_scale", "input_scale_2"):
            key = f"{prefix}_{name}"
            value = get_live_param(layer, f"{sublayer}_{name}")
            setattr(config, key, value)
    return config


def select_humming_moe_experts(
    config: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
) -> type[mk.FusedMoEExperts] | None:
    """Select the primary Humming MoE Experts class
    Note: Shape-specific fallbacks may still occur at runtime.
    """
    if not has_humming():
        return None

    # NOTE: the kernels are selected in the following order.
    AVAILABLE_EXPERTS: list[type[mk.FusedMoEExperts]] = [
        BatchedHummingGroupedExperts,
        HummingGroupedExperts,
        HummingIndexedExperts,
    ]

    # NOTE(rob): We need to peak into the P/F selection to determine
    # if we are using the batched or standard expert format, which
    # if not ideal. Once we unify TP + DP/EP, we can select P/F first.
    activation_format = config.activation_format

    def _make_log_backend(experts_cls: type[mk.FusedMoEExperts]):
        return f"Using {experts_cls.__name__} Humming MoE backend."

    def _make_log_unsupported(
        experts_cls: type[mk.FusedMoEExperts], reason: str | None
    ) -> str:
        if reason:
            return (
                f"Humming MoE experts {experts_cls.__name__} does not support the "
                f"deployment configuration since {reason}."
            )
        else:
            return (
                f"Humming MoE experts '{experts_cls.__name__}' does not support the "
                "deployment configuration."
            )

    for k_cls in AVAILABLE_EXPERTS:
        supported, reason = k_cls.is_supported_config(
            k_cls,
            config,
            weight_key,
            activation_key,
            activation_format,
        )
        if supported:
            logger.debug_once(_make_log_backend(k_cls))
            return k_cls
        else:
            logger.debug_once(_make_log_unsupported(k_cls, reason))

    return None


def make_humming_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    experts_cls: type[mk.FusedMoEExperts],
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> mk.FusedMoEKernel:
    # Create Prepare/Finalize.
    prepare_finalize = maybe_make_prepare_finalize(
        moe=moe_config,
        quant_config=moe_quant_config,
        routing_tables=routing_tables,
        allow_new_interface=True,
        use_monolithic=issubclass(experts_cls, mk.FusedMoEExpertsMonolithic),
    )
    assert prepare_finalize is not None

    logger.info_once("Using %s", prepare_finalize.__class__.__name__)

    # Create Experts.
    if prepare_finalize.activation_format.is_batched:
        max_num_tokens = prepare_finalize.max_num_tokens_per_rank()
        assert max_num_tokens is not None
        experts = experts_cls(
            moe_config=moe_config,
            quant_config=moe_quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=prepare_finalize.num_dispatchers(),
        )
    else:
        experts = experts_cls(
            moe_config=moe_config,
            quant_config=moe_quant_config,
        )

    kernel = mk.FusedMoEKernel(
        prepare_finalize,
        experts,
    )

    return kernel


def _extract_sublayer_tensors(
    layer: "RoutedExperts",
    sublayer_name: str,
) -> dict[str, torch.Tensor]:
    """Extract a sublayer's live params and persistent buffers."""
    buffers = {
        name: buffer
        for name, buffer in layer._buffers.items()
        if buffer is not None and name not in layer._non_persistent_buffers_set
    }
    return {
        key.removeprefix(sublayer_name + "_"): value
        for key, value in (kernel_parameters(layer) | buffers).items()
        if key.startswith(sublayer_name + "_")
    }


def _replace_layer_parameters(
    layer: "RoutedExperts",
    sublayer_name: str,
    tensors: dict[str, torch.Tensor],
    preserve_bias: bool = False,
) -> None:
    """Replace layer parameters for a sublayer with new tensors.

    Args:
        layer: The RoutedExperts layer
        sublayer_name: Name of the sublayer (e.g., "w13", "w2")
        tensors: Dict of parameter name to tensor
        preserve_bias: If True, don't delete bias parameters

    """
    names = [
        name
        for name in layer._parameters
        if name.startswith(sublayer_name + "_")
        and not (preserve_bias and name == sublayer_name + "_bias")
    ]
    replace_layer_parameters(
        layer, {f"{sublayer_name}_{n}": t for n, t in tensors.items()}, names
    )


def _convert_sublayer_to_humming(
    layer: "RoutedExperts",
    sublayer_name: str,
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    input_schema: Any,
    num_experts: int,
    param_dtype: torch.dtype,
) -> tuple[Any, Any]:
    """Convert a sublayer's weights from checkpoint format to Humming format.

    Returns:
        Tuple of (converted_weight_schema, converted_input_schema)

    """
    tensors = _extract_sublayer_tensors(layer, sublayer_name)

    shape_k_stacks = [shape_k]
    shape_n_stacks = [shape_n]
    if sublayer_name == "w13" and layer.moe_config.activation.is_gated:
        shape_n_stacks = [shape_n // 2] * 2

    converted_weight_schema, converted_tensors = weight_schema.convert_humming(
        tensors=tensors,
        shape_n_stacks=shape_n_stacks,
        shape_k_stacks=shape_k_stacks,
        param_dtype=param_dtype,
        num_experts=num_experts,
    )

    converted_input_schema, input_tensors = input_schema.convert_humming(
        tensors=tensors,
        shape_n_stacks=shape_n_stacks,
        shape_k_stacks=shape_k_stacks,
        param_dtype=param_dtype,
        num_experts=num_experts,
    )
    converted_tensors.update(input_tensors)

    _replace_layer_parameters(layer, sublayer_name, converted_tensors)

    return converted_weight_schema, converted_input_schema


def _can_use_humming_w2_pad_k32(
    sublayer_name: str | None,
    shape_k: int | None,
    input_schema: Any,
    weight_schema: Any | None,
) -> bool:
    """Whether D20 exact K=288 (pad_k=32 via 4D TMA-B OOB zero-fill) applies."""
    if (
        not envs.VLLM_HUMMING_W2_EXACT_PAD_K
        or sublayer_name != "w2"
        or shape_k is None
        or shape_k <= 0
        or shape_k % 32 != 0
        or shape_k % 64 == 0
        or not current_platform.is_device_capability_family(120)
        or weight_schema is None
    ):
        return False
    a_dtype = getattr(input_schema, "a_dtype", None)
    b_dtype = getattr(weight_schema, "b_dtype", None)
    bs_dtype = getattr(weight_schema, "bs_dtype", None)
    if (
        a_dtype is None
        or b_dtype is None
        or bs_dtype is None
        or getattr(a_dtype, "num_bits", 0) != 8
        or not getattr(a_dtype, "is_floating_point_type", False)
        or getattr(b_dtype, "num_bits", 0) != 4
        or not getattr(b_dtype, "is_floating_point_type", False)
        or getattr(weight_schema, "weight_scale_group_size", 0) != 32
        or getattr(input_schema, "input_scale_group_size", 0) not in (0, 32)
        or getattr(weight_schema, "has_zero_point", False)
    ):
        return False
    return True


def _pad_multiples(
    input_schema: Any,
    *,
    sublayer_name: str | None = None,
    shape_k: int | None = None,
    weight_schema: Any | None = None,
) -> tuple[int, int]:
    """N and K multiples the Humming MoE weights are padded to.

    The kernels read every padded weight row. On SM120,
    `VLLM_HUMMING_MOE_PAD_N` below 256 pads N to that multiple and K to one
    warp K step (512 activation bits), or to 32 (one MXFP8 pack_size_k slab)
    for W2 when `VLLM_HUMMING_W2_EXACT_PAD_K=1` and `shape_k % 64 == 32`.
    """
    pad_n = envs.VLLM_HUMMING_MOE_PAD_N
    if pad_n >= 256 or not current_platform.is_device_capability_family(120):
        return 256, 128
    a_bits = 16 if input_schema.a_dtype is None else input_schema.a_dtype.num_bits
    pad_k = 512 // a_bits
    if _can_use_humming_w2_pad_k32(sublayer_name, shape_k, input_schema, weight_schema):
        pad_k = 32
    return pad_n, pad_k


def _pair_interleave_gate_up_n(tensor: torch.Tensor) -> torch.Tensor:
    """Permute [..., 2 * N_half, K_dim] from [gate | up] to [g0, u0, g1, u1, ...]."""
    n_total = tensor.shape[-2]
    assert n_total % 2 == 0, f"Expected even N for gate/up pairing, got {n_total}"
    n_half = n_total // 2
    return (
        tensor.reshape(*tensor.shape[:-2], 2, n_half, tensor.shape[-1])
        .transpose(-3, -2)
        .contiguous()
        .reshape(*tensor.shape[:-2], n_total, tensor.shape[-1])
    )


def _should_pair_interleave_humming_w13(
    layer: "RoutedExperts",
    sublayer_name: str,
    shape_n: int,
    weight_schema: Any,
    input_schema: Any,
    has_bias: bool,
) -> bool:
    """Whether D18/D20 fused W13 SiLU*Mul+MXFP8 epilogue applies to this MoE layer."""
    w13_fused_silu_on = bool(envs.VLLM_HUMMING_FUSED_W13_SILU_MXFP8)
    indexed_fused_silu_on = bool(envs.VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8)
    if (
        sublayer_name != "w13"
        or not (w13_fused_silu_on or indexed_fused_silu_on)
        or envs.VLLM_HUMMING_USE_F16_ACCUM
        or has_bias
        or shape_n <= 0
        or shape_n % 64 != 0
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return False

    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (  # noqa: E501
        masked_activation_params,
    )
    from vllm.utils.humming import (
        ComputeConfig,
        InputQuantizationMode,
        WeightScale2Type,
        WeightScaleType,
        dtypes,
    )

    moe_config = getattr(layer, "moe_config", None)
    if moe_config is None or not moe_config.activation.is_gated:
        return False
    if not w13_fused_silu_on and indexed_fused_silu_on:
        from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
            get_humming_moe_gemm_type,
        )

        if get_humming_moe_gemm_type(moe_config) != "indexed":
            return False
    clamp_limit = getattr(layer, "swiglu_limit", None)
    if clamp_limit is None:
        clamp_limit = getattr(moe_config, "swiglu_limit", None)
    act_cfg = ApplyMoEActivationConfig(
        clamp_limit=clamp_limit,
        alpha=getattr(moe_config, "swiglu_alpha", None) or 1.0,
        beta=getattr(moe_config, "swiglu_beta", None) or 0.0,
        activation_situ_beta=getattr(moe_config, "activation_situ_beta", None),
        activation_situ_linear_beta=getattr(
            moe_config, "activation_situ_linear_beta", None
        ),
    )
    act_params = masked_activation_params(moe_config.activation, act_cfg)
    if act_params is None:
        return False
    if act_params.is_situ and not hasattr(ComputeConfig, "epilogue_silu_is_situ"):
        return False

    if (
        getattr(weight_schema, "has_zero_point", False)
        or getattr(weight_schema, "hadamard_block_size", 0) > 1
        or getattr(weight_schema, "b_dtype", None) != dtypes.float4e2m1
        or getattr(weight_schema, "bs_dtype", None) != dtypes.float8e8m0
        or getattr(weight_schema, "weight_scale_group_size", 0) != 32
        or getattr(weight_schema, "weight_scale_type", WeightScaleType.GROUP)
        != WeightScaleType.GROUP
        or getattr(weight_schema, "weight_scale_2_type", WeightScale2Type.NONE)
        not in (None, WeightScale2Type.NONE)
    ):
        return False

    in_mode = getattr(input_schema, "input_quant_mode", None)
    if isinstance(in_mode, str):
        in_mode = InputQuantizationMode(in_mode)
    if (
        in_mode not in (None, InputQuantizationMode.DynamicGroup)
        or getattr(input_schema, "a_dtype", None) != dtypes.float8e4m3
        or getattr(input_schema, "input_scale_dtype", dtypes.float8e8m0)
        not in (None, dtypes.float8e8m0)
        or getattr(input_schema, "input_scale_group_size", 0) != 32
        or getattr(input_schema, "static_tensor_scale_name", None) is not None
    ):
        return False
    return True


def _prepare_and_transform_sublayer(
    layer: "RoutedExperts",
    sublayer_name: str,
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    input_schema: Any,
    has_bias: bool,
    num_experts: int,
    param_dtype: torch.dtype,
) -> "LayerConfig":
    """Prepare Humming configuration and transform one sublayer's tensors."""
    from vllm.utils.humming import (
        prepare_and_transform_humming_tensors,
    )

    source_tensors = _extract_sublayer_tensors(layer, sublayer_name)
    for name in ("input_scale", "input_scale_2"):
        if name != input_schema.static_tensor_scale_name:
            source_tensors.pop(name, None)
    if sublayer_name == "w13":
        if _should_pair_interleave_humming_w13(
            layer,
            sublayer_name,
            shape_n,
            weight_schema,
            input_schema,
            has_bias,
        ):
            source_tensors["weight"] = _pair_interleave_gate_up_n(
                source_tensors["weight"]
            )
            source_tensors["weight_scale"] = _pair_interleave_gate_up_n(
                source_tensors["weight_scale"]
            )
            cast(Any, layer)._humming_w13_paired_gate_up = True
            logger.info_once(
                "D18 Humming W13 fused SiLU*Mul+MXFP8: pair-interleaved w13 gate/up "
                "weights along N (shape_n=%d, shape_k=%d, num_experts=%d).",
                shape_n,
                shape_k,
                num_experts,
            )
        else:
            cast(Any, layer)._humming_w13_paired_gate_up = False
    pad_n, pad_k = _pad_multiples(
        input_schema,
        sublayer_name=sublayer_name,
        shape_k=shape_k,
        weight_schema=weight_schema,
    )
    config, tensors = prepare_and_transform_humming_tensors(
        tensors=source_tensors,
        shape_n=shape_n,
        shape_k=shape_k,
        pad_n_to_multiple=pad_n,
        pad_k_to_multiple=pad_k,
        input_schema=input_schema,
        weight_schema=weight_schema,
        has_bias=has_bias,
        num_experts=num_experts,
        torch_dtype=param_dtype,
        device=getattr(layer, f"{sublayer_name}_weight").device,
    )
    for name in ("input_scale", "input_scale_2"):
        if name in source_tensors:
            tensors[name] = source_tensors[name]
    _replace_layer_parameters(layer, sublayer_name, tensors)
    return config


def _process_single_sublayer(
    layer: "RoutedExperts",
    sublayer_name: str,
    shape_n: int,
    shape_k: int,
    weight_schema: Any,
    input_schema: Any,
    has_bias: bool,
    num_experts: int,
    param_dtype: torch.dtype,
    force_weight_schema: Any | None = None,
    allow_input_schema_fallback: bool = True,
) -> tuple[Any, Any, "LayerConfig"]:
    """Process a single sublayer: convert, optionally requant, prepare, and transform.

    This combines the common logic from convert_to_humming_moe_kernel_format
    for processing a single sublayer.

    Args:
        layer: The RoutedExperts layer
        sublayer_name: Name of the sublayer (e.g., "w13", "w2")
        shape_n: Output dimension size
        shape_k: Input dimension size
        weight_schema: Initial weight quantization schema
        input_schema: Initial input quantization schema
        has_bias: Whether the layer has bias terms
        num_experts: Number of experts
        param_dtype: Parameter data type
        force_weight_schema: Optional schema to force requantization to
        allow_input_schema_fallback: Whether incompatible input schemas may be replaced.

    Returns:
        Tuple of the final weight schema, input schema, and Humming layer config.

    """
    from vllm.utils.humming import HummingWeightSchema

    # Step 1: Convert from checkpoint format to humming format if needed
    current_weight_schema, current_input_schema = _convert_sublayer_to_humming(
        layer=layer,
        sublayer_name=sublayer_name,
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=weight_schema,
        input_schema=input_schema,
        num_experts=num_experts,
        param_dtype=param_dtype,
    )

    # Step 2: Force requant if needed
    assert isinstance(current_weight_schema, HummingWeightSchema)
    if force_weight_schema is not None and current_weight_schema != force_weight_schema:
        source_tensors = _extract_sublayer_tensors(layer, sublayer_name)

        tensors = current_weight_schema.requant_tensors(
            tensors=source_tensors,
            target_weight_schema=force_weight_schema,
            param_dtype=param_dtype,
        )
        name = current_input_schema.static_tensor_scale_name
        if name is not None:
            tensors[name] = source_tensors[name]

        current_weight_schema = force_weight_schema
        _replace_layer_parameters(layer, sublayer_name, tensors, preserve_bias=True)
        del tensors

    # Step 3: Prepare layer metadata and transform weights
    current_input_schema = humming_schema.check_and_fallback_input_schema(
        weight_schema=current_weight_schema,
        input_schema=current_input_schema,
        param_dtype=param_dtype,
        allow_fallback=allow_input_schema_fallback,
        # Humming's MoE grouped GEMM has no working FP8 path on SM100-SM119
        # (the tuner can emit an invalid two-CTA UMMA config); keep the BF16
        # fallback there until it is fixed.
        allow_fp8_sm100=False,
    )
    config = _prepare_and_transform_sublayer(
        layer=layer,
        sublayer_name=sublayer_name,
        shape_n=shape_n,
        shape_k=shape_k,
        weight_schema=current_weight_schema,
        input_schema=current_input_schema,
        has_bias=has_bias,
        num_experts=num_experts,
        param_dtype=param_dtype,
    )

    return current_weight_schema, current_input_schema, config


def stage_moe_weights_for_humming(
    layer: "RoutedExperts",
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w13_input_scale: torch.Tensor | None = None,
    w2_input_scale: torch.Tensor | None = None,
) -> str:
    """Install canonical weights and scales for Humming's layer-based converter.

    Returns the scale parameter name used, `weight_scale` or
    `weight_scale_inv`.
    """
    scale_name = (
        "weight_scale_inv" if hasattr(layer, "w13_weight_scale_inv") else "weight_scale"
    )
    replace_parameter(layer, "w13_weight", w13)
    replace_parameter(layer, "w2_weight", w2)
    replace_parameter(layer, f"w13_{scale_name}", w13_scale)
    replace_parameter(layer, f"w2_{scale_name}", w2_scale)
    if w13_input_scale is not None:
        replace_parameter(layer, "w13_input_scale", w13_input_scale)
    if w2_input_scale is not None:
        replace_parameter(layer, "w2_input_scale", w2_input_scale)
    return scale_name


def _resolve_moe_schemas_and_sublayers(
    layer: "RoutedExperts",
    quant_config: dict | None = None,
    sublayer_configs: dict[str, Any] | None = None,
    weight_schema: Any | None = None,
    input_schema: Any | None = None,
    allow_input_schema_fallback: bool = True,
) -> tuple[Any, Any, dict[str, Any], bool]:
    if weight_schema is None or input_schema is None:
        if quant_config is None:
            raise ValueError(
                "Must provide either weight_schema/input_schema or quant_config"
            )

        from vllm.utils.humming import BaseWeightSchema, HummingInputSchema

        if weight_schema is None:
            weight_schema = BaseWeightSchema.from_config(quant_config)

        if input_schema is None:
            input_quant_config = (envs.VLLM_HUMMING_INPUT_QUANT_CONFIG or {}).copy()
            if humming_is_layer_skipped(input_quant_config, layer.layer_name):
                input_schema = HummingInputSchema()
            else:
                # TODO: read input_quant_config from quant_config
                input_quant_config = humming_schema.resolve_humming_layer_config(
                    input_quant_config, layer.layer_name
                )
                allow_input_schema_fallback = input_quant_config.pop(
                    "allow_fallback", False
                )
                input_schema = HummingInputSchema.from_config(input_quant_config)

    if sublayer_configs is None:
        is_gated = layer.moe_config.activation.is_gated
        intermediate_size = layer.moe_config.intermediate_size_per_partition
        sublayer_configs = {
            "w13": {
                "shape_n": intermediate_size * (2 if is_gated else 1),
                "shape_k": layer.moe_config.hidden_dim,
            },
            "w2": {
                "shape_n": layer.moe_config.hidden_dim,
                "shape_k": intermediate_size,
            },
        }

    return weight_schema, input_schema, sublayer_configs, allow_input_schema_fallback


def _converted_weight_schema(
    layer: "RoutedExperts", sublayer_name: str, schema: Any, num_experts: int
) -> Any:
    """`schema` as converting the sublayer's weights resolved it.

    Stacked shards with different global scales (e.g. ModelOpt NVFP4 gate and
    up) convert to a per-channel secondary scale instead of the schema's
    per-tensor one; the size of the loaded secondary scale tells them apart.
    """
    scale_2 = get_live_param(layer, f"{sublayer_name}_weight_scale_2")
    if scale_2 is None or scale_2.numel() == num_experts:
        return schema
    from vllm.utils.humming import WeightScale2Type

    if schema.weight_scale_2_type != WeightScale2Type.TENSOR:
        return schema
    return dataclasses.replace(schema, weight_scale_2_type=WeightScale2Type.CHANNEL)


def prepare_humming_moe_configs_for_pre_processed(
    layer: "RoutedExperts",
    quant_config: dict | None = None,
    sublayer_configs: dict[str, Any] | None = None,
    weight_schema: Any | None = None,
    input_schema: Any | None = None,
    force_weight_schema: Any | None = None,
    allow_input_schema_fallback: bool = True,
) -> dict[str, "LayerConfig"]:
    """Rebuild Humming MoE schemas and `LayerConfig`s for pre-processed weights
    without converting or repacking tensors."""
    from vllm.utils.humming import prepare_layer_config

    has_bias = layer.moe_config.has_bias
    num_experts = layer.moe_config.num_local_experts
    param_dtype = getattr(layer, "params_dtype", None) or layer.param_dtype

    weight_schema, input_schema, sublayer_configs, allow_input_schema_fallback = (
        _resolve_moe_schemas_and_sublayers(
            layer,
            quant_config=quant_config,
            sublayer_configs=sublayer_configs,
            weight_schema=weight_schema,
            input_schema=input_schema,
            allow_input_schema_fallback=allow_input_schema_fallback,
        )
    )

    weight_schemas: dict[str, Any] = {}
    input_schemas: dict[str, Any] = {}
    cast(Any, layer).weight_schemas = weight_schemas
    cast(Any, layer).input_schemas = input_schemas
    humming_configs: dict[str, LayerConfig] = {}

    for sublayer_name, configs in sublayer_configs.items():
        final_weight_schema = force_weight_schema or _converted_weight_schema(
            layer,
            sublayer_name,
            weight_schema.to_humming_schema(param_dtype),
            num_experts,
        )
        final_input_schema = humming_schema.check_and_fallback_input_schema(
            weight_schema=final_weight_schema,
            input_schema=input_schema,
            param_dtype=param_dtype,
            allow_fallback=allow_input_schema_fallback,
            allow_fp8_sm100=False,
        )
        pad_n, pad_k = _pad_multiples(
            final_input_schema,
            sublayer_name=sublayer_name,
            shape_k=configs["shape_k"],
            weight_schema=final_weight_schema,
        )
        # For pre-processed checkpoints, match the actual stored weight K-slabs
        # so pre-padded K=320 checkpoints never fail shape checks when D20 is on.
        if pad_k == 32:
            stored_w = getattr(layer, f"{sublayer_name}_weight", None)
            if (
                stored_w is not None
                and stored_w.ndim >= 2
                and int(stored_w.shape[-2]) != configs["shape_k"] // 32
            ):
                pad_k = 64
        config = prepare_layer_config(
            shape_n=configs["shape_n"],
            shape_k=configs["shape_k"],
            pad_n_to_multiple=pad_n,
            pad_k_to_multiple=pad_k,
            input_schema=final_input_schema,
            weight_schema=final_weight_schema,
            has_bias=has_bias,
            num_experts=num_experts,
            torch_dtype=param_dtype,
            device=getattr(layer, f"{sublayer_name}_weight").device,
        )
        retire_unused_humming_params(
            layer,
            final_weight_schema,
            final_input_schema,
            layer_config=config,
            prefix=f"{sublayer_name}_",
        )
        weight_schemas[sublayer_name] = final_weight_schema
        input_schemas[sublayer_name] = final_input_schema
        humming_configs[sublayer_name] = config

    from vllm.model_executor.utils import is_pre_processed_w13_paired_gate_up

    paired_from_cache = is_pre_processed_w13_paired_gate_up()
    w13_cfg_dict = sublayer_configs.get("w13")
    if paired_from_cache:
        can_pair = (
            w13_cfg_dict is not None
            and "w13" in weight_schemas
            and "w13" in input_schemas
            and _should_pair_interleave_humming_w13(
                layer,
                "w13",
                w13_cfg_dict["shape_n"],
                weight_schemas["w13"],
                input_schemas["w13"],
                has_bias,
            )
        )
        if not can_pair:
            raise RuntimeError(
                "Pre-processed IPC weight cache supplied gate/up pair-interleaved "
                "Humming w13 weights, but fused W13 SiLU*Mul+MXFP8 epilogue is "
                "disabled or unsupported in this worker. Ensure "
                "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8 matches the preload daemon."
            )
        assert w13_cfg_dict is not None
        cast(Any, layer)._humming_w13_paired_gate_up = True
        logger.info_once(
            "D20-1a Humming W13 fused SiLU*Mul+MXFP8: enabled for pre-processed "
            "IPC weights (shape_n=%d, shape_k=%d, num_experts=%d).",
            w13_cfg_dict["shape_n"],
            w13_cfg_dict["shape_k"],
            num_experts,
        )
    else:
        cast(Any, layer)._humming_w13_paired_gate_up = False
        if envs.VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8:
            logger.warning_once(
                "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8=1 is disabled for pre-processed "
                "Humming MoE weights because the weight cache/checkpoint is not "
                "gate/up pair-interleaved (restart preload with "
                "VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8=1)."
            )
        elif envs.VLLM_HUMMING_FUSED_W13_SILU_MXFP8:
            logger.warning_once(
                "VLLM_HUMMING_FUSED_W13_SILU_MXFP8=1 is disabled for pre-processed "
                "Humming MoE weights (checkpoint weights are not gate/up pair-interleaved)."
            )
    layer.humming_configs = humming_configs
    return humming_configs


def convert_to_humming_moe_kernel_format(
    layer: "RoutedExperts",
    quant_config: dict | None = None,
    sublayer_configs: dict[str, Any] | None = None,
    weight_schema: Any | None = None,
    input_schema: Any | None = None,
    force_weight_schema: Any | None = None,
    allow_input_schema_fallback: bool = True,
) -> dict[str, "LayerConfig"]:
    """Convert MoE weights from checkpoint format to Humming kernel format.

    This function processes weights for each sublayer (w13, w2) by:
    1. Converting from checkpoint format to humming format if needed
    2. Force requanting if a different quantization schema is specified
    3. Preparing layer metadata for the Humming kernel
    4. Transforming weights for inference

    Args:
        layer: The RoutedExperts layer containing weights to process
        quant_config: Optional quantization config dict. Required if weight_schema
                     or input_schema are None. Used to build schemas via
                     BaseWeightSchema.from_config().
        sublayer_configs: Optional configuration dict for each sublayer (w13, w2).
                         Each config must have "shape_n" and "shape_k" keys.
                         If None, configs are built from layer.moe_config properties.
        weight_schema: Optional initial weight quantization schema.
                      If None, built from quant_config.
        input_schema: Optional initial input quantization schema.
                     If None, built from quant_config or env vars.
        force_weight_schema: Optional schema to force requantization to
        allow_input_schema_fallback: Whether incompatible input schemas may be replaced.

    Side effects:
        - Modifies layer parameters in place
        - Sets layer.weight_schemas and layer.input_schemas
        - Sets layer.humming_configs for quant config construction

    """
    # Build schemas from quant_config if not provided
    has_bias = layer.moe_config.has_bias
    num_experts = layer.moe_config.num_local_experts
    param_dtype = getattr(layer, "params_dtype", None) or layer.param_dtype

    weight_schema, input_schema, sublayer_configs, allow_input_schema_fallback = (
        _resolve_moe_schemas_and_sublayers(
            layer,
            quant_config=quant_config,
            sublayer_configs=sublayer_configs,
            weight_schema=weight_schema,
            input_schema=input_schema,
            allow_input_schema_fallback=allow_input_schema_fallback,
        )
    )

    layer.weight_schemas = {}
    layer.input_schemas = {}
    humming_configs = {}

    for sublayer_name, configs in sublayer_configs.items():
        final_weight_schema, final_input_schema, humming_config = (
            _process_single_sublayer(
                layer=layer,
                sublayer_name=sublayer_name,
                shape_n=configs["shape_n"],
                shape_k=configs["shape_k"],
                weight_schema=weight_schema,
                input_schema=input_schema,
                has_bias=has_bias,
                num_experts=num_experts,
                param_dtype=param_dtype,
                force_weight_schema=force_weight_schema,
                allow_input_schema_fallback=allow_input_schema_fallback,
            )
        )

        layer.weight_schemas[sublayer_name] = final_weight_schema
        layer.input_schemas[sublayer_name] = final_input_schema
        humming_configs[sublayer_name] = humming_config

    layer.humming_configs = humming_configs
    return humming_configs
