# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare and execute Humming linear layers."""

import functools
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import vllm.utils.humming as _hm
from vllm import envs
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.humming.schema import (
    check_and_fallback_input_schema,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.utils import (
    get_live_param,
    kernel_parameters,
    move_parameter,
    replace_parameter,
    retire_parameter,
    set_kernel_parameter,
)

if TYPE_CHECKING:
    from vllm.utils.humming import BaseInputSchema, LayerConfig

# A param the conversion leaves unused keeps its loaded data, retired, when it is
# at most this fraction of the largest converted tensor (scalars, per-tensor and
# per-channel scales); a larger one backs a new tensor (its data is in them).
_KEEP_UNUSED_FRACTION = 1 / 256


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def replace_layer_parameters(
    layer: torch.nn.Module, tensors: dict[str, torch.Tensor], names: list[str]
) -> None:
    """Write `tensors` into `layer`, keeping existing parameter objects.

    A param in `names` that gets no new tensor stays registered: an alias of a
    replaced param follows it; one whose storage a new tensor is in, or a large
    one, is also registered under a new name (see `move_parameter`); any other
    keeps its data, retired."""
    params = layer._parameters
    replaced = {id(p) for name in tensors if (p := params.get(name)) is not None}
    leftovers = {
        name: p
        for name in names
        if name not in tensors
        and (p := params.get(name)) is not None
        and id(p) not in replaced
    }

    def adopt(src: str, dst: str) -> None:
        move_parameter(layer, src, dst)
        for name in [n for n, p in leftovers.items() if p is params[src]]:
            del leftovers[name]

    new = [name for name in tensors if name not in params]
    for name in new:
        ptr = tensors[name].untyped_storage().data_ptr()
        src = next(
            (n for n, p in leftovers.items() if p.untyped_storage().data_ptr() == ptr),
            None,
        )
        if ptr and src is not None:
            adopt(src, name)
    limit = _KEEP_UNUSED_FRACTION * max(map(_nbytes, tensors.values()), default=0)
    large = sorted(
        (n for n, p in leftovers.items() if _nbytes(p) > limit),
        key=lambda n: _nbytes(leftovers[n]),
        reverse=True,
    )
    free = sorted(
        (n for n in new if n not in params),
        key=lambda n: _nbytes(tensors[n]),
        reverse=True,
    )
    for src, dst in zip(large, free):
        if src in leftovers:
            adopt(src, dst)
    for name in leftovers:
        retire_parameter(layer, name)
    for name, tensor in tensors.items():
        set_kernel_parameter(layer, name, tensor)


def convert_linear_layer_to_humming_standard(
    layer: LinearBase, name_map: dict[str, str]
):
    """Rename/reshape a linear layer's quantized params (the canonical MPLinear
    layout: `weight_packed` int32 + `weight_scale`) into the parameter names
    and layout humming's weight schema expects (`weight` / `weight_scale`)."""
    for name, checkpoint_name in name_map.items():
        param = getattr(layer, checkpoint_name)
        tensor = param.data

        if name == "weight":
            # (input_dim, output_dim) after PWAL, if it transposed the weight.
            input_dim, output_dim = getattr(
                layer,
                "processed_weight_dims",
                (getattr(param, "input_dim", 1), getattr(param, "output_dim", 0)),
            )

            if input_dim == 0 and output_dim == 1:
                tensor = tensor.transpose(1, 0).contiguous()
            else:
                assert output_dim == 0 and input_dim == 1

            tensor = tensor.view(tensor.size(0), -1).view(torch.int32)
        elif name in ["weight_scale", "zero_point"]:
            if getattr(param, "output_dim", 0) == 1:
                tensor = tensor.transpose(0, 1).contiguous()
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(1)

            tensor = tensor.view(torch.int32) if name == "zero_point" else tensor

        if name != checkpoint_name:
            # One param under both names: the loader keeps its name.
            move_parameter(layer, checkpoint_name, name)
        replace_parameter(layer, name, tensor)


def prepare_humming_linear(
    layer: LinearBase,
    quant_config: dict,
    input_quant_config: dict | None = None,
    *,
    input_schema: "BaseInputSchema | None" = None,
    allow_input_schema_fallback: bool = True,
) -> "HummingLinearForward":
    from vllm.utils.humming import (
        BaseInputSchema,
        BaseWeightSchema,
        HummingInputSchema,
        prepare_and_transform_humming_tensors,
    )

    weight_schema = BaseWeightSchema.from_config(quant_config)
    if input_schema is None:
        if input_quant_config is not None:
            input_schema = BaseInputSchema.from_config(input_quant_config)
        else:
            input_schema = HummingInputSchema()

    # ReplicatedLinear has no TP partitioning and so does not set
    # input_size_per_partition; for it that is just input_size. Use hasattr
    # rather than getattr's default arg, which is evaluated eagerly and would
    # raise on layers lacking input_size (e.g. ParallelLMHead).
    if hasattr(layer, "input_size_per_partition"):
        input_size_per_partition = layer.input_size_per_partition
    else:
        input_size_per_partition = layer.input_size
    shape_k_stacks = [input_size_per_partition]
    shape_n_stacks = layer.output_partition_sizes

    # Step 1: convert weight and input schemas to humming standard format
    source_tensors = kernel_parameters(layer)
    weight_schema, tensors = weight_schema.convert_humming(
        tensors=source_tensors,
        shape_n_stacks=shape_n_stacks,
        shape_k_stacks=shape_k_stacks,
        param_dtype=layer.params_dtype,
    )
    input_schema, input_tensors = input_schema.convert_humming(
        tensors=source_tensors,
        shape_n_stacks=shape_n_stacks,
        shape_k_stacks=shape_k_stacks,
        param_dtype=layer.params_dtype,
    )

    if (
        weight_schema.has_zero_point
        and input_schema.a_dtype is not None
        and weight_schema.b_dtype.num_bits == input_schema.a_dtype.num_bits
    ):
        raise ValueError(
            "Humming does not support asymmetric (zero_point) weights "
            "when weight and activation bit widths are equal "
            f"(W{weight_schema.b_dtype.num_bits}"
            f"A{input_schema.a_dtype.num_bits}). "
            "Use symmetric weights or a different activation bit width."
        )

    tensors.update(input_tensors)
    layer.weight_schema = weight_schema
    input_schema = check_and_fallback_input_schema(
        weight_schema=weight_schema,
        input_schema=input_schema,
        param_dtype=layer.params_dtype,
        allow_fallback=allow_input_schema_fallback,
    )
    for name in ("input_scale", "input_scale_2"):
        if name != input_schema.static_tensor_scale_name:
            tensors.pop(name, None)
            input_tensors.pop(name, None)

    # Step 2: transform weight (humming standard format) for forwarding.
    config, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors,
        shape_n=sum(layer.output_partition_sizes),
        shape_k=input_size_per_partition,
        weight_schema=weight_schema,
        input_schema=input_schema,
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        has_bias=layer.has_bias,
        torch_dtype=layer.params_dtype,
        device=tensors["weight"].device,
    )
    tensors.update(input_tensors)
    if "bias" in tensors:
        zero_bias = torch.zeros_like(tensors["bias"])
        layer.register_buffer("zero_bias", zero_bias)
    replace_layer_parameters(layer, tensors, list(layer._parameters))

    return HummingLinearForward.from_layer(
        layer, config, weight_schema.hadamard_block_size
    )


def retire_unused_humming_params(
    layer: torch.nn.Module,
    weight_schema: object,
    input_schema: object,
    *,
    layer_config: object | None = None,
    prefix: str = "",
) -> None:
    """Re-apply `.retired` flags on pre-processed Humming parameters.

    The weight cache IPC loader installs every exported parameter without
    preserving custom Python attributes like `.retired`, so unused scale or
    zero-point parameters must be retired again after schema resolution.
    """
    static_scale = getattr(input_schema, "static_tensor_scale_name", None)
    for name in ("input_scale", "input_scale_2"):
        param_name = f"{prefix}{name}"
        if name != static_scale and param_name in layer._parameters:
            retire_parameter(layer, param_name)
    if not getattr(weight_schema, "has_zero_point", False):
        zp_name = f"{prefix}zero_point"
        if zp_name in layer._parameters:
            retire_parameter(layer, zp_name)
    if layer_config is not None:
        scale2_type = getattr(layer_config, "weight_scale_2_type", None)
        if (
            scale2_type is None
            or str(scale2_type).lower().endswith("none")
            or getattr(scale2_type, "name", "").lower() == "none"
        ):
            scale2_name = f"{prefix}weight_scale_2"
            if scale2_name in layer._parameters:
                retire_parameter(layer, scale2_name)


@functools.lru_cache(maxsize=32)
def _compute_config_uses_m_major(compute_config: str) -> bool:
    return bool(json.loads(compute_config).get("use_m_major_input_scale", False))


def get_humming_linear_compute_config() -> str:
    return json.dumps(
        {
            "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
            "use_f16_accum": envs.VLLM_HUMMING_USE_F16_ACCUM,
            "gemm_type": "dense",
        }
    )


def _validate_prequantized_humming_mxfp8(
    x: QuantizedActivation,
    layer_config: "LayerConfig",
    compute_config: str,
    hadamard_block_size: int | None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    mode = layer_config.input_quant_mode
    if x.quant_key != kMxfp8Dynamic:
        raise ValueError(
            "apply_humming_linear only supports kMxfp8Dynamic pre-quantized "
            f"activations, got {x.quant_key}"
        )
    if not (
        mode.should_quantize
        and mode.has_group_scale
        and not mode.has_secondary_scale
        and str(getattr(layer_config, "a_dtype", "")) == "float8e4m3"
        and str(getattr(layer_config, "as_dtype", "")) == "float8e8m0"
        and getattr(layer_config, "input_scale_group_size", 0) == 32
    ):
        raise ValueError(
            "apply_humming_linear received pre-quantized MXFP8 activation "
            f"for incompatible layer_config={layer_config}"
        )
    expected_scale_cols = (x.data.size(-1) // 32 + 3) // 4
    if (
        x.data.dtype != torch.float8_e4m3fn
        or x.scale.dtype != torch.int32
        or x.scale.ndim != x.data.ndim
        or x.scale2 is not None
        or not x.data.is_contiguous()
        or not x.scale.is_contiguous()
        or x.scale.size(-1) != expected_scale_cols
    ):
        raise ValueError(
            "apply_humming_linear requires contiguous row-major FP8 data and "
            "packed int32 UE8M0 scales "
            f"(expected scale_cols={expected_scale_cols}), got "
            f"data={x.data.dtype}/{x.data.shape} "
            f"(contig={x.data.is_contiguous()}), "
            f"scale={x.scale.dtype}/{x.scale.shape} "
            f"(contig={x.scale.is_contiguous()}), scale2={x.scale2}"
        )
    if int(getattr(layer_config, "pad_shape_k", 0)) != 0 or x.data.size(-1) != int(
        layer_config.shape_k
    ):
        raise ValueError(
            "apply_humming_linear pre-quantized input K mismatch: "
            f"data_k={x.data.size(-1)}, shape_k={layer_config.shape_k}, "
            f"pad_shape_k={getattr(layer_config, 'pad_shape_k', 0)}"
        )
    if hadamard_block_size is not None and hadamard_block_size > 1:
        raise ValueError(
            "apply_humming_linear cannot accept pre-quantized inputs with "
            f"hadamard_block_size={hadamard_block_size}"
        )
    if _compute_config_uses_m_major(compute_config):
        raise ValueError(
            "apply_humming_linear pre-quantized MXFP8 path requires "
            "row-major input scales (use_m_major_input_scale=False)"
        )
    return (
        x.data.reshape(-1, x.data.size(-1)),
        x.scale.reshape(-1, x.scale.size(-1)),
        tuple(x.orig_shape[:-1]),
    )


@dataclass(frozen=True)
class HummingLinearForward:
    """The forward of one Humming linear layer, with its arguments resolved once
    `process_weights_after_loading` has settled the layer's parameters."""

    layer_config: "LayerConfig"
    compute_config: str
    locks: torch.Tensor
    tensors: dict[str, torch.Tensor | None]
    weight_tensors: dict[str, torch.Tensor | None]
    bias: torch.Tensor | None
    zero_bias: torch.Tensor | None
    hadamard_block_size: int | None

    @classmethod
    def from_layer(
        cls,
        layer: torch.nn.Module,
        layer_config: "LayerConfig",
        hadamard_block_size: int | None,
    ) -> "HummingLinearForward":
        mode = layer_config.input_quant_mode
        weight_tensors = {
            name: get_live_param(layer, name)
            for name in ("weight", "weight_scale", "zero_point", "weight_scale_2")
        }
        tensors = dict(weight_tensors)
        tensors["input_scale"] = (
            get_live_param(layer, "input_scale") if mode.should_quantize else None
        )
        tensors["input_scale_2"] = (
            get_live_param(layer, "input_scale_2") if mode.has_secondary_scale else None
        )
        return cls(
            layer_config=layer_config,
            compute_config=get_humming_linear_compute_config(),
            locks=_hm.create_humming_locks(layer.weight.device),
            tensors=tensors,
            weight_tensors=weight_tensors,
            bias=get_live_param(layer, "bias"),
            zero_bias=get_live_param(layer, "zero_bias"),
            hadamard_block_size=hadamard_block_size,
        )

    def __call__(
        self, x: torch.Tensor | QuantizedActivation, skip_bias_add: bool
    ) -> torch.Tensor:
        if isinstance(x, QuantizedActivation):
            flatten_inputs, input_scale, out_prefix = (
                _validate_prequantized_humming_mxfp8(
                    x, self.layer_config, self.compute_config, self.hadamard_block_size
                )
            )
            output = _hm.humming_forward(
                self.layer_config,
                inputs=flatten_inputs,
                bias=self.zero_bias if skip_bias_add else self.bias,
                input_scale=input_scale,
                input_scale_2=None,
                hadamard_block_size=None,
                locks=self.locks,
                compute_config=self.compute_config,
                **self.weight_tensors,
            )
            return output.view(*out_prefix, output.size(-1))
        output = _hm.humming_forward(
            self.layer_config,
            inputs=x.reshape(-1, x.size(-1)),
            bias=self.zero_bias if skip_bias_add else self.bias,
            hadamard_block_size=self.hadamard_block_size,
            locks=self.locks,
            compute_config=self.compute_config,
            **self.tensors,
        )
        return output.view(*x.shape[:-1], output.size(-1))


def apply_humming_linear(
    layer: LinearBase,
    x: torch.Tensor | QuantizedActivation,
    *,
    skip_bias_add: bool = False,
    layer_config: "LayerConfig",
    compute_config: str,
    locks: torch.Tensor,
) -> torch.Tensor:
    from vllm.utils.humming import humming_forward

    if isinstance(x, QuantizedActivation):
        hadamard = getattr(
            getattr(layer, "weight_schema", None), "hadamard_block_size", None
        )
        flatten_inputs, input_scale, out_prefix = _validate_prequantized_humming_mxfp8(
            x, layer_config, compute_config, hadamard
        )
        input_scale_2 = None
        hadamard_block_size = None
    else:
        mode = layer_config.input_quant_mode
        input_scale = (
            get_live_param(layer, "input_scale") if mode.should_quantize else None
        )
        input_scale_2 = (
            get_live_param(layer, "input_scale_2") if mode.has_secondary_scale else None
        )
        flatten_inputs = x.reshape(-1, x.size(-1))
        hadamard_block_size = layer.weight_schema.hadamard_block_size
        out_prefix = x.shape[:-1]
    output = humming_forward(
        layer_config,
        inputs=flatten_inputs,
        weight=layer.weight,
        weight_scale=get_live_param(layer, "weight_scale"),
        zero_point=get_live_param(layer, "zero_point"),
        bias=get_live_param(layer, "zero_bias" if skip_bias_add else "bias"),
        weight_scale_2=get_live_param(layer, "weight_scale_2"),
        input_scale=input_scale,
        input_scale_2=input_scale_2,
        hadamard_block_size=hadamard_block_size,
        locks=locks,
        compute_config=compute_config,
    )
    return output.view(*out_prefix, output.size(-1))
