# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import torch

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.humming import (
    apply_humming_linear,
    convert_linear_layer_to_humming_standard,
    get_humming_linear_compute_config,
    humming_executed_input_quant_key,
    prepare_humming_linear_layer_config,
    quant_key_to_input_schema,
)
from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (
    masked_mxfp8_supported,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.humming import create_humming_locks
from vllm.utils.import_utils import has_humming

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig


class HummingMxFp4LinearKernel(MxFp4LinearKernel):
    """Humming GEMM Kernel for MXFP4."""

    supports_pre_processed_weights = True

    weight_quant_config = {
        "quant_method": "humming",
        "dtype": "float4e2m1",
        "scale_dtype": "float8e8m0",
        "group_size": 32,
        "weight_scale_type": "group",
    }

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "Humming only supported on CUDA"

        if not has_humming():
            return False, "Humming is not installed"

        if not current_platform.has_device_capability(75):
            return False, "Humming only supported on SM75+"

        return True, None

    @classmethod
    def _supports_quant_scheme(
        cls,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        if weight_key != kMxfp4Static:
            return False
        try:
            quant_key_to_input_schema(activation_key)
        except ValueError:
            return False
        return True

    @staticmethod
    def _allows_input_schema_fallback(activation_key: QuantKey | None) -> bool:
        # Keep checkpoint-declared FP8 activations instead of falling back to
        # A16 for group-scaled weights.
        return (
            activation_key is None
            or activation_key.dtype != current_platform.fp8_dtype()
        )

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return humming_executed_input_quant_key(
            cls.weight_quant_config,
            activation_quant_key,
            allow_fallback=cls._allows_input_schema_fallback(activation_quant_key),
        )

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        try:
            quant_key_to_input_schema(config.activation_quant_key)
        except ValueError as error:
            return False, str(error)
        return True, None

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    def restore_pre_processed_weights(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.quantization.utils.humming.linear import (
            retire_unused_humming_params,
        )
        from vllm.model_executor.layers.quantization.utils.humming.schema import (
            check_and_fallback_input_schema,
        )
        from vllm.utils.humming import (
            BaseWeightSchema,
            prepare_layer_config,
        )

        act_key = self.config.activation_quant_key
        weight_schema = BaseWeightSchema.from_config(
            self.weight_quant_config
        ).to_humming_schema(layer.params_dtype)
        input_schema = check_and_fallback_input_schema(
            weight_schema=weight_schema,
            input_schema=quant_key_to_input_schema(act_key),
            param_dtype=layer.params_dtype,
            allow_fallback=self._allows_input_schema_fallback(act_key),
        )
        layer.weight_schema = weight_schema
        in_features = (
            layer.input_size_per_partition
            if hasattr(layer, "input_size_per_partition")
            else layer.input_size
        )
        self.layer_config = prepare_layer_config(
            shape_n=sum(layer.output_partition_sizes),
            shape_k=in_features,
            weight_schema=weight_schema,
            input_schema=input_schema,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            has_bias=layer.has_bias,
            torch_dtype=layer.params_dtype,
            device=layer.weight.device,
        )
        retire_unused_humming_params(
            layer, weight_schema, input_schema, layer_config=self.layer_config
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(layer.weight.device)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight_scale.data = layer.weight_scale.data.view(torch.float8_e8m0fnu)
        name_map = {"weight": "weight", "weight_scale": "weight_scale"}

        convert_linear_layer_to_humming_standard(layer=layer, name_map=name_map)
        act_key = self.config.activation_quant_key
        input_schema = quant_key_to_input_schema(act_key)
        self.layer_config = prepare_humming_linear_layer_config(
            layer,
            self.weight_quant_config,
            input_schema=input_schema,
            allow_input_schema_fallback=self._allows_input_schema_fallback(act_key),
        )
        self.compute_config = get_humming_linear_compute_config()
        self.locks = create_humming_locks(layer.weight.device)

    def supports_prequantized_humming_mxfp8(self, layer: torch.nn.Module) -> bool:
        """Whether this kernel directly accepts row-major MXFP8 `QuantizedActivation`
        (FP8 E4M3 data + packed int32 UE8M0 group-32 scales) without padding or
        input Hadamard rotation."""
        layer_config = getattr(self, "layer_config", None)
        compute_config = getattr(self, "compute_config", None)
        if layer_config is None or compute_config is None:
            return False
        in_features = int(
            getattr(layer, "input_size_per_partition", getattr(layer, "input_size", 0))
        )
        if (
            in_features <= 0
            or int(getattr(layer_config, "pad_shape_k", 0)) != 0
            or int(getattr(layer_config, "shape_k", 0)) != in_features
        ):
            return False
        hadamard = getattr(
            getattr(layer, "weight_schema", None), "hadamard_block_size", None
        )
        if hadamard is not None and hadamard > 1:
            return False
        if json.loads(compute_config).get("use_m_major_input_scale", False):
            return False
        return masked_mxfp8_supported(layer_config, in_features)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_humming_linear(
            layer,
            x,
            skip_bias_add=bias is None,
            layer_config=self.layer_config,
            compute_config=self.compute_config,
            locks=self.locks,
        )
