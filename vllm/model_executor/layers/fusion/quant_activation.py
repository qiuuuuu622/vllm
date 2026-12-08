# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A QuantizedActivation is a pre-quantized activation produced by a fused kernel
and consumed directly by a linear layer, letting the layer skip its own input
quantization. A linear advertises the key its kernel can consume via
expose_input_quant_key; the kernel validates and reads the activation via
as_quantized_activation. Producers query the effective capability through
get_input_quant_key, which hides the key when another consumer branch needs the
original activation.
"""

import math
from dataclasses import dataclass, replace

import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey

# Dynamic per-token FP8 scale bounds matching
# `_C.dynamic_per_token_scaled_fp8_quant` (`min_scale = 1 / (fp8_max * 512)`).
FP8_E4M3_MAX: float = 448.0


def fp8_min_scale(fp8_max: float = FP8_E4M3_MAX) -> float:
    """Return the dynamic per-token FP8 minimum scale floor for `fp8_max`."""
    return 1.0 / (fp8_max * 512.0)


FP8_E4M3_MIN_SCALE: float = fp8_min_scale(FP8_E4M3_MAX)


@dataclass(slots=True)
class QuantizedActivation:
    """A quantized activation paired with its scale and original metadata.

    The quant_key describes how data and scale are to be interpreted (dtype,
    scale granularity, value packing). Details the key does not capture, such
    as blockscale layout or activation padding, must follow the consumer
    kernel's convention.

    TODO(mgoin): Encode layout and padding requirements in the contract so
    producers can match consumer kernels without relying on convention.
    """

    data: torch.Tensor
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: torch.Size
    quant_key: QuantKey
    scale2: torch.Tensor | None = None

    def flatten(self) -> "QuantizedActivation":
        """Return a view with all leading dimensions collapsed into one.

        Scales with one entry per token (per-token or per-group) are flattened
        with the data; per-tensor and pre-flattened (e.g. swizzled) scales are
        kept as they are.
        """
        data, scale, scale2 = self.data, self.scale, self.scale2
        if data.ndim > 2:
            if scale.ndim == data.ndim:
                scale = scale.view(-1, scale.shape[-1])
            if scale2 is not None and scale2.ndim == data.ndim:
                scale2 = scale2.view(-1, scale2.shape[-1])
            data = data.view(-1, data.shape[-1])
        *lead, hidden = self.orig_shape
        orig_shape = torch.Size((math.prod(lead), hidden))
        return replace(
            self, data=data, scale=scale, scale2=scale2, orig_shape=orig_shape
        )

    def weak_ref(self) -> "QuantizedActivation":
        """Return a copy with non-owning tensor references for CUDA graph replay."""
        from vllm.utils.torch_utils import weak_ref_tensor

        return replace(
            self,
            data=weak_ref_tensor(self.data),
            scale=weak_ref_tensor(self.scale),
            scale2=weak_ref_tensor(self.scale2) if self.scale2 is not None else None,
        )


def expose_input_quant_key(layer: torch.nn.Module, kernel) -> None:
    """Store the kernel's pre-quantized input key on the layer, if any.

    This is the bridge from a kernel's input_quant_key() to the layer capability
    that fusion call sites read through get_input_quant_key. The raw key is left
    unset when the kernel quantizes its own input.

    TODO(mgoin): Producers also need the consumer's quantization scales (e.g.
    static input scale, global scale). Expose those here as well so producers
    do not reach into kernel-specific layer attributes.
    """
    key = kernel.input_quant_key()
    if key is not None:
        layer._input_quant_key = key


def get_input_quant_key(layer: torch.nn.Module) -> QuantKey | None:
    """Return the pre-quantized input key the complete layer can consume."""
    if getattr(layer, "requires_unquantized_input", False):
        return None
    return getattr(layer, "_input_quant_key", None)


def as_quantized_activation(
    x: "torch.Tensor | QuantizedActivation", expected_key: QuantKey | None
) -> "QuantizedActivation | None":
    """Validate and narrow a pre-quantized activation for a consumer kernel.

    Returns the QuantizedActivation when x is one whose key matches the
    kernel's declared expected_key, and None when x is a plain tensor (the
    caller quantizes in-kernel). Raises on a key mismatch so a wrongly routed
    activation fails loudly instead of being silently re-quantized.
    """
    if not isinstance(x, QuantizedActivation):
        return None
    assert x.quant_key == expected_key, (
        f"QuantizedActivation key {x.quant_key} != consumer kernel "
        f"input_quant_key {expected_key}"
    )
    return x


def consumer_quant_fp8_uses_cuda(consumer: torch.nn.Module) -> bool:
    """Whether `consumer`'s FP8 activation quantizer executes on CUDA.

    Safe both during model construction (when `current_vllm_config` is set) and
    during `forward()` (when `current_vllm_config` is unset and `QuantFP8` has
    already resolved its `_forward_method`).
    """
    from vllm.config.vllm import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        return False
    if get_current_vllm_config_or_none() is not None:
        return QuantFP8.enabled()
    qm = getattr(consumer, "quant_method", None)
    for attr in ("quant_fp8", "fp8_linear", "w8a8_linear", "kernel"):
        obj = getattr(qm, attr, None)
        if obj is None:
            continue
        qop = (
            obj
            if hasattr(obj, "_forward_method") and hasattr(obj, "forward_native")
            else getattr(obj, "quant_fp8", None)
        )
        if (
            qop is not None
            and hasattr(qop, "_forward_method")
            and hasattr(qop, "forward_native")
        ):
            return qop._forward_method != qop.forward_native
    return True
