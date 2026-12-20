# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared SM12x pre-quantized F8_128x4 swizzled MXFP8 linear fusion helpers.

Preserves the exact ``B12xMxfp8LinearKernel`` checks when
``VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE`` is off (default), and opts
``FlashInferCutlassMxfp8LinearKernel`` layers into pre-quantized swizzled
MXFP8 activation consumption and zero-copy ``out=`` projection writes when
explicitly enabled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs

if TYPE_CHECKING:
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )


def swizzled_mxfp8_in_features(
    linear: torch.nn.Module | None,
    *,
    allow_flashinfer_cutlass: bool | None = None,
) -> int | None:
    """Return unpadded ``K`` (multiple of 128) if ``linear`` can directly
    consume ``QuantizedActivation(kMxfp8Dynamic)`` with 1D ``F8_128x4``
    swizzled UE8M0 scales, or ``None`` otherwise.

    - ``B12xMxfp8LinearKernel``: exact original packed-weight contract
      (unchanged regardless of ``VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE``).
    - ``FlashInferCutlassMxfp8LinearKernel``: allowed only when
      ``VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=1`` (or explicit
      ``allow_flashinfer_cutlass=True``) and all shape, bias, quantization key,
      and 1D swizzled weight-scale invariants hold.
    """
    if (
        linear is None
        or getattr(linear, "bias", None) is not None
        or getattr(linear, "requires_unquantized_input", False)
    ):
        return None

    kernel = getattr(getattr(linear, "quant_method", None), "kernel", None)
    if kernel is None:
        return None

    from vllm.model_executor.kernels.linear.mxfp8.b12x import (
        B12xMxfp8LinearKernel,
    )

    if type(kernel) is B12xMxfp8LinearKernel:
        packed = getattr(linear, "b12x_mxfp8_packed_weight", None)
        if packed is None:
            return None
        in_feat = int(getattr(packed, "in_features", 0))
        padded_in = int(getattr(packed, "padded_in_features", 0))
        if in_feat > 0 and in_feat == padded_in and in_feat % 128 == 0:
            return in_feat
        return None

    enabled = (
        envs.VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE
        if allow_flashinfer_cutlass is None
        else bool(allow_flashinfer_cutlass)
    )
    if not enabled:
        return None

    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutlassMxfp8LinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_SCALE_DTYPE,
        MXFP8_VALUE_DTYPE,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    if type(kernel) is not FlashInferCutlassMxfp8LinearKernel:
        return None
    if kernel.input_quant_key() != kMxfp8Dynamic:
        return None

    weight = getattr(linear, "weight", None)
    weight_scale = getattr(linear, "weight_scale", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(weight_scale, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype != MXFP8_VALUE_DTYPE
        or weight_scale.ndim != 1
        or weight_scale.dtype != MXFP8_SCALE_DTYPE
    ):
        return None

    padded_n, in_feat = int(weight.shape[0]), int(weight.shape[1])
    if padded_n <= 0 or in_feat <= 0 or in_feat % 128 != 0:
        return None

    cfg = getattr(kernel, "config", None)
    if cfg is not None:
        cfg_shape = getattr(cfg, "weight_shape", None)
        if cfg_shape is not None and int(cfg_shape[1]) != in_feat:
            return None

    expected_scale_bytes = ((padded_n + 127) // 128) * (in_feat // 128) * 512
    if int(weight_scale.numel()) != expected_scale_bytes:
        return None
    return in_feat


def run_flashinfer_cutlass_mxfp8_out(
    layer: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    out: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> bool:
    """Execute ``FlashInferCutlassMxfp8LinearKernel`` directly into ``out``
    (zero copy when ``padded_n == output_size_per_partition`` and ``out`` is
    contiguous).

    Returns ``True`` if written in place into ``out``, or ``False`` so callers
    can fall back to ``out.copy_(layer(x)[0])``.
    """
    if (
        not envs.VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE
        or bias is not None
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "reduce_results", False)
        or getattr(layer, "gather_output", False)
        or getattr(layer, "requires_unquantized_input", False)
        or not getattr(layer, "input_is_parallel", True)
    ):
        return False

    qm = getattr(layer, "quant_method", None)
    kernel = getattr(qm, "kernel", None)
    if kernel is None:
        return False

    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutlassMxfp8LinearKernel,
    )

    if type(kernel) is not FlashInferCutlassMxfp8LinearKernel:
        return False

    fmt = getattr(qm, "fmt", None)
    if fmt is not None:
        from vllm.model_executor.layers.quantization.modelopt import FormatScheme

        if type(fmt).apply is not FormatScheme.apply:
            return False

    weight = getattr(layer, "weight", None)
    n_out = getattr(layer, "output_size_per_partition", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or n_out is None
        or int(weight.shape[0]) != int(n_out)
    ):
        return False

    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )

    if isinstance(x, QuantizedActivation):
        if x.quant_key != kernel.input_quant_key():
            return False
        x_shape = x.orig_shape
        out_dtype = x.orig_dtype
        x_device = x.data.device
    elif isinstance(x, torch.Tensor):
        x_shape = x.shape
        out_dtype = getattr(layer, "params_dtype", x.dtype)
        x_device = x.device
    else:
        return False

    expected_shape = (*x_shape[:-1], int(n_out))
    if (
        not out.is_contiguous()
        or tuple(out.shape) != tuple(expected_shape)
        or out.dtype != out_dtype
        or out.device != x_device
    ):
        return False

    kernel.apply_weights(layer, x, bias=None, out=out)
    return True
