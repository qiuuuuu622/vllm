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

from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs

if TYPE_CHECKING:
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )


def _in_cudagraph_capture_or_warmup() -> bool:
    from vllm.forward_context import in_cudagraph_capture_or_warmup

    return bool(in_cudagraph_capture_or_warmup())

_SCALING_TYPE: Any = getattr(torch.nn.functional, "ScalingType", None)
_SWIZZLE_TYPE: Any = getattr(torch.nn.functional, "SwizzleType", None)
_E8M0_DTYPE: torch.dtype | None = getattr(torch, "float8_e8m0fnu", None)
_ATEN_SCALED_MM_V2: Any = getattr(torch.ops.aten, "_scaled_mm_v2", None)
_ATEN_SCALED_MM_V2_OUT: Any = (
    getattr(_ATEN_SCALED_MM_V2, "out", None) if _ATEN_SCALED_MM_V2 is not None else None
)
_CUBLAS_MXFP8_MIN_N = 128


def _cublas_mxfp8_ops_available() -> bool:
    return (
        _E8M0_DTYPE is not None
        and _SCALING_TYPE is not None
        and _SWIZZLE_TYPE is not None
        and _ATEN_SCALED_MM_V2_OUT is not None
        and hasattr(_SCALING_TYPE, "BlockWise1x32")
        and hasattr(_SWIZZLE_TYPE, "SWIZZLE_32_4_4")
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


def _cublas_mxfp8_cutlass_weight_views(
    layer: torch.nn.Module | None,
) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Validate and extract zero-copy ``(w_val, w_sf_e8m0, n, k)`` from a
    ``FlashInferCutlassMxfp8LinearKernel`` layer whose ``weight_scale`` is
    already in 1D ``F8_128x4`` (``SWIZZLE_32_4_4``) layout."""
    if (
        layer is None
        or not _cublas_mxfp8_ops_available()
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "reduce_results", False)
        or getattr(layer, "gather_output", False)
        or getattr(layer, "requires_unquantized_input", False)
        or not getattr(layer, "input_is_parallel", True)
    ):
        return None

    qm = getattr(layer, "quant_method", None)
    kernel = getattr(qm, "kernel", None)
    if kernel is None:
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

    fmt = getattr(qm, "fmt", None)
    if fmt is not None:
        from vllm.model_executor.layers.quantization.modelopt import FormatScheme

        if type(fmt).apply is not FormatScheme.apply:
            return None

    weight = getattr(layer, "weight", None)
    weight_scale = getattr(layer, "weight_scale", None)
    n_out = getattr(layer, "output_size_per_partition", None)
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(weight_scale, torch.Tensor)
        or n_out is None
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != MXFP8_VALUE_DTYPE
        or not weight.is_contiguous()
        or (weight.data_ptr() % 16) != 0
        or not weight_scale.is_cuda
        or weight_scale.ndim != 1
        or weight_scale.dtype not in (MXFP8_SCALE_DTYPE, _E8M0_DTYPE)
        or not weight_scale.is_contiguous()
    ):
        return None

    n, k = int(weight.shape[0]), int(weight.shape[1])
    if (
        n != int(n_out)
        or n < _CUBLAS_MXFP8_MIN_N
        or (n % 16) != 0
        or k < 128
        or (k % 128) != 0
    ):
        return None

    expected_scale_bytes = ((n + 127) // 128) * (k // 128) * 512
    if int(weight_scale.numel()) != expected_scale_bytes:
        return None

    assert _E8M0_DTYPE is not None
    return weight, weight_scale.view(_E8M0_DTYPE), n, k


def supports_cublas_mxfp8_cutlass_linear(layer: torch.nn.Module | None) -> bool:
    """Whether ``layer`` is a ``FlashInferCutlassMxfp8LinearKernel`` linear
    eligible for zero-copy non-persistent cuBLASLt ``aten._scaled_mm_v2.out``."""
    return _cublas_mxfp8_cutlass_weight_views(layer) is not None


def supports_cublas_mxfp8_overlap_linear(layer: torch.nn.Module | None) -> bool:
    """Whether ``layer`` can execute via non-persistent cuBLASLt MXFP8 during
    deferred ``C(last)`` overlap (either ``FlashInferCutlassMxfp8LinearKernel``
    or ``B12xMxfp8LinearKernel``)."""
    if (
        layer is None
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "reduce_results", False)
        or getattr(layer, "gather_output", False)
        or getattr(layer, "requires_unquantized_input", False)
        or not getattr(layer, "input_is_parallel", True)
    ):
        return False
    if supports_cublas_mxfp8_cutlass_linear(layer):
        return True
    return getattr(layer, "b12x_mxfp8_packed_weight", None) is not None


def apply_cublas_mxfp8_cutlass_linear_out(
    layer: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    out: torch.Tensor,
) -> bool:
    """Write BF16 MXFP8 linear ``x @ W^T`` directly into pre-allocated ``out``
    using non-persistent cuBLASLt ``aten._scaled_mm_v2.out`` (``SWIZZLE_32_4_4``)
    zero-copy on ``FlashInferCutlassMxfp8LinearKernel`` weights.

    Co-resides on the 156 free SM120 SMs alongside a 32-SM GreenCtx ``C(last)``
    RDMA combine without persistent-kernel CTA serialization. Returns ``False``
    if any guard fails so callers fall back cleanly.
    """
    if (
        torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
        or _in_cudagraph_capture_or_warmup()
    ):
        return False
    views = _cublas_mxfp8_cutlass_weight_views(layer)
    if views is None:
        return False
    w_val, w_sf, n, k = views

    if (
        not out.is_cuda
        or out.ndim != 2
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (out.data_ptr() % 16) != 0
        or int(out.shape[1]) != n
    ):
        return False
    m = int(out.shape[0])
    if m < 16 or (m % 16) != 0:
        return False

    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        MXFP8_VALUE_DTYPE,
        mxfp8_e4m3_quantize,
        swizzle_mxfp8_scale,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    m_tiles = (m + 127) // 128
    k_tiles = k // 128
    expected_a_sf_bytes = m_tiles * k_tiles * 512
    assert _E8M0_DTYPE is not None

    if isinstance(x, QuantizedActivation):
        if x.quant_key != kMxfp8Dynamic or x.orig_dtype != torch.bfloat16:
            return False
        a_val = x.data.view(-1, k) if x.data.ndim != 2 else x.data
        if (
            not a_val.is_cuda
            or a_val.dtype != MXFP8_VALUE_DTYPE
            or tuple(a_val.shape) != (m, k)
            or not a_val.is_contiguous()
            or (a_val.data_ptr() % 16) != 0
        ):
            return False
        scale = x.scale
        if (
            not isinstance(scale, torch.Tensor)
            or not scale.is_cuda
            or scale.element_size() != 1
            or not scale.is_contiguous()
        ):
            return False
        if scale.ndim == 1 and int(scale.numel()) == expected_a_sf_bytes:
            a_sf = scale.view(_E8M0_DTYPE)
        elif scale.ndim == 5 and tuple(scale.shape) == (m_tiles, k_tiles, 32, 4, 4):
            a_sf = scale.view(-1).view(_E8M0_DTYPE)
        elif scale.ndim == 2 and tuple(scale.shape) == (m, k // MXFP8_BLOCK_SIZE):
            a_sf = swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(_E8M0_DTYPE)
        else:
            return False
    elif isinstance(x, torch.Tensor):
        if (
            not x.is_cuda
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or tuple(x.shape) != (m, k)
            or not x.is_contiguous()
            or (x.data_ptr() % 16) != 0
        ):
            return False
        a_val, a_sf_raw = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
        if (
            not a_val.is_contiguous()
            or (a_val.data_ptr() % 16) != 0
            or a_sf_raw.ndim != 1
            or int(a_sf_raw.numel()) != expected_a_sf_bytes
            or a_sf_raw.element_size() != 1
            or not a_sf_raw.is_contiguous()
        ):
            return False
        a_sf = a_sf_raw.view(_E8M0_DTYPE)
    else:
        return False

    assert _ATEN_SCALED_MM_V2_OUT is not None
    assert _SCALING_TYPE is not None and _SWIZZLE_TYPE is not None
    _ATEN_SCALED_MM_V2_OUT(
        a_val,
        w_val.t(),
        [a_sf],
        [_SCALING_TYPE.BlockWise1x32.value],
        [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
        [w_sf],
        [_SCALING_TYPE.BlockWise1x32.value],
        [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
        None,
        torch.bfloat16,
        [],
        False,
        out=out,
    )
    return True


def apply_cublas_mxfp8_overlap_out(
    layer: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    out: torch.Tensor,
) -> bool:
    """Opt-in non-persistent cuBLASLt MXFP8 direct-out projection for
    ``C(last)``-concurrent deferred-combine GEMMs (both
    ``FlashInferCutlassMxfp8LinearKernel`` and ``B12xMxfp8LinearKernel``),
    gated by ``VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8=1``."""
    if (
        not getattr(envs, "VLLM_SM120_DEFER_COMBINE_CUBLAS_MXFP8", False)
        or torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
        or _in_cudagraph_capture_or_warmup()
    ):
        return False
    if apply_cublas_mxfp8_cutlass_linear_out(layer, x, out):
        return True
    if (
        getattr(layer, "bias", None) is None
        and not getattr(layer, "reduce_results", False)
        and not getattr(layer, "gather_output", False)
        and not getattr(layer, "requires_unquantized_input", False)
        and getattr(layer, "b12x_mxfp8_packed_weight", None) is not None
    ):
        try:
            from vllm.model_executor.kernels.linear.mxfp8.b12x import (
                apply_cublas_mxfp8_packed_linear_out,
            )
        except ImportError:
            return False
        return bool(apply_cublas_mxfp8_packed_linear_out(layer, x, out))
    return False
