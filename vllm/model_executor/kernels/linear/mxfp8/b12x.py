# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.utils import is_weights_pre_processed, replace_parameter
from vllm.platforms import current_platform
from vllm.utils.b12x import B12xWarmupUnit, reuse_packed_weight_storage
from vllm.utils.b12x import (
    get_b12x_mxfp8_linear as _import_b12x_mxfp8,
)
from vllm.utils.torch_utils import current_stream

from ..decode_gemv import (
    SM12X_DECODE_GEMV,
    apply_decode_gemv,
    attach_decode_gemv,
    restore_decode_gemv,
)
from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

_B12X_PACKED_BUFFER_PREFIX = "_b12x_mxfp8_packed_"
_B12X_PACKED_META_BUFFER = "_b12x_mxfp8_packed_meta"
_TEMPLATE_DIM = 128
_PACKED_WEIGHT_TEMPLATE_CACHE: dict[tuple[int, torch.device], Any] = {}


def _is_json_scalar(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_scalar(item) for item in value)
    return False


def _collect_packed_fields(
    obj: Any,
    tensors: dict[str, torch.Tensor],
    scalars: dict[str, Any],
    prefix: str = "",
) -> None:
    if not is_dataclass(obj):
        return
    for field in fields(obj):
        path = f"{prefix}__{field.name}" if prefix else field.name
        value = getattr(obj, field.name)
        if isinstance(value, torch.Tensor):
            tensors[path] = value
        elif is_dataclass(value):
            _collect_packed_fields(value, tensors, scalars, path)
        elif _is_json_scalar(value):
            scalars[path] = value


@dataclass(frozen=True, slots=True)
class _PackedNodeSpec:
    cls: type[Any]
    fields: tuple[tuple[str, Any], ...]


def _extract_node_spec(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return None
    if is_dataclass(obj):
        return _PackedNodeSpec(
            cls=type(obj),
            fields=tuple(
                (field.name, _extract_node_spec(getattr(obj, field.name)))
                for field in fields(obj)
            ),
        )
    return obj


def _get_packed_weight_template(mxfp8: Any, device: torch.device) -> _PackedNodeSpec:
    key = (id(mxfp8), device)
    template = _PACKED_WEIGHT_TEMPLATE_CACHE.get(key)
    if template is not None:
        return template
    dummy_weight = torch.zeros(
        (_TEMPLATE_DIM, _TEMPLATE_DIM), dtype=MXFP8_VALUE_DTYPE, device=device
    )
    dummy_scale = torch.zeros(
        (_TEMPLATE_DIM, _TEMPLATE_DIM // MXFP8_BLOCK_SIZE),
        dtype=MXFP8_SCALE_DTYPE,
        device=device,
    )
    sample = mxfp8.pack_weight(dummy_weight, dummy_scale)
    template = _extract_node_spec(sample)
    if not isinstance(template, _PackedNodeSpec):
        raise RuntimeError(
            "b12x.gemm.mxfp8_linear.pack_weight must return a dataclass to "
            "reconstruct pre-processed weights"
        )
    _PACKED_WEIGHT_TEMPLATE_CACHE[key] = template
    return template


def _register_packed_weight_buffers(layer: torch.nn.Module, packed_weight: Any) -> None:
    tensors: dict[str, torch.Tensor] = {}
    scalars: dict[str, Any] = {}
    _collect_packed_fields(packed_weight, tensors, scalars)
    for name in list(layer._buffers):
        if name == _B12X_PACKED_META_BUFFER or name.startswith(
            _B12X_PACKED_BUFFER_PREFIX
        ):
            layer._buffers.pop(name, None)
    if not tensors:
        return
    for path, tensor in tensors.items():
        layer.register_buffer(
            f"{_B12X_PACKED_BUFFER_PREFIX}{path}", tensor, persistent=False
        )
    if scalars:
        encoded = json.dumps(scalars, sort_keys=True).encode("utf-8")
        meta = torch.tensor(list(encoded), dtype=torch.uint8, device="cpu")
        layer.register_buffer(_B12X_PACKED_META_BUFFER, meta, persistent=False)


def _rebuild_packed_node(
    spec: _PackedNodeSpec,
    buffers: dict[str, torch.Tensor],
    meta: dict[str, Any],
    prefix: str = "",
) -> Any:
    kwargs: dict[str, Any] = {}
    for field_name, default_value in spec.fields:
        path = f"{prefix}__{field_name}" if prefix else field_name
        if path in buffers:
            kwargs[field_name] = buffers[path]
        elif isinstance(default_value, _PackedNodeSpec):
            kwargs[field_name] = _rebuild_packed_node(
                default_value, buffers, meta, path
            )
        elif path in meta:
            value = meta[path]
            if isinstance(default_value, tuple) and isinstance(value, list):
                value = tuple(value)
            kwargs[field_name] = value
        else:
            kwargs[field_name] = default_value
    return spec.cls(**kwargs)


def _rebuild_packed_weight_from_buffers(layer: torch.nn.Module, mxfp8: Any) -> Any:
    buffers = {
        name.removeprefix(_B12X_PACKED_BUFFER_PREFIX): tensor
        for name, tensor in layer._buffers.items()
        if tensor is not None
        and name != _B12X_PACKED_META_BUFFER
        and name.startswith(_B12X_PACKED_BUFFER_PREFIX)
    }
    if not buffers:
        raise RuntimeError(
            "Pre-processed b12x MXFP8 layer is missing packed weight buffers"
        )
    meta: dict[str, Any] = {}
    meta_buf = layer._buffers.get(_B12X_PACKED_META_BUFFER)
    if meta_buf is not None and meta_buf.numel() > 0:
        meta = json.loads(bytes(meta_buf.cpu().tolist()).decode("utf-8"))
    device = next(iter(buffers.values())).device
    template = _get_packed_weight_template(mxfp8, device)
    return _rebuild_packed_node(template, buffers, meta)


def _make_padded_k_weight(packed_weight: Any) -> Any | None:
    """Zero-copy view of `packed_weight` whose `in_features` equals
    `padded_in_features`, so callers providing pre-zero-padded activations skip
    `b12x`'s per-call `_pad_k` zero-fill and copy."""
    if not is_dataclass(packed_weight) or isinstance(packed_weight, type):
        return None
    in_features = getattr(packed_weight, "in_features", None)
    padded_in_features = getattr(packed_weight, "padded_in_features", None)
    if (
        isinstance(in_features, int)
        and isinstance(padded_in_features, int)
        and padded_in_features > in_features
    ):
        return replace(packed_weight, in_features=padded_in_features)
    return None


_CUBLAS_MXFP8_MIN_M = 4096
_CUBLAS_MXFP8_MIN_N = 128
_CUBLAS_MXFP8_MAX_N = 16384

_F_SCALED_MM: Any = getattr(torch.nn.functional, "scaled_mm", None)
_SCALING_TYPE: Any = getattr(torch.nn.functional, "ScalingType", None)
_SWIZZLE_TYPE: Any = getattr(torch.nn.functional, "SwizzleType", None)
_E8M0_DTYPE: torch.dtype | None = getattr(torch, "float8_e8m0fnu", None)
_CUBLAS_MXFP8_AVAILABLE = (
    _F_SCALED_MM is not None
    and _SCALING_TYPE is not None
    and _SWIZZLE_TYPE is not None
    and _E8M0_DTYPE is not None
    and hasattr(_SCALING_TYPE, "BlockWise1x32")
    and hasattr(_SWIZZLE_TYPE, "SWIZZLE_32_4_4")
)

_B12X_QUANT_PROBED = False
_B12X_EMPTY_ROWS_FN: Any = None
_B12X_QUANT_ROWS_FN: Any = None


def _get_b12x_row_quantizers() -> tuple[Any, Any]:
    global _B12X_QUANT_PROBED, _B12X_EMPTY_ROWS_FN, _B12X_QUANT_ROWS_FN
    if not _B12X_QUANT_PROBED:
        _B12X_QUANT_PROBED = True
        try:
            from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
            from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm

            _B12X_EMPTY_ROWS_FN = empty_mxfp8_rows_for_dense_gemm
            _B12X_QUANT_ROWS_FN = quantize_mxfp8_rows_cute
        except Exception:
            _B12X_EMPTY_ROWS_FN = None
            _B12X_QUANT_ROWS_FN = None
    return _B12X_EMPTY_ROWS_FN, _B12X_QUANT_ROWS_FN


def _get_cublas_mxfp8_weight_views(
    layer: torch.nn.Module,
    packed_weight: Any,
    m: int,
    k: int,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not _CUBLAS_MXFP8_AVAILABLE
        or _E8M0_DTYPE is None
        or torch.compiler.is_compiling()
        or bias is not None
        or out_dtype != torch.bfloat16
        or envs.VLLM_BATCH_INVARIANT
    ):
        return None
    if m < _CUBLAS_MXFP8_MIN_M or (m % 16) != 0 or (k % 128) != 0:
        return None
    n = getattr(packed_weight, "out_features", None)
    in_features = getattr(packed_weight, "in_features", None)
    padded_in_features = getattr(packed_weight, "padded_in_features", None)
    if (
        not isinstance(n, int)
        or n < _CUBLAS_MXFP8_MIN_N
        or n > _CUBLAS_MXFP8_MAX_N
        or (n % 16) != 0
        or in_features != k
        or padded_in_features != k
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    pw_id = id(packed_weight)
    cached = getattr(layer, "_cublas_mxfp8_weight_cache", None)
    if cached is not None and cached[0] == pw_id:
        return cached[1], cached[2]

    weight_obj = getattr(packed_weight, "weight", None)
    if weight_obj is None:
        return None
    w_val = getattr(weight_obj, "values", None)
    scale_mma = getattr(weight_obj, "scale_mma", None)
    if not isinstance(w_val, torch.Tensor) or not isinstance(scale_mma, torch.Tensor):
        return None
    if (
        not w_val.is_cuda
        or w_val.ndim != 2
        or w_val.shape != (n, k)
        or w_val.dtype != MXFP8_VALUE_DTYPE
        or not w_val.is_contiguous()
        or (w_val.data_ptr() % 16) != 0
    ):
        return None
    expected_smma_shape = (32, 4, (n + 127) // 128, 4, k // 128, 1)
    if (
        not scale_mma.is_cuda
        or scale_mma.ndim != 6
        or scale_mma.shape != expected_smma_shape
    ):
        return None
    perm = scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not perm.is_contiguous():
        return None
    w_sf = perm.view(-1).view(_E8M0_DTYPE)
    setattr(layer, "_cublas_mxfp8_weight_cache", (pw_id, w_val, w_sf))
    return w_val, w_sf


def _try_cublas_mxfp8_packed(
    layer: torch.nn.Module,
    input_2d: torch.Tensor,
    packed_weight: Any,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    if (
        _E8M0_DTYPE is None
        or not input_2d.is_cuda
        or input_2d.dtype != torch.bfloat16
        or not input_2d.is_contiguous()
        or (input_2d.data_ptr() % 16) != 0
    ):
        return None
    m, k = int(input_2d.shape[0]), int(input_2d.shape[1])
    w_views = _get_cublas_mxfp8_weight_views(
        layer, packed_weight, m, k, input_2d.dtype, bias
    )
    if w_views is None:
        return None
    empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
    if empty_rows_fn is None or quant_rows_fn is None:
        return None

    rows = empty_rows_fn(m, k, device=input_2d.device)
    quant_rows_fn(
        input_2d, rows.values, rows.scale_rows, rows.scale_mma, expected_m=m
    )
    a_val = rows.values
    if a_val.ndim == 3 and a_val.shape[2] == 1:
        a_val = a_val.squeeze(-1)
    if (
        a_val.ndim != 2
        or a_val.shape != (m, k)
        or not a_val.is_contiguous()
        or (a_val.data_ptr() % 16) != 0
    ):
        return None
    expected_a_smma = (32, 4, (m + 127) // 128, 4, k // 128, 1)
    if rows.scale_mma.ndim != 6 or rows.scale_mma.shape != expected_a_smma:
        return None
    a_perm = rows.scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not a_perm.is_contiguous():
        return None
    a_sf = a_perm.view(-1).view(_E8M0_DTYPE)
    w_val, w_sf = w_views
    return _F_SCALED_MM(
        a_val,
        w_val.t(),
        scale_a=a_sf,
        scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
        scale_b=w_sf,
        scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
        swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )


def _try_cublas_mxfp8_prequantized(
    layer: torch.nn.Module,
    x: QuantizedActivation,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    a_val = x.data
    if (
        _E8M0_DTYPE is None
        or not a_val.is_cuda
        or a_val.dtype != MXFP8_VALUE_DTYPE
        or not a_val.is_contiguous()
        or (a_val.data_ptr() % 16) != 0
    ):
        return None
    m, k = int(a_val.shape[0]), int(a_val.shape[1])
    packed_weight = layer.b12x_mxfp8_packed_weight
    w_views = _get_cublas_mxfp8_weight_views(
        layer, packed_weight, m, k, x.orig_dtype, bias
    )
    if w_views is None:
        return None

    scale = x.scale
    if not isinstance(scale, torch.Tensor) or not scale.is_cuda:
        return None
    m_tiles = (m + 127) // 128
    k_tiles = k // 128
    if (
        scale.ndim == 5
        and scale.shape == (m_tiles, k_tiles, 32, 4, 4)
        and scale.is_contiguous()
    ):
        a_sf = scale.view(-1).view(_E8M0_DTYPE)
    elif scale.ndim == 2 and scale.shape == (m, k // MXFP8_BLOCK_SIZE):
        a_sf = swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(_E8M0_DTYPE)
    else:
        return None

    w_val, w_sf = w_views
    return _F_SCALED_MM(
        a_val,
        w_val.t(),
        scale_a=a_sf,
        scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
        scale_b=w_sf,
        scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
        swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        output_dtype=x.orig_dtype,
    )


_ATEN_SCALED_MM_V2 = getattr(torch.ops.aten, "_scaled_mm_v2", None)
_ATEN_SCALED_MM_V2_OUT = (
    getattr(_ATEN_SCALED_MM_V2, "out", None)
    if _ATEN_SCALED_MM_V2 is not None
    else None
)


def apply_cublas_mxfp8_packed_linear_out(
    layer: torch.nn.Module,
    x: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Write BF16 MXFP8 linear `x @ W^T` directly into pre-allocated `out`
    using non-persistent cuBLASLt `aten._scaled_mm_v2.out`.

    Unlike 188-CTA persistent `b12x.mm`, cuBLASLt tile grids co-execute cleanly
    on the 156 free SMs while a 32-SM GreenCtx RDMA combine runs concurrently.
    Allows wide `N` (e.g. `wq_b` `N=32768`). Returns False if any guard fails.
    """
    if (
        not _CUBLAS_MXFP8_AVAILABLE
        or _E8M0_DTYPE is None
        or _SCALING_TYPE is None
        or _SWIZZLE_TYPE is None
        or _ATEN_SCALED_MM_V2_OUT is None
        or torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
    ):
        return False
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or (x.data_ptr() % 16) != 0
        or not out.is_cuda
        or out.ndim != 2
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (out.data_ptr() % 16) != 0
    ):
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(out.shape[1])
    if (
        int(out.shape[0]) != m
        or m < 16
        or (m % 16) != 0
        or (k % 128) != 0
        or n < _CUBLAS_MXFP8_MIN_N
        or (n % 16) != 0
    ):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False

    packed_weight = getattr(layer, "b12x_mxfp8_packed_weight", None)
    if packed_weight is None:
        return False
    if (
        getattr(packed_weight, "out_features", None) != n
        or getattr(packed_weight, "in_features", None) != k
        or getattr(packed_weight, "padded_in_features", None) != k
    ):
        return False

    pw_id = id(packed_weight)
    cached = getattr(layer, "_cublas_mxfp8_weight_cache", None)
    if cached is not None and cached[0] == pw_id:
        w_val, w_sf = cached[1], cached[2]
    else:
        weight_obj = getattr(packed_weight, "weight", None)
        if weight_obj is None:
            return False
        w_val = getattr(weight_obj, "values", None)
        scale_mma = getattr(weight_obj, "scale_mma", None)
        if not isinstance(w_val, torch.Tensor) or not isinstance(
            scale_mma, torch.Tensor
        ):
            return False
        if (
            not w_val.is_cuda
            or w_val.ndim != 2
            or w_val.shape != (n, k)
            or w_val.dtype != MXFP8_VALUE_DTYPE
            or not w_val.is_contiguous()
            or (w_val.data_ptr() % 16) != 0
        ):
            return False
        expected_smma_shape = (32, 4, (n + 127) // 128, 4, k // 128, 1)
        if (
            not scale_mma.is_cuda
            or scale_mma.ndim != 6
            or scale_mma.shape != expected_smma_shape
        ):
            return False
        perm = scale_mma.permute(5, 2, 4, 0, 1, 3)
        if not perm.is_contiguous():
            return False
        w_sf = perm.view(-1).view(_E8M0_DTYPE)
        setattr(layer, "_cublas_mxfp8_weight_cache", (pw_id, w_val, w_sf))

    empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
    if empty_rows_fn is None or quant_rows_fn is None:
        return False

    rows = empty_rows_fn(m, k, device=x.device)
    quant_rows_fn(x, rows.values, rows.scale_rows, rows.scale_mma, expected_m=m)
    a_val = rows.values
    if a_val.ndim == 3 and a_val.shape[2] == 1:
        a_val = a_val.squeeze(-1)
    if (
        a_val.ndim != 2
        or a_val.shape != (m, k)
        or not a_val.is_contiguous()
        or (a_val.data_ptr() % 16) != 0
    ):
        return False
    expected_a_smma = (32, 4, (m + 127) // 128, 4, k // 128, 1)
    if rows.scale_mma.ndim != 6 or rows.scale_mma.shape != expected_a_smma:
        return False
    a_perm = rows.scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not a_perm.is_contiguous():
        return False
    a_sf = a_perm.view(-1).view(_E8M0_DTYPE)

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


def _apply_b12x_mxfp8_packed_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    packed_weight = layer.b12x_mxfp8_packed_weight
    padded_k_weight = getattr(layer, "b12x_mxfp8_padded_k_weight", None)

    input_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if padded_k_weight is not None and input_2d.shape[-1] == int(
        padded_k_weight.in_features
    ):
        packed_weight = padded_k_weight
    output_shape = [*x.shape[:-1], int(packed_weight.out_features)]

    cublas_out = _try_cublas_mxfp8_packed(layer, input_2d, packed_weight, bias)
    if cublas_out is not None:
        return cublas_out.view(*output_shape)

    mxfp8 = _import_b12x_mxfp8()
    assert mxfp8 is not None
    output = mxfp8.mm(
        input_2d,
        packed_weight,
        bias=bias,
        expected_m=max(1, int(input_2d.shape[0])),
    )
    return output.view(*output_shape)


def _apply_b12x_mxfp8_prequantized_linear(
    layer: torch.nn.Module,
    x: QuantizedActivation,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    assert x.quant_key == kMxfp8Dynamic and x.data.ndim == 2
    cublas_out = _try_cublas_mxfp8_prequantized(layer, x, bias)
    if cublas_out is not None:
        return cublas_out
    mxfp8 = _import_b12x_mxfp8()
    assert mxfp8 is not None
    return mxfp8.mm(
        (x.data, x.scale),
        layer.b12x_mxfp8_packed_weight,
        bias=bias,
        expected_m=max(1, int(x.data.shape[0])),
        out_dtype=x.orig_dtype,
    )


class B12xMxfp8LinearKernel(Mxfp8LinearKernel):
    """ModelOpt MXFP8 linear through the native b12x SM120 dense GEMM path,
    with decode steps of a few rows on the FP8 GEMV (`decode_gemv.py`).

    It also takes MXFP8 rows a producer quantized (`kMxfp8Dynamic`, UE8M0
    scales compact `[M, K / 32]` or F8_128x4-swizzled) without advertising the
    key: producers that write other scale layouts target only the kernels
    that declare it. A producer sets `layer.prequantized_input` so the warm-up
    compiles the GEMM of such rows too."""

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls,
        compute_capability: int | None = None,
    ) -> tuple[bool, str | None]:
        del compute_capability
        if not current_platform.is_cuda():
            return False, "b12x MXFP8 kernels are only available on CUDA"
        if not current_platform.is_device_capability_family(120):
            return False, "b12x MXFP8 kernels require a Blackwell 12x device"
        mxfp8 = _import_b12x_mxfp8()
        if mxfp8 is None:
            return False, "The b12x backend requires flashinfer-python>=0.7.2"
        if not mxfp8.is_supported():
            return False, "b12x.gemm.mxfp8_linear is not supported"
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        del c
        return True, None

    def restore_pre_processed_weights(self, layer: torch.nn.Module) -> None:
        mxfp8 = _import_b12x_mxfp8()
        assert mxfp8 is not None
        layer.b12x_mxfp8_packed_weight = _rebuild_packed_weight_from_buffers(
            layer, mxfp8
        )
        layer.b12x_mxfp8_padded_k_weight = _make_padded_k_weight(
            layer.b12x_mxfp8_packed_weight
        )
        restore_decode_gemv(
            layer,
            SM12X_DECODE_GEMV,
            _apply_b12x_mxfp8_packed_linear,
        )
        layer.b12x_warmup_provider = self

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if is_weights_pre_processed():
            self.restore_pre_processed_weights(layer)
            return

        weight = layer.weight.data
        assert weight.dtype == MXFP8_VALUE_DTYPE, (
            f"b12x MXFP8 requires {MXFP8_VALUE_DTYPE}, got {weight.dtype}"
        )
        assert weight.ndim == 2, f"b12x MXFP8 weight must be 2D, got {weight.ndim}D"
        assert hasattr(layer, "weight_scale"), "b12x MXFP8 linear requires weight_scale"

        out_features, in_features = map(int, weight.shape)
        assert in_features % MXFP8_BLOCK_SIZE == 0, (
            "b12x MXFP8 requires input features divisible by "
            f"{MXFP8_BLOCK_SIZE}, got {in_features}"
        )
        weight_scale = layer.weight_scale.data
        assert weight_scale.dtype == MXFP8_SCALE_DTYPE, (
            f"b12x MXFP8 requires {MXFP8_SCALE_DTYPE} weight_scale, "
            f"got {weight_scale.dtype}"
        )
        assert weight_scale.ndim == 2, (
            f"b12x MXFP8 weight_scale must be 2D, got {weight_scale.ndim}D"
        )

        attach_decode_gemv(
            layer,
            weight,
            weight_scale,
            SM12X_DECODE_GEMV,
            _apply_b12x_mxfp8_packed_linear,
        )
        mxfp8 = _import_b12x_mxfp8()
        assert mxfp8 is not None
        scale_k = in_features // MXFP8_BLOCK_SIZE
        packed_weight = mxfp8.pack_weight(
            weight[:out_features, :in_features].detach(),
            weight_scale[:out_features, :scale_k].detach(),
        )
        layer.b12x_mxfp8_packed_weight = reuse_packed_weight_storage(
            getattr(layer, "b12x_mxfp8_packed_weight", None),
            packed_weight,
        )
        layer.b12x_mxfp8_padded_k_weight = _make_padded_k_weight(
            layer.b12x_mxfp8_packed_weight
        )
        _register_packed_weight_buffers(layer, layer.b12x_mxfp8_packed_weight)
        replace_parameter(layer, "weight", weight.new_empty((0,)))
        replace_parameter(layer, "weight_scale", weight_scale.new_empty((0,)))
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        packed_weight = layer.b12x_mxfp8_packed_weight
        padded_k_weight = getattr(layer, "b12x_mxfp8_padded_k_weight", None)
        device = torch.device(packed_weight.weight.values.device)

        prequantized = getattr(layer, "prequantized_input", False)
        in_features = int(packed_weight.in_features)

        def compile() -> None:
            mxfp8 = _import_b12x_mxfp8()
            assert mxfp8 is not None
            for tokens in token_counts:
                source = torch.zeros(
                    (tokens, in_features), dtype=output_dtype, device=device
                )
                mxfp8.mm(
                    source,
                    packed_weight,
                    expected_m=max(1, int(tokens)),
                    stream=current_stream().cuda_stream,
                )
                if padded_k_weight is not None:
                    padded_source = torch.zeros(
                        (tokens, int(padded_k_weight.in_features)),
                        dtype=output_dtype,
                        device=device,
                    )
                    mxfp8.mm(
                        padded_source,
                        padded_k_weight,
                        expected_m=max(1, int(tokens)),
                        stream=current_stream().cuda_stream,
                    )
                if prequantized:
                    mxfp8.mm(
                        (
                            source.to(MXFP8_VALUE_DTYPE),
                            torch.zeros(
                                (tokens, in_features // MXFP8_BLOCK_SIZE),
                                dtype=torch.uint8,
                                device=device,
                            ),
                        ),
                        packed_weight,
                        expected_m=max(1, int(tokens)),
                        out_dtype=output_dtype,
                        stream=current_stream().cuda_stream,
                    )

        return B12xWarmupUnit(
            name="MXFP8",
            key=(
                type(self),
                device,
                int(packed_weight.in_features),
                int(packed_weight.padded_in_features),
                int(packed_weight.out_features),
                output_dtype,
                prequantized,
            ),
            compile=compile,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(x, QuantizedActivation):
            return _apply_b12x_mxfp8_prequantized_linear(layer, x, bias)
        if bias is None and (out := apply_decode_gemv(layer, x)) is not None:
            return out
        return _apply_b12x_mxfp8_packed_linear(layer, x, bias)


from .b12x_bmm import B12xMxfp8BmmLinearKernel as B12xMxfp8BmmLinearKernel  # noqa: E402, F401
