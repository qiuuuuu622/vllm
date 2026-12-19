# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import inspect
import json
import typing
import weakref
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any

import torch

import vllm.envs as envs
from vllm.forward_context import in_cudagraph_capture_or_warmup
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


_CUBLAS_MXFP8_MIN_M = 1024
_CUBLAS_MXFP8_MIN_N = 128
_CUBLAS_MXFP8_MAX_N = 16384
_CUBLAS_MXFP8_WIDE_N_MAX = 32768

_B12X_DENSE_GEMM_MOD_PROBED = False
_B12X_DENSE_GEMM_MOD: Any = None


def _get_b12x_dense_gemm_mod() -> Any:
    global _B12X_DENSE_GEMM_MOD_PROBED, _B12X_DENSE_GEMM_MOD
    if not _B12X_DENSE_GEMM_MOD_PROBED:
        _B12X_DENSE_GEMM_MOD_PROBED = True
        try:
            from b12x._lib import dense_gemm as _mod

            _B12X_DENSE_GEMM_MOD = _mod
        except Exception:
            try:
                from flashinfer.experimental.b12x._lib import dense_gemm as _mod

                _B12X_DENSE_GEMM_MOD = _mod
            except Exception:
                _B12X_DENSE_GEMM_MOD = None
    return _B12X_DENSE_GEMM_MOD


def _prefill_wq_b_mode() -> str:
    """Return Prefill `wq_b` optimization mode (default ``"off"``).

    - ``"rope"`` (`VLLM_PREFILL_WQ_B_MODE=1|rope`): fused b12x `(128,128,64)`
      swizzle-16 + in-SMEM Q-RoPE64 epilogue + KV-only insert (non-Engram
      layers) AND raises cuBLASLt wide-N cap to 32768 (fixing L1/L14 Engram).
    - ``"cublas"`` (`VLLM_PREFILL_WQ_B_MODE=cublas`): raises cuBLASLt wide-N
      cap to 32768 (zero-risk floor for L1/L14).
    - ``"l2_stripe"`` (`VLLM_PREFILL_WQ_B_MODE=l2_stripe` or
      `VLLM_PREFILL_WQ_B_L2_STRIPE=1`): L2-striped cuBLASLt `wq_b` +
      immediate in-place Q-RoPE64 per 128-row-aligned stripe + KV-only insert.
    """
    raw = envs.VLLM_PREFILL_WQ_B_MODE.lower()
    if raw in ("1", "true", "yes", "on", "rope", "epilogue_rope"):
        return "rope"
    if raw in ("cublas", "wide_n"):
        return "cublas"
    if raw in ("l2_stripe", "stripe"):
        return "l2_stripe"
    l2_raw = envs.VLLM_PREFILL_WQ_B_L2_STRIPE
    if l2_raw and l2_raw not in ("0", "false", "no", "off"):
        return "l2_stripe"
    return "off"


def _prefill_wq_b_l2_stripe_rows() -> int:
    raw = envs.VLLM_PREFILL_WQ_B_L2_STRIPE_ROWS
    try:
        rows = int(raw)
    except ValueError:
        rows = 1024
    return max(128, (rows // 128) * 128)


def _cublas_unaligned_m_enabled() -> bool:
    # OPT14C_CUBLAS_M_ALIGN: allow cuBLASLt MXFP8 on unaligned M % 16 != 0 via zero-copy padding/tiling.
    return envs.VLLM_MXFP8_CUBLAS_UNALIGNED_M


def _cublas_in_cudagraph_enabled() -> bool:
    # Allow warmed and cached cuBLASLt MXFP8 GEMMs & post-GEMM quant kernels
    # inside Piecewise CUDA Graph capture.
    return envs.VLLM_MXFP8_CUBLAS_IN_CUDAGRAPH


def _cuda_device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    return torch.accelerator.current_device_index() if device.type == "cuda" else 0


def _m16_zeropad_enabled() -> bool:
    # VLLM_MXFP8_CUBLAS_M16_ZEROPAD: eliminate cuBLASLt MXFP8 unaligned-M tail splits via localized
    # m_pad = (m + 15) & ~15 zero-padding at producers + [:m] output slice.
    return _cublas_unaligned_m_enabled() and envs.VLLM_MXFP8_CUBLAS_M16_ZEROPAD


def _m16_zeropad_min_tokens() -> int:
    """Minimum M for producer-side OPT16 M16 zero-padding on dense cuBLASLt linears.

    Matches `_CUBLAS_MXFP8_MIN_M = 1024` when `VLLM_PREFILL_POST_GEMM_QUANT=1`
    (closing the 1024 <= M < 4096 unaligned-M split gap), preserving 4096 when OFF.
    """
    return _CUBLAS_MXFP8_MIN_M if envs.VLLM_PREFILL_POST_GEMM_QUANT else 4096


def _m16_zeropad_bmm_min_tokens() -> int:
    """Minimum M for producer-side OPT16 M16 zero-padding on grouped `wo_a` inputs.

    Matches `VLLM_PREFILL_WO_A_PLAN=1` (`tokens >= 2048`) when
    `VLLM_PREFILL_POST_GEMM_QUANT=1`, preserving 4096 when OFF.
    """
    return 2048 if envs.VLLM_PREFILL_POST_GEMM_QUANT else 4096


def _fill_swizzled_scale_pad_rows(
    scale_phys_u8: torch.Tensor, m: int, m_pad: int
) -> None:
    """Set swizzled UE8M0 scales for padded rows `[m, m_pad)` to 127 (1.0).

    `scale_phys_u8` has shape `[..., m_tiles, k_tiles, 32, 4, 4]` (uint8).
    Since `16 | 32` and `m_pad = (m + 15) & ~15`, all rows in `[m, m_pad)` fall
    in the last 128-row tile, share `row4 = (m & 127) >> 5`, and occupy one
    contiguous `row32` slice `[r32_start:r32_end)`.
    """
    if m_pad <= m:
        return
    rem = m & 127
    r4 = rem >> 5
    r32_start = rem & 31
    r32_end = r32_start + (m_pad - m)
    scale_phys_u8[..., -1, :, r32_start:r32_end, r4, :].fill_(127)


def _attach_m16_padded_2d(
    view: torch.Tensor,
    padded: torch.Tensor,
    *,
    scales_clean: bool = False,
) -> None:
    """Tag logical `[m, k]` view with its zero-padded `[m_pad, k]` buffer."""
    try:
        setattr(view, "_m16_padded", padded)
        if scales_clean:
            setattr(view, "_m16_scales_clean", True)
    except (AttributeError, TypeError):
        pass


def _get_m16_padded_2d(tensor: torch.Tensor, m_pad: int, k: int) -> torch.Tensor | None:
    padded = getattr(tensor, "_m16_padded", None)
    if (
        isinstance(padded, torch.Tensor)
        and padded.is_cuda
        and padded.dtype == tensor.dtype
        and padded.device == tensor.device
        and padded.ndim == 2
        and padded.shape == (m_pad, k)
        and padded.is_contiguous()
        and padded.data_ptr() == tensor.data_ptr()
        and (padded.data_ptr() % 16) == 0
    ):
        return padded
    return None


def _attach_m16_padded_out(
    out_view: torch.Tensor,
    out_padded: torch.Tensor,
) -> None:
    """Tag logical `[m, n]` output view with its `[m_pad, n]` backing buffer."""
    try:
        setattr(out_view, "_m16_padded_out", out_padded)
    except (AttributeError, TypeError):
        pass


def _get_m16_padded_out(out: torch.Tensor, m_pad: int, n: int) -> torch.Tensor | None:
    padded = getattr(out, "_m16_padded_out", None)
    if (
        isinstance(padded, torch.Tensor)
        and padded.is_cuda
        and padded.dtype == out.dtype
        and padded.device == out.device
        and padded.ndim == 2
        and padded.shape == (m_pad, n)
        and padded.is_contiguous()
        and padded.data_ptr() == out.data_ptr()
        and (padded.data_ptr() % 16) == 0
    ):
        return padded
    return None


def _attach_m16_grouped_meta(
    values: torch.Tensor,
    logical_m: int,
    *,
    scales_clean: bool = False,
) -> None:
    """Tag padded `[m_pad, k, g]` grouped MXFP8 values with logical row count."""
    try:
        setattr(values, "_m16_logical_m", int(logical_m))
        if scales_clean:
            setattr(values, "_m16_scales_clean", True)
    except (AttributeError, TypeError):
        pass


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
_CUBLAS_MXFP8_WARMED_DEVICES: set[int] = set()

_B12X_QUANT_PROBED = False
_B12X_EMPTY_ROWS_FN: Any = None
_B12X_QUANT_ROWS_FN: Any = None
_B12X_QUANT_NONE_SCALE_ROWS_SUPPORT: weakref.WeakKeyDictionary[Any, bool] = (
    weakref.WeakKeyDictionary()
)


def _quant_rows_supports_none_scale_rows(quant_rows_fn: Any) -> bool:
    """Whether `quant_rows_fn` accepts `scale_rows=None` to skip dead-store
    row-major scale writes when only `scale_mma` is consumed."""
    if quant_rows_fn is None:
        return False
    try:
        cached = _B12X_QUANT_NONE_SCALE_ROWS_SUPPORT.get(quant_rows_fn)
        if cached is not None:
            return cached
    except TypeError:
        cached = None
    supported = False
    try:
        mod = inspect.getmodule(quant_rows_fn)
        compiled_helper = (
            getattr(mod, "_get_compiled_mxfp8_rows_quant", None)
            if mod is not None
            else None
        )
        if callable(compiled_helper):
            supported = (
                "write_scale_rows" in inspect.signature(compiled_helper).parameters
            )
        else:
            param = inspect.signature(quant_rows_fn).parameters.get("scale_rows")
            if param is not None and param.annotation is not inspect.Parameter.empty:
                ann = param.annotation
                if isinstance(ann, str):
                    supported = "None" in ann
                else:
                    supported = type(None) in typing.get_args(ann)
    except (TypeError, ValueError):
        supported = False
    with contextlib.suppress(TypeError):
        _B12X_QUANT_NONE_SCALE_ROWS_SUPPORT[quant_rows_fn] = supported
    return supported


def _dense_gemm_scale_rows_arg(quant_rows_fn: Any, rows: Any) -> Any:
    """Return `None` when `quant_rows_fn` supports skipping dead-store
    `scale_rows` writes, else fall back to `rows.scale_rows`."""
    return (
        None
        if _quant_rows_supports_none_scale_rows(quant_rows_fn)
        else rows.scale_rows
    )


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
    if (
        m < _CUBLAS_MXFP8_MIN_M
        or ((m % 16) != 0 and not _cublas_unaligned_m_enabled())
        or (k % 128) != 0
    ):
        return None
    n = getattr(packed_weight, "out_features", None)
    in_features = getattr(packed_weight, "in_features", None)
    padded_in_features = getattr(packed_weight, "padded_in_features", None)
    max_n = (
        _CUBLAS_MXFP8_WIDE_N_MAX
        if _prefill_wq_b_mode() != "off"
        else _CUBLAS_MXFP8_MAX_N
    )
    if (
        not isinstance(n, int)
        or n < _CUBLAS_MXFP8_MIN_N
        or n > max_n
        or (n % 16) != 0
        or in_features != k
        or padded_in_features != k
    ):
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    pw_id = id(packed_weight)
    cached = getattr(layer, "_cublas_mxfp8_weight_cache", None)
    if cached is not None and cached[0] == pw_id:
        if capturing:
            if not _cublas_in_cudagraph_enabled():
                return None
            if (
                _cuda_device_index(cached[1].device)
                not in _CUBLAS_MXFP8_WARMED_DEVICES
            ):
                return None
        return cached[1], cached[2]
    if capturing:
        return None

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
        or input_2d.ndim != 2
        or input_2d.stride(1) != 1
        or (input_2d.data_ptr() % 16) != 0
    ):
        return None
    m, k = int(input_2d.shape[0]), int(input_2d.shape[1])
    w_views = _get_cublas_mxfp8_weight_views(
        layer, packed_weight, m, k, input_2d.dtype, bias
    )
    if w_views is None:
        return None
    m_pad = (m + 15) & ~15
    capturing = torch.cuda.is_current_stream_capturing()
    dev_idx = _cuda_device_index(input_2d.device)
    if envs.VLLM_PREFILL_POST_GEMM_QUANT and not torch.compiler.is_compiling():
        from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
            is_quantize_mxfp8_rows_swizzled_warmed,
            quantize_mxfp8_rows_swizzled,
        )

        stride_ok_for_capture = (int(input_2d.stride(0)) % 8) == 0
        if not capturing or (
            _cublas_in_cudagraph_enabled()
            and stride_ok_for_capture
            and is_quantize_mxfp8_rows_swizzled_warmed(input_2d.device, k)
        ):
            a_val, scales_u8 = quantize_mxfp8_rows_swizzled(input_2d, m_pad=m_pad)
            if (a_val.data_ptr() % 16) != 0:
                return None
            a_sf = scales_u8.view(_E8M0_DTYPE)
            w_val, w_sf = w_views
            out = _F_SCALED_MM(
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
            if not capturing:
                _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
            return out[:m] if m_pad != m else out

    if not input_2d.is_contiguous():
        input_2d = input_2d.contiguous()

    empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
    if empty_rows_fn is None or quant_rows_fn is None:
        return None

    rows = empty_rows_fn(m_pad, k, device=input_2d.device)
    a_val = rows.values
    if a_val.ndim == 3 and a_val.shape[2] == 1:
        a_val = a_val.squeeze(-1)
    if (
        a_val.ndim != 2
        or a_val.shape != (m_pad, k)
        or not a_val.is_contiguous()
        or (a_val.data_ptr() % 16) != 0
    ):
        return None
    quant_rows_fn(
        input_2d,
        rows.values,
        _dense_gemm_scale_rows_arg(quant_rows_fn, rows),
        rows.scale_mma,
        expected_m=m,
    )
    if m_pad > m:
        a_val[m:].zero_()
    expected_a_smma = (32, 4, (m_pad + 127) // 128, 4, k // 128, 1)
    if rows.scale_mma.ndim != 6 or rows.scale_mma.shape != expected_a_smma:
        return None
    a_perm = rows.scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not a_perm.is_contiguous():
        return None
    a_sf = a_perm.view(-1).view(_E8M0_DTYPE)
    w_val, w_sf = w_views
    out = _F_SCALED_MM(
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
    if not capturing:
        _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
    return out[:m] if m_pad != m else out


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
    padded_k_weight = getattr(layer, "b12x_mxfp8_padded_k_weight", None)
    if (
        envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K
        and padded_k_weight is not None
        and k == int(padded_k_weight.in_features)
    ):
        packed_weight = padded_k_weight
    w_views = _get_cublas_mxfp8_weight_views(
        layer, packed_weight, m, k, x.orig_dtype, bias
    )
    if w_views is None:
        return None

    scale = x.scale
    if not isinstance(scale, torch.Tensor) or not scale.is_cuda:
        return None
    # VLLM_PREFILL_QUANT_FUSION: accept 1D F8_128x4 swizzled scales zero-copy
    # alongside 5D `(m_tiles, k_tiles, 32, 4, 4)` and 2D compact scales.
    m_tiles = (m + 127) // 128
    k_tiles = k // 128
    is_1d_swiz = (
        scale.ndim == 1
        and scale.numel() == m_tiles * k_tiles * 512
        and scale.element_size() == 1
        and scale.is_contiguous()
    )
    if is_1d_swiz:
        scale = scale.view(m_tiles, k_tiles, 32, 4, 4)
    is_5d = (
        scale.ndim == 5
        and scale.shape == (m_tiles, k_tiles, 32, 4, 4)
        and scale.is_contiguous()
    )
    is_2d = scale.ndim == 2 and scale.shape == (m, k // MXFP8_BLOCK_SIZE)
    if not (is_5d or is_2d):
        return None

    w_val, w_sf = w_views
    capturing = torch.cuda.is_current_stream_capturing()
    dev_idx = _cuda_device_index(a_val.device)
    if (m % 16) == 0:
        a_sf = (
            scale.view(-1).view(_E8M0_DTYPE)
            if is_5d
            else swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(_E8M0_DTYPE)
        )
        out = _F_SCALED_MM(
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
        if not capturing:
            _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
        return out

    if _m16_zeropad_enabled():
        m_pad = (m + 15) & ~15
        a_padded = _get_m16_padded_2d(a_val, m_pad, k)
        if a_padded is not None:
            if is_5d:
                if not getattr(a_val, "_m16_scales_clean", False):
                    _fill_swizzled_scale_pad_rows(scale.view(torch.uint8), m, m_pad)
                a_sf = scale.view(-1).view(_E8M0_DTYPE)
            else:
                a_sf = swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(
                    _E8M0_DTYPE
                )
            out = _F_SCALED_MM(
                a_padded,
                w_val.t(),
                scale_a=a_sf,
                scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
                scale_b=w_sf,
                scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
                swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
                swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
                output_dtype=x.orig_dtype,
            )
            if not capturing:
                _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
            return out[:m]

    # Unaligned M % 16 != 0: zero-copy 128-row tile split on outer m_tiles axis.
    if _ATEN_SCALED_MM_V2_OUT is None or _SCALING_TYPE is None or _SWIZZLE_TYPE is None:
        return None
    head_tiles = m // 128
    head = head_tiles * 128
    tail = m - head
    tail_pad = (tail + 15) & ~15
    n = int(w_val.shape[0])
    out = torch.empty((m, n), dtype=x.orig_dtype, device=a_val.device)
    if (out.data_ptr() % 16) != 0:
        return None
    scale_5d = (
        scale
        if is_5d
        else swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(
            m_tiles, k_tiles, 32, 4, 4
        )
    )
    if head > 0:
        head_sf = scale_5d[:head_tiles].view(-1).view(_E8M0_DTYPE)
        _ATEN_SCALED_MM_V2_OUT(
            a_val[:head],
            w_val.t(),
            [head_sf],
            [_SCALING_TYPE.BlockWise1x32.value],
            [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
            [w_sf],
            [_SCALING_TYPE.BlockWise1x32.value],
            [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
            None,
            x.orig_dtype,
            [],
            False,
            out=out[:head],
        )
    if tail > 0:
        a_tail = torch.zeros((tail_pad, k), dtype=a_val.dtype, device=a_val.device)
        a_tail[:tail].copy_(a_val[head:])
        tail_sf = scale_5d[head_tiles:].view(-1).view(_E8M0_DTYPE)
        tail_out = _F_SCALED_MM(
            a_tail,
            w_val.t(),
            scale_a=tail_sf,
            scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
            scale_b=w_sf,
            scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
            swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
            swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
            output_dtype=x.orig_dtype,
        )
        out[head:].copy_(tail_out[:tail])
    if not capturing:
        _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
    return out


def run_b12x_mxfp8_prequantized_out(
    layer: torch.nn.Module,
    x: QuantizedActivation,
    out: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> bool:
    """Execute prequantized cuBLASLt MXFP8 linear directly into ``out`` (zero copy).

    Returns ``True`` if executed in place into ``out``, or ``False`` when the
    shape/alignment/kernel prerequisites are not met so callers can fall back to
    ``out.copy_(layer(x)[0])``.
    """
    if (
        bias is not None
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "reduce_results", False)
        or getattr(layer, "gather_output", False)
        or x.quant_key != kMxfp8Dynamic
        or _ATEN_SCALED_MM_V2_OUT is None
        or _SCALING_TYPE is None
        or _SWIZZLE_TYPE is None
        or _E8M0_DTYPE is None
    ):
        return False
    a_val = x.data
    if (
        not a_val.is_cuda
        or a_val.ndim != 2
        or a_val.dtype != MXFP8_VALUE_DTYPE
        or not a_val.is_contiguous()
        or (a_val.data_ptr() % 16) != 0
        or not out.is_cuda
        or out.ndim != 2
        or out.dtype != x.orig_dtype
        or not out.is_contiguous()
        or (out.data_ptr() % 16) != 0
    ):
        return False
    m, k = int(a_val.shape[0]), int(a_val.shape[1])
    if m <= 0 or (k % 128) != 0:
        return False
    a_exec = a_val
    out_exec = out
    m_pad = m
    if (m % 16) != 0:
        if in_cudagraph_capture_or_warmup() or not _m16_zeropad_enabled():
            return False
        m_pad = (m + 15) & ~15
        a_pad = _get_m16_padded_2d(a_val, m_pad, k)
        out_pad = _get_m16_padded_out(out, m_pad, int(out.shape[1]))
        if a_pad is None or out_pad is None:
            return False
        a_exec = a_pad
        out_exec = out_pad
    packed_weight = getattr(layer, "b12x_mxfp8_packed_weight", None)
    if packed_weight is None:
        return False
    padded_k_weight = getattr(layer, "b12x_mxfp8_padded_k_weight", None)
    if (
        envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K
        and padded_k_weight is not None
        and k == int(padded_k_weight.in_features)
    ):
        packed_weight = padded_k_weight
    w_views = _get_cublas_mxfp8_weight_views(
        layer, packed_weight, m, k, x.orig_dtype, None
    )
    if w_views is None:
        return False
    w_val, w_sf = w_views
    if tuple(out.shape) != (m, int(w_val.shape[0])):
        return False

    scale = x.scale
    if (
        not isinstance(scale, torch.Tensor)
        or not scale.is_cuda
        or scale.device != a_val.device
    ):
        return False
    m_tiles = (m + 127) // 128
    k_tiles = k // 128
    if (
        scale.ndim == 1
        and scale.numel() == m_tiles * k_tiles * 512
        and scale.element_size() == 1
        and scale.is_contiguous()
    ):
        if m_pad > m and not getattr(a_val, "_m16_scales_clean", False):
            _fill_swizzled_scale_pad_rows(
                scale.view(torch.uint8).view(m_tiles, k_tiles, 32, 4, 4), m, m_pad
            )
        a_sf = scale.view(_E8M0_DTYPE)
    elif (
        scale.ndim == 5
        and scale.shape == (m_tiles, k_tiles, 32, 4, 4)
        and scale.element_size() == 1
        and scale.is_contiguous()
    ):
        if m_pad > m and not getattr(a_val, "_m16_scales_clean", False):
            _fill_swizzled_scale_pad_rows(scale.view(torch.uint8), m, m_pad)
        a_sf = scale.view(-1).view(_E8M0_DTYPE)
    elif scale.ndim == 2 and scale.shape == (m, k // MXFP8_BLOCK_SIZE):
        a_sf = swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(_E8M0_DTYPE)
    else:
        return False

    _ATEN_SCALED_MM_V2_OUT(
        a_exec,
        w_val.t(),
        [a_sf],
        [_SCALING_TYPE.BlockWise1x32.value],
        [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
        [w_sf],
        [_SCALING_TYPE.BlockWise1x32.value],
        [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
        None,
        x.orig_dtype,
        [],
        False,
        out=out_exec,
    )
    if not torch.cuda.is_current_stream_capturing():
        _CUBLAS_MXFP8_WARMED_DEVICES.add(_cuda_device_index(a_val.device))
    return True


_SHARED_STRIPE_MIN_M = 9216
_SHARED_STRIPE_ROWS = 5888


def try_l2_striped_gate_up_silu_mxfp8(
    gate_up_proj: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    *,
    clamped: bool = False,
    limit: float = 0.0,
    alpha: float = 1.0,
    beta: float = 0.0,
    situ: bool = False,
    situ_beta: float = 1.0,
    situ_linear_beta: float | None = None,
    padded_width: int = 0,
    stripe_rows: int = _SHARED_STRIPE_ROWS,
) -> QuantizedActivation | None:
    """D26-B: L2-hot 2-stripe cuBLASLt `gate_up_proj` + `silu_and_mul_mxfp8`.

    When `M >= 9216` (e.g. 5P `M = 11040 / 11151`), the `[M, 4608]` BF16
    `gate_up` intermediate (~102 MB) overflows SM120's 128 MiB L2 cache and
    spills to GDDR7 before `silu_and_mul_mxfp8` reads it back. Running two
    128-row-aligned stripes (`stripe_rows = 5888`, ~54 MB BF16 per stripe)
    into a reusable BF16 scratch buffer keeps `gate_up` 100% L2-resident
    with 0-ULP bit-exact output and lower 600W TDP energy (`mJ/step`).
    Returns `None` if any guard fails so callers fall back cleanly.
    """
    if (
        not _CUBLAS_MXFP8_AVAILABLE
        or _E8M0_DTYPE is None
        or _SCALING_TYPE is None
        or _SWIZZLE_TYPE is None
        or _ATEN_SCALED_MM_V2_OUT is None
        or torch.compiler.is_compiling()
        or envs.VLLM_BATCH_INVARIANT
        or getattr(gate_up_proj, "bias", None) is not None
        or getattr(gate_up_proj, "requires_unquantized_input", False)
        or getattr(gate_up_proj, "gather_output", False)
    ):
        return None
    if stripe_rows <= 0 or (stripe_rows % 128) != 0:
        return None
    packed_weight = getattr(gate_up_proj, "b12x_mxfp8_packed_weight", None)
    if packed_weight is None:
        return None

    if isinstance(x, QuantizedActivation):
        is_prequant = True
        x_tensor = x.data
    else:
        is_prequant = False
        x_tensor = x
    if (
        not isinstance(x_tensor, torch.Tensor)
        or not x_tensor.is_cuda
        or x_tensor.ndim != 2
        or not x_tensor.is_contiguous()
        or (x_tensor.data_ptr() % 16) != 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    m, k = int(x_tensor.shape[0]), int(x_tensor.shape[1])
    if m < _SHARED_STRIPE_MIN_M or m <= stripe_rows or (k % 128) != 0:
        return None
    unaligned_m = (m % 16) != 0
    if unaligned_m and not _m16_zeropad_enabled():
        return None

    w_views = _get_cublas_mxfp8_weight_views(
        gate_up_proj, packed_weight, stripe_rows, k, torch.bfloat16, None
    )
    if w_views is None:
        return None
    w_val, w_sf = w_views
    n2 = int(w_val.shape[0])
    if (n2 % 64) != 0:
        return None
    n = n2 // 2
    padded_n = int(padded_width) if padded_width > 0 else n
    if (n % 32) != 0 or padded_n < n or (padded_n % 128) != 0:
        return None

    m_pad = ((m + 15) & ~15) if unaligned_m else m
    m_tiles = (m_pad + 127) // 128
    k_tiles_in = k // 128
    k_tiles_out = padded_n // 128

    if is_prequant:
        assert isinstance(x, QuantizedActivation)
        if (
            x.quant_key != kMxfp8Dynamic
            or x.orig_dtype != torch.bfloat16
            or x_tensor.dtype != MXFP8_VALUE_DTYPE
            or not isinstance(x.scale, torch.Tensor)
            or not x.scale.is_cuda
            or not x.scale.is_contiguous()
            or x.scale.element_size() != 1
        ):
            return None
        scale = x.scale
        if scale.ndim == 1 and scale.numel() == m_tiles * k_tiles_in * 512:
            a_sf_5d = scale.view(m_tiles, k_tiles_in, 32, 4, 4)
        elif scale.ndim == 5 and scale.shape == (m_tiles, k_tiles_in, 32, 4, 4):
            a_sf_5d = scale
        else:
            return None
        if m_pad > m:
            a_full = _get_m16_padded_2d(x_tensor, m_pad, k)
            if a_full is None:
                return None
            if not getattr(x_tensor, "_m16_scales_clean", False):
                _fill_swizzled_scale_pad_rows(a_sf_5d.view(torch.uint8), m, m_pad)
        else:
            a_full = x_tensor
    else:
        if x_tensor.dtype != torch.bfloat16:
            return None
        from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
            quantize_mxfp8_rows_swizzled,
        )

        a_full, a_sf_u8 = quantize_mxfp8_rows_swizzled(x_tensor, m_pad=m_pad)
        if (a_full.data_ptr() % 16) != 0:
            return None
        a_sf_5d = a_sf_u8.view(m_tiles, k_tiles_in, 32, 4, 4)

    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        _silu_and_mul_mxfp8_swizzled_kernel,
        _situ_and_mul_mxfp8_swizzled_kernel,
    )

    device = x_tensor.device
    scratch_gu = torch.empty((stripe_rows, n2), dtype=torch.bfloat16, device=device)
    codes_full = torch.empty((m_pad, padded_n), dtype=MXFP8_VALUE_DTYPE, device=device)
    scales_u8 = torch.empty(
        (m_tiles * k_tiles_out * 512,), dtype=torch.uint8, device=device
    )
    if (scratch_gu.data_ptr() % 16) != 0 or (codes_full.data_ptr() % 16) != 0:
        return None

    w_t = w_val.t()
    scaling_type = [_SCALING_TYPE.BlockWise1x32.value]
    swizzle_type = [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value]
    for s0 in range(0, m, stripe_rows):
        s1 = min(m, s0 + stripe_rows)
        sm = s1 - s0
        sm_pad = ((sm + 15) & ~15) if (sm % 16) != 0 else sm
        st0 = s0 // 128
        st1 = (s1 + 127) // 128
        sm_tiles = st1 - st0
        gu_s = scratch_gu[:sm_pad]
        sf_in_s = a_sf_5d[st0:st1].view(-1).view(_E8M0_DTYPE)
        _ATEN_SCALED_MM_V2_OUT(
            a_full[s0 : s0 + sm_pad],
            w_t,
            [sf_in_s],
            scaling_type,
            swizzle_type,
            [w_sf],
            scaling_type,
            swizzle_type,
            None,
            torch.bfloat16,
            [],
            False,
            out=gu_s,
        )
        gu_stride = int(gu_s.stride(0))
        gu_align8 = (
            gu_stride >= 0 and (gu_stride % 8) == 0 and (gu_s.data_ptr() % 16) == 0
        )
        if situ:
            has_linear_beta = situ_linear_beta is not None
            _situ_and_mul_mxfp8_swizzled_kernel[(sm_tiles * 16, k_tiles_out)](
                gu_s,
                codes_full[s0 : s0 + sm_pad].view(torch.uint8),
                scales_u8[st0 * k_tiles_out * 512 : st1 * k_tiles_out * 512],
                sm,
                sm_pad,
                gu_stride // 8 if gu_align8 else gu_stride,
                N=n,
                PADDED_N=padded_n,
                K_TILES=k_tiles_out,
                BETA=float(situ_beta),
                HAS_LINEAR_BETA=has_linear_beta,
                LINEAR_BETA=float(situ_linear_beta) if has_linear_beta else 1.0,
                BLOCK_M=8,
                STRIDE_ALIGN8=gu_align8,
                num_warps=4,
            )
        else:
            _silu_and_mul_mxfp8_swizzled_kernel[(sm_tiles * 16, k_tiles_out)](
                gu_s,
                codes_full[s0 : s0 + sm_pad].view(torch.uint8),
                scales_u8[st0 * k_tiles_out * 512 : st1 * k_tiles_out * 512],
                sm,
                sm_pad,
                gu_stride // 8 if gu_align8 else gu_stride,
                N=n,
                PADDED_N=padded_n,
                K_TILES=k_tiles_out,
                CLAMPED=clamped,
                LIMIT=float(limit),
                ALPHA=float(alpha),
                BETA=float(beta),
                BLOCK_M=8,
                STRIDE_ALIGN8=gu_align8,
                num_warps=4,
            )

    _CUBLAS_MXFP8_WARMED_DEVICES.add(_cuda_device_index(device))
    if m_pad > m:
        codes = codes_full[:m]
        _attach_m16_padded_2d(codes, codes_full, scales_clean=True)
    else:
        codes = codes_full
    return QuantizedActivation(
        data=codes,
        scale=scales_u8,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((m, padded_n)),
        quant_key=kMxfp8Dynamic,
    )


_ATEN_SCALED_MM_V2 = getattr(torch.ops.aten, "_scaled_mm_v2", None)
_ATEN_SCALED_MM_V2_OUT = (
    getattr(_ATEN_SCALED_MM_V2, "out", None) if _ATEN_SCALED_MM_V2 is not None else None
)


def apply_cublas_mxfp8_packed_linear_out(
    layer: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    out: torch.Tensor,
    *,
    allow_capture: bool = False,
) -> bool:
    """Write BF16 MXFP8 linear `x @ W^T` directly into pre-allocated `out`
    using non-persistent cuBLASLt `aten._scaled_mm_v2.out`.

    Supports both BF16 `x` (quantized via `b12x`) and pre-quantized
    `QuantizedActivation` (`kMxfp8Dynamic`, 1D/5D `F8_128x4` swizzled or 2D
    compact scales). Returns False if any guard fails.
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
    if isinstance(x, QuantizedActivation):
        is_prequant = True
        if x.quant_key != kMxfp8Dynamic:
            return False
        x_tensor = x.data
    else:
        is_prequant = False
        x_tensor = x
    if (
        not x_tensor.is_cuda
        or x_tensor.ndim != 2
        or (
            x_tensor.dtype != MXFP8_VALUE_DTYPE
            if is_prequant
            else x_tensor.dtype != torch.bfloat16
        )
        or not x_tensor.is_contiguous()
        or (x_tensor.data_ptr() % 16) != 0
        or not out.is_cuda
        or out.ndim != 2
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (out.data_ptr() % 16) != 0
    ):
        return False
    m, k = int(x_tensor.shape[0]), int(x_tensor.shape[1])
    n = int(out.shape[1])
    if (
        int(out.shape[0]) != m
        or m < 16
        or ((m % 16) != 0 and not _cublas_unaligned_m_enabled())
        or (k % 128) != 0
        or n < _CUBLAS_MXFP8_MIN_N
        or (n % 16) != 0
    ):
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    dev_idx = _cuda_device_index(x_tensor.device)
    if capturing and (not allow_capture or dev_idx not in _CUBLAS_MXFP8_WARMED_DEVICES):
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

    if is_prequant:
        assert isinstance(x, QuantizedActivation)
        scale = x.scale
        if not isinstance(scale, torch.Tensor) or not scale.is_cuda:
            return False
        m_tiles = (m + 127) // 128
        k_tiles = k // 128
        if (
            scale.ndim == 1
            and scale.numel() == m_tiles * k_tiles * 512
            and scale.element_size() == 1
            and scale.is_contiguous()
        ):
            scale_5d = scale.view(m_tiles, k_tiles, 32, 4, 4)
            is_swiz = True
        elif (
            scale.ndim == 5
            and scale.shape == (m_tiles, k_tiles, 32, 4, 4)
            and scale.is_contiguous()
        ):
            scale_5d = scale
            is_swiz = True
        elif scale.ndim == 2 and scale.shape == (m, k // MXFP8_BLOCK_SIZE):
            scale_5d = swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(
                m_tiles, k_tiles, 32, 4, 4
            )
            is_swiz = False
        else:
            return False
        if (m % 16) == 0:
            a_sf = scale_5d.view(-1).view(_E8M0_DTYPE)
            _ATEN_SCALED_MM_V2_OUT(
                x_tensor,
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
            if not capturing:
                _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
            return True
        if not capturing and _m16_zeropad_enabled():
            m_pad = (m + 15) & ~15
            a_pad = _get_m16_padded_2d(x_tensor, m_pad, k)
            out_padded = _get_m16_padded_out(out, m_pad, n)
            if a_pad is not None and out_padded is not None:
                if is_swiz and not getattr(x_tensor, "_m16_scales_clean", False):
                    _fill_swizzled_scale_pad_rows(scale_5d.view(torch.uint8), m, m_pad)
                a_sf_p = scale_5d.view(-1).view(_E8M0_DTYPE)
                _ATEN_SCALED_MM_V2_OUT(
                    a_pad,
                    w_val.t(),
                    [a_sf_p],
                    [_SCALING_TYPE.BlockWise1x32.value],
                    [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                    [w_sf],
                    [_SCALING_TYPE.BlockWise1x32.value],
                    [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                    None,
                    torch.bfloat16,
                    [],
                    False,
                    out=out_padded,
                )
                _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
                return True
        head_tiles = m // 128
        head_128 = head_tiles * 128
        tail_128 = m - head_128
        tail_pad = (tail_128 + 15) & ~15
        if head_128 > 0:
            head_sf = scale_5d[:head_tiles].view(-1).view(_E8M0_DTYPE)
            _ATEN_SCALED_MM_V2_OUT(
                x_tensor[:head_128],
                w_val.t(),
                [head_sf],
                [_SCALING_TYPE.BlockWise1x32.value],
                [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                [w_sf],
                [_SCALING_TYPE.BlockWise1x32.value],
                [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                None,
                torch.bfloat16,
                [],
                False,
                out=out[:head_128],
            )
        if tail_128 > 0:
            a_tail_p = torch.zeros(
                (tail_pad, k), dtype=x_tensor.dtype, device=x_tensor.device
            )
            a_tail_p[:tail_128].copy_(x_tensor[head_128:])
            tail_sf = scale_5d[head_tiles:].view(-1).view(_E8M0_DTYPE)
            tail_res = _F_SCALED_MM(
                a_tail_p,
                w_val.t(),
                scale_a=tail_sf,
                scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
                scale_b=w_sf,
                scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
                swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
                swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )
            out[head_128:].copy_(tail_res[:tail_128])
        if not capturing:
            _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
        return True
    assert isinstance(x, torch.Tensor)
    head = (m // 16) * 16
    tail = m - head
    use_4band = False
    if (
        envs.VLLM_PREFILL_POST_GEMM_QUANT
        and m >= 64
        and not torch.compiler.is_compiling()
    ):
        if not capturing:
            use_4band = True
        elif m >= _CUBLAS_MXFP8_MIN_M and _cublas_in_cudagraph_enabled():
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                is_quantize_mxfp8_rows_swizzled_warmed,
            )

            use_4band = is_quantize_mxfp8_rows_swizzled_warmed(x.device, k)
    if tail == 0:
        if use_4band:
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                quantize_mxfp8_rows_swizzled,
            )

            a_val, scales_u8 = quantize_mxfp8_rows_swizzled(x, m_pad=m)
            if (a_val.data_ptr() % 16) != 0:
                return False
            a_sf = scales_u8.view(_E8M0_DTYPE)
        else:
            empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
            if empty_rows_fn is None or quant_rows_fn is None:
                return False
            rows = empty_rows_fn(m, k, device=x.device)
            quant_rows_fn(
                x,
                rows.values,
                _dense_gemm_scale_rows_arg(quant_rows_fn, rows),
                rows.scale_mma,
                expected_m=m,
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
        if not capturing:
            _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
        return True

    if not torch.cuda.is_current_stream_capturing() and _m16_zeropad_enabled():
        m_pad = (m + 15) & ~15
        out_padded = _get_m16_padded_out(out, m_pad, n)
        if out_padded is not None:
            if use_4band:
                from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                    quantize_mxfp8_rows_swizzled,
                )

                a_pad, scales_u8 = quantize_mxfp8_rows_swizzled(x, m_pad=m_pad)
                if (a_pad.data_ptr() % 16) == 0:
                    _ATEN_SCALED_MM_V2_OUT(
                        a_pad,
                        w_val.t(),
                        [scales_u8.view(_E8M0_DTYPE)],
                        [_SCALING_TYPE.BlockWise1x32.value],
                        [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                        [w_sf],
                        [_SCALING_TYPE.BlockWise1x32.value],
                        [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                        None,
                        torch.bfloat16,
                        [],
                        False,
                        out=out_padded,
                    )
                    _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
                    return True
            empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
            if empty_rows_fn is None or quant_rows_fn is None:
                return False
            rows_p = empty_rows_fn(m_pad, k, device=x.device)
            a_pad = rows_p.values
            if a_pad.ndim == 3 and a_pad.shape[2] == 1:
                a_pad = a_pad.squeeze(-1)
            if (
                a_pad.ndim == 2
                and a_pad.shape == (m_pad, k)
                and a_pad.is_contiguous()
                and (a_pad.data_ptr() % 16) == 0
            ):
                quant_rows_fn(
                    x,
                    rows_p.values,
                    _dense_gemm_scale_rows_arg(quant_rows_fn, rows_p),
                    rows_p.scale_mma,
                    expected_m=m,
                )
                a_pad[m:].zero_()
                expected_p_smma = (32, 4, (m_pad + 127) // 128, 4, k // 128, 1)
                if (
                    rows_p.scale_mma.ndim == 6
                    and rows_p.scale_mma.shape == expected_p_smma
                ):
                    p_perm = rows_p.scale_mma.permute(5, 2, 4, 0, 1, 3)
                    if p_perm.is_contiguous():
                        a_sf_p = p_perm.view(-1).view(_E8M0_DTYPE)
                        _ATEN_SCALED_MM_V2_OUT(
                            a_pad,
                            w_val.t(),
                            [a_sf_p],
                            [_SCALING_TYPE.BlockWise1x32.value],
                            [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                            [w_sf],
                            [_SCALING_TYPE.BlockWise1x32.value],
                            [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
                            None,
                            torch.bfloat16,
                            [],
                            False,
                            out=out_padded,
                        )
                        _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
                        return True

    # Unaligned M % 16 != 0: write aligned head directly into out[:head], and
    # pad only the <= 15 tail rows into a tiny 16-row cuBLASLt launch.
    empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
    if empty_rows_fn is None or quant_rows_fn is None:
        return False
    if head > 0:
        x_head = x[:head]
        if use_4band and head >= _CUBLAS_MXFP8_MIN_M:
            from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
                quantize_mxfp8_rows_swizzled,
            )

            a_head, scales_h_u8 = quantize_mxfp8_rows_swizzled(x_head, m_pad=head)
            if (a_head.data_ptr() % 16) != 0:
                return False
            a_sf_h = scales_h_u8.view(_E8M0_DTYPE)
        else:
            rows_h = empty_rows_fn(head, k, device=x.device)
            quant_rows_fn(
                x_head,
                rows_h.values,
                _dense_gemm_scale_rows_arg(quant_rows_fn, rows_h),
                rows_h.scale_mma,
                expected_m=head,
            )
            a_head = rows_h.values
            if a_head.ndim == 3 and a_head.shape[2] == 1:
                a_head = a_head.squeeze(-1)
            if (
                a_head.ndim != 2
                or a_head.shape != (head, k)
                or not a_head.is_contiguous()
                or (a_head.data_ptr() % 16) != 0
            ):
                return False
            expected_h_smma = (32, 4, (head + 127) // 128, 4, k // 128, 1)
            if rows_h.scale_mma.ndim != 6 or rows_h.scale_mma.shape != expected_h_smma:
                return False
            h_perm = rows_h.scale_mma.permute(5, 2, 4, 0, 1, 3)
            if not h_perm.is_contiguous():
                return False
            a_sf_h = h_perm.view(-1).view(_E8M0_DTYPE)
        _ATEN_SCALED_MM_V2_OUT(
            a_head,
            w_val.t(),
            [a_sf_h],
            [_SCALING_TYPE.BlockWise1x32.value],
            [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
            [w_sf],
            [_SCALING_TYPE.BlockWise1x32.value],
            [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value],
            None,
            torch.bfloat16,
            [],
            False,
            out=out[:head],
        )

    x_tail = x[head:]
    rows_t = empty_rows_fn(16, k, device=x.device)
    a_tail = rows_t.values
    if a_tail.ndim == 3 and a_tail.shape[2] == 1:
        a_tail = a_tail.squeeze(-1)
    if (
        a_tail.ndim != 2
        or a_tail.shape != (16, k)
        or not a_tail.is_contiguous()
        or (a_tail.data_ptr() % 16) != 0
    ):
        return False
    quant_rows_fn(
        x_tail,
        rows_t.values,
        _dense_gemm_scale_rows_arg(quant_rows_fn, rows_t),
        rows_t.scale_mma,
        expected_m=16,
    )
    a_tail[tail:].zero_()
    expected_t_smma = (32, 4, 1, 4, k // 128, 1)
    if rows_t.scale_mma.ndim != 6 or rows_t.scale_mma.shape != expected_t_smma:
        return False
    t_perm = rows_t.scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not t_perm.is_contiguous():
        return False
    a_sf_t = t_perm.view(-1).view(_E8M0_DTYPE)
    tail_out = _F_SCALED_MM(
        a_tail,
        w_val.t(),
        scale_a=a_sf_t,
        scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
        scale_b=w_sf,
        scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
        swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )
    out[head:].copy_(tail_out[:tail])
    if not capturing:
        _CUBLAS_MXFP8_WARMED_DEVICES.add(dev_idx)
    return True


def apply_b12x_mxfp8_wqb_rope_out(
    layer: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    min_m: int = 1024,
) -> bool:
    """Fused Prefill `wq_b` MXFP8 GEMM + in-SMEM GPT-J Q-RoPE64 epilogue.

    Writes rotated BF16 `Q` directly into `out` (`[M, N]`) using b12x
    `(128, 128, 64)` (`swizzle_size=16`, `coprime` SF, `defer_consumer_wait`),
    eliminating the post-GEMM Q-RoPE DRAM read+write pass (`182.7 MB/layer`).
    Returns False if any guard fails so callers fall back cleanly.
    """
    if torch.compiler.is_compiling() or envs.VLLM_BATCH_INVARIANT:
        return False
    dense_mod = _get_b12x_dense_gemm_mod()
    if (
        dense_mod is None
        or not getattr(dense_mod, "_prefill_wq_b_rope_supported", lambda: False)()
    ):
        return False
    if isinstance(x, QuantizedActivation):
        is_prequant = True
        if x.quant_key != kMxfp8Dynamic:
            return False
        x_tensor = x.data
    else:
        is_prequant = False
        x_tensor = x
    if (
        not isinstance(x_tensor, torch.Tensor)
        or not x_tensor.is_cuda
        or x_tensor.ndim != 2
        or (
            x_tensor.dtype != MXFP8_VALUE_DTYPE
            if is_prequant
            else x_tensor.dtype != torch.bfloat16
        )
        or not x_tensor.is_contiguous()
        or (x_tensor.data_ptr() % 16) != 0
        or not out.is_cuda
        or out.ndim != 2
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (out.data_ptr() % 16) != 0
        or not positions.is_cuda
        or positions.ndim != 1
        or not positions.is_contiguous()
        or positions.dtype not in (torch.int32, torch.int64)
        or not cos_sin_cache.is_cuda
        or cos_sin_cache.ndim != 2
        or int(cos_sin_cache.shape[1]) != rope_dim
        or not cos_sin_cache.is_contiguous()
        or cos_sin_cache.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    m, k = int(x_tensor.shape[0]), int(x_tensor.shape[1])
    n = int(out.shape[1])
    if (
        int(out.shape[0]) != m
        or int(positions.shape[0]) != m
        or m < min_m
        or (k % 128) != 0
        or rope_dim != 64
        or head_dim != nope_dim + rope_dim
        or (nope_dim % 64) != 0
        or (n % head_dim) != 0
        or torch.cuda.is_current_stream_capturing()
    ):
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
    weight_obj = getattr(packed_weight, "weight", None)
    if weight_obj is None:
        return False
    w_val = getattr(weight_obj, "values", None)
    w_smma = getattr(weight_obj, "scale_mma", None)
    if (
        not isinstance(w_val, torch.Tensor)
        or not isinstance(w_smma, torch.Tensor)
        or not w_val.is_cuda
        or w_val.ndim != 2
        or w_val.shape != (n, k)
        or w_val.dtype != MXFP8_VALUE_DTYPE
        or not w_val.is_contiguous()
        or (w_val.data_ptr() % 16) != 0
        or not w_smma.is_cuda
        or w_smma.ndim != 6
        or w_smma.shape != (32, 4, (n + 127) // 128, 4, k // 128, 1)
    ):
        return False

    if is_prequant:
        assert isinstance(x, QuantizedActivation)
        scale = x.scale
        if not isinstance(scale, torch.Tensor) or not scale.is_cuda:
            return False
        m_tiles = (m + 127) // 128
        k_tiles = k // 128
        if (
            scale.ndim == 1
            and scale.numel() == m_tiles * k_tiles * 512
            and scale.element_size() == 1
            and scale.is_contiguous()
        ):
            scale_5d = scale.view(m_tiles, k_tiles, 32, 4, 4)
        elif (
            scale.ndim == 5
            and scale.shape == (m_tiles, k_tiles, 32, 4, 4)
            and scale.is_contiguous()
        ):
            scale_5d = scale
        elif scale.ndim == 2 and scale.shape == (m, k // MXFP8_BLOCK_SIZE):
            scale_5d = swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(
                m_tiles, k_tiles, 32, 4, 4
            )
        else:
            return False
        a_3d = x_tensor.unsqueeze(-1)
        sfa_6d = (
            scale_5d.view(torch.float8_e8m0fnu).unsqueeze(0).permute(3, 4, 1, 5, 2, 0)
        )
    else:
        empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
        if empty_rows_fn is None or quant_rows_fn is None:
            return False
        rows = empty_rows_fn(m, k, device=x_tensor.device)
        quant_rows_fn(
            x_tensor,
            rows.values,
            _dense_gemm_scale_rows_arg(quant_rows_fn, rows),
            rows.scale_mma,
            expected_m=m,
        )
        a_3d = rows.values
        if a_3d.ndim == 2:
            a_3d = a_3d.unsqueeze(-1)
        sfa_6d = rows.scale_mma

    b_3d = w_val.unsqueeze(-1)
    dense_mod.dense_gemm_epilogue_rope(
        (a_3d, sfa_6d),
        (b_3d, w_smma.view(torch.float8_e8m0fnu)),
        positions,
        cos_sin_cache,
        out=out,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        expected_m=max(2048, m),
        mma_tiler_mn=(128, 128),
        _tile_k_override=64,
    )
    return True


def apply_cublas_mxfp8_wqb_l2_stripe_rope_out(
    layer: torch.nn.Module,
    x: torch.Tensor | QuantizedActivation,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    stripe_rows: int | None = None,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    min_m: int = 2048,
) -> bool:
    """L2-striped cuBLASLt `wq_b` + immediate L2-hot Q-RoPE64 per M-stripe.

    Processes `M` in 128-row-aligned stripes (default `S=1024`, writing
    `67.1 MB` BF16 + `43.25 MB` weight = `110.4 MB < 128 MB` SM120 L2) so each
    stripe's RoPE columns (`8.4 MB`) stay L2-resident for immediate in-place
    Q-RoPE64 with `evict_first` before the next stripe executes.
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
    if isinstance(x, QuantizedActivation):
        is_prequant = True
        if x.quant_key != kMxfp8Dynamic:
            return False
        x_tensor = x.data
    else:
        is_prequant = False
        x_tensor = x
    if (
        not isinstance(x_tensor, torch.Tensor)
        or not x_tensor.is_cuda
        or x_tensor.ndim != 2
        or (
            x_tensor.dtype != MXFP8_VALUE_DTYPE
            if is_prequant
            else x_tensor.dtype != torch.bfloat16
        )
        or not x_tensor.is_contiguous()
        or (x_tensor.data_ptr() % 16) != 0
        or not out.is_cuda
        or out.ndim != 2
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or (out.data_ptr() % 16) != 0
        or not positions.is_cuda
        or positions.ndim != 1
        or not positions.is_contiguous()
        or not cos_sin_cache.is_cuda
        or cos_sin_cache.ndim != 2
        or int(cos_sin_cache.shape[1]) != rope_dim
    ):
        return False
    m, k = int(x_tensor.shape[0]), int(x_tensor.shape[1])
    n = int(out.shape[1])
    if (
        int(out.shape[0]) != m
        or int(positions.shape[0]) != m
        or m < min_m
        or (k % 128) != 0
        or head_dim != 512
        or nope_dim != 448
        or rope_dim != 64
        or (n % head_dim) != 0
        or torch.cuda.is_current_stream_capturing()
    ):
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
        if (
            not isinstance(w_val, torch.Tensor)
            or not isinstance(scale_mma, torch.Tensor)
            or not w_val.is_cuda
            or w_val.ndim != 2
            or w_val.shape != (n, k)
            or w_val.dtype != MXFP8_VALUE_DTYPE
            or not w_val.is_contiguous()
            or (w_val.data_ptr() % 16) != 0
            or not scale_mma.is_cuda
            or scale_mma.ndim != 6
            or scale_mma.shape != (32, 4, (n + 127) // 128, 4, k // 128, 1)
        ):
            return False
        perm = scale_mma.permute(5, 2, 4, 0, 1, 3)
        if not perm.is_contiguous():
            return False
        w_sf = perm.view(-1).view(_E8M0_DTYPE)
        setattr(layer, "_cublas_mxfp8_weight_cache", (pw_id, w_val, w_sf))

    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        qrope64_inplace_only,
    )

    m_tiles = (m + 127) // 128
    k_tiles = k // 128
    if is_prequant:
        assert isinstance(x, QuantizedActivation)
        scale = x.scale
        if not isinstance(scale, torch.Tensor) or not scale.is_cuda:
            return False
        if (
            scale.ndim == 1
            and scale.numel() == m_tiles * k_tiles * 512
            and scale.element_size() == 1
            and scale.is_contiguous()
        ):
            scale_5d = scale.view(m_tiles, k_tiles, 32, 4, 4)
        elif (
            scale.ndim == 5
            and scale.shape == (m_tiles, k_tiles, 32, 4, 4)
            and scale.is_contiguous()
        ):
            scale_5d = scale
        elif scale.ndim == 2 and scale.shape == (m, k // MXFP8_BLOCK_SIZE):
            scale_5d = swizzle_mxfp8_scale(scale.view(torch.uint8), m, k).view(
                m_tiles, k_tiles, 32, 4, 4
            )
        else:
            return False
        m_pad = (m + 15) & ~15
        a_pad = _get_m16_padded_2d(x_tensor, m_pad, k) if (m % 16) != 0 else None
        a_all = a_pad if a_pad is not None else x_tensor
    else:
        empty_rows_fn, quant_rows_fn = _get_b12x_row_quantizers()
        if empty_rows_fn is None or quant_rows_fn is None:
            return False
        m_pad = (m + 15) & ~15
        rows = empty_rows_fn(m_pad, k, device=x_tensor.device)
        a_all = rows.values
        if a_all.ndim == 3 and a_all.shape[2] == 1:
            a_all = a_all.squeeze(-1)
        if a_all.ndim != 2 or a_all.shape != (m_pad, k) or not a_all.is_contiguous():
            return False
        quant_rows_fn(
            x_tensor,
            rows.values,
            _dense_gemm_scale_rows_arg(quant_rows_fn, rows),
            rows.scale_mma,
            expected_m=m,
        )
        if m_pad > m:
            a_all[m:].zero_()
        scale_5d = rows.scale_mma.permute(5, 2, 4, 0, 1, 3).squeeze(0)
        if not scale_5d.is_contiguous():
            return False

    s_rows = (
        _prefill_wq_b_l2_stripe_rows()
        if stripe_rows is None
        else max(128, (int(stripe_rows) // 128) * 128)
    )
    num_heads = n // head_dim
    scaling_type = [_SCALING_TYPE.BlockWise1x32.value]
    swizzle_type = [_SWIZZLE_TYPE.SWIZZLE_32_4_4.value]
    w_t = w_val.t()

    m0 = 0
    while m0 < m:
        m1 = min(m, m0 + s_rows)
        t0 = m0 // 128
        t1 = (m1 + 127) // 128
        rows_s = m1 - m0
        a_sf_s = scale_5d[t0:t1].view(-1).view(_E8M0_DTYPE)
        if (rows_s % 16) == 0:
            _ATEN_SCALED_MM_V2_OUT(
                a_all[m0:m1],
                w_t,
                [a_sf_s],
                scaling_type,
                swizzle_type,
                [w_sf],
                scaling_type,
                swizzle_type,
                None,
                torch.bfloat16,
                [],
                False,
                out=out[m0:m1],
            )
        else:
            # Final unaligned tail: align to 16 rows.
            rows_pad = (rows_s + 15) & ~15
            if a_all.shape[0] >= m0 + rows_pad:
                a_tail = a_all[m0 : m0 + rows_pad]
            else:
                a_tail = torch.zeros(
                    (rows_pad, k), dtype=a_all.dtype, device=a_all.device
                )
                a_tail[:rows_s].copy_(a_all[m0:m1])
            if is_prequant and not getattr(x_tensor, "_m16_scales_clean", False):
                _fill_swizzled_scale_pad_rows(
                    scale_5d.view(torch.uint8), m, (m + 15) & ~15
                )
                a_sf_s = scale_5d[t0:t1].view(-1).view(_E8M0_DTYPE)
            tail_res = _F_SCALED_MM(
                a_tail,
                w_t,
                scale_a=a_sf_s,
                scale_recipe_a=_SCALING_TYPE.BlockWise1x32,
                scale_b=w_sf,
                scale_recipe_b=_SCALING_TYPE.BlockWise1x32,
                swizzle_a=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
                swizzle_b=_SWIZZLE_TYPE.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )
            out[m0:m1].copy_(tail_res[:rows_s])
        qrope64_inplace_only(
            out[m0:m1].view(rows_s, num_heads, head_dim),
            positions[m0:m1],
            cos_sin_cache,
            evict_q_first=True,
        )
        m0 = m1
    _CUBLAS_MXFP8_WARMED_DEVICES.add(_cuda_device_index(x_tensor.device))
    return True


def _apply_b12x_mxfp8_packed_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    packed_weight = layer.b12x_mxfp8_packed_weight
    padded_k_weight = getattr(layer, "b12x_mxfp8_padded_k_weight", None)

    # Preserve row-strided 2D views (e.g. KDA `f_a` sliced from packed
    # `in_proj_qkvgfab`) so `_try_cublas_mxfp8_packed`'s swizzled Triton
    # quantizer reads strided rows in place without a `direct_copy` launch.
    if x.ndim == 2 and x.stride(1) == 1 and (x.data_ptr() % 16) == 0:
        input_2d = x
    else:
        input_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if padded_k_weight is not None and input_2d.shape[-1] == int(
        padded_k_weight.in_features
    ):
        packed_weight = padded_k_weight
    output_shape = [*x.shape[:-1], int(packed_weight.out_features)]

    cublas_out = _try_cublas_mxfp8_packed(layer, input_2d, packed_weight, bias)
    if cublas_out is not None:
        return cublas_out.view(*output_shape)

    if not input_2d.is_contiguous():
        input_2d = input_2d.contiguous()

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
    packed_weight = layer.b12x_mxfp8_packed_weight
    padded_k_weight = getattr(layer, "b12x_mxfp8_padded_k_weight", None)
    if (
        envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K
        and padded_k_weight is not None
        and int(x.data.shape[1]) == int(padded_k_weight.in_features)
    ):
        packed_weight = padded_k_weight
    return mxfp8.mm(
        (x.data, x.scale),
        packed_weight,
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
            if (
                envs.VLLM_PREFILL_POST_GEMM_QUANT
                and output_dtype == torch.bfloat16
                and any(int(t) >= _CUBLAS_MXFP8_MIN_M for t in token_counts)
            ):
                from vllm.model_executor.layers.quantization.utils import (
                    mxfp8_activation,
                )

                warm_ks = [in_features]
                if padded_k_weight is not None:
                    warm_ks.append(int(padded_k_weight.in_features))
                for warm_k in dict.fromkeys(warm_ks):
                    if warm_k % 128 == 0:
                        mxfp8_activation.quantize_mxfp8_rows_swizzled(
                            torch.zeros(
                                (128, warm_k), dtype=output_dtype, device=device
                            ),
                            m_pad=128,
                        )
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
                    prequant_values = source.to(MXFP8_VALUE_DTYPE)
                    sf_k = in_features // MXFP8_BLOCK_SIZE
                    mxfp8.mm(
                        (
                            prequant_values,
                            torch.zeros(
                                (tokens, sf_k),
                                dtype=torch.uint8,
                                device=device,
                            ),
                        ),
                        packed_weight,
                        expected_m=max(1, int(tokens)),
                        out_dtype=output_dtype,
                        stream=current_stream().cuda_stream,
                    )
                    padded_sf_k = (
                        int(packed_weight.padded_in_features) // MXFP8_BLOCK_SIZE
                    )
                    swizzled_scale_bytes = (
                        ((tokens + 127) // 128) * 128 * (((padded_sf_k + 3) // 4) * 4)
                    )
                    swizzled_scales = torch.zeros(
                        (swizzled_scale_bytes,),
                        dtype=torch.uint8,
                        device=device,
                    )
                    mxfp8.mm(
                        (prequant_values, swizzled_scales),
                        packed_weight,
                        expected_m=max(1, int(tokens)),
                        out_dtype=output_dtype,
                        stream=current_stream().cuda_stream,
                    )
                    m_tiles = (tokens + 127) // 128
                    k_tiles = (int(packed_weight.padded_in_features) + 127) // 128
                    mxfp8.mm(
                        (
                            prequant_values,
                            torch.zeros(
                                (m_tiles, k_tiles, 32, 4, 4),
                                dtype=torch.uint8,
                                device=device,
                            ),
                        ),
                        packed_weight,
                        expected_m=max(1, int(tokens)),
                        out_dtype=output_dtype,
                        stream=current_stream().cuda_stream,
                    )
                    if (
                        envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K
                        and padded_k_weight is not None
                    ):
                        padded_in_features = int(padded_k_weight.in_features)
                        padded_prequant_values = torch.zeros(
                            (tokens, padded_in_features),
                            dtype=MXFP8_VALUE_DTYPE,
                            device=device,
                        )
                        padded_k_sf = (
                            int(padded_k_weight.padded_in_features) // MXFP8_BLOCK_SIZE
                        )
                        padded_swizzled_bytes = (
                            ((tokens + 127) // 128)
                            * 128
                            * (((padded_k_sf + 3) // 4) * 4)
                        )
                        mxfp8.mm(
                            (
                                padded_prequant_values,
                                torch.zeros(
                                    (padded_swizzled_bytes,),
                                    dtype=torch.uint8,
                                    device=device,
                                ),
                            ),
                            padded_k_weight,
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
                bool(
                    envs.VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K
                    and prequantized
                    and padded_k_weight is not None
                ),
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
