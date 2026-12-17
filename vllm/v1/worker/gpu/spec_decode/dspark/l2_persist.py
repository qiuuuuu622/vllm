# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-safe CUDA L2 persisting cache window for DSpark `markov_w2`.

On SM80+/SM120 (e.g. RTX PRO 6000 with 96 MiB L2), DSpark's sequential
Markov loop reads `markov_w2` (~33 MiB FP8 / ~66 MiB BF16) once per draft
step while streaming KV-cache reads in the surrounding layers evict it.

When `VLLM_DSPARK_MARKOV_L2_PERSIST=1`:
  1. Outside CUDA Graph capture (during model post-load / sampler init, or
     lazily on the first eager step), `prepare_markov_l2_persist` reserves up
     to `min(weight.nbytes, max_persisting_l2)` bytes via
     `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)`, never
     shrinking an existing reservation.
  2. Around the sequential Markov sampling loop, `markov_l2_persist_window`
     applies `cudaStreamSetAttribute(..., cudaStreamAttributeAccessPolicyWindow)`
     for `weight` and resets `num_bytes=0` on exit. `cudaStreamSetAttribute`
     is CUDA-Graph capture safe: CUDA bakes the access-policy window directly
     onto the captured Markov kernel nodes and clears it for subsequent nodes.
"""

from __future__ import annotations

import ctypes
from contextlib import nullcontext, suppress
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.system_utils import find_loaded_library

logger = init_logger(__name__)

# CUDA Runtime API constants (driver_types.h, CUDA 11.0+ / 12.x).
_CUDA_SUCCESS = 0
_CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE = 108
_CUDA_DEV_ATTR_MAX_ACCESS_POLICY_WINDOW_SIZE = 109
_CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE = 6
_CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW = 1
_CUDA_ACCESS_PROPERTY_NORMAL = 0
_CUDA_ACCESS_PROPERTY_STREAMING = 1
_CUDA_ACCESS_PROPERTY_PERSISTING = 2


class CudaAccessPolicyWindow(ctypes.Structure):
    """ABI-compatible `struct cudaAccessPolicyWindow` (LP64)."""

    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class CudaStreamAttrValue(ctypes.Union):
    """ABI-compatible 64-byte `union cudaStreamAttrValue`."""

    _fields_ = [
        ("pad", ctypes.c_byte * 64),
        ("accessPolicyWindow", CudaAccessPolicyWindow),
    ]


class _CudaL2Runtime:
    """Thin ctypes wrapper around the 5 libcudart L2-persistence symbols."""

    __slots__ = (
        "cudaDeviceGetAttribute",
        "cudaDeviceGetLimit",
        "cudaDeviceSetLimit",
        "cudaStreamSetAttribute",
        "_cudaGetLastError",
    )

    def __init__(self, lib: Any) -> None:
        self.cudaDeviceGetAttribute = lib.cudaDeviceGetAttribute
        self.cudaDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.cudaDeviceGetAttribute.restype = ctypes.c_int

        self.cudaDeviceGetLimit = lib.cudaDeviceGetLimit
        self.cudaDeviceGetLimit.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]
        self.cudaDeviceGetLimit.restype = ctypes.c_int

        self.cudaDeviceSetLimit = lib.cudaDeviceSetLimit
        self.cudaDeviceSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
        self.cudaDeviceSetLimit.restype = ctypes.c_int

        self.cudaStreamSetAttribute = lib.cudaStreamSetAttribute
        self.cudaStreamSetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(CudaStreamAttrValue),
        ]
        self.cudaStreamSetAttribute.restype = ctypes.c_int

        self._cudaGetLastError = getattr(lib, "cudaGetLastError", None)
        if self._cudaGetLastError is not None:
            self._cudaGetLastError.argtypes = []
            self._cudaGetLastError.restype = ctypes.c_int

    def clear_error(self) -> None:
        if self._cudaGetLastError is not None:
            with suppress(Exception):
                self._cudaGetLastError()


_REQUIRED_SYMBOLS = (
    "cudaDeviceGetAttribute",
    "cudaDeviceGetLimit",
    "cudaDeviceSetLimit",
    "cudaStreamSetAttribute",
)

_runtime_probed = False
_runtime: _CudaL2Runtime | None = None
# device_index -> (max_persisting_l2_bytes, max_access_window_bytes, set_limit_bytes)
_device_caps: dict[int, tuple[int, int, int]] = {}
_disabled_devices: set[int] = set()


def _reset_state_for_tests() -> None:
    global _runtime_probed, _runtime
    _runtime_probed = False
    _runtime = None
    _device_caps.clear()
    _disabled_devices.clear()


def _load_cuda_l2_runtime() -> _CudaL2Runtime | None:
    candidates: list[str | None] = []
    so_file = find_loaded_library("libcudart") or envs.VLLM_CUDART_SO_PATH
    if so_file:
        candidates.append(so_file)
    candidates.extend(("libcudart.so.12", "libcudart.so", None))
    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
        except OSError:
            continue
        if all(hasattr(lib, sym) for sym in _REQUIRED_SYMBOLS):
            try:
                return _CudaL2Runtime(lib)
            except Exception:
                continue
    return None


def _get_runtime() -> _CudaL2Runtime | None:
    global _runtime_probed, _runtime
    if not _runtime_probed:
        _runtime_probed = True
        try:
            _runtime = _load_cuda_l2_runtime()
        except Exception as exc:
            logger.warning_once(
                "Disabling DSpark markov_w2 L2 persistence "
                "(libcudart load failed: %s).",
                exc,
            )
            _runtime = None
        if _runtime is None:
            logger.warning_once(
                "Disabling DSpark markov_w2 L2 persistence "
                "(CUDA Runtime L2 persistence symbols unavailable)."
            )
    return _runtime


def _is_stream_capturing(device: torch.device) -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _current_stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _device_index(weight: torch.Tensor) -> int:
    idx = weight.device.index
    if idx is not None:
        return int(idx)
    return int(torch.accelerator.current_device_index())


def _is_valid_cuda_weight(weight: torch.Tensor | None) -> bool:
    return (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and not weight.is_meta
        and weight.is_contiguous()
        and weight.nbytes > 0
        and weight.data_ptr() != 0
    )


def get_markov_l2_persist_weight(model: Any) -> torch.Tensor | None:
    """Return the active contiguous `markov_w2` tensor (FP8 if quantized, else BF16)."""
    fp8_fn = getattr(model, "markov_bias_weight_fp8", None)
    if callable(fp8_fn):
        fp8_pair = fp8_fn()
        if fp8_pair is not None:
            return fp8_pair[0]
    w2_fn = getattr(model, "markov_bias_weight", None)
    if callable(w2_fn):
        return w2_fn()
    return None


def prepare_markov_l2_persist(weight: torch.Tensor | None) -> bool:
    """Reserve device L2 persisting set-aside for `weight` outside graph capture.

    Must NOT be called while capturing a CUDA Graph (`cudaDeviceSetLimit` is a
    device-global operation); returns False cleanly without side effects if
    capture is active, if `VLLM_DSPARK_MARKOV_L2_PERSIST` is off, or if the
    device/runtime does not support L2 persistence.
    """
    if not envs.VLLM_DSPARK_MARKOV_L2_PERSIST or not _is_valid_cuda_weight(weight):
        return False
    assert weight is not None
    dev_idx = _device_index(weight)
    if dev_idx in _disabled_devices:
        return False
    if _is_stream_capturing(weight.device):
        return False
    rt = _get_runtime()
    if rt is None:
        return False

    try:
        cached = _device_caps.get(dev_idx)
        if cached is None:
            max_persist = ctypes.c_int(0)
            status = rt.cudaDeviceGetAttribute(
                ctypes.byref(max_persist),
                _CUDA_DEV_ATTR_MAX_PERSISTING_L2_CACHE_SIZE,
                dev_idx,
            )
            if status != _CUDA_SUCCESS:
                rt.clear_error()
                _disabled_devices.add(dev_idx)
                logger.warning_once(
                    "Disabling DSpark markov_w2 L2 persistence on device %d "
                    "(cudaDeviceGetAttribute max_persisting failed: %d).",
                    dev_idx,
                    status,
                )
                return False

            max_window = ctypes.c_int(0)
            status = rt.cudaDeviceGetAttribute(
                ctypes.byref(max_window),
                _CUDA_DEV_ATTR_MAX_ACCESS_POLICY_WINDOW_SIZE,
                dev_idx,
            )
            if status != _CUDA_SUCCESS:
                rt.clear_error()
                _disabled_devices.add(dev_idx)
                logger.warning_once(
                    "Disabling DSpark markov_w2 L2 persistence on device %d "
                    "(cudaDeviceGetAttribute max_window failed: %d).",
                    dev_idx,
                    status,
                )
                return False

            max_persist_bytes = int(max_persist.value)
            max_window_bytes = int(max_window.value)
            if max_persist_bytes <= 0 or max_window_bytes <= 0:
                _disabled_devices.add(dev_idx)
                logger.info_once(
                    "DSpark markov_w2 L2 persistence unsupported on device %d "
                    "(max_persisting=%d, max_window=%d).",
                    dev_idx,
                    max_persist_bytes,
                    max_window_bytes,
                )
                return False
            configured_bytes = 0
        else:
            max_persist_bytes, max_window_bytes, configured_bytes = cached

        desired_bytes = min(int(weight.nbytes), max_persist_bytes, max_window_bytes)
        if desired_bytes <= configured_bytes and cached is not None:
            return True

        dev_ctx = (
            torch.accelerator.device_index(dev_idx)
            if torch.cuda.is_available()
            else nullcontext()
        )
        with dev_ctx:
            current_limit = ctypes.c_size_t(0)
            status = rt.cudaDeviceGetLimit(
                ctypes.byref(current_limit),
                _CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE,
            )
            if status != _CUDA_SUCCESS:
                rt.clear_error()
                current_bytes = 0
            else:
                current_bytes = int(current_limit.value)

            # Never shrink another caller's persisting L2 reservation.
            target_bytes = max(current_bytes, desired_bytes)
            target_bytes = min(target_bytes, max_persist_bytes)
            if target_bytes > current_bytes:
                status = rt.cudaDeviceSetLimit(
                    _CUDA_LIMIT_PERSISTING_L2_CACHE_SIZE,
                    ctypes.c_size_t(target_bytes),
                )
                if status != _CUDA_SUCCESS:
                    rt.clear_error()
                    _disabled_devices.add(dev_idx)
                    logger.warning_once(
                        "Disabling DSpark markov_w2 L2 persistence on device %d "
                        "(cudaDeviceSetLimit(%d) failed: %d).",
                        dev_idx,
                        target_bytes,
                        status,
                    )
                    return False

        _device_caps[dev_idx] = (max_persist_bytes, max_window_bytes, target_bytes)
        logger.info_once(
            "DSpark markov_w2 L2 persisting cache prepared on device %d: "
            "weight=%.1f MiB, set_aside=%.1f MiB (max_persist=%.1f MiB, "
            "max_window=%.1f MiB).",
            dev_idx,
            weight.nbytes / (1024 * 1024),
            target_bytes / (1024 * 1024),
            max_persist_bytes / (1024 * 1024),
            max_window_bytes / (1024 * 1024),
        )
        return True
    except Exception as exc:
        rt.clear_error()
        _disabled_devices.add(dev_idx)
        logger.warning_once(
            "Disabling DSpark markov_w2 L2 persistence on device %d (%s).",
            dev_idx,
            exc,
        )
        return False


class _MarkovL2PersistWindow:
    """CUDA-Graph capture-safe context manager applying an L2 access policy window."""

    __slots__ = (
        "_weight",
        "_num_steps",
        "_rt",
        "_stream",
        "_dev_idx",
        "_window_bytes",
        "_active",
        "_demoted",
    )

    def __init__(
        self, weight: torch.Tensor | None, *, num_steps: int | None = None
    ) -> None:
        self._weight = weight
        self._num_steps = num_steps
        self._rt: _CudaL2Runtime | None = None
        self._stream: int = 0
        self._dev_idx: int = -1
        self._window_bytes: int = 0
        self._active: bool = False
        self._demoted: bool = False

    def __enter__(self) -> _MarkovL2PersistWindow:
        if not envs.VLLM_DSPARK_MARKOV_L2_PERSIST:
            return self
        # A 1-step Markov pass reads markov_w2 once with zero reuse; skip
        # tagging lines as persisting so L2 stays completely free.
        if self._num_steps is not None and self._num_steps <= 1:
            return self
        weight = self._weight
        if not _is_valid_cuda_weight(weight):
            return self
        assert weight is not None
        dev_idx = _device_index(weight)
        if dev_idx in _disabled_devices:
            return self
        rt = _get_runtime()
        if rt is None:
            return self

        caps = _device_caps.get(dev_idx)
        if caps is None:
            if not prepare_markov_l2_persist(weight):
                return self
            caps = _device_caps.get(dev_idx)
            if caps is None:
                return self
        else:
            max_persist_bytes, max_window_bytes, configured_bytes = caps
            if (
                min(int(weight.nbytes), max_persist_bytes, max_window_bytes)
                > configured_bytes
                and not _is_stream_capturing(weight.device)
            ):
                prepare_markov_l2_persist(weight)
                caps = _device_caps.get(dev_idx, caps)

        _, max_window_bytes, configured_bytes = caps
        window_bytes = min(int(weight.nbytes), max_window_bytes)
        budget_bytes = min(int(weight.nbytes), configured_bytes)
        if window_bytes <= 0 or budget_bytes <= 0:
            return self
        hit_ratio = (
            1.0
            if window_bytes <= budget_bytes
            else float(budget_bytes) / float(window_bytes)
        )

        try:
            stream_ptr = _current_stream_ptr(weight.device)
            attr = CudaStreamAttrValue()
            attr.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(weight.data_ptr()))
            attr.accessPolicyWindow.num_bytes = window_bytes
            attr.accessPolicyWindow.hitRatio = hit_ratio
            attr.accessPolicyWindow.hitProp = _CUDA_ACCESS_PROPERTY_PERSISTING
            attr.accessPolicyWindow.missProp = _CUDA_ACCESS_PROPERTY_STREAMING
            status = rt.cudaStreamSetAttribute(
                ctypes.c_void_p(stream_ptr),
                _CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW,
                ctypes.byref(attr),
            )
            if status != _CUDA_SUCCESS:
                rt.clear_error()
                _disabled_devices.add(dev_idx)
                logger.warning_once(
                    "Disabling DSpark markov_w2 L2 persistence on device %d "
                    "(cudaStreamSetAttribute enable failed: %d).",
                    dev_idx,
                    status,
                )
                return self
            self._rt = rt
            self._stream = stream_ptr
            self._dev_idx = dev_idx
            self._window_bytes = window_bytes
            self._active = True
            self._demoted = False
        except Exception as exc:
            rt.clear_error()
            _disabled_devices.add(dev_idx)
            logger.warning_once(
                "Disabling DSpark markov_w2 L2 persistence on device %d (%s).",
                dev_idx,
                exc,
            )
        return self

    def demote_to_streaming(self) -> None:
        """Downgrade persisting `markov_w2` cache lines to streaming on the
        final Markov step (CUDA-Graph capture-safe, stream-ordered, zero host
        sync).

        Resetting only `num_bytes=0` on exit leaves already-persisting lines
        pinned in SM120's L2 persisting set-aside across all 40 target layers
        (Wave-A17 regression). Issuing a `STREAMING` access-policy window on
        `markov_w2` right before the final step lets the final read hit L2
        while demoting every line back to evict-first for subsequent layers.
        """
        if (
            not self._active
            or self._demoted
            or self._rt is None
            or self._weight is None
            or self._window_bytes <= 0
        ):
            return
        self._demoted = True
        rt = self._rt
        try:
            demote_attr = CudaStreamAttrValue()
            demote_attr.accessPolicyWindow.base_ptr = ctypes.c_void_p(
                int(self._weight.data_ptr())
            )
            demote_attr.accessPolicyWindow.num_bytes = self._window_bytes
            demote_attr.accessPolicyWindow.hitRatio = 1.0
            demote_attr.accessPolicyWindow.hitProp = _CUDA_ACCESS_PROPERTY_STREAMING
            demote_attr.accessPolicyWindow.missProp = _CUDA_ACCESS_PROPERTY_NORMAL
            status = rt.cudaStreamSetAttribute(
                ctypes.c_void_p(self._stream),
                _CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW,
                ctypes.byref(demote_attr),
            )
            if status != _CUDA_SUCCESS:
                rt.clear_error()
                _disabled_devices.add(self._dev_idx)
                logger.warning_once(
                    "Disabling DSpark markov_w2 L2 persistence on device %d "
                    "(cudaStreamSetAttribute demote failed: %d).",
                    self._dev_idx,
                    status,
                )
        except Exception as exc:
            rt.clear_error()
            _disabled_devices.add(self._dev_idx)
            logger.warning_once(
                "Disabling DSpark markov_w2 L2 persistence on device %d (%s).",
                self._dev_idx,
                exc,
            )

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if not self._active or self._rt is None:
            return
        self._active = False
        rt = self._rt
        try:
            reset_attr = CudaStreamAttrValue()
            reset_attr.accessPolicyWindow.num_bytes = 0
            status = rt.cudaStreamSetAttribute(
                ctypes.c_void_p(self._stream),
                _CUDA_STREAM_ATTR_ACCESS_POLICY_WINDOW,
                ctypes.byref(reset_attr),
            )
            if status != _CUDA_SUCCESS:
                rt.clear_error()
                _disabled_devices.add(self._dev_idx)
                logger.warning_once(
                    "Disabling DSpark markov_w2 L2 persistence on device %d "
                    "(cudaStreamSetAttribute reset failed: %d).",
                    self._dev_idx,
                    status,
                )
        except Exception as exc:
            rt.clear_error()
            _disabled_devices.add(self._dev_idx)
            logger.warning_once(
                "Disabling DSpark markov_w2 L2 persistence on device %d (%s).",
                self._dev_idx,
                exc,
            )


def markov_l2_persist_window(
    weight: torch.Tensor | None,
    *,
    num_steps: int | None = None,
) -> _MarkovL2PersistWindow:
    """Apply a CUDA L2 persisting access-policy window to `weight` for a block."""
    return _MarkovL2PersistWindow(weight, num_steps=num_steps)
