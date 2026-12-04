# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fork-safe pre-fork module preload and CUDA/NVML isolation for `vllm warm-pool`."""

import contextlib
import importlib
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any

_FULL_PRELOAD_AOT_TRIGGERS: frozenset[str] = frozenset(
    {"vllm.v1.worker.gpu_worker", "vllm.utils.cute_dsl_aot_cache"}
)

_NVML_PROBE_CODE = (
    "import ctypes\n"
    "try:\n"
    "    lib = ctypes.CDLL('libnvidia-ml.so.1')\n"
    "    init_fn = getattr(lib, 'nvmlInit_v2', lib.nvmlInit)\n"
    "    if init_fn() != 0:\n"
    "        print('0 0 0 0')\n"
    "    else:\n"
    "        try:\n"
    "            cnt = ctypes.c_uint(0)\n"
    "            get_cnt = getattr(\n"
    "                lib, 'nvmlDeviceGetCount_v2', lib.nvmlDeviceGetCount\n"
    "            )\n"
    "            rc = get_cnt(ctypes.byref(cnt))\n"
    "            n = cnt.value if rc == 0 else 0\n"
    "            maj, mn = ctypes.c_int(0), ctypes.c_int(0)\n"
    "            if n > 0:\n"
    "                h = ctypes.c_void_p()\n"
    "                get_h = getattr(\n"
    "                    lib,\n"
    "                    'nvmlDeviceGetHandleByIndex_v2',\n"
    "                    lib.nvmlDeviceGetHandleByIndex,\n"
    "                )\n"
    "                if get_h(0, ctypes.byref(h)) == 0:\n"
    "                    lib.nvmlDeviceGetCudaComputeCapability(\n"
    "                        h, ctypes.byref(maj), ctypes.byref(mn)\n"
    "                    )\n"
    "            print(f'1 {n} {maj.value} {mn.value}')\n"
    "        finally:\n"
    "            lib.nvmlShutdown()\n"
    "except Exception:\n"
    "    print('0 0 0 0')\n"
)

_PRELOAD_IN_PROGRESS: bool = False
_PRELOAD_NVML_PROBE_CACHE: tuple[bool, int, int, int] | None = None


def _maybe_prewarm_cute_dsl_identity(loaded: Sequence[str]) -> None:
    """Pre-populate CPU-only CuTe DSL AOT code/host identity before fork."""
    if not any(mod_name in _FULL_PRELOAD_AOT_TRIGGERS for mod_name in loaded):
        return
    with contextlib.suppress(Exception):
        aot_mod = sys.modules.get("vllm.utils.cute_dsl_aot_cache")
        if aot_mod is None:
            aot_mod = importlib.import_module("vllm.utils.cute_dsl_aot_cache")
        aot_mod.prewarm_code_identity()


def _probe_nvml_in_subprocess() -> tuple[bool, int, int, int]:
    """Query NVML availability, GPU count, and compute capability in a
    disposable subprocess so the zygote parent never loads `libnvidia-ml.so.1`
    or opens `/dev/nvidia*`."""
    try:
        res = subprocess.run(
            [sys.executable, "-S", "-c", _NVML_PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        parts = res.stdout.strip().split()
        if res.returncode == 0 and len(parts) >= 2:
            maj = int(parts[2]) if len(parts) >= 4 else 0
            mn = int(parts[3]) if len(parts) >= 4 else 0
            return parts[0] == "1", max(0, int(parts[1])), max(0, maj), max(0, mn)
    except Exception:
        pass
    return False, 0, 0, 0


def _cached_prefork_probe() -> tuple[bool, int, int, int] | None:
    global _PRELOAD_NVML_PROBE_CACHE
    if not _PRELOAD_IN_PROGRESS:
        return None
    if _PRELOAD_NVML_PROBE_CACHE is None:
        raw = _probe_nvml_in_subprocess()
        _PRELOAD_NVML_PROBE_CACHE = (raw[0], raw[1], 0, 0) if len(raw) == 2 else raw
    return _PRELOAD_NVML_PROBE_CACHE


def get_prefork_nvml_probe() -> tuple[bool, int] | None:
    """Return `(nvml_available, device_count)` from a fork-isolated probe while
    warm-pool preload is active, or `None` outside preload."""
    probe = _cached_prefork_probe()
    return None if probe is None else (probe[0], probe[1])


def get_prefork_device_capability() -> tuple[int, int] | None:
    """Return `(major, minor)` from the fork-isolated NVML probe while
    warm-pool preload is active, or `None` outside preload or unavailable."""
    probe = _cached_prefork_probe()
    if probe is None or not probe[0] or probe[2] <= 0:
        return None
    return (probe[2], probe[3])


def _prefork_visible_device_count(raw_count: int) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return raw_count
    tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
    if not tokens:
        return 0
    if all(tok.lstrip("-").isdigit() for tok in tokens):
        valid = 0
        for tok in tokens:
            idx = int(tok)
            if idx < 0 or idx >= raw_count:
                break
            valid += 1
        return valid
    return min(len(tokens), raw_count)


def _prefork_device_count_nvml() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        return 0
    probe = get_prefork_nvml_probe()
    if probe is None or not probe[0]:
        return -1
    return _prefork_visible_device_count(probe[1])


def _open_nvidia_device_fds() -> list[tuple[int, str]]:
    """Return open `/dev/nvidia*` descriptors in the current process."""
    found: list[tuple[int, str]] = []
    try:
        names = os.listdir("/proc/self/fd")
    except OSError:
        return found
    for name in names:
        with contextlib.suppress(OSError, ValueError):
            fd = int(name)
            target = os.readlink(f"/proc/self/fd/{name}")
            if target.startswith("/dev/nvidia"):
                found.append((fd, target))
    return found


def _pynvml_is_initialized() -> bool:
    pynvml_mod = sys.modules.get("vllm.third_party.pynvml")
    if pynvml_mod is None:
        return False
    return (
        getattr(pynvml_mod, "nvmlLib", None) is not None
        or int(getattr(pynvml_mod, "_nvmlLib_refcount", 0)) > 0
    )


def _clear_cache_if_present(obj: Any) -> None:
    cache_clear = getattr(obj, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()


def _clear_prefork_device_caches() -> None:
    """Clear device/env caches populated during preload before `os.fork()`."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        _clear_cache_if_present(
            getattr(getattr(torch_mod, "cuda", None), "device_count", None)
        )
    cuda_plat = sys.modules.get("vllm.platforms.cuda")
    if cuda_plat is not None:
        for attr in ("_cuda_device_count_stateless", "_detect_confidential_compute"):
            _clear_cache_if_present(getattr(cuda_plat, attr, None))
        _clear_cache_if_present(
            getattr(
                getattr(cuda_plat, "NvmlCudaPlatform", None),
                "get_device_capability",
                None,
            )
        )
    plat_utils = sys.modules.get("vllm.utils.platform_utils")
    if plat_utils is not None:
        _clear_cache_if_present(getattr(plat_utils, "is_uva_available", None))


def preload_module_list(modules: Sequence[str]) -> tuple[list[str], float]:
    """Import `modules` best-effort with zero in-process CUDA/NVML init."""
    global _PRELOAD_IN_PROGRESS, _PRELOAD_NVML_PROBE_CACHE
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    t0 = time.monotonic()
    loaded: list[str] = []
    nvidia_fds_before = {fd for fd, _ in _open_nvidia_device_fds()}
    pynvml_init_before = _pynvml_is_initialized()
    orig_device_count_nvml: Any = None
    torch_cuda_mod: Any = None

    def _maybe_patch_torch_nvml() -> None:
        nonlocal orig_device_count_nvml, torch_cuda_mod
        if torch_cuda_mod is not None:
            return
        torch_mod = sys.modules.get("torch")
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        if cuda_mod is not None and hasattr(cuda_mod, "_device_count_nvml"):
            torch_cuda_mod = cuda_mod
            orig_device_count_nvml = cuda_mod._device_count_nvml
            cuda_mod._device_count_nvml = _prefork_device_count_nvml

    _PRELOAD_IN_PROGRESS = True
    _PRELOAD_NVML_PROBE_CACHE = None
    try:
        _maybe_patch_torch_nvml()
        for mod_name in modules:
            with contextlib.suppress(ImportError):
                importlib.import_module(mod_name)
                loaded.append(mod_name)
            _maybe_patch_torch_nvml()
        _maybe_prewarm_cute_dsl_identity(loaded)
    finally:
        _PRELOAD_IN_PROGRESS = False
        _PRELOAD_NVML_PROBE_CACHE = None
        if torch_cuda_mod is not None and orig_device_count_nvml is not None:
            torch_cuda_mod._device_count_nvml = orig_device_count_nvml
        _clear_prefork_device_caches()

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_initialized():
        raise RuntimeError(
            "CUDA was initialized during warm-pool preload; refusing to fork"
        )
    new_nvidia_fds = [
        (fd, target)
        for fd, target in _open_nvidia_device_fds()
        if fd not in nvidia_fds_before
    ]
    new_pynvml_init = not pynvml_init_before and _pynvml_is_initialized()
    if new_nvidia_fds or new_pynvml_init:
        raise RuntimeError(
            "NVIDIA driver/NVML state was initialized during warm-pool preload "
            f"(open_nvidia_fds={new_nvidia_fds}, "
            f"pynvml_initialized={new_pynvml_init}); refusing to fork"
        )
    return loaded, time.monotonic() - t0
