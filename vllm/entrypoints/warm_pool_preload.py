# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fork-safe pre-fork module preload and accelerator isolation for `vllm warm-pool`."""

import contextlib
import importlib
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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

_ROCM_PROBE_CODE = (
    "try:\n"
    "    import amdsmi\n"
    "    amdsmi.amdsmi_init()\n"
    "    try:\n"
    "        n = len(amdsmi.amdsmi_get_processor_handles())\n"
    "        print(f'1 {n} 0 0')\n"
    "    finally:\n"
    "        amdsmi.amdsmi_shut_down()\n"
    "except Exception:\n"
    "    print('0 0 0 0')\n"
)


def _pynvml_is_initialized() -> bool:
    pynvml_mod = sys.modules.get("vllm.third_party.pynvml")
    if pynvml_mod is None:
        return False
    return (
        getattr(pynvml_mod, "nvmlLib", None) is not None
        or int(getattr(pynvml_mod, "_nvmlLib_refcount", 0)) > 0
    )


@dataclass(frozen=True)
class _AcceleratorGuard:
    name: str
    dev_prefixes: tuple[str, ...]
    torch_backend: str
    probe_code: str | None = None
    probe_no_site: bool = True
    mgmt_initialized: Callable[[], bool] | None = None


_ACCELERATOR_GUARDS: dict[str, _AcceleratorGuard] = {
    "nvidia": _AcceleratorGuard(
        name="nvidia",
        dev_prefixes=("/dev/nvidia",),
        torch_backend="cuda",
        probe_code=_NVML_PROBE_CODE,
        probe_no_site=True,
        mgmt_initialized=_pynvml_is_initialized,
    ),
    "rocm": _AcceleratorGuard(
        name="rocm",
        dev_prefixes=("/dev/kfd", "/dev/dri/renderD"),
        torch_backend="cuda",
        probe_code=_ROCM_PROBE_CODE,
        probe_no_site=False,
    ),
    "xpu": _AcceleratorGuard(
        name="xpu",
        dev_prefixes=("/dev/dri/renderD",),
        torch_backend="xpu",
    ),
    "ascend": _AcceleratorGuard(
        name="ascend",
        dev_prefixes=("/dev/davinci", "/dev/hisi_hdc"),
        torch_backend="npu",
    ),
}

_ACCELERATOR_DEV_PREFIXES: tuple[str, ...] = tuple(
    dict.fromkeys(p for g in _ACCELERATOR_GUARDS.values() for p in g.dev_prefixes)
)
_TORCH_BACKENDS: tuple[str, ...] = tuple(
    dict.fromkeys(g.torch_backend for g in _ACCELERATOR_GUARDS.values())
)

_PRELOAD_IN_PROGRESS: bool = False
_PRELOAD_PROBE_CACHE: dict[str, tuple[bool, int, int, int]] = {}


def _maybe_prewarm_cute_dsl_identity(loaded: Sequence[str]) -> None:
    """Pre-populate CPU-only CuTe DSL AOT code/host identity before fork."""
    if not any(mod_name in _FULL_PRELOAD_AOT_TRIGGERS for mod_name in loaded):
        return
    with contextlib.suppress(Exception):
        aot_mod = sys.modules.get("vllm.utils.cute_dsl_aot_cache")
        if aot_mod is None:
            aot_mod = importlib.import_module("vllm.utils.cute_dsl_aot_cache")
        aot_mod.prewarm_code_identity()


def _run_subprocess_probe(
    code: str, *, no_site: bool = True
) -> tuple[bool, int, int, int]:
    cmd = [sys.executable, *(("-S",) if no_site else ()), "-c", code]
    try:
        res = subprocess.run(
            cmd,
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


def _probe_nvml_in_subprocess() -> tuple[bool, int, int, int]:
    """Query NVML availability, GPU count, and compute capability out-of-process."""
    return _run_subprocess_probe(_NVML_PROBE_CODE, no_site=True)


def _probe_backend_in_subprocess(backend: str) -> tuple[bool, int, int, int]:
    if backend == "nvidia":
        return _probe_nvml_in_subprocess()
    guard = _ACCELERATOR_GUARDS.get(backend)
    if guard is None or not guard.probe_code:
        return False, 0, 0, 0
    return _run_subprocess_probe(guard.probe_code, no_site=guard.probe_no_site)


def get_prefork_probe(backend: str) -> tuple[bool, int, int, int] | None:
    """Return cached `(available, count, major, minor)` from a fork-isolated probe
    for `backend` while warm-pool preload is active, or `None` outside preload."""
    if not _PRELOAD_IN_PROGRESS:
        return None
    cached = _PRELOAD_PROBE_CACHE.get(backend)
    if cached is None:
        raw = _probe_backend_in_subprocess(backend)
        cached = (raw[0], raw[1], 0, 0) if len(raw) == 2 else raw
        _PRELOAD_PROBE_CACHE[backend] = cached
    return cached


def get_prefork_nvml_probe() -> tuple[bool, int] | None:
    """Return `(nvml_available, device_count)` from a fork-isolated probe while
    warm-pool preload is active, or `None` outside preload."""
    probe = get_prefork_probe("nvidia")
    return None if probe is None else (probe[0], probe[1])


def get_prefork_device_capability() -> tuple[int, int] | None:
    """Return `(major, minor)` from the fork-isolated NVML probe while
    warm-pool preload is active, or `None` outside preload or unavailable."""
    probe = get_prefork_probe("nvidia")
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


def _open_accelerator_device_fds() -> list[tuple[int, str]]:
    """Return open accelerator device descriptors in the current process."""
    found: list[tuple[int, str]] = []
    try:
        names = os.listdir("/proc/self/fd")
    except OSError:
        return found
    for name in names:
        with contextlib.suppress(OSError, ValueError):
            fd = int(name)
            target = os.readlink(f"/proc/self/fd/{name}")
            if target.startswith(_ACCELERATOR_DEV_PREFIXES):
                found.append((fd, target))
    return found


def _initialized_torch_backends(torch_mod: Any) -> list[str]:
    if torch_mod is None:
        return []
    active: list[str] = []
    for name in _TORCH_BACKENDS:
        backend = getattr(torch_mod, name, None)
        is_init = getattr(backend, "is_initialized", None)
        if callable(is_init):
            with contextlib.suppress(Exception):
                if is_init():
                    active.append(name)
    return active


def _initialized_mgmt_libs() -> set[str]:
    return {
        name
        for name, guard in _ACCELERATOR_GUARDS.items()
        if guard.mgmt_initialized is not None and guard.mgmt_initialized()
    }


def _clear_cache_if_present(obj: Any) -> None:
    cache_clear = getattr(obj, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()


def _clear_prefork_device_caches() -> None:
    """Clear device/env caches populated during preload before `os.fork()`."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        for name in _TORCH_BACKENDS:
            _clear_cache_if_present(
                getattr(getattr(torch_mod, name, None), "device_count", None)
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
    rocm_plat = sys.modules.get("vllm.platforms.rocm")
    if rocm_plat is not None:
        for attr in ("on_gfx942", "on_gfx950", "on_mi3xx", "on_gfx9"):
            _clear_cache_if_present(getattr(rocm_plat, attr, None))
        rocm_cls = getattr(rocm_plat, "RocmPlatform", None)
        for attr in ("get_device_capability", "get_device_name", "device_count"):
            _clear_cache_if_present(getattr(rocm_cls, attr, None))
    plat_utils = sys.modules.get("vllm.utils.platform_utils")
    if plat_utils is not None:
        _clear_cache_if_present(getattr(plat_utils, "is_uva_available", None))
    quack_utils = sys.modules.get("quack.cute_dsl_utils")
    if quack_utils is not None:
        _clear_cache_if_present(
            getattr(quack_utils, "_get_device_capacity_cached", None)
        )


def preload_module_list(modules: Sequence[str]) -> tuple[list[str], float]:
    """Import `modules` best-effort with zero in-process accelerator init."""
    global _PRELOAD_IN_PROGRESS
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    t0 = time.monotonic()
    loaded: list[str] = []
    dev_fds_before = {fd for fd, _ in _open_accelerator_device_fds()}
    mgmt_init_before = _initialized_mgmt_libs()
    orig_device_count_nvml: Any = None
    orig_get_device_capability: Any = None
    torch_cuda_mod: Any = None

    def _prefork_get_device_capability(device: Any = None) -> tuple[int, int]:
        if _prefork_device_count_nvml() > 0:
            cap = get_prefork_device_capability()
            if cap is not None:
                return cap
        assert orig_get_device_capability is not None
        return orig_get_device_capability(device)

    def _maybe_patch_torch_nvml() -> None:
        nonlocal orig_device_count_nvml, orig_get_device_capability, torch_cuda_mod
        if torch_cuda_mod is not None:
            return
        torch_mod = sys.modules.get("torch")
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        if cuda_mod is not None and hasattr(cuda_mod, "_device_count_nvml"):
            torch_cuda_mod = cuda_mod
            orig_device_count_nvml = cuda_mod._device_count_nvml
            cuda_mod._device_count_nvml = _prefork_device_count_nvml
            if hasattr(cuda_mod, "get_device_capability"):
                orig_get_device_capability = cuda_mod.get_device_capability
                cuda_mod.get_device_capability = _prefork_get_device_capability

    _PRELOAD_IN_PROGRESS = True
    _PRELOAD_PROBE_CACHE.clear()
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
        _PRELOAD_PROBE_CACHE.clear()
        if torch_cuda_mod is not None and orig_device_count_nvml is not None:
            torch_cuda_mod._device_count_nvml = orig_device_count_nvml
        if torch_cuda_mod is not None and orig_get_device_capability is not None:
            torch_cuda_mod.get_device_capability = orig_get_device_capability
        _clear_prefork_device_caches()

    init_backends = _initialized_torch_backends(sys.modules.get("torch"))
    if init_backends:
        raise RuntimeError(
            f"Accelerator runtime ({', '.join(init_backends)}) was initialized "
            "during warm-pool preload; refusing to fork"
        )
    new_dev_fds = [
        (fd, target)
        for fd, target in _open_accelerator_device_fds()
        if fd not in dev_fds_before
    ]
    new_mgmt_init = sorted(_initialized_mgmt_libs() - mgmt_init_before)
    if new_dev_fds or new_mgmt_init:
        raise RuntimeError(
            "Accelerator driver/management state was initialized during warm-pool "
            f"preload (open_device_fds={new_dev_fds}, "
            f"mgmt_initialized={new_mgmt_init}); refusing to fork"
        )
    return loaded, time.monotonic() - t0
