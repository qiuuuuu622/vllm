# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Versioned shared-library symbol hot-swapper without unsafe `dlclose`."""

from __future__ import annotations

import ctypes
import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import threading
from collections.abc import Mapping
from typing import Any

from vllm.utils.artifact_cache import file_sha256

_ALLOWED_PREFIXES = ("vllm.", "flashinfer.", "humming.")
_ALLOWED_EXACT = frozenset({"vllm", "flashinfer", "humming"})
_SO_LOCK = threading.Lock()
_LOADED_SO_DIGESTS: dict[str, str] = {}
_TARGET_SO_PATHS: dict[str, str] = {}
_RETAINED_SO_HANDLES: list[Any] = []


def _is_allowed_module(name: str) -> bool:
    return name in _ALLOWED_EXACT or name.startswith(_ALLOWED_PREFIXES)


def validate_so_swaps(raw: Mapping[str, Any] | str | None) -> dict[str, str] | None:
    """Validate `{'pkg.mod:attr': '/path/to/new_<sha12>.so:symbol'}` mappings."""
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw.strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string for so_swaps: {exc}") from exc
    else:
        parsed = raw
    if not isinstance(parsed, Mapping):
        raise ValueError(f"so_swaps must be a mapping, got {type(parsed).__name__}")
    if not parsed:
        return None
    from vllm.v1.worker.hot_reload import validate_reload_module_name

    out: dict[str, str] = {}
    for target, spec in parsed.items():
        if not isinstance(target, str) or ":" not in target:
            raise ValueError(
                f"Invalid so_swaps target {target!r}; expected 'module:attr'"
            )
        mod_name, _, attr_path = target.partition(":")
        validate_reload_module_name(mod_name)
        if not attr_path or any(not p.isidentifier() for p in attr_path.split(".")):
            raise ValueError(f"Invalid attribute path in so_swaps target {target!r}")
        if not isinstance(spec, str) or ":" not in spec or "\x00" in spec:
            raise ValueError(
                f"Invalid so_swaps source {spec!r}; "
                "expected '/path/to/lib_<sha>.so:symbol'"
            )
        so_path, _, symbol = spec.rpartition(":")
        base = os.path.basename(so_path)
        if (
            not so_path
            or not symbol.isidentifier()
            or not (base.endswith((".so", ".dylib")) or ".so." in base)
        ):
            raise ValueError(f"Invalid shared library or symbol in so_swaps: {spec!r}")
        out[target] = f"{so_path}:{symbol}"
    return out


def apply_versioned_so_swaps(so_swaps: Mapping[str, str]) -> list[str]:
    """Load versioned `.so` libraries without `dlclose` and rebind callables."""
    validated = validate_so_swaps(so_swaps) or {}
    prepared: list[tuple[str, str, str, str, str, str]] = []
    with _SO_LOCK:
        for target, spec in validated.items():
            mod_name, _, attr_path = target.partition(":")
            so_path, _, symbol = spec.rpartition(":")
            real_path = os.path.realpath(so_path)
            if not os.path.isfile(real_path):
                raise FileNotFoundError(f"so_swaps library not found: {real_path}")
            digest = file_sha256(real_path)
            prev_digest = _LOADED_SO_DIGESTS.get(real_path)
            if prev_digest is not None and prev_digest != digest:
                raise ValueError(
                    f"Refusing in-place overwritten library {real_path!r}; "
                    "use a content-hashed filename to avoid stale dlopen "
                    "or duplicate TORCH_LIBRARY registration."
                )
            for loaded_mod in list(sys.modules.values()):
                mod_file = getattr(loaded_mod, "__file__", None)
                if (
                    isinstance(mod_file, str)
                    and os.path.realpath(mod_file) == real_path
                    and prev_digest is None
                ):
                    _LOADED_SO_DIGESTS[real_path] = digest
            prepared.append((target, mod_name, attr_path, real_path, symbol, digest))

        swapped: list[str] = []
        for target, mod_name, attr_path, real_path, symbol, digest in prepared:
            mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
            parts = attr_path.split(".")
            owner: Any = mod
            for part in parts[:-1]:
                owner = getattr(owner, part)
            leaf = parts[-1]
            old_fn = getattr(owner, leaf, None)

            cdll = ctypes.CDLL(real_path, mode=ctypes.RTLD_LOCAL)
            _RETAINED_SO_HANDLES.append(cdll)
            _LOADED_SO_DIGESTS[real_path] = digest
            if not symbol.startswith("PyInit_") and hasattr(cdll, symbol):
                new_fn: Any = getattr(cdll, symbol)
                if hasattr(old_fn, "argtypes") and old_fn.argtypes is not None:
                    new_fn.argtypes = old_fn.argtypes
                if hasattr(old_fn, "restype"):
                    new_fn.restype = old_fn.restype
            else:
                stem = os.path.basename(real_path).split(".")[0]
                loader = importlib.machinery.ExtensionFileLoader(stem, real_path)
                ext_spec = importlib.util.spec_from_loader(stem, loader)
                if ext_spec is None:
                    raise ImportError(f"Cannot build extension spec for {real_path}")
                ext_mod = importlib.util.module_from_spec(ext_spec)
                loader.exec_module(ext_mod)
                _RETAINED_SO_HANDLES.append(ext_mod)
                new_fn = getattr(ext_mod, symbol)

            setattr(owner, leaf, new_fn)
            _TARGET_SO_PATHS[target] = real_path
            if old_fn is not None:
                for mname, mobj in list(sys.modules.items()):
                    if mobj is not None and _is_allowed_module(mname):
                        mdict = getattr(mobj, "__dict__", None)
                        if isinstance(mdict, dict):
                            for k, v in list(mdict.items()):
                                if v is old_fn:
                                    mdict[k] = new_fn
            swapped.append(f"{target}->{real_path}:{symbol}")
    return swapped
