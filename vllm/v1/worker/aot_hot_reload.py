# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-demand AOT operator cache hot-reload (CuTe-DSL `.cuteaot` & Triton)."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import sys
import threading
import time
import types
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import vllm.envs as envs
from vllm.utils.artifact_cache import DEFAULT_RACY_WINDOW_NS, file_sha256
from vllm.v1.worker.so_hot_swap import apply_versioned_so_swaps
from vllm.v1.worker.so_hot_swap import validate_so_swaps as validate_so_swaps

_ALLOWED_PREFIXES = ("vllm.", "flashinfer.", "humming.")
_ALLOWED_EXACT = frozenset({"vllm", "flashinfer", "humming"})
_TRITON_LOCK = threading.Lock()
_TRITON_INIT_NS = time.time_ns()
_TRITON_BASELINE: dict[str, tuple[int, int, str]] = {}


def matches_aot_patterns(candidates: Iterable[str], patterns: Sequence[str]) -> bool:
    """True when any non-'auto' pattern matches a candidate (glob or substring)."""
    lowered = [c.lower() for c in candidates if c]
    for raw in patterns:
        pat = raw.strip().lower()
        if not pat or pat == "auto":
            continue
        is_glob = any(ch in pat for ch in "*?[")
        if any(fnmatch.fnmatchcase(c, pat) if is_glob else (pat in c) for c in lowered):
            return True
    return False


def _triton_cache_dirs() -> list[str]:
    knob = getattr(
        getattr(getattr(sys.modules.get("triton"), "knobs", None), "cache", None),
        "dir",
        None,
    )
    raws = (
        os.environ.get("TRITON_CACHE_DIR"),
        knob if isinstance(knob, str) else None,
        os.path.join(envs.VLLM_CACHE_ROOT, "triton"),
    )
    seen: set[str] = set()
    out: list[str] = []
    for raw in raws:
        if (
            raw
            and (rp := os.path.realpath(os.path.expanduser(raw))) not in seen
            and os.path.isdir(rp)
        ):
            seen.add(rp)
            out.append(rp)
    return out


def _iter_triton_binary_files() -> Iterable[tuple[str, str, str]]:
    for root in _triton_cache_dirs():
        for dp, _, fns in os.walk(root):
            dir_hash = os.path.basename(dp)
            for fn in fns:
                if fn.endswith((".cubin", ".hsaco")) and not fn.startswith("."):
                    yield dir_hash, fn, os.path.realpath(os.path.join(dp, fn))


def snapshot_triton_cache_baseline() -> int:
    """Record current `(mtime_ns, size, sha256)` for binaries under TRITON_CACHE_DIR."""
    count = 0
    with _TRITON_LOCK:
        for _, _, rp in _iter_triton_binary_files():
            try:
                st = os.stat(rp)
                _TRITON_BASELINE[rp] = (st.st_mtime_ns, st.st_size, file_sha256(rp))
                count += 1
            except OSError:
                continue
    return count


def _scan_triton_disk_updates() -> tuple[
    set[str], set[str], dict[tuple[str, str], str]
]:
    now_ns = time.time_ns()
    mod_names: set[str] = set()
    mod_hashes: set[str] = set()
    disk_shas: dict[tuple[str, str], str] = {}
    with _TRITON_LOCK:
        for dir_hash, fn, rp in _iter_triton_binary_files():
            try:
                st = os.stat(rp)
            except OSError:
                continue
            prev = _TRITON_BASELINE.get(rp)
            racy = abs(now_ns - st.st_mtime_ns) <= DEFAULT_RACY_WINDOW_NS
            if prev and (st.st_mtime_ns, st.st_size) == prev[:2] and not racy:
                sha, changed = prev[2], False
            else:
                try:
                    sha = file_sha256(rp)
                except OSError:
                    continue
                changed = prev[2] != sha if prev else st.st_mtime_ns >= _TRITON_INIT_NS
            _TRITON_BASELINE[rp] = (st.st_mtime_ns, st.st_size, sha)
            stem = os.path.splitext(fn)[0]
            kname = stem
            meta_path = os.path.join(os.path.dirname(rp), f"{stem}.json")
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, encoding="utf-8") as mf:
                        kname = str(json.load(mf).get("name") or stem)
                except (OSError, ValueError):
                    pass
            disk_shas[(dir_hash, kname)] = disk_shas[("", kname)] = sha
            if changed:
                mod_names.update((stem, kname))
                mod_hashes.add(dir_hash)
    return mod_names, mod_hashes, disk_shas


def _inst_dict(obj: Any) -> dict[str, Any] | None:
    try:
        d = object.__getattribute__(obj, "__dict__")
        return d if isinstance(d, dict) else None
    except AttributeError:
        return None


def _iter_triton_kernels() -> list[tuple[Any, list[Any], str, str]]:
    found: dict[int, tuple[Any, list[Any], str, str]] = {}
    unwrap_prefixes = _ALLOWED_PREFIXES + ("triton.",)

    def visit(obj: Any, mod_name: str, attr_name: str) -> None:
        autotuners: list[Any] = []
        cur, seen = obj, set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if isinstance(cur, (types.ModuleType, type)):
                return
            d = _inst_dict(cur)
            if d is None:
                return
            cls = type(cur)
            tname = cls.__name__
            if tname == "JITFunction" and ("cache" in d or "device_caches" in d):
                entry = found.setdefault(id(cur), (cur, [], mod_name, attr_name))
                for at in autotuners:
                    if all(at is not prev for prev in entry[1]):
                        entry[1].append(at)
                return
            is_wrapper = tname in ("Autotuner", "CachingAutotuner", "Heuristics")
            if is_wrapper and "fn" in d and "cache" in d:
                autotuners.append(cur)
            if not (is_wrapper or cls.__module__.startswith(unwrap_prefixes)):
                return
            cur = d.get("fn") or d.get("_kernel") or d.get("kernel")

    for mod_name, mod in list(sys.modules.items()):
        if not (mod_name in _ALLOWED_EXACT or mod_name.startswith(_ALLOWED_PREFIXES)):
            continue
        mdict = _inst_dict(mod) if mod is not None else None
        if mdict is None:
            continue
        for attr_name, val in list(mdict.items()):
            visit(val, mod_name, attr_name)
            if isinstance(val, dict):
                for sub_val in list(val.values()):
                    visit(sub_val, mod_name, attr_name)
    return list(found.values())


def _compiled_entries(jit_fn: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(cache := getattr(jit_fn, "cache", None), dict):
        for val in cache.values():
            out.extend(val.values() if isinstance(val, dict) else (val,))
    if isinstance(dev_caches := getattr(jit_fn, "device_caches", None), dict):
        for val in dev_caches.values():
            if isinstance(val, tuple) and val and isinstance(val[0], dict):
                out.extend(val[0].values())
    return out


def _clear_triton_kernel(jit_fn: Any, autotuners: Sequence[Any]) -> int:
    cleared = 0
    if isinstance(cache := getattr(jit_fn, "cache", None), dict) and cache:
        if all(isinstance(v, dict) for v in cache.values()):
            for sub in cache.values():
                cleared += len(sub)
                sub.clear()
        else:
            cleared += len(cache)
            cache.clear()
    if isinstance(dev_caches := getattr(jit_fn, "device_caches", None), dict):
        for val in dev_caches.values():
            if isinstance(val, tuple) and val and isinstance(val[0], dict):
                cleared += len(val[0])
                val[0].clear()
                if len(val) > 1 and isinstance(val[1], dict):
                    val[1].clear()
    for at in autotuners:
        if isinstance(at_cache := getattr(at, "cache", None), dict) and at_cache:
            cleared += len(at_cache)
            at_cache.clear()
    return cleared


def reload_triton_aot_caches(patterns: Sequence[str]) -> list[str]:
    """Evict matching or disk-updated Triton `JITFunction` / `Autotuner` entries."""
    use_auto = any(p.strip().lower() == "auto" for p in patterns)
    has_exp = any(p.strip() and p.strip().lower() != "auto" for p in patterns)
    mod_names, mod_hashes, disk_shas = (
        _scan_triton_disk_updates() if use_auto else (set(), set(), {})
    )
    evicted: list[str] = []
    for jit_fn, autotuners, mod_name, attr_name in _iter_triton_kernels():
        src = getattr(jit_fn, "fn", None) or jit_fn
        fn_name = getattr(src, "__name__", None) or attr_name
        fn_mod = getattr(src, "__module__", None) or mod_name
        qual = f"{fn_mod}:{fn_name}"
        hit = has_exp and matches_aot_patterns(
            (fn_name, fn_mod, qual, attr_name), patterns
        )
        if not hit and use_auto:
            hit = fn_name in mod_names
            for ck in () if hit else _compiled_entries(jit_fn):
                ck_hash = str(getattr(ck, "hash", "") or "")
                asm = getattr(ck, "asm", None)
                raw = (
                    (asm.get("cubin") or asm.get("hsaco"))
                    if isinstance(asm, Mapping)
                    else None
                )
                dsha = disk_shas.get((ck_hash, fn_name)) or disk_shas.get(("", fn_name))
                if (ck_hash and ck_hash in mod_hashes) or (
                    isinstance(raw, (bytes, bytearray))
                    and dsha
                    and hashlib.sha256(raw).hexdigest() != dsha
                ):
                    hit = True
                    break
        if hit and _clear_triton_kernel(jit_fn, autotuners) > 0:
            evicted.append(qual)
    return sorted(set(evicted))


def apply_aot_hot_reload(
    aot_patterns: Sequence[str] | None = None,
    so_swaps: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Reload modified/matching CuTe & Triton AOT caches and swap versioned `.so`."""
    t0 = time.perf_counter()
    cute_evicted: list[str] = []
    triton_evicted: list[str] = []
    if aot_patterns:
        from vllm.utils.cute_dsl_aot_cache import reload_modified_aot_entries

        cute_evicted = list(
            reload_modified_aot_entries(patterns=list(aot_patterns)).get(
                "cute_evicted", ()
            )
        )
        triton_evicted = reload_triton_aot_caches(aot_patterns)
    so_swapped = apply_versioned_so_swaps(so_swaps) if so_swaps else []
    return {
        "cute_evicted": cute_evicted,
        "triton_evicted": triton_evicted,
        "so_swapped": so_swapped,
        "aot_reload_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
