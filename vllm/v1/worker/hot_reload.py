# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-process live hot-reload helpers for fast dev/tuning iterations.

Supports updating process environment variables, clearing cached `vllm.envs`
lookups, reloading allowlisted Python modules (`vllm.*`, `flashinfer.*`,
`humming.*`) from mounted overlays, and optionally recapturing CUDA graphs
without restarting the container or reloading model weights.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

ALLOWED_RELOAD_MODULE_PREFIXES: tuple[str, ...] = (
    "vllm.",
    "flashinfer.",
    "humming.",
)
ALLOWED_RELOAD_EXACT_MODULES: frozenset[str] = frozenset(
    {
        "vllm",
        "flashinfer",
        "humming",
    }
)
VALID_RECAPTURE_MODES: frozenset[str] = frozenset(
    {
        "full",
        "piecewise",
        "decode",
        "inner",
        "speculator",
        "encoder",
    }
)
_RECAPTURE_MODE_ALIASES: dict[str, str] = {
    "decode": "full",
}
# Init-time-allocated or weight/layout-shaping env vars that MUST NOT be
# mutated on a live worker via `hot_reload_tune`; changing them post-init
# leaves mismatched buffers, RDMA contexts, or layer state (or triggers GPU
# faults) and requires a full worker restart/redeploy.
HOT_RELOAD_DISALLOWED_ENV_VARS: frozenset[str] = frozenset(
    {
        "VLLM_KIMI_K3_DEFER_LAST_COMBINE",
        "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT",
        "VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS",
        "VLLM_FLASHINFER_RDMA_DISPATCH_NUM_CONTEXTS",
        "VLLM_FLASHINFER_RDMA_COMBINE_NUM_CONTEXTS",
        "VLLM_FLASHINFER_RDMA_GIN",
        "FLASHINFER_RDMA_GIN",
        "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE",
        "VLLM_DCP_GATHER_MAX_TOKENS",
    }
)
# Compiled FlashInfer SM120 DSA sample tile switch values; unsupported tile
# sizes (e.g. "48") can trigger illegal instruction / GPU Xid 13.
VALID_SM120_DSA_SAMPLE_TILES: frozenset[str] = frozenset({"12", "32", "64"})


def validate_hot_reload_env_updates(
    env_updates: Mapping[str, str | None],
) -> str | None:
    """Validate normalized `env_updates` against init-time denylist and
    value-safety rules. Returns an actionable error string if invalid, else None."""
    blocked = sorted(
        key for key in env_updates if key in HOT_RELOAD_DISALLOWED_ENV_VARS
    )
    if blocked:
        return (
            "Refused to mutate init-time/unsafe environment variable(s) via "
            f"hot_reload_tune: {', '.join(blocked)}. Restart or redeploy the "
            "serving worker with these environment variables set at startup."
        )
    if "FLASHINFER_SM120_DSA_SAMPLE_TILES" in env_updates:
        tile_val = env_updates["FLASHINFER_SM120_DSA_SAMPLE_TILES"]
        if tile_val is not None and tile_val not in VALID_SM120_DSA_SAMPLE_TILES:
            allowed = ", ".join(sorted(VALID_SM120_DSA_SAMPLE_TILES))
            return (
                f"Invalid FLASHINFER_SM120_DSA_SAMPLE_TILES={tile_val!r} for "
                f"hot_reload_tune; expected one of {{{allowed}}} (or None/unset) "
                "to match FlashInfer SM120 compiled tile switches and prevent "
                "GPU Xid 13."
            )
    return None


def build_hot_reload_error_result(
    error: str,
    *,
    role: str = "worker",
    rank: int | None = None,
    local_rank: int | None = None,
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Build a structured `ok=False` hot-reload result without mutating state."""
    return {
        "ok": False,
        "status": "error",
        "error": error,
        "pid": os.getpid(),
        "role": role,
        "rank": rank,
        "local_rank": local_rank,
        "elapsed_s": round(elapsed_s, 4),
        "elapsed_ms": round(elapsed_s * 1000.0, 2),
        "phase_elapsed_s": {
            "env_s": 0.0,
            "reload_s": 0.0,
            "recapture_s": 0.0,
        },
        "phase_elapsed_ms": {
            "env_ms": 0.0,
            "reload_ms": 0.0,
            "recapture_ms": 0.0,
        },
        "applied_env": {},
        "envs_cache_cleared": False,
        "reloaded_modules": [],
        "aot_reload": {
            "cute_evicted": [],
            "triton_evicted": [],
            "so_swapped": [],
            "aot_reload_ms": 0.0,
        },
        "recaptured_cudagraphs": False,
        "recapture_modes": None,
        "recapture_sizes": None,
        "lazy_recapture": False,
    }


def validate_reload_module_name(name: Any) -> str:
    """Validate that `name` is a well-formed dotted module under an allowed
    package prefix (`vllm.*`, `flashinfer.*`, `humming.*`)."""
    if not isinstance(name, str):
        raise ValueError(
            f"reload_modules entries must be strings, got {type(name).__name__}"
        )
    if not name or name.strip() != name:
        raise ValueError(f"Invalid module name for reload: {name!r}")
    parts = name.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        raise ValueError(f"Invalid Python module path for reload: {name!r}")
    if name not in ALLOWED_RELOAD_EXACT_MODULES and not name.startswith(
        ALLOWED_RELOAD_MODULE_PREFIXES
    ):
        allowed = ", ".join(f"{p}*" for p in ALLOWED_RELOAD_MODULE_PREFIXES)
        raise ValueError(
            f"Module {name!r} is not allowed for hot-reload; "
            f"only modules matching ({allowed}) may be reloaded."
        )
    return name


def _maybe_parse_json_str(value: Any, *, field_name: str) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON string for {field_name}: {exc}") from exc


def _parse_bool_arg(value: Any, *, field_name: str) -> bool:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes"):
            return True
        if lowered in ("0", "false", "no", ""):
            return False
        raise ValueError(f"Invalid boolean for {field_name}: {value!r}")
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be a bool, got {type(value).__name__}")


def normalize_hot_reload_extra_args(
    aot_patterns: Sequence[str] | str | None = None,
    so_swaps: Mapping[str, Any] | str | None = None,
    recapture_sizes: Sequence[int] | str | None = None,
    lazy_recapture: bool | str = False,
) -> tuple[list[str] | None, dict[str, str] | None, list[int] | None, bool]:
    """Normalize optional AOT hot-reload and selective/lazy CG arguments."""
    from vllm.v1.worker.aot_hot_reload import validate_so_swaps

    norm_patterns: list[str] | None = None
    if aot_patterns is not None:
        if isinstance(aot_patterns, str):
            stripped = aot_patterns.strip()
            if not stripped:
                raw_pats: Sequence[Any] = ()
            elif stripped.startswith("["):
                raw_pats = _maybe_parse_json_str(stripped, field_name="aot_patterns")
            else:
                raw_pats = [p.strip() for p in stripped.split(",") if p.strip()]
        else:
            raw_pats = aot_patterns
        if isinstance(raw_pats, (str, bytes)) or not isinstance(raw_pats, Sequence):
            raise ValueError(
                "aot_patterns must be a list of pattern strings, "
                f"got {type(raw_pats).__name__}"
            )
        dedup_pats: list[str] = []
        seen_pats: set[str] = set()
        for pat in raw_pats:
            if not isinstance(pat, str) or not pat.strip() or "\x00" in pat:
                raise ValueError(f"Invalid aot_patterns entry: {pat!r}")
            clean = pat.strip()
            if clean not in seen_pats:
                seen_pats.add(clean)
                dedup_pats.append(clean)
        norm_patterns = dedup_pats or None

    norm_swaps = validate_so_swaps(so_swaps)

    norm_sizes: list[int] | None = None
    if recapture_sizes is not None:
        if isinstance(recapture_sizes, str):
            stripped_s = recapture_sizes.strip()
            if not stripped_s:
                raw_sizes: Sequence[Any] = ()
            elif stripped_s.startswith("["):
                raw_sizes = _maybe_parse_json_str(
                    stripped_s, field_name="recapture_sizes"
                )
            else:
                raw_sizes = [
                    int(tok.strip()) for tok in stripped_s.split(",") if tok.strip()
                ]
        else:
            raw_sizes = recapture_sizes
        if isinstance(raw_sizes, (str, bytes)) or not isinstance(raw_sizes, Sequence):
            raise ValueError(
                "recapture_sizes must be a list of positive ints, "
                f"got {type(raw_sizes).__name__}"
            )
        dedup_sizes: list[int] = []
        seen_sizes: set[int] = set()
        for sz in raw_sizes:
            if isinstance(sz, bool) or not isinstance(sz, int) or sz <= 0:
                raise ValueError(
                    f"recapture_sizes entries must be positive ints, got {sz!r}"
                )
            if sz not in seen_sizes:
                seen_sizes.add(sz)
                dedup_sizes.append(sz)
        norm_sizes = dedup_sizes or None

    norm_lazy = _parse_bool_arg(lazy_recapture, field_name="lazy_recapture")
    return norm_patterns, norm_swaps, norm_sizes, norm_lazy


def normalize_hot_reload_args(
    env_updates: Mapping[str, Any] | str | None = None,
    reload_modules: Sequence[str] | str | None = None,
    recapture_cudagraphs: bool | str = False,
    recapture_modes: Sequence[str] | str | None = None,
) -> tuple[dict[str, str | None], list[str], bool, list[str] | None]:
    """Normalize and validate all `hot_reload_tune` inputs up front so invalid
    requests fail before mutating environment or module state."""
    parsed_env = _maybe_parse_json_str(env_updates, field_name="env_updates")
    normalized_env: dict[str, str | None] = {}
    if parsed_env is not None:
        if not isinstance(parsed_env, Mapping):
            raise ValueError(
                f"env_updates must be a JSON object/mapping, "
                f"got {type(parsed_env).__name__}"
            )
        for key, raw_val in parsed_env.items():
            if not isinstance(key, str) or not key or "=" in key or "\x00" in key:
                raise ValueError(f"Invalid environment variable name: {key!r}")
            if raw_val is None:
                normalized_env[key] = None
            elif isinstance(raw_val, bool):
                normalized_env[key] = "1" if raw_val else "0"
            elif isinstance(raw_val, (str, int, float)):
                val_str = str(raw_val)
                if "\x00" in val_str:
                    raise ValueError(f"Environment variable {key!r} contains NUL byte")
                normalized_env[key] = val_str
            else:
                raise ValueError(
                    f"env_updates[{key!r}] must be str/int/float/bool/None, "
                    f"got {type(raw_val).__name__}"
                )

    parsed_mods = _maybe_parse_json_str(reload_modules, field_name="reload_modules")
    normalized_mods: list[str] = []
    if parsed_mods is not None:
        if isinstance(parsed_mods, (str, bytes)) or not isinstance(
            parsed_mods, Sequence
        ):
            raise ValueError(
                f"reload_modules must be a list of module names, "
                f"got {type(parsed_mods).__name__}"
            )
        seen: set[str] = set()
        for mod in parsed_mods:
            valid = validate_reload_module_name(mod)
            if valid not in seen:
                seen.add(valid)
                normalized_mods.append(valid)

    if isinstance(recapture_cudagraphs, str):
        lowered = recapture_cudagraphs.strip().lower()
        if lowered in ("1", "true", "yes"):
            normalized_recapture = True
        elif lowered in ("0", "false", "no", ""):
            normalized_recapture = False
        else:
            raise ValueError(
                f"Invalid boolean for recapture_cudagraphs: {recapture_cudagraphs!r}"
            )
    elif isinstance(recapture_cudagraphs, bool):
        normalized_recapture = recapture_cudagraphs
    else:
        raise ValueError(
            f"recapture_cudagraphs must be a bool, "
            f"got {type(recapture_cudagraphs).__name__}"
        )

    parsed_modes = _maybe_parse_json_str(recapture_modes, field_name="recapture_modes")
    normalized_modes: list[str] | None = None
    if parsed_modes is not None:
        if isinstance(parsed_modes, (str, bytes)) or not isinstance(
            parsed_modes, Sequence
        ):
            raise ValueError(
                f"recapture_modes must be a list of mode names, "
                f"got {type(parsed_modes).__name__}"
            )
        deduped_modes: list[str] = []
        seen_modes: set[str] = set()
        for mode in parsed_modes:
            if not isinstance(mode, str):
                raise ValueError(
                    f"recapture_modes entries must be strings, "
                    f"got {type(mode).__name__}"
                )
            lowered_mode = mode.strip().lower()
            if lowered_mode not in VALID_RECAPTURE_MODES:
                raise ValueError(
                    f"Unsupported recapture mode {mode!r}; expected one of "
                    f"{sorted(VALID_RECAPTURE_MODES)}"
                )
            canonical = _RECAPTURE_MODE_ALIASES.get(lowered_mode, lowered_mode)
            if canonical not in seen_modes:
                seen_modes.add(canonical)
                deduped_modes.append(canonical)
        normalized_modes = deduped_modes or None

    return (
        normalized_env,
        normalized_mods,
        normalized_recapture,
        normalized_modes,
    )


def clear_vllm_envs_cache() -> bool:
    """Clear cached `vllm.envs` values if `enable_envs_cache()` is active."""
    import vllm.envs as envs

    if envs._is_envs_cache_enabled():
        envs.__getattr__.cache_clear()
        return True
    return False


def apply_env_updates(
    env_updates: Mapping[str, str | None],
) -> dict[str, str | None]:
    """Apply `env_updates` to `os.environ` (`None` deletes the key)."""
    applied: dict[str, str | None] = {}
    for key, value in env_updates.items():
        if value is None:
            os.environ.pop(key, None)
            applied[key] = None
        else:
            os.environ[key] = value
            applied[key] = value
    return applied


def reload_allowed_modules(reload_modules: Sequence[str]) -> list[str]:
    """Invalidate import finder caches and reload allowlisted modules in order."""
    validated = [validate_reload_module_name(m) for m in reload_modules]
    if not validated:
        return []
    importlib.invalidate_caches()
    reloaded: list[str] = []
    for mod_name in validated:
        existing = sys.modules.get(mod_name)
        if existing is not None:
            importlib.reload(existing)
        else:
            importlib.import_module(mod_name)
        reloaded.append(mod_name)
    return reloaded


def apply_process_hot_reload(
    env_updates: Mapping[str, Any] | str | None = None,
    reload_modules: Sequence[str] | str | None = None,
    recapture_cudagraphs: bool | str = False,
    *,
    recapture_modes: Sequence[str] | str | None = None,
    aot_patterns: Sequence[str] | str | None = None,
    so_swaps: Mapping[str, Any] | str | None = None,
    recapture_sizes: Sequence[int] | str | None = None,
    lazy_recapture: bool | str = False,
    recapture_fn: Callable[..., bool] | None = None,
    role: str = "worker",
    rank: int | None = None,
    local_rank: int | None = None,
    skip_env_reload_pid: int | None = None,
) -> dict[str, Any]:
    """Apply hot-reload updates in the current process and return timing JSON."""
    t_total = time.perf_counter()
    norm_env, norm_mods, norm_recapture, norm_modes = normalize_hot_reload_args(
        env_updates=env_updates,
        reload_modules=reload_modules,
        recapture_cudagraphs=recapture_cudagraphs,
        recapture_modes=recapture_modes,
    )
    norm_aot_patterns, norm_so_swaps, norm_sizes, norm_lazy = (
        normalize_hot_reload_extra_args(
            aot_patterns=aot_patterns,
            so_swaps=so_swaps,
            recapture_sizes=recapture_sizes,
            lazy_recapture=lazy_recapture,
        )
    )
    env_error = validate_hot_reload_env_updates(norm_env)
    if env_error is not None:
        logger.warning("hot_reload_tune rejected: %s", env_error)
        return build_hot_reload_error_result(
            env_error,
            role=role,
            rank=rank,
            local_rank=local_rank,
            elapsed_s=time.perf_counter() - t_total,
        )

    same_pid_skip = (
        skip_env_reload_pid is not None and skip_env_reload_pid == os.getpid()
    )

    t_env = time.perf_counter()
    if same_pid_skip:
        applied_env = dict(norm_env)
        envs_cache_cleared = False
    else:
        applied_env = apply_env_updates(norm_env)
        envs_cache_cleared = clear_vllm_envs_cache()
    env_s = time.perf_counter() - t_env

    t_reload = time.perf_counter()
    if same_pid_skip:
        reloaded = list(norm_mods)
    else:
        reloaded = reload_allowed_modules(norm_mods)
        if reloaded:
            envs_cache_cleared = clear_vllm_envs_cache() or envs_cache_cleared
    aot_receipt: dict[str, Any] = {
        "cute_evicted": [],
        "triton_evicted": [],
        "so_swapped": [],
        "aot_reload_ms": 0.0,
    }
    if norm_aot_patterns or norm_so_swaps:
        from vllm.v1.worker.aot_hot_reload import apply_aot_hot_reload

        aot_receipt = apply_aot_hot_reload(
            aot_patterns=norm_aot_patterns,
            so_swaps=norm_so_swaps,
        )
    reload_s = time.perf_counter() - t_reload

    t_recapture = time.perf_counter()
    recaptured = False
    should_recapture = norm_recapture or bool(norm_sizes) or norm_lazy
    if should_recapture and recapture_fn is not None:
        try:
            recaptured = bool(
                recapture_fn(
                    norm_modes,
                    recapture_sizes=norm_sizes,
                    lazy_recapture=norm_lazy,
                )
            )
        except TypeError:
            recaptured = bool(recapture_fn(norm_modes))
    recapture_s = time.perf_counter() - t_recapture

    total_s = time.perf_counter() - t_total
    return {
        "ok": True,
        "status": "ok",
        "pid": os.getpid(),
        "role": role,
        "rank": rank,
        "local_rank": local_rank,
        "elapsed_s": round(total_s, 4),
        "elapsed_ms": round(total_s * 1000.0, 2),
        "phase_elapsed_s": {
            "env_s": round(env_s, 4),
            "reload_s": round(reload_s, 4),
            "recapture_s": round(recapture_s, 4),
        },
        "phase_elapsed_ms": {
            "env_ms": round(env_s * 1000.0, 2),
            "reload_ms": round(reload_s * 1000.0, 2),
            "recapture_ms": round(recapture_s * 1000.0, 2),
        },
        "applied_env": applied_env,
        "envs_cache_cleared": envs_cache_cleared,
        "reloaded_modules": reloaded,
        "aot_reload": aot_receipt,
        "recaptured_cudagraphs": recaptured,
        "recapture_modes": norm_modes,
        "recapture_sizes": norm_sizes,
        "lazy_recapture": norm_lazy,
    }


def aggregate_hot_reload_results(
    *,
    engine_core_result: dict[str, Any],
    rank_results: list[dict[str, Any]],
    dp_rank: int,
    total_elapsed_s: float,
    workers_elapsed_s: float,
) -> dict[str, Any]:
    """Aggregate EngineCore + worker rank results for one DP engine."""
    ok = bool(engine_core_result.get("ok", False)) and all(
        isinstance(r, dict) and bool(r.get("ok", False)) for r in rank_results
    )
    recaptured = any(
        isinstance(r, dict) and bool(r.get("recaptured_cudagraphs", False))
        for r in rank_results
    )
    core_phases_s = engine_core_result.get("phase_elapsed_s", {})
    env_s = float(core_phases_s.get("env_s", 0.0))
    reload_s = float(core_phases_s.get("reload_s", 0.0))
    error = engine_core_result.get("error")
    if not error:
        for r in rank_results:
            if isinstance(r, dict) and r.get("error"):
                error = r["error"]
                break
    cute_evicted: set[str] = set()
    triton_evicted: set[str] = set()
    so_swapped: set[str] = set()
    max_aot_ms = 0.0
    for r in rank_results:
        if isinstance(r, dict) and isinstance(r.get("aot_reload"), dict):
            ar = r["aot_reload"]
            cute_evicted.update(ar.get("cute_evicted") or ())
            triton_evicted.update(ar.get("triton_evicted") or ())
            so_swapped.update(ar.get("so_swapped") or ())
            max_aot_ms = max(max_aot_ms, float(ar.get("aot_reload_ms", 0.0)))
    first_rank = next((r for r in rank_results if isinstance(r, dict)), {})
    out = {
        "ok": ok,
        "status": "ok" if ok else "error",
        "dp_rank": dp_rank,
        "elapsed_s": round(total_elapsed_s, 4),
        "elapsed_ms": round(total_elapsed_s * 1000.0, 2),
        "phase_elapsed_s": {
            "engine_core_env_s": round(env_s, 4),
            "engine_core_reload_s": round(reload_s, 4),
            "workers_s": round(workers_elapsed_s, 4),
        },
        "phase_elapsed_ms": {
            "engine_core_env_ms": round(env_s * 1000.0, 2),
            "engine_core_reload_ms": round(reload_s * 1000.0, 2),
            "workers_ms": round(workers_elapsed_s * 1000.0, 2),
        },
        "applied_env": engine_core_result.get("applied_env", {}),
        "envs_cache_cleared": bool(engine_core_result.get("envs_cache_cleared", False))
        or any(
            isinstance(r, dict) and bool(r.get("envs_cache_cleared", False))
            for r in rank_results
        ),
        "reloaded_modules": engine_core_result.get("reloaded_modules", []),
        "aot_reload": {
            "cute_evicted": sorted(cute_evicted),
            "triton_evicted": sorted(triton_evicted),
            "so_swapped": sorted(so_swapped),
            "aot_reload_ms": round(max_aot_ms, 2),
        },
        "recaptured_cudagraphs": recaptured,
        "recapture_modes": engine_core_result.get("recapture_modes"),
        "recapture_sizes": first_rank.get(
            "recapture_sizes", engine_core_result.get("recapture_sizes")
        ),
        "lazy_recapture": bool(
            first_rank.get(
                "lazy_recapture", engine_core_result.get("lazy_recapture", False)
            )
        ),
        "engine_core": engine_core_result,
        "rank_results": rank_results,
    }
    if error:
        out["error"] = error
    return out
