# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persist and reuse the memory-profiling result across engine boots.

On startup, vLLM measures how much GPU memory the KV cache can use and
computes the `--kv-cache-memory` value that reproduces that allocation.
For a fixed (model, config, hardware, library) combination the result is
deterministic, yet it is re-measured on every boot.

When `VLLM_ENABLE_STARTUP_PLAN=1`, each worker persists that value under
`{VLLM_CACHE_ROOT}/startup_plan/` (regenerable derived state, alongside
the torch.compile cache), keyed by a fingerprint of everything the value
depends on, and later boots apply it automatically -- skipping the
memory-profiling measurement and the CUDA-graph memory estimation pass --
if and only if the fingerprint matches and the device has at least as much
free memory as when the plan was recorded. On any mismatch the worker
falls back to full profiling, so a stale plan costs nothing and is never
trusted.

Ranks in lockstep apply their plans together or not at all, and the key covers
the sizing settings the compile factors leave out; see `startup_plan_safety`.
"""

import hashlib
import json
import os
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.utils import hash_factors
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.artifact_cache import atomic_write_json, read_json
from vllm.v1.worker.startup_plan_safety import (
    agree_on_plan,
    lacks_free_memory,
    memory_sizing_factors,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

PLAN_SCHEMA_VERSION = 2

# Top-level `VllmConfig.compile_factors()` sections that never affect GPU
# weights, activations, workspaces, KV layout, batch bounds, or CUDA graphs.
_IGNORED_TOP_LEVEL_COMPILE_SECTIONS = frozenset(
    {
        "profiler",
        "observability",
        "structured_outputs",
        "load",
        "device",
    }
)
_IGNORED_MODEL_COMPILE_FIELDS = frozenset(
    {
        "generation_config",
        "override_generation_config",
        "trust_remote_code",
        "revision",
        "code_revision",
        "mm_hasher_algorithm",
    }
)
_IGNORED_PARALLEL_COMPILE_FIELDS = frozenset(
    {
        "dp_sync_interval",
        "dbo_decode_token_threshold",
        "dbo_prefill_token_threshold",
        "dbo_schedule",
        "disable_nccl_for_dp_synchronization",
    }
)
_IGNORED_EPLB_FIELDS = frozenset(
    {
        "window_size",
        "initial_step_interval",
        "log_balancedness",
        "log_balancedness_interval",
        "min_rearrange_gain",
        "policy",
    }
)
_IGNORED_COMPILATION_COMPILE_FIELDS = frozenset(
    {
        "cudagraph_num_of_warmups",
        "fast_moe_cold_start",
    }
)
_IGNORED_SPECULATIVE_COMPILE_FIELDS = frozenset(
    {
        "revision",
        "code_revision",
        "dynamic_spec_batch_thresholds",
        "dynamic_spec_ema_alpha",
        "dynamic_spec_cooldown_steps",
        "dynamic_spec_hysteresis",
        "draft_confidence_threshold",
        "draft_temperature_scale",
        "synthetic_acceptance_rates",
        "synthetic_acceptance_length",
        "fly_entropy_threshold",
        "typical_posterior_kappa",
    }
)
_STATIC_EPLB_STEP_INTERVAL_THRESHOLD = 100_000


def _sanitize_eplb_compile_factor(raw_eplb: object) -> object:
    """Strip online EPLB cadence/logging knobs while preserving redundant-expert
    sizing, migration buffer flags, and the static-CoW step_interval regime."""
    if (
        not isinstance(raw_eplb, (tuple, list))
        or len(raw_eplb) != 2
        or not isinstance(raw_eplb[0], str)
        or not isinstance(raw_eplb[1], (tuple, list))
    ):
        return raw_eplb
    kept: list[tuple[str, object]] = []
    for entry in raw_eplb[1]:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            kept.append(entry)  # type: ignore[arg-type]
            continue
        k, v = entry[0], entry[1]
        if k in _IGNORED_EPLB_FIELDS:
            continue
        if k == "step_interval" and isinstance(v, int):
            kept.append(
                ("static_eplb_cow_skip", v >= _STATIC_EPLB_STEP_INTERVAL_THRESHOLD)
            )
            continue
        kept.append((k, v))
    return (raw_eplb[0], tuple(kept))


def _plan_config_hash(vllm_config: VllmConfig) -> str:
    """Hash `vllm_config.compile_factors()` after removing pure observability,
    profiling, logging, and runtime heuristic cadence fields."""
    factors = dict(vllm_config.compile_factors())
    for section in _IGNORED_TOP_LEVEL_COMPILE_SECTIONS:
        factors.pop(section, None)

    model_factors = factors.get("model")
    if isinstance(model_factors, dict):
        factors["model"] = {
            k: v
            for k, v in model_factors.items()
            if k not in _IGNORED_MODEL_COMPILE_FIELDS
        }

    parallel_factors = factors.get("parallel")
    if isinstance(parallel_factors, dict):
        cleaned_parallel = {
            k: v
            for k, v in parallel_factors.items()
            if k not in _IGNORED_PARALLEL_COMPILE_FIELDS
        }
        if "eplb_config" in cleaned_parallel:
            cleaned_parallel["eplb_config"] = _sanitize_eplb_compile_factor(
                cleaned_parallel["eplb_config"]
            )
        factors["parallel"] = cleaned_parallel

    compilation_factors = factors.get("compilation")
    if isinstance(compilation_factors, dict):
        factors["compilation"] = {
            k: v
            for k, v in compilation_factors.items()
            if k not in _IGNORED_COMPILATION_COMPILE_FIELDS
        }

    speculative_factors = factors.get("speculative")
    if isinstance(speculative_factors, dict):
        factors["speculative"] = {
            k: v
            for k, v in speculative_factors.items()
            if k not in _IGNORED_SPECULATIVE_COMPILE_FIELDS
        }

    return hash_factors(factors)


def _pp_transport_in_use(worker: "Worker") -> str:
    from vllm.distributed.pp_transport.copy_engine import CopyEngineTransport

    if isinstance(worker._pp_transport, CopyEngineTransport):
        return "copy_engine"
    return "nccl"


def compute_plan_fingerprint(
    vllm_config: VllmConfig, rank: int, world_size: int, pp_transport: str = "nccl"
) -> str:
    """Hash everything the profiled KV-cache memory value depends on.

    `VllmConfig.compile_factors()` covers the vLLM version and the model,
    cache, parallel, and compilation configs, but deliberately contains no
    device identity (`DeviceConfig.compile_factors` is empty), so device
    name, total memory, compute capability, and the torch/CUDA build are
    added here. The vLLM version is also pinned as an explicit factor so
    version invalidation holds no matter how `compile_factors` evolves.
    Rank is included because per-rank memory use differs under TP/PP.
    Driver-only changes are not part of the key; the free-memory gate at
    apply time bounds the residual risk.
    `memory_sizing_factors` adds the settings that size the value without
    changing compiled graphs, and the data-parallel rank.
    """
    # Imported here (as VllmConfig.compile_factors does) to avoid a cycle with
    # the top-level vllm package.
    from vllm import __version__ as vllm_version

    capability = current_platform.get_device_capability()
    factors = {
        "schema": PLAN_SCHEMA_VERSION,
        "vllm": vllm_version,
        "vllm_config": _plan_config_hash(vllm_config),
        "device_name": current_platform.get_device_name(),
        "device_total_memory": current_platform.get_device_total_memory(),
        "device_capability": str(capability) if capability else "",
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "",
        "rank": rank,
        "world_size": world_size,
        # The PP transport in use changes the memory reserved beside the KV
        # cache, and "auto" may pick either.
        "pp_transport": pp_transport,
        "sizing": memory_sizing_factors(vllm_config),
    }
    digest = hashlib.sha256(json.dumps(factors, sort_keys=True).encode()).hexdigest()
    return digest[:16]


def _boot_fingerprint(worker: "Worker") -> str:
    """This boot's plan fingerprint, computed once at its first use.

    The apply step runs before memory profiling and the save step after
    warmup, and the config can change in between: B300 Kimi-K3.1 boots see
    `hf_config.model_type` go from "kimi_k3" to "kimi_k31", because both model
    types register the same config class and registration sets the class
    attribute. A plan saved under the later key is never found by the next
    boot's apply step, so both steps use the key the apply step computes.
    """
    fingerprint = getattr(worker, "_startup_plan_fingerprint", None)
    if fingerprint is None:
        fingerprint = compute_plan_fingerprint(
            worker.vllm_config,
            worker.rank,
            worker.parallel_config.world_size,
            _pp_transport_in_use(worker),
        )
        worker._startup_plan_fingerprint = fingerprint
    return fingerprint


def _plan_path(fingerprint: str) -> str:
    """Plans are regenerable derived state, so they live under the standard
    vLLM cache root (like the torch.compile cache) and relocate with
    `VLLM_CACHE_ROOT` instead of needing a location knob of their own."""
    # VLLM_CACHE_ROOT is already user-expanded by envs.py.
    return os.path.join(
        envs.VLLM_CACHE_ROOT, "startup_plan", f"startup_plan_{fingerprint}.json"
    )


def _load_plan(fingerprint: str) -> dict | None:
    """Load a plan for this fingerprint; None if absent or unreadable."""
    plan = read_json(_plan_path(fingerprint), warn_on_error=True)
    if (
        not isinstance(plan, dict)
        or plan.get("schema") != PLAN_SCHEMA_VERSION
        or plan.get("fingerprint") != fingerprint
    ):
        return None
    return plan


def _applicable_kv_cache_memory_bytes(
    plan: dict, current_free_memory: int
) -> int | None:
    """The apply-time OOM-safety gate.

    The recorded value is only valid if the device has at least as much
    free memory now as when the plan was measured (co-tenants, leaked
    allocations, or MIG changes all reduce it). Outside that envelope,
    return None and let the caller re-profile.
    A shortfall within allocator noise still counts as enough.
    """
    kv_bytes = plan.get("kv_cache_memory_bytes")
    baseline = plan.get("free_memory_baseline")
    if not isinstance(kv_bytes, int) or not isinstance(baseline, int):
        return None
    if kv_bytes <= 0:
        return None
    if lacks_free_memory(current_free_memory, baseline):
        logger.debug(
            "Startup plan not applied: current free memory (%.2f GiB) is "
            "below the recorded baseline (%.2f GiB); falling back to full "
            "memory profiling.",
            current_free_memory / (1 << 30),
            baseline / (1 << 30),
        )
        return None
    return kv_bytes


def maybe_apply_startup_plan(worker: "Worker") -> None:
    """If enabled and `--kv-cache-memory` was not set explicitly, apply a
    persisted plan by setting `worker.cache_config.kv_cache_memory_bytes`.
    No-op unless `VLLM_ENABLE_STARTUP_PLAN=1`."""
    if (
        not envs.VLLM_ENABLE_STARTUP_PLAN
        or worker.cache_config.kv_cache_memory_bytes is not None
    ):
        return
    fingerprint = _boot_fingerprint(worker)
    plan = _load_plan(fingerprint)
    if plan is None:
        # The other ranks wait for this rank's vote.
        agree_on_plan(None, None, worker.init_snapshot.free_memory)
        return
    current_free_memory = worker.init_snapshot.free_memory
    kv_bytes = _applicable_kv_cache_memory_bytes(plan, current_free_memory)
    kv_bytes = agree_on_plan(plan, kv_bytes, current_free_memory)
    if kv_bytes is None:
        return
    logger.info(
        "Applying persisted startup plan (fingerprint %s): "
        "kv_cache_memory_bytes=%d (%.2f GiB), recorded free-memory "
        "baseline %.2f GiB, current %.2f GiB. Memory profiling will "
        "be skipped.",
        fingerprint,
        kv_bytes,
        kv_bytes / (1 << 30),
        plan["free_memory_baseline"] / (1 << 30),
        current_free_memory / (1 << 30),
    )
    worker.cache_config.kv_cache_memory_bytes = kv_bytes


def maybe_save_startup_plan(worker: "Worker", kv_cache_memory_bytes: int) -> None:
    """Atomically persist this boot's profiling result for future boots.
    Active when `VLLM_ENABLE_STARTUP_PLAN=1`; I/O failures log a warning."""
    if not envs.VLLM_ENABLE_STARTUP_PLAN:
        return
    fingerprint = _boot_fingerprint(worker)
    path = _plan_path(fingerprint)
    payload = {
        "schema": PLAN_SCHEMA_VERSION,
        "fingerprint": fingerprint,
        "kv_cache_memory_bytes": int(kv_cache_memory_bytes),
        "free_memory_baseline": int(worker.init_snapshot.free_memory),
    }
    if atomic_write_json(path, payload):
        logger.info("Saved startup plan to %s", path)
    else:
        logger.warning("Failed to save startup plan to %s", path)
