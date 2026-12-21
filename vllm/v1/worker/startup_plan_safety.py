# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When `startup_plan` may reuse a recorded plan.

A plan records one rank's profiled KV cache budget. Reusing it is safe only
while everything the budget depends on is unchanged, and only if every rank in
lockstep reuses its own: a rank that applies a plan skips the profiling passes,
whose collectives the other ranks still run.
"""

from collections.abc import Mapping

import torch

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.utils import normalize_value
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger
from vllm.utils.mem_utils import format_gib

logger = init_logger(__name__)

# Settings the recorded budget depends on that `VllmConfig.compile_factors()`
# leaves out, since they do not change compiled graphs. Attribute paths from
# `VllmConfig`, grouped by where the sizing path reads them.
_SIZING_FIELDS = (
    # `request_memory()`: the budget the KV cache is cut from, and whether the
    # recorded value sizes the KV cache or caps an extensible one.
    "cache_config.gpu_memory_utilization",
    "cache_config.enable_extensible_kv_cache",
    # Model runner state: Mamba prefix-caching buffers, and workspaces sized by
    # the per-step token budget (b12x).
    "cache_config.enable_prefix_caching",
    "scheduler_config.max_num_scheduled_tokens",
    # `profile_run()`: the encoder pass and the encoder cache it reserves, the
    # draft slots of the dummy batch, and the dummy sampler pass.
    "scheduler_config.max_num_encoder_input_tokens",
    "scheduler_config.encoder_cache_size",
    "model_config.multimodal_config.skip_mm_profiling",
    "model_config.multimodal_config.mm_processor_kwargs",
    "model_config.multimodal_config.mm_encoder_tp_mode",
    "speculative_config.num_speculative_tokens",
    "model_config.logprobs_mode",
    "model_config.use_fp64_gumbel",
    "model_config.return_sampling_mask",
    # Whether CUDA graphs are captured, whose memory the recorded value excludes.
    "model_config.enforce_eager",
    # Each data-parallel rank profiles its own device, so it keeps its own plan.
    "parallel_config.data_parallel_index",
    # --- STARTUP_PLAN_KV_EXTRA_SIZING ---
    # DeepSeek-V4.1 boundary decoder CG sizes / replay budgets live here.
    "kv_transfer_config.kv_connector_extra_config",
)

# Free memory at startup moves by a few 2 MiB driver pages between otherwise
# identical boots: one rank's recorded budget varied by 4 MiB over nine boots of
# DeepSeek-V4.1 DP8 on RTX PRO 6000. A shortfall this small is allocator noise,
# not a co-tenant, and stays far inside the 150 MiB the recorded budget keeps
# free.
FREE_MEMORY_TOLERANCE_BYTES = 16 << 20

# A rank's vote on applying its plan.
_APPLIES, _NO_PLAN, _LOW_MEMORY, _UNUSABLE = range(4)


# Volatile endpoint, per-boot identity, timeout, and logging keys in
# `kv_connector_extra_config` that never alter GPU peak memory or graph sizes.
_VOLATILE_KV_EXTRA_KEYS = frozenset(
    {
        "engine_id",
        "instance_id",
        "host",
        "ip",
        "port",
        "kv_ip",
        "kv_port",
        "local_hostname",
        "metadata_server",
        "master_server_address",
        "self_describing_kv_events",
        "log_level",
        "num_threads",
        "num_sender_workers",
        "num_workers",
    }
)
_VOLATILE_KV_EXTRA_SUFFIXES = (
    "_port",
    "_host",
    "_hostname",
    "_ip",
    "_address",
    "_url",
    "_endpoint",
    "_endpoints",
    "_timeout",
    "_timeout_s",
    "_timeout_ms",
)


def _is_volatile_kv_extra_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in _VOLATILE_KV_EXTRA_KEYS or lowered.endswith(
        _VOLATILE_KV_EXTRA_SUFFIXES
    )


def _sanitize_kv_connector_extra(value: object) -> object:
    """Recursively strip ephemeral ports, hostnames, engine IDs, and timeouts
    from `kv_connector_extra_config` (including `MultiConnector.connectors`)
    while retaining all GPU memory, pool, block-size, and CG-sizing fields."""
    if isinstance(value, Mapping):
        cleaned: dict[str, object] = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_volatile_kv_extra_key(key_str):
                continue
            cleaned[key_str] = _sanitize_kv_connector_extra(v)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize_kv_connector_extra(item) for item in value]
    return value


def memory_sizing_factors(vllm_config: VllmConfig) -> dict[str, object]:
    """The settings the profiled KV cache budget depends on beyond the compile
    factors, keyed by their path; absent optional configs give None."""
    extensible_kv = bool(
        getattr(
            getattr(vllm_config, "cache_config", None),
            "enable_extensible_kv_cache",
            False,
        )
    )
    factors: dict[str, object] = {
        # Adds the CUDA graph estimate to the profiled peak when not using
        # extensible KV cache (which skips the throwaway estimate pass).
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": (
            False if extensible_kv else envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
        ),
    }
    for path in _SIZING_FIELDS:
        value: object = vllm_config
        for name in path.split("."):
            value = getattr(value, name, None)
        if path == "kv_transfer_config.kv_connector_extra_config":
            value = _sanitize_kv_connector_extra(value)
        factors[path] = normalize_value(value)
    return factors


def lacks_free_memory(free_memory: int, baseline: int) -> bool:
    """Whether the device has less free memory than when the plan was
    recorded, beyond allocator noise."""
    return free_memory < baseline - FREE_MEMORY_TOLERANCE_BYTES


def agree_on_plan(
    plan: dict | None, kv_bytes: int | None, free_memory: int
) -> int | None:
    """`kv_bytes` if every rank in lockstep applies its plan, else None.

    Takes this rank's plan (None without one), the budget it would apply (None
    if the plan is not applicable) and its free memory. Every rank of the world
    group must call this together: one CPU all-reduce collects the votes, and
    the first rank logs which ranks forced the fallback and why. A single rank,
    or a process without a process group, decides alone.
    """
    baseline = plan.get("free_memory_baseline") if plan is not None else None
    if not isinstance(baseline, int):
        baseline = -1
    if kv_bytes is not None:
        status = _APPLIES
    elif plan is None:
        status = _NO_PLAN
    elif baseline >= 0 and lacks_free_memory(free_memory, baseline):
        status = _LOW_MEMORY
    else:
        status = _UNUSABLE
    rank, votes = _gather_votes([status, free_memory, baseline])
    if all(vote[0] == _APPLIES for vote in votes):
        return kv_bytes
    # A boot without any plan is the one that records them.
    if rank == 0 and any(vote[0] != _NO_PLAN for vote in votes):
        logger.info(
            "Startup plan not applied: %s. %s",
            "; ".join(
                _describe(voter, vote)
                for voter, vote in enumerate(votes)
                if vote[0] != _APPLIES
            ),
            "Running full memory profiling."
            if len(votes) == 1
            else f"All {len(votes)} ranks run full memory profiling, since "
            "ranks in lockstep apply their plans together or not at all.",
        )
    return None


# --- STARTUP_PLAN_DP_LOCKSTEP_START ---
def _gather_votes(vote: list[int]) -> tuple[int, list[list[int]]]:
    """This rank's index and the vote of every rank across TP*PP*DP.

    Under DP > 1 (e.g. c33 Decode TP=1, DP=24, EP=24), `profile_run()` runs
    DP/EP collectives (`sync_cudagraph_and_dp_padding` + EP all2all). Every DP
    rank must therefore vote in lockstep with `world_group` so partial plan
    hits across DP ranks cannot deadlock.
    """
    if not torch.distributed.is_initialized():
        return 0, [vote]

    from vllm.distributed.parallel_state import get_dp_group

    world = get_world_group()
    w_size = world.world_size if world is not None else 1
    w_rank = world.rank_in_group if world is not None else 0

    world_votes = torch.zeros(w_size, len(vote), dtype=torch.int64)
    world_votes[w_rank] = torch.tensor(vote, dtype=torch.int64)
    if world is not None and w_size > 1:
        torch.distributed.all_reduce(world_votes, group=world.cpu_group)

    dp = None
    try:
        dp = get_dp_group()
    except Exception:
        dp = None
    if dp is None or dp.world_size <= 1:
        return w_rank, world_votes.tolist()

    all_votes = torch.zeros(dp.world_size, w_size, len(vote), dtype=torch.int64)
    all_votes[dp.rank_in_group] = world_votes
    torch.distributed.all_reduce(all_votes, group=dp.cpu_group)
    global_rank = dp.rank_in_group * w_size + w_rank
    return global_rank, all_votes.reshape(-1, len(vote)).tolist()


# --- STARTUP_PLAN_DP_LOCKSTEP_END ---


def _describe(rank: int, vote: list[int]) -> str:
    status, free_memory, baseline = vote
    if status == _NO_PLAN:
        return f"rank {rank} has no plan for this configuration"
    if status == _LOW_MEMORY:
        return (
            f"rank {rank} has {format_gib(free_memory)} GiB free, less than the "
            f"{format_gib(baseline)} GiB its plan was recorded with"
        )
    return f"rank {rank} has an unusable plan"
