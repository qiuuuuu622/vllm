# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When engine boots reuse a startup plan (`VLLM_ENABLE_STARTUP_PLAN`): every
data-parallel rank together or none, and only under the same sizing settings."""

import logging
import multiprocessing as mp
import os
import traceback
from dataclasses import fields
from multiprocessing.queues import Queue
from types import SimpleNamespace

import pytest
import torch

from vllm.config import (
    CacheConfig,
    ModelConfig,
    MultiModalConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.startup_plan import compute_plan_fingerprint

RESULT_TIMEOUT_S = 240
NUM_RANKS = 3
RECORDED_FREE_MEMORY = 40 * GiB_bytes
RECORDED_KV_BYTES = 20 * GiB_bytes
# Free memory of each DP rank on the boots after the one that records the
# plans; None drops that rank's plan.
BOOTS: dict[str, list[int | None]] = {
    "every rank fits": [RECORDED_FREE_MEMORY] * NUM_RANKS,
    "rank 1 is short": [RECORDED_FREE_MEMORY, 39 * GiB_bytes, RECORDED_FREE_MEMORY],
    "rank 1 is 2 MiB short": [
        RECORDED_FREE_MEMORY,
        RECORDED_FREE_MEMORY - (2 << 20),
        RECORDED_FREE_MEMORY,
    ],
    "rank 2 has no plan": [RECORDED_FREE_MEMORY, RECORDED_FREE_MEMORY, None],
}
# What follows the decision: skipping profiling, or running its collectives.
EXPECTED_PATH = {
    "every rank fits": "pinned_kv_cache",
    "rank 1 is short": "profile_run",
    "rank 1 is 2 MiB short": "pinned_kv_cache",
    "rank 2 has no plan": "profile_run",
}
COLLECTIVES = (
    "all_reduce",
    "all_gather",
    "all_gather_object",
    "broadcast",
    "broadcast_object_list",
)


class _PlanLog(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("vllm.v1.worker.startup_plan"):
            self.lines.append(record.getMessage())


def _boot_dp_rank(dp_rank: int, master_port: int, cache_root: str, result: Queue):
    """Record this DP rank's plan, then boot through BOOTS and report, per boot,
    the collectives the plan decision ran, the path it took and the log lines."""
    try:
        os.environ["VLLM_ENABLE_STARTUP_PLAN"] = "1"
        os.environ["VLLM_CACHE_ROOT"] = cache_root
        import torch.distributed as dist

        from vllm.config import set_current_vllm_config
        from vllm.distributed.parallel_state import (
            get_world_group,
            init_distributed_environment,
        )
        from vllm.v1.worker import startup_plan

        parallel_config = ParallelConfig(
            data_parallel_size=NUM_RANKS, data_parallel_rank=dp_rank
        )
        parallel_config.data_parallel_master_ip = "127.0.0.1"
        parallel_config._data_parallel_master_port_list = [master_port]
        vllm_config = VllmConfig(parallel_config=parallel_config)
        with set_current_vllm_config(vllm_config):
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0, backend="gloo"
            )
        cpu_group = get_world_group().cpu_group

        def worker(free_memory: int) -> SimpleNamespace:
            return SimpleNamespace(
                vllm_config=vllm_config,
                rank=0,
                parallel_config=parallel_config,
                init_snapshot=SimpleNamespace(free_memory=free_memory),
                cache_config=SimpleNamespace(kv_cache_memory_bytes=None),
                _pp_transport=None,
            )

        startup_plan.maybe_save_startup_plan(
            worker(RECORDED_FREE_MEMORY), RECORDED_KV_BYTES
        )
        plan_path = startup_plan._plan_path(compute_plan_fingerprint(vllm_config, 0, 1))

        trace: list[str] = []

        def recorded(name: str):
            collective = getattr(dist, name)

            def record(*args, **kwargs):
                trace.append(name)
                return collective(*args, **kwargs)

            return record

        for name in COLLECTIVES:
            setattr(dist, name, recorded(name))
        log = _PlanLog()
        vllm_logger = logging.getLogger("vllm")
        vllm_logger.addHandler(log)
        vllm_logger.setLevel(logging.INFO)

        outcomes = {}
        for boot, free_memories in BOOTS.items():
            free_memory = free_memories[dp_rank]
            dist.barrier(group=cpu_group)
            if free_memory is None:
                os.remove(plan_path)
                free_memory = RECORDED_FREE_MEMORY
            dist.barrier(group=cpu_group)
            trace.clear()
            log.lines.clear()
            booted = worker(free_memory)
            startup_plan.maybe_apply_startup_plan(booted)
            pinned = booted.cache_config.kv_cache_memory_bytes == RECORDED_KV_BYTES
            trace.append("pinned_kv_cache" if pinned else "profile_run")
            outcomes[boot] = (list(trace), list(log.lines))
        result.put((dp_rank, outcomes, None))
    except Exception:
        result.put((dp_rank, None, traceback.format_exc()))


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="gloo backend required"
)
def test_dp_ranks_apply_their_plans_together_or_not_at_all(tmp_path):
    """A rank that applies its plan skips profile_run(), whose collectives the
    other ranks run, so one rank that cannot apply its plan makes all of them
    profile. Each DP rank keeps its own plan, and a 2 MiB shortfall is noise."""
    ctx = mp.get_context("spawn")
    result: Queue = ctx.Queue()
    master_port = get_open_port()
    procs = [
        ctx.Process(
            target=_boot_dp_rank, args=(dp_rank, master_port, str(tmp_path), result)
        )
        for dp_rank in range(NUM_RANKS)
    ]
    for proc in procs:
        proc.start()
    reports: list[tuple[int, dict | None, str | None]] = []
    try:
        while len(reports) < len(procs):
            reports.append(result.get(timeout=RESULT_TIMEOUT_S))
            if reports[-1][2] is not None:
                break  # the peers would wait on this rank; do not wait for them
    finally:
        for proc in procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.kill()

    outcomes: dict[int, dict] = {}
    for dp_rank, outcome, error in reports:
        assert outcome is not None, f"DP rank {dp_rank} failed:\n{error}"
        outcomes[dp_rank] = outcome
    for boot, path in EXPECTED_PATH.items():
        traces = [outcomes[dp_rank][boot][0] for dp_rank in range(NUM_RANKS)]
        assert traces == [traces[0]] * NUM_RANKS, f"{boot}: {traces}"
        assert traces[0][-1] == path, f"{boot}: {traces[0]}"

    # The first rank logs one line naming the rank that forced the fallback.
    logs = [outcomes[dp_rank]["rank 1 is short"][1] for dp_rank in range(NUM_RANKS)]
    assert logs[1:] == [[]] * (NUM_RANKS - 1), logs
    assert len(logs[0]) == 1, logs[0]
    assert "rank 1 has 39.0 GiB free, less than the 40.0 GiB" in logs[0][0]
    # Every rank kept its own plan; rank 2 dropped its one.
    assert len(os.listdir(tmp_path / "startup_plan")) == NUM_RANKS - 1


@pytest.mark.parametrize(
    ("section", "name", "value"),
    [
        ("cache_config", "gpu_memory_utilization", 0.8),
        ("cache_config", "enable_extensible_kv_cache", True),
        ("cache_config", "enable_prefix_caching", False),
        ("scheduler_config", "max_num_scheduled_tokens", 1024),
        ("scheduler_config", "max_num_encoder_input_tokens", 4096),
        ("scheduler_config", "encoder_cache_size", 4096),
        ("parallel_config", "data_parallel_index", 1),
        (None, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "0"),
    ],
)
def test_kv_sizing_settings_change_the_plan_fingerprint(
    monkeypatch: pytest.MonkeyPatch, section: str | None, name: str, value: object
):
    """Settings that resize the profiled KV cache budget, though not compiled
    graphs, key the plan: a plan recorded under other values is not found."""
    base = compute_plan_fingerprint(VllmConfig(), 0, 1)
    assert compute_plan_fingerprint(VllmConfig(), 0, 1) == base
    changed = VllmConfig()
    if section is None:
        monkeypatch.setenv(name, str(value))
    else:
        setattr(getattr(changed, section), name, value)
    assert compute_plan_fingerprint(changed, 0, 1) != base


def test_sizing_settings_name_config_fields():
    """Every keyed setting resolves to a field of its config."""
    from vllm.v1.worker.startup_plan_safety import memory_sizing_factors

    owners = {
        "cache_config": CacheConfig,
        "scheduler_config": SchedulerConfig,
        "parallel_config": ParallelConfig,
        "model_config": ModelConfig,
        "model_config.multimodal_config": MultiModalConfig,
        "speculative_config": SpeculativeConfig,
    }
    for key in memory_sizing_factors(VllmConfig()):
        owner, _, name = key.rpartition(".")
        if owner:
            assert name in {f.name for f in fields(owners[owner])}, key
