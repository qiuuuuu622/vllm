# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup launches widen to every alignment and integer class a live batch can
move a kernel's arguments to."""

import pytest
import torch

from vllm.model_executor.warmup.triton_specialization_warmup import (
    _MAX_COMBINATIONS,
    TritonLaunchRecorder,
    _combinations,
    merge_varying,
    specialization_jobs,
)
from vllm.triton_utils import HAS_TRITON, tl, triton

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="needs Triton")

if HAS_TRITON:

    @triton.jit(do_not_specialize=["rows"])
    def _kernel(view_ptr, base_ptr, num_tokens, rows, BLOCK: tl.constexpr):
        pass


def _jobs(*launches: tuple[tuple, dict]) -> list[dict]:
    recorder = TritonLaunchRecorder()
    for args, kwargs in launches:
        recorder._record(_kernel, args, kwargs)
    return [kwargs for _, kwargs in specialization_jobs(recorder._launches)]


def test_varying_views_and_sizes_compile_every_class():
    buffer = torch.zeros(64, dtype=torch.int64)
    jobs = _jobs(
        ((buffer[1:], buffer, 5, 3), {"BLOCK": 32}),
        ((buffer[2:], buffer, 7, 4), {"BLOCK": 32}),
    )
    assert {(job["view_ptr"].aligned, job["num_tokens"]) for job in jobs} == {
        (aligned, rep) for aligned in (True, False) for rep in (1, 16, 2)
    }
    # Pointers seen aligned only, constexprs and unspecialized ints stay put.
    assert all(job["base_ptr"].aligned for job in jobs)
    assert {(job["BLOCK"], job["rows"]) for job in jobs} == {(32, 3), (32, 4)}


def test_jobs_keep_the_launch_option_order():
    """Triton's kernel cache key holds the launch options in call order."""
    buffer = torch.zeros(64, dtype=torch.int64)
    jobs = _jobs(
        ((buffer[1:], buffer, 5, 3), {"BLOCK": 32, "num_warps": 4, "launch_pdl": False})
    )
    assert jobs
    for job in jobs:
        names = list(job)
        assert names.index("num_warps") < names.index("launch_pdl")


def test_classes_other_ranks_saw_compile_here():
    """The first token shard starts at offset 0: its rank never sees the views
    move that the other ranks' shards do."""
    buffer = torch.zeros(64, dtype=torch.int64)
    first, other = TritonLaunchRecorder(), TritonLaunchRecorder()
    first._record(_kernel, (buffer, buffer, 5, 3), {"BLOCK": 32})
    other._record(_kernel, (buffer[1:], buffer, 5, 3), {"BLOCK": 32})
    assert not specialization_jobs(first._launches, first.varying())
    varying = merge_varying([first.varying(), other.varying()])
    jobs = specialization_jobs(first._launches, varying)
    assert {job["view_ptr"].aligned for _, job in jobs} == {True, False}
    assert all(job["base_ptr"].aligned for _, job in jobs)


def test_steady_launches_compile_nothing():
    buffer = torch.zeros(64, dtype=torch.int64)
    assert not _jobs(
        ((buffer, buffer, 5, 3), {"BLOCK": 32}),
        ((buffer, buffer, 5, 4), {"BLOCK": 64}),
    )


def test_aligned_views_still_vary():
    """A view at an aligned offset moves with the batch all the same."""
    buffer = torch.zeros(64, dtype=torch.int64)
    jobs = _jobs(((buffer[2:], buffer, 5, 3), {"BLOCK": 32}))
    assert {job["view_ptr"].aligned for job in jobs} == {True, False}


def test_combinations_stay_bounded():
    varying = {f"ptr{i}": (True, False) for i in range(9)}
    combinations = list(_combinations(varying))
    assert 2**9 > _MAX_COMBINATIONS >= len(combinations)
    assert all(not value for value in combinations[-1].values())
    assert {name for c in combinations[1:-1] for name, v in c.items() if not v} == set(
        varying
    )


def test_compile_rank_shards_jobs_and_preserves_single_rank_order(monkeypatch):
    """Multi-rank compile shards specialization jobs so ranks compile disjoint
    slices first, while single-rank preserves identity order."""
    import sys
    from types import ModuleType, SimpleNamespace

    from vllm.distributed import parallel_state
    from vllm.model_executor.warmup import triton_specialization_warmup as tsw
    from vllm.model_executor.warmup.scheduler import (
        estimate_shape_compile_weight,
        lpt_partition_by_rank,
    )

    buffer = torch.zeros(64, dtype=torch.int64)
    recorder = TritonLaunchRecorder()
    recorder._record(_kernel, (buffer[1:], buffer, 5, 3), {"BLOCK": 32})
    recorder._record(_kernel, (buffer[2:], buffer, 7, 4), {"BLOCK": 32})

    expected_jobs = specialization_jobs(recorder._launches)
    assert len(expected_jobs) == 12

    def _job_key(kwargs: dict) -> tuple:
        return (
            kwargs["view_ptr"].aligned,
            kwargs["base_ptr"].aligned,
            kwargs["num_tokens"],
            kwargs["rows"],
            kwargs["BLOCK"],
        )

    expected_keys = [_job_key(kwargs) for _, kwargs in expected_jobs]

    fake_driver_mod = ModuleType("triton.runtime.driver")
    monkeypatch.setattr(
        fake_driver_mod,
        "driver",
        SimpleNamespace(active=SimpleNamespace(get_current_device=lambda: 0)),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "triton.runtime.driver", fake_driver_mod)
    monkeypatch.setattr(tsw, "_settle", lambda fns, device: [])
    monkeypatch.setattr(
        tsw, "compile_triton_warmup", lambda compile_all, num_jobs: compile_all()
    )

    def run_for_rank(local_rank: int, world_size: int) -> list[tuple]:
        seen: list[tuple] = []
        cache: dict[tuple, object] = {}
        monkeypatch.setattr(_kernel, "device_caches", {0: (cache, None)}, raising=False)

        def fake_run(*, grid, warmup, **kwargs):
            assert warmup is True
            key = _job_key(kwargs)
            seen.append(key)
            cache[key] = object()

        monkeypatch.setattr(_kernel, "run", fake_run)
        monkeypatch.setattr(
            parallel_state,
            "_WORLD",
            SimpleNamespace(local_rank=local_rank, world_size=world_size),
        )
        monkeypatch.setattr(parallel_state, "_NODE_COUNT", 1)
        added = recorder.compile()
        assert added == len(expected_keys)
        return seen

    # Single-rank preserves exact identity order.
    assert run_for_rank(0, 1) == expected_keys

    # Multi-rank (TP8) deterministically partitions first slices via LPT across ranks.
    world_size = 8
    per_rank = [run_for_rank(r, world_size) for r in range(world_size)]
    assert run_for_rank(3, world_size) == per_rank[3]
    bins = lpt_partition_by_rank(
        expected_jobs,
        min(world_size, len(expected_jobs)),
        weight_fn=lambda job: estimate_shape_compile_weight(job[1]),
    )
    first_slices: list[tuple] = []
    for rank, ordered in enumerate(per_rank):
        assert len(ordered) == len(expected_keys)
        assert set(ordered) == set(expected_keys)
        expected_bin_keys = [_job_key(kw) for _, kw in bins[rank % len(bins)]]
        assert ordered[: len(expected_bin_keys)] == expected_bin_keys
        if rank < len(bins):
            first_slices.extend(expected_bin_keys)
    assert len(first_slices) == len(expected_keys)
    assert set(first_slices) == set(expected_keys)


def test_compile_retains_settled_b12x_triton_kernels(monkeypatch):
    """`TritonLaunchRecorder.compile()` retains settled `b12x.*` specializations
    after `_settle()` so later `b12x.preparation` calls cannot evict them."""
    import sys
    from types import ModuleType, SimpleNamespace

    from vllm.distributed import parallel_state
    from vllm.model_executor.warmup import triton_specialization_warmup as tsw

    buffer = torch.zeros(64, dtype=torch.int64)
    recorder = TritonLaunchRecorder()
    recorder._record(_kernel, (buffer[1:], buffer, 5, 3), {"BLOCK": 32})

    events: list[tuple[str, object]] = []
    cache: dict[tuple, object] = {}

    fake_driver_mod = ModuleType("triton.runtime.driver")
    monkeypatch.setattr(
        fake_driver_mod,
        "driver",
        SimpleNamespace(active=SimpleNamespace(get_current_device=lambda: 0)),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "triton.runtime.driver", fake_driver_mod)
    monkeypatch.setattr(_kernel, "device_caches", {0: (cache, None)}, raising=False)
    monkeypatch.setattr(
        _kernel,
        "run",
        lambda *, grid, warmup, **kw: cache.setdefault(
            (kw["view_ptr"].aligned, kw["num_tokens"]), object()
        ),
    )
    monkeypatch.setattr(
        tsw, "compile_triton_warmup", lambda compile_all, num_jobs: compile_all()
    )
    monkeypatch.setattr(
        tsw,
        "_settle",
        lambda fns, device: (events.append(("settle", (tuple(fns), device))) or []),
    )
    monkeypatch.setattr(
        tsw,
        "retain_b12x_triton_kernels",
        lambda fns, device: (events.append(("retain", (tuple(fns), device))) or 0),
    )
    monkeypatch.setattr(
        parallel_state,
        "_WORLD",
        SimpleNamespace(local_rank=0, world_size=1),
    )
    monkeypatch.setattr(parallel_state, "_NODE_COUNT", 1)

    recorder.compile()

    assert events == [
        ("settle", ((_kernel,), 0)),
        ("retain", ((_kernel,), 0)),
    ]
