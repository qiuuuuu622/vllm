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

_NEEDS_TRITON = pytest.mark.skipif(not HAS_TRITON, reason="needs Triton")

if HAS_TRITON:

    @triton.jit(do_not_specialize=["rows"])
    def _kernel(view_ptr, base_ptr, num_tokens, rows, BLOCK: tl.constexpr):
        pass


def _jobs(*launches: tuple[tuple, dict]) -> list[dict]:
    recorder = TritonLaunchRecorder()
    for args, kwargs in launches:
        recorder._record(_kernel, args, kwargs)
    return [kwargs for _, kwargs in specialization_jobs(recorder._launches)]


@_NEEDS_TRITON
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


@_NEEDS_TRITON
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


@_NEEDS_TRITON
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


@_NEEDS_TRITON
def test_steady_launches_compile_nothing():
    buffer = torch.zeros(64, dtype=torch.int64)
    assert not _jobs(
        ((buffer, buffer, 5, 3), {"BLOCK": 32}),
        ((buffer, buffer, 5, 4), {"BLOCK": 64}),
    )


@_NEEDS_TRITON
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


@_NEEDS_TRITON
def test_compile_rank_shards_jobs_and_preserves_single_rank_order(monkeypatch):
    """Multi-rank compile deduplicates `do_not_specialize` duplicates, shards
    1/N across local ranks sharing `TRITON_CACHE_DIR`, and synchronizes on
    `cpu_group`, while falling back to full local compile without a shared
    barrier group."""
    import sys
    from types import ModuleType, SimpleNamespace

    from vllm.distributed import parallel_state
    from vllm.model_executor.warmup import triton_specialization_warmup as tsw
    from vllm.model_executor.warmup.triton_specialization_warmup import (
        _dedupe_and_sort_jobs,
    )

    buffer = torch.zeros(64, dtype=torch.int64)
    recorder = TritonLaunchRecorder()
    recorder._record(_kernel, (buffer[1:], buffer, 5, 3), {"BLOCK": 32})
    recorder._record(_kernel, (buffer[2:], buffer, 7, 4), {"BLOCK": 32})

    raw_jobs = specialization_jobs(recorder._launches)
    assert len(raw_jobs) == 12
    unique_jobs = _dedupe_and_sort_jobs(raw_jobs)
    assert len(unique_jobs) == 6

    def _spec_key(kwargs: dict) -> tuple:
        return (
            kwargs["view_ptr"].aligned,
            kwargs["base_ptr"].aligned,
            kwargs["num_tokens"],
            kwargs["BLOCK"],
        )

    expected_keys = [_spec_key(kwargs) for _, kwargs in unique_jobs]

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
    monkeypatch.setenv("TRITON_CACHE_DIR", "/tmp/shared_triton_cache")

    barriers: list[object] = []
    fake_cpu_group = object()
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda group=None: barriers.append(group),
    )

    def run_for_rank(
        local_rank: int, world_size: int, *, with_cpu_group: bool = True
    ) -> list[tuple]:
        seen: list[tuple] = []
        cache: dict[tuple, object] = {}
        monkeypatch.setattr(_kernel, "device_caches", {0: (cache, None)}, raising=False)

        def fake_run(*, grid, warmup, **kwargs):
            assert warmup is True
            key = _spec_key(kwargs)
            seen.append(key)
            cache[key] = object()

        monkeypatch.setattr(_kernel, "run", fake_run)
        monkeypatch.setattr(
            parallel_state,
            "_WORLD",
            SimpleNamespace(
                rank=local_rank,
                rank_in_group=local_rank,
                local_rank=local_rank,
                world_size=world_size,
                ranks=list(range(world_size)),
                cpu_group=fake_cpu_group if with_cpu_group and world_size > 1 else None,
            ),
        )
        monkeypatch.setattr(parallel_state, "_TP", None)
        monkeypatch.setattr(parallel_state, "_PP", None)
        monkeypatch.setattr(parallel_state, "_NODE_COUNT", 1)
        monkeypatch.setattr(parallel_state, "_NODE_RANKS", None)
        added = recorder.compile()
        assert added == len(seen)
        return seen

    # Single-rank compiles all 6 unique specializations in canonical order.
    assert run_for_rank(0, 1) == expected_keys
    assert barriers == []

    # 8-rank co-located node shards 6 unique jobs 1/8 (ranks 0..5 compile 1 each,
    # ranks 6..7 compile 0 and still participate in the cpu_group barrier).
    per_rank = [run_for_rank(r, 8, with_cpu_group=True) for r in range(8)]
    assert len(barriers) == 8
    assert [len(s) for s in per_rank] == [1, 1, 1, 1, 1, 1, 0, 0]
    flattened = [k for s in per_rank for k in s]
    assert sorted(flattened) == sorted(expected_keys)


@_NEEDS_TRITON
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
        lambda fns, device: events.append(("settle", (tuple(fns), device))) or [],
    )
    monkeypatch.setattr(
        tsw,
        "retain_b12x_triton_kernels",
        lambda fns, device: events.append(("retain", (tuple(fns), device))) or 0,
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


class _FakeParam:
    def __init__(
        self,
        name: str,
        *,
        is_constexpr: bool = False,
        do_not_specialize: bool = False,
        do_not_specialize_on_alignment: bool = False,
    ) -> None:
        self.name = name
        self.is_constexpr = is_constexpr
        self.do_not_specialize = do_not_specialize
        self.do_not_specialize_on_alignment = do_not_specialize_on_alignment


class _FakeJitKernel:
    def __init__(self, name: str, params: list[_FakeParam]) -> None:
        self.__module__ = "fake_triton_mod"
        self.__qualname__ = name
        self.params = params
        self.arg_names = [p.name for p in params]
        self.device_caches: dict[int, tuple[dict, None]] = {0: ({}, None)}
        self.seen: list[tuple] = []

    def run(self, *, grid, warmup, **kwargs) -> None:
        assert warmup is True
        key = (
            kwargs["view_ptr"].aligned,
            kwargs["num_tokens"],
            kwargs["BLOCK"],
        )
        self.seen.append(key)
        self.device_caches[0][0][key] = object()


def test_shared_triton_cache_dir_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.warmup.triton_specialization_warmup import (
        _is_shared_triton_cache_dir,
    )

    assert _is_shared_triton_cache_dir("/root/.triton/cache") is True
    assert _is_shared_triton_cache_dir("/var/cache/vllm/triton_cache_default") is True
    assert _is_shared_triton_cache_dir("/tmp/triton_rank_0") is False
    assert _is_shared_triton_cache_dir("/tmp/triton/local_rank3/cache") is False
    assert _is_shared_triton_cache_dir("/tmp/triton/rk_7") is False
    assert _is_shared_triton_cache_dir("/tmp/triton/worker-2") is False
    assert _is_shared_triton_cache_dir("/tmp/triton/{rank}") is False

    monkeypatch.setenv("TRITON_CACHE_DIR", "/tmp/triton_tp4")
    assert _is_shared_triton_cache_dir() is False
    monkeypatch.setenv("TRITON_CACHE_DIR", "/state/cache/triton")
    assert _is_shared_triton_cache_dir() is True


def test_local_rank_sharded_compile_dedup_multinode_and_per_rank_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU-runnable end-to-end verification of 8-way local rank sharding,
    `do_not_specialize` deduplication, multi-node TP16 per-node sharding,
    asymmetric rank-0 kernel safety, and per-rank `TRITON_CACHE_DIR` fallback."""
    import sys
    from types import ModuleType, SimpleNamespace

    from vllm.distributed import parallel_state
    from vllm.model_executor.warmup import triton_specialization_warmup as tsw

    fake_driver_mod = ModuleType("triton.runtime.driver")
    monkeypatch.setattr(
        fake_driver_mod,
        "driver",
        SimpleNamespace(active=SimpleNamespace(get_current_device=lambda: 0)),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "triton.runtime.driver", fake_driver_mod)
    monkeypatch.setattr(tsw, "_settle", lambda fns, device: [])
    monkeypatch.setattr(tsw, "retain_b12x_triton_kernels", lambda fns, device: 0)
    monkeypatch.setattr(
        tsw, "compile_triton_warmup", lambda compile_all, num_jobs: compile_all()
    )

    params = [
        _FakeParam("view_ptr"),
        _FakeParam("num_tokens"),
        _FakeParam("rows", do_not_specialize=True),
        _FakeParam("BLOCK", is_constexpr=True),
    ]

    def _build_recorder(fn: _FakeJitKernel) -> TritonLaunchRecorder:
        buf = torch.zeros(64, dtype=torch.int64)
        rec = TritonLaunchRecorder(enabled=False)
        rec.enabled = True
        # 3 BLOCK constexprs * 2 alignments * 3 int classes = 18 unique specs,
        # recorded across 2 `do_not_specialize` `rows` values (36 -> 18 unique).
        for block in (32, 64, 128):
            rec._record(fn, (buf[1:], 5, 3), {"BLOCK": block})
            rec._record(fn, (buf[2:], 7, 9), {"BLOCK": block})
        return rec

    fake_cpu_group = object()
    barriers: list[object] = []
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda group=None: barriers.append(group),
    )

    # 1. Single-node TP8 with shared TRITON_CACHE_DIR: each rank compiles ~1/8
    # (3, 3, 2, 2, 2, 2, 2, 2 = 18 total across 8 ranks instead of 8 * 36 = 288!).
    monkeypatch.setenv("TRITON_CACHE_DIR", "/tmp/shared_triton_cache")
    per_rank_seen: list[list[tuple]] = []
    for r in range(8):
        fn = _FakeJitKernel("kern_a", params)
        rec = _build_recorder(fn)
        monkeypatch.setattr(
            parallel_state,
            "_WORLD",
            SimpleNamespace(
                rank=r,
                rank_in_group=r,
                local_rank=r,
                world_size=8,
                ranks=list(range(8)),
                cpu_group=fake_cpu_group,
            ),
        )
        monkeypatch.setattr(
            parallel_state,
            "_TP",
            SimpleNamespace(
                rank_in_group=r,
                world_size=8,
                ranks=list(range(8)),
                cpu_group=fake_cpu_group,
            ),
        )
        monkeypatch.setattr(parallel_state, "_PP", SimpleNamespace(world_size=1))
        monkeypatch.setattr(parallel_state, "_NODE_COUNT", 1)
        monkeypatch.setattr(parallel_state, "_NODE_RANKS", ((0, 1, 2, 3, 4, 5, 6, 7),))
        added = rec.compile(all_gather=lambda v: [v] * 8)
        assert added == len(fn.seen)
        per_rank_seen.append(fn.seen)

    assert len(barriers) == 8
    assert [len(s) for s in per_rank_seen] == [3, 3, 2, 2, 2, 2, 2, 2]
    union_seen = [k for s in per_rank_seen for k in s]
    assert len(union_seen) == 18
    assert len(set(union_seen)) == 18

    # 2. Multi-node TP16 (2 nodes x 8 GPUs): each physical node independently
    # compiles all 18 specializations across its 8 local ranks and barriers.
    barriers.clear()
    node_unions: list[set[tuple]] = [set(), set()]
    for global_rank in range(16):
        node_id, local_rank = divmod(global_rank, 8)
        fn = _FakeJitKernel("kern_a", params)
        rec = _build_recorder(fn)
        monkeypatch.setattr(
            parallel_state,
            "_WORLD",
            SimpleNamespace(
                rank=global_rank,
                rank_in_group=global_rank,
                local_rank=local_rank,
                world_size=16,
                ranks=list(range(16)),
                cpu_group=fake_cpu_group,
            ),
        )
        monkeypatch.setattr(
            parallel_state,
            "_TP",
            SimpleNamespace(
                rank_in_group=global_rank,
                world_size=16,
                ranks=list(range(16)),
                cpu_group=fake_cpu_group,
            ),
        )
        monkeypatch.setattr(parallel_state, "_NODE_COUNT", 2)
        monkeypatch.setattr(parallel_state, "_NODE_RANKS", None)
        rec.compile(all_gather=lambda v: [v] * 16)
        node_unions[node_id].update(fn.seen)

    assert len(barriers) == 16
    assert len(node_unions[0]) == 18
    assert node_unions[0] == node_unions[1]

    # 3. Per-rank TRITON_CACHE_DIR disables sharding so isolated caches get all 18.
    barriers.clear()
    monkeypatch.setenv("TRITON_CACHE_DIR", "/tmp/triton_cache/rank_3")
    fn_isolated = _FakeJitKernel("kern_a", params)
    rec_isolated = _build_recorder(fn_isolated)
    monkeypatch.setattr(
        parallel_state,
        "_WORLD",
        SimpleNamespace(
            rank=3,
            rank_in_group=3,
            local_rank=3,
            world_size=8,
            ranks=list(range(8)),
            cpu_group=fake_cpu_group,
        ),
    )
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(
            rank_in_group=3,
            world_size=8,
            ranks=list(range(8)),
            cpu_group=fake_cpu_group,
        ),
    )
    monkeypatch.setattr(parallel_state, "_NODE_COUNT", 1)
    assert rec_isolated.compile() == 18
    assert len(fn_isolated.seen) == 18
    assert barriers == []
