# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 specialized decode wide-decode optimization tests (CPU-runnable):

- `QueryWait` grid sizing across small/wide batches (`QUERY_WAIT_MAX_CTAS=128`).
- High-priority DSA query `side_stream` creation so `Q_B -> MlaAbsorb -> QueryWait`
  are not starved behind the main-stream indexer chain.
- WideMoE `ExpertsKernel` FC2(B) tail work-stealing policy, geometry, shared
  `window_unit` routing, and window-3 bounds / exact-once job coverage invariants.
"""

import ast
import inspect
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    ("batch", "want_ctas"),
    [(1, 2), (5, 9), (16, 27), (32, 54), (64, 108), (128, 128), (320, 128)],
)
def test_query_wait_ctas_scaling(batch: int, want_ctas: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.overlap import (
        QUERY_WAIT_MAX_CTAS,
        QueryWait,
    )

    wait = QueryWait(batch, gathered=96, q_heads=128, q_bytes=1)
    assert wait.ctas == want_ctas
    assert 1 <= wait.ctas <= QUERY_WAIT_MAX_CTAS
    # At M=128 (C=32, K=3), 128 CTAs cut per-thread polling steps from 54 to 14.
    if batch == 128:
        steps = -(-wait.chunks // (wait.ctas * 256))
        assert steps == 14


def test_dsa_side_stream_uses_high_priority(monkeypatch):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import overlap

    created: list[tuple[int, int]] = []

    class FakeStream:
        @staticmethod
        def priority_range():
            return (0, -5)

        def __init__(self, *, device: int, priority: int = 0):
            created.append((device, priority))

    overlap.side_stream.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
        monkeypatch.setattr(
            torch.cuda,
            "current_stream",
            lambda _dev: SimpleNamespace(priority_range=FakeStream.priority_range),
        )
        monkeypatch.setattr(
            torch.accelerator, "device_index", lambda _idx: nullcontext()
        )
        overlap.side_stream(3)
        assert created == [(3, -5)]
    finally:
        overlap.side_stream.cache_clear()


@pytest.mark.parametrize(
    ("batch", "want_steal"),
    [
        (1, False),
        (8, False),
        (9, True),
        (64, True),
        (65, True),
        (80, True),
        (128, True),
        (160, True),
        (320, True),
        (321, False),
        (1024, False),
    ],
)
def test_wide_experts_steal_policy(batch: int, want_steal: bool):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.experts_runtime import (  # noqa: E501
        stealing,
    )

    assert stealing(batch) is want_steal


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("capacity", [64, 128, 256, 512])
def test_wide_experts_steal_geometry_and_shared_window_helper(tp: int, capacity: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.experts import (
        ExpertsKernel,
    )

    wide = capacity > 64
    base = ExpertsKernel(
        tp, capacity, 896, 148, pregrouped=True, steal=False, listed=wide
    )
    stolen = ExpertsKernel(
        tp, capacity, 896, 148, pregrouped=True, steal=True, listed=wide
    )
    assert stolen.steal is True
    assert stolen.listed is wide
    assert stolen.smem_bytes == base.smem_bytes
    assert stolen.workspace_bytes == base.workspace_bytes
    assert stolen.victims == 3
    assert stolen.zone == (12 if wide and tp == 8 else 8)

    for method in (ExpertsKernel.fetch_windows, ExpertsKernel.list_windows):
        tree = ast.parse(inspect.getsource(method).lstrip())
        calls = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert "window_unit" in calls


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("grid", [132, 144, 148, 152])
def test_wide_fc2_steal_window_invariants(tp: int, grid: int):
    """Window 3 loaded by `window_unit` covers every own and stolen FC2(B) unit,
    every FC2(B) job is assigned exactly once, and `fc2_steal`'s >15 guard keeps
    dense routing within the 16-slot window."""
    jobs = 14 if tp == 8 else 28
    grain = 1 if tp == 8 else 3
    zone = 12 if tp == 8 else 8
    victims = 3

    unit_counts = (
        1,
        16,
        40,
        41,
        80,
        200,
        540,
        620,
        760,
        896,
        1050,
        1150,
        1500,
        2048,
        2944,
    )
    for total_units in unit_counts:
        middle = (total_units * 50 + 99) // 100 if total_units > 40 else total_units
        start, count = middle, total_units - middle
        if count == 0:
            continue

        windows: dict[int, tuple[int, set[int]]] = {}
        for cta in range(grid):
            lo = cta * jobs * count // grid
            stop = min(cta + victims + 1, grid)
            hi = stop * jobs * count // grid
            first = start + lo // jobs
            last = start + (hi - 1) // jobs
            loaded = set()
            for slot in range(16):
                unit = first + slot
                if lo < hi and unit <= last:
                    assert 0 <= unit < total_units
                    loaded.add(unit)
            windows[cta] = (first, loaded)

        covered: set[int] = set()
        for cta in range(grid):
            lo = jobs * start + cta * jobs * count // grid
            hi = jobs * start + (cta + 1) * jobs * count // grid
            first, loaded = windows[cta]
            assert first == lo // jobs

            for job in range(lo, hi):
                unit = job // jobs
                assert unit in loaded
                assert 0 <= unit - first <= 15
                assert job not in covered
                covered.add(job)

            for victim in range(cta + 1, min(cta + victims + 1, grid)):
                v_lo = jobs * start + victim * jobs * count // grid
                v_hi = jobs * start + (victim + 1) * jobs * count // grid
                v_grains = min((v_hi - v_lo) // grain, zone)
                if (v_hi - 1) // jobs - first > 15:
                    break
                for job in range(v_hi - v_grains * grain, v_hi):
                    unit = job // jobs
                    assert unit in loaded
                    assert 0 <= unit - first <= 15

        assert covered == set(range(jobs * start, jobs * (start + count)))
