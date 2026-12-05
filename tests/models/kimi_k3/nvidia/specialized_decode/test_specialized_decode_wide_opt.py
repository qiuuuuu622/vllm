# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 specialized decode DSA overlap tests (CPU-runnable):

- `QueryWait` grid sizing across small/wide batches (`QUERY_WAIT_MAX_CTAS=128`).
- High-priority DSA query `side_stream` creation so `Q_B -> MlaAbsorb -> QueryWait`
  are not starved behind the main-stream indexer chain.
"""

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
