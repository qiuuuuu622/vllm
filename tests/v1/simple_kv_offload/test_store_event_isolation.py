# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable regression test ensuring `SimpleCPUOffloadWorker.wait_for_save`
allocates a fresh compute-done event per store instead of mutating a shared
event across steps while `DmaCopyBackend`'s worker thread consumes it."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker


class _DummyEvent:
    def __init__(self) -> None:
        self.recorded_streams: list[Any] = []

    def record(self, stream: Any = None) -> None:
        self.recorded_streams.append(stream)


class _RecordingBackend:
    def __init__(self) -> None:
        self.wait_events: list[Any] = []

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[Any],
        wait_event: Any = None,
    ) -> None:
        if is_store:
            self.wait_events.append(wait_event)


def test_wait_for_save_allocates_distinct_compute_done_event_per_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "Event", _DummyEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "fake_stream")

    worker = SimpleCPUOffloadWorker(None, kv_cache_config=None, cpu_capacity_bytes=0)
    backend = _RecordingBackend()
    worker._backend = backend  # type: ignore[assignment]

    for step in range(3):
        worker._connector_metadata = SimpleCPUOffloadMetadata(
            store_event=step,
            store_gpu_blocks=[step],
            store_cpu_blocks=[step],
        )
        worker.wait_for_save()

    assert len(backend.wait_events) == 3
    assert len({id(ev) for ev in backend.wait_events}) == 3
    assert all(ev.recorded_streams == ["fake_stream"] for ev in backend.wait_events)
