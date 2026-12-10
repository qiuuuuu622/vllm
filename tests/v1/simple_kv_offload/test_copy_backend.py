# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable unit tests for DmaCopyBackend split H2D/D2H worker threads."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
import torch

from vllm.v1.simple_kv_offload import copy_backend as copy_backend_mod
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.metadata import (
    LoadSpec,
    SimpleCPUOffloadMetadata,
)
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class _FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name
        self.waited_events: list[Any] = []
        self.recorded_events: list[Any] = []

    def wait_event(self, event: Any) -> None:
        self.waited_events.append(event)


class _FakeEvent:
    def __init__(self) -> None:
        self.stream: Any = None
        self.completed = False

    def record(self, stream: Any = None) -> None:
        self.stream = stream
        if hasattr(stream, "recorded_events"):
            stream.recorded_events.append(self)
        self.completed = True

    def query(self) -> bool:
        return self.completed

    def synchronize(self) -> None:
        self.completed = True


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


def test_split_threads_h2d_load_not_blocked_by_slow_d2h_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D2H descriptor build / batch submission on the store thread must not
    delay H2D load submission on the dedicated load thread, both threads must
    bind the target device, and shutdown must cleanly join both threads."""
    set_device_calls: list[tuple[int, torch.device]] = []
    set_device_lock = threading.Lock()
    copy_records: list[dict[str, Any]] = []
    copy_lock = threading.Lock()

    store_entered = threading.Event()
    release_store = threading.Event()

    def fake_set_device(device: torch.device) -> None:
        with set_device_lock:
            set_device_calls.append((threading.get_ident(), device))

    def fake_build_params(
        src_caches: dict[str, Any],
        dst_caches: dict[str, Any],
        stream: Any,
        src_access_order: int = 0,
    ) -> dict[str, Any]:
        return {
            "stream": stream,
            "src": list(src_caches.keys()),
            "dst": list(dst_caches.keys()),
            "src_access_order": src_access_order,
        }

    def fake_copy_blocks(
        src_block_ids: list[int],
        dst_block_ids: list[int],
        params: dict[str, Any],
    ) -> None:
        stream_name = params["stream"].name
        if stream_name == "store":
            store_entered.set()
            assert release_store.wait(timeout=5.0), "store barrier timed out"
        with copy_lock:
            copy_records.append(
                {
                    "thread_id": threading.get_ident(),
                    "stream": stream_name,
                    "src": list(src_block_ids),
                    "dst": list(dst_block_ids),
                    "keys": params["src"],
                }
            )

    monkeypatch.setattr(
        copy_backend_mod.current_platform, "set_device", fake_set_device
    )
    monkeypatch.setattr(copy_backend_mod, "build_params", fake_build_params)
    monkeypatch.setattr(copy_backend_mod, "copy_blocks", fake_copy_blocks)
    monkeypatch.setattr(torch, "Event", _FakeEvent)

    load_stream = _FakeStream("load")
    store_stream = _FakeStream("store")
    device = torch.device("cpu")

    backend = DmaCopyBackend()
    backend.init(
        gpu_caches={"primary": torch.empty(1)},
        cpu_caches={"primary": torch.empty(1)},
        device=device,
        load_stream=load_stream,  # type: ignore[arg-type]
        store_stream=store_stream,  # type: ignore[arg-type]
        ssm_gpu_caches={"ssm": torch.empty(1)},
        ssm_cpu_caches={"ssm": torch.empty(1)},
    )
    try:
        assert backend._load_thread is not None
        assert backend._store_thread is not None
        assert backend._load_thread is not backend._store_thread
        assert backend._load_thread.is_alive()
        assert backend._store_thread.is_alive()

        # Both worker threads must bind device context on startup.
        assert _wait_until(lambda: len(set_device_calls) == 2)
        tids = {tid for tid, _ in set_device_calls}
        assert tids == {backend._load_thread.ident, backend._store_thread.ident}
        assert all(dev == device for _, dev in set_device_calls)

        store_events: list[tuple[int, Any]] = []
        load_events: list[tuple[int, Any]] = []
        compute_done = _FakeEvent()

        # Enqueue a slow D2H store and wait until the store thread is blocked
        # mid-copy (simulating a huge 8192-chunked descriptor build).
        backend.launch_copy(
            src_blocks=[1, 2, 3],
            dst_blocks=[10, 20, 30],
            is_store=True,
            event_idx=7,
            events_list=store_events,
            wait_event=compute_done,  # type: ignore[arg-type]
        )
        assert store_entered.wait(timeout=5.0)
        assert store_events == []

        # While the store thread is blocked, submit an H2D load (primary + SSM).
        # It must finish immediately on the dedicated load thread!
        backend.launch_copy(
            src_blocks=[40, 41],
            dst_blocks=[4, 5],
            is_store=False,
            event_idx=11,
            events_list=load_events,
            ssm_src_blocks=[9],
            ssm_dst_blocks=[2],
        )
        assert _wait_until(lambda: len(load_events) == 1)
        assert load_events[0][0] == 11
        assert load_events[0][1].stream is load_stream
        # Store is STILL blocked, proving zero head-of-line blocking!
        assert store_events == []

        # Release the slow D2H store and verify completion on store_stream.
        release_store.set()
        assert _wait_until(lambda: len(store_events) == 1)
        assert store_events[0][0] == 7
        assert store_events[0][1].stream is store_stream
        assert store_stream.waited_events == [compute_done]

        load_recs = [r for r in copy_records if r["stream"] == "load"]
        store_recs = [r for r in copy_records if r["stream"] == "store"]
        assert len(load_recs) == 2  # primary + ssm
        assert len(store_recs) == 1
        assert {r["thread_id"] for r in load_recs} == {backend._load_thread.ident}
        assert {r["thread_id"] for r in store_recs} == {backend._store_thread.ident}
    finally:
        release_store.set()
        backend.shutdown()

    assert not backend._load_thread.is_alive()
    assert not backend._store_thread.is_alive()
    # Second shutdown is an idempotent no-op.
    backend.shutdown()
    with pytest.raises(RuntimeError, match="shut down"):
        backend.launch_copy([0], [0], is_store=False, event_idx=12, events_list=[])


@pytest.mark.parametrize("failing_is_store", [False, True])
def test_split_threads_error_propagation_on_launch_and_worker_poll(
    monkeypatch: pytest.MonkeyPatch,
    failing_is_store: bool,
) -> None:
    """An exception in either copy thread propagates to launch_copy() and to
    SimpleCPUOffloadWorker polling, while shutdown() never raises."""

    def fake_set_device(device: torch.device) -> None:
        pass

    def fake_build_params(
        src_caches: dict[str, Any],
        dst_caches: dict[str, Any],
        stream: Any,
        src_access_order: int = 0,
    ) -> dict[str, Any]:
        return {"stream": stream}

    def failing_copy_blocks(
        src_block_ids: list[int],
        dst_block_ids: list[int],
        params: dict[str, Any],
    ) -> None:
        raise RuntimeError("synthetic hipMemcpyBatchAsync failure")

    monkeypatch.setattr(
        copy_backend_mod.current_platform, "set_device", fake_set_device
    )
    monkeypatch.setattr(copy_backend_mod, "build_params", fake_build_params)
    monkeypatch.setattr(copy_backend_mod, "copy_blocks", failing_copy_blocks)
    monkeypatch.setattr(torch, "Event", _FakeEvent)

    backend = DmaCopyBackend()
    backend.init(
        gpu_caches={"k": torch.empty(1)},
        cpu_caches={"k": torch.empty(1)},
        device=torch.device("cpu"),
        load_stream=_FakeStream("load"),  # type: ignore[arg-type]
        store_stream=_FakeStream("store"),  # type: ignore[arg-type]
    )
    try:
        events: list[tuple[int, Any]] = []
        backend.launch_copy(
            [0],
            [0],
            is_store=failing_is_store,
            event_idx=0,
            events_list=events,
        )
        failing_thread = (
            backend._store_thread if failing_is_store else backend._load_thread
        )
        assert failing_thread is not None
        failing_thread.join(timeout=5.0)
        assert not failing_thread.is_alive()

        # Direct check_error() and subsequent launch_copy() (even on the other
        # direction) surface the worker exception immediately.
        with pytest.raises(RuntimeError, match="synthetic hipMemcpyBatchAsync failure"):
            backend.check_error()
        with pytest.raises(RuntimeError, match="synthetic hipMemcpyBatchAsync failure"):
            backend.launch_copy(
                [1],
                [1],
                is_store=not failing_is_store,
                event_idx=1,
                events_list=[],
            )

        # SimpleCPUOffloadWorker polling surfaces the failure instead of hanging.
        worker = SimpleCPUOffloadWorker(
            None,  # type: ignore[arg-type]
            kv_cache_config=None,
            cpu_capacity_bytes=0,
        )
        worker._backend = backend
        worker.bind_connector_metadata(
            SimpleCPUOffloadMetadata(
                loads=[LoadSpec(load_event=0, gpu_blocks=[0], cpu_blocks=[0])],
                load_event_to_reqs={0: ["req-0"]},
                store_event=0,
                store_gpu_blocks=[0],
                store_cpu_blocks=[0],
            )
        )
        with pytest.raises(RuntimeError, match="synthetic hipMemcpyBatchAsync failure"):
            if failing_is_store:
                worker.build_connector_worker_meta()
            else:
                worker.get_finished(set())
    finally:
        # shutdown() must cleanly stop the surviving thread and never raise.
        backend.shutdown()

    assert backend._load_thread is not None and not backend._load_thread.is_alive()
    assert backend._store_thread is not None and not backend._store_thread.is_alive()
