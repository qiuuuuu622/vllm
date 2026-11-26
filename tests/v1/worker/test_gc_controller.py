# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for WorkerGCController and worker GC lifecycle hooks."""

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.worker.gc_controller import WorkerGCController
from vllm.v1.worker.gpu_worker import Worker


@pytest.fixture(autouse=True)
def _restore_gc_state():
    was_enabled = gc.isenabled()
    yield
    gc.unfreeze()
    if was_enabled:
        gc.enable()
    else:
        gc.disable()


def test_gc_controller_default_disabled():
    controller = WorkerGCController()
    assert not controller.freeze_enabled
    assert not controller.is_active
    assert controller.activate() is False
    assert not controller.is_active
    assert gc.isenabled() is True
    assert controller.step() is False
    assert controller.total_collections == 0


def test_inactive_restore_preserves_host_freeze():
    gc.freeze()
    controller = WorkerGCController()
    controller.restore()
    assert gc.get_freeze_count() > 0


def test_gc_controller_freeze_only_disables_automatic_gc(monkeypatch):
    collect_calls: list[tuple] = []
    orig_collect = gc.collect

    def _spy_collect(*args, **kwargs):
        collect_calls.append(args)
        return orig_collect(*args, **kwargs)

    monkeypatch.setattr(gc, "collect", _spy_collect)
    controller = WorkerGCController(freeze=True, interval_steps=0)
    assert controller.freeze_enabled
    assert controller.activate() is True
    assert controller.is_active
    assert gc.isenabled() is False

    collect_calls.clear()
    for _ in range(16):
        assert controller.step() is False
    assert collect_calls == []
    assert controller.total_collections == 0

    controller.restore()
    assert not controller.is_active
    assert gc.isenabled() is True


def test_gc_controller_deterministic_interval_across_ep16_ranks(monkeypatch):
    collect_events: list[tuple[int, int]] = []
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(gc, "unfreeze", lambda: None)
    monkeypatch.setattr(gc, "disable", lambda: None)
    monkeypatch.setattr(gc, "enable", lambda: None)
    monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: 0)

    ranks = [WorkerGCController(freeze=True, interval_steps=8) for _ in range(16)]
    for ctrl in ranks:
        assert ctrl.activate() is True

    for step_idx in range(1, 25):
        fired_ranks = [r for r, ctrl in enumerate(ranks) if ctrl.step()]
        if step_idx % 8 == 0:
            assert fired_ranks == list(range(16))
            collect_events.append((step_idx, len(fired_ranks)))
        else:
            assert fired_ranks == []

    assert collect_events == [(8, 16), (16, 16), (24, 16)]
    assert all(ctrl.total_collections == 3 for ctrl in ranks)
    assert all(ctrl.step_count == 0 for ctrl in ranks)


def test_gc_controller_interval_implies_freeze():
    controller = WorkerGCController(freeze=False, interval_steps=4)
    assert controller.freeze_enabled is True
    assert controller.interval_steps == 4


def test_gc_controller_collect_now_resets_counter(monkeypatch):
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(gc, "unfreeze", lambda: None)
    monkeypatch.setattr(gc, "disable", lambda: None)
    monkeypatch.setattr(gc, "enable", lambda: None)
    monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: 5)

    controller = WorkerGCController(freeze=True, interval_steps=4)
    controller.activate()
    assert controller.step() is False
    assert controller.step() is False
    assert controller.step_count == 2

    reclaimed = controller.collect_now()
    assert reclaimed == 5
    assert controller.step_count == 0
    assert controller.total_collections == 1

    # Next collection must happen 4 steps after collect_now().
    assert [controller.step() for _ in range(4)] == [False, False, False, True]
    assert controller.total_collections == 2


def test_gc_controller_negative_interval_rejected():
    with pytest.raises(ValueError, match="VLLM_WORKER_GC_INTERVAL_STEPS"):
        WorkerGCController(freeze=True, interval_steps=-1)


def test_gc_controller_from_env(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_GC_FREEZE", "1")
    monkeypatch.setenv("VLLM_WORKER_GC_INTERVAL_STEPS", "64")
    controller = WorkerGCController.from_env()
    assert controller.freeze_enabled is True
    assert controller.interval_steps == 64

    monkeypatch.setenv("VLLM_WORKER_GC_FREEZE", "0")
    monkeypatch.setenv("VLLM_WORKER_GC_INTERVAL_STEPS", "0")
    disabled = WorkerGCController.from_env()
    assert disabled.freeze_enabled is False
    assert disabled.interval_steps == 0


def test_gc_controller_restore_preserves_initially_disabled_gc():
    gc.disable()
    controller = WorkerGCController(freeze=True, interval_steps=0)
    controller.activate()
    assert gc.isenabled() is False
    controller.restore()
    assert gc.isenabled() is False


def test_worker_gc_hooks_wired(monkeypatch):
    monkeypatch.setattr(gc, "freeze", lambda: None)
    monkeypatch.setattr(gc, "unfreeze", lambda: None)
    monkeypatch.setattr(gc, "disable", lambda: None)
    monkeypatch.setattr(gc, "enable", lambda: None)
    monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: 0)

    worker = Worker.__new__(Worker)
    worker.gc_controller = WorkerGCController(freeze=True, interval_steps=2)
    worker.gc_controller.activate()
    worker.iteration_timer = None
    worker.profiler = None
    worker.parallel_config = SimpleNamespace(data_parallel_size=1)
    worker.elastic_ep_executor = MagicMock()
    worker.model_runner = SimpleNamespace(
        sample_tokens=MagicMock(return_value="sample-out"),
        _dummy_run=MagicMock(return_value=None),
        decode_query_len=1,
        shutdown=MagicMock(return_value=None),
        eplb_state=None,
    )
    worker.device_config = SimpleNamespace(device=None)

    assert worker.sample_tokens(grammar_output=None) == "sample-out"
    assert worker.gc_controller.step_count == 1
    assert worker.gc_controller.total_collections == 0

    worker.execute_dummy_batch()
    assert worker.gc_controller.step_count == 0
    assert worker.gc_controller.total_collections == 1

    worker.shutdown()
    assert worker.gc_controller.is_active is False
