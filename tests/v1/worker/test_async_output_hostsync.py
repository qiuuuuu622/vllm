# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for AsyncOutput D2H pooling and UniProc non-blocking polling."""

from __future__ import annotations

import contextlib
import queue
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor import uniproc_executor as uniproc_mod
from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils as async_utils_mod
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.iteration_timing import _WithIterationRecords


class _FakeEvent:
    """CPU stand-in for `torch.Event` recording query/sync/record counts."""

    def __init__(self, *, blocking: bool = False, enable_timing: bool = False):
        self.blocking = blocking
        self.enable_timing = enable_timing
        self.ready = True
        self.ready_after_queries: int | None = None
        self.query_calls = 0
        self.sync_calls = 0
        self.record_calls: list[object] = []
        self.fail_on_query: Exception | None = None
        self.fail_on_sync: Exception | None = None

    def record(self, stream=None) -> None:
        self.record_calls.append(stream)

    def query(self) -> bool:
        self.query_calls += 1
        if self.fail_on_query is not None:
            raise self.fail_on_query
        if self.ready_after_queries is not None:
            return self.query_calls >= self.ready_after_queries
        return self.ready

    def synchronize(self) -> None:
        self.sync_calls += 1
        if self.fail_on_sync is not None:
            raise self.fail_on_sync
        self.ready = True


class _FakeStream:
    def __init__(self, name: str):
        self.name = name
        self.wait_stream_calls: list[object] = []
        self.wait_event_calls: list[object] = []

    def wait_stream(self, other) -> None:
        self.wait_stream_calls.append(other)

    def wait_event(self, event) -> None:
        self.wait_event_calls.append(event)


def _make_sampler_output(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
) -> SamplerOutput:
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=torch.zeros_like(num_sampled),
    )


def test_env_vars_registered_as_non_compile_factors(monkeypatch):
    for var in (
        "VLLM_ASYNC_OUTPUT_POOLED_D2H",
        "VLLM_UNIPROC_ASYNC_OUTPUT_POLL",
        "VLLM_ASYNC_OUTPUT_POLL_SLEEP_US",
    ):
        assert var in envs.environment_variables
        assert var in NOT_COMPILE_FACTORS
        assert var not in COMPILE_FACTORS

    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_POOLED_D2H", raising=False)
    monkeypatch.delenv("VLLM_UNIPROC_ASYNC_OUTPUT_POLL", raising=False)
    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", raising=False)
    assert envs.VLLM_ASYNC_OUTPUT_POOLED_D2H is False
    assert envs.VLLM_UNIPROC_ASYNC_OUTPUT_POLL is False
    assert envs.VLLM_ASYNC_OUTPUT_POLL_SLEEP_US == -1

    monkeypatch.setenv("VLLM_ASYNC_OUTPUT_POOLED_D2H", "1")
    monkeypatch.setenv("VLLM_UNIPROC_ASYNC_OUTPUT_POLL", "true")
    monkeypatch.setenv("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", "50")
    assert envs.VLLM_ASYNC_OUTPUT_POOLED_D2H is True
    assert envs.VLLM_UNIPROC_ASYNC_OUTPUT_POLL is True
    assert envs.VLLM_ASYNC_OUTPUT_POLL_SLEEP_US == 50


def test_d2h_pool_reuses_events_and_handles_varying_shapes(monkeypatch):
    created_events: list[_FakeEvent] = []

    def _event_factory(*, blocking: bool = False, enable_timing: bool = False):
        ev = _FakeEvent(blocking=blocking, enable_timing=enable_timing)
        created_events.append(ev)
        return ev

    monkeypatch.setattr(async_utils_mod.torch, "Event", _event_factory)
    monkeypatch.setattr(async_utils_mod, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(
        async_utils_mod, "stream", lambda *args: contextlib.nullcontext()
    )
    monkeypatch.setattr(async_utils_mod, "async_copy_to_np", lambda t: t.numpy().copy())
    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT", raising=False)
    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", raising=False)

    pool = async_utils_mod.AsyncOutputD2HPool(
        ring_size=3, max_num_reqs=8, max_sampled_cols=6
    )
    # 1 handoff_event + 3 slot copy_events created upfront; zero per-step events.
    assert len(created_events) == 4
    main_stream = _FakeStream("main")
    copy_stream = _FakeStream("copy")

    # Step 1 (K=5 -> 6 cols) and Step 2 (K=2 -> 3 cols) in-flight simultaneously.
    out1 = async_utils_mod.AsyncOutput(
        ModelRunnerOutput(req_ids=["r0", "r1"]),
        _make_sampler_output(
            torch.tensor(
                [[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]], dtype=torch.int64
            ),
            torch.tensor([3, 1], dtype=torch.int32),
        ),
        torch.tensor([3, 1], dtype=torch.int32),
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        num_drafted_tokens_per_req=torch.tensor([5, 5], dtype=torch.int32),
        num_verified_tokens_per_req=torch.tensor([2, 0], dtype=torch.int32),
        d2h_pool=pool,
    )
    out2 = async_utils_mod.AsyncOutput(
        ModelRunnerOutput(req_ids=["r2", "r3", "r4"]),
        _make_sampler_output(
            torch.tensor([[30, 31, 32], [40, 41, 42], [50, 51, 52]], dtype=torch.int64),
            torch.tensor([2, 3, 1], dtype=torch.int32),
        ),
        torch.tensor([2, 3, 1], dtype=torch.int32),
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        num_drafted_tokens_per_req=torch.tensor([2, 2, 2], dtype=torch.int32),
        num_verified_tokens_per_req=torch.tensor([1, 2, 0], dtype=torch.int32),
        d2h_pool=pool,
    )

    assert len(created_events) == 4
    assert copy_stream.wait_stream_calls == []
    assert len(copy_stream.wait_event_calls) == 2
    assert all(ev is pool.handoff_event for ev in copy_stream.wait_event_calls)
    assert out1._d2h_slot is not out2._d2h_slot
    assert out1.sampled_token_ids.flags["C_CONTIGUOUS"]
    assert out2.sampled_token_ids.flags["C_CONTIGUOUS"]

    # wait_for_stream reuses handoff_event and resets _copy_synced.
    assert out1.is_ready() is True
    out1.wait_for_stream(main_stream)
    assert out1._copy_synced is False
    assert len(copy_stream.wait_event_calls) == 3

    res1 = out1.get_output()
    assert res1.sampled_token_ids == [[10, 11, 12], [20]]
    assert res1.num_drafted_tokens_per_req == [5, 5]
    assert res1.num_verified_tokens_per_req == [2, 0]
    assert out1._d2h_slot is None  # Released back to ring.

    res2 = out2.get_output()
    assert res2.sampled_token_ids == [[30, 31], [40, 41, 42], [50]]
    assert res2.num_drafted_tokens_per_req == [2, 2, 2]
    assert res2.num_verified_tokens_per_req == [1, 2, 0]
    assert out2._d2h_slot is None

    # Empty batch (0 reqs) works cleanly on pooled path.
    out_empty = async_utils_mod.AsyncOutput(
        ModelRunnerOutput(req_ids=[]),
        _make_sampler_output(
            torch.empty((0, 3), dtype=torch.int64),
            torch.empty((0,), dtype=torch.int32),
        ),
        torch.empty((0,), dtype=torch.int32),
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        d2h_pool=pool,
    )
    assert out_empty.get_output().sampled_token_ids == []
    assert len(created_events) == 4


def test_d2h_pool_exhaustion_fallback_and_error_keeps_slot_pinned(monkeypatch):
    created_events: list[_FakeEvent] = []

    def _event_factory(*, blocking: bool = False, enable_timing: bool = False):
        ev = _FakeEvent(blocking=blocking, enable_timing=enable_timing)
        created_events.append(ev)
        return ev

    monkeypatch.setattr(async_utils_mod.torch, "Event", _event_factory)
    monkeypatch.setattr(async_utils_mod, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(
        async_utils_mod, "stream", lambda *args: contextlib.nullcontext()
    )
    monkeypatch.setattr(async_utils_mod, "async_copy_to_np", lambda t: t.numpy().copy())
    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", raising=False)

    pool = async_utils_mod.AsyncOutputD2HPool(
        ring_size=2, max_num_reqs=4, max_sampled_cols=2
    )
    main_stream = _FakeStream("main")
    copy_stream = _FakeStream("copy")

    def _make(val: int):
        return async_utils_mod.AsyncOutput(
            ModelRunnerOutput(req_ids=["r0"]),
            _make_sampler_output(
                torch.tensor([[val]], dtype=torch.int64),
                torch.tensor([1], dtype=torch.int32),
            ),
            torch.tensor([1], dtype=torch.int32),
            main_stream=main_stream,
            copy_stream=copy_stream,
            check_ep_fault=False,
            pending_aux_output=None,
            d2h_pool=pool,
        )

    o1 = _make(1)
    o2 = _make(2)
    # Pool exhausted -> gracefully falls back to unpooled event/buffers.
    o3 = _make(3)
    assert o1._d2h_slot is not None
    assert o2._d2h_slot is not None
    assert o3._d2h_slot is None
    assert o3.get_output().sampled_token_ids == [[3]]

    # If synchronizing o1 fails, slot must NOT be released (DMA may still run).
    slot1 = o1._d2h_slot
    o1.copy_event.fail_on_sync = RuntimeError("cuda sync failed")
    with pytest.raises(RuntimeError, match="cuda sync failed"):
        o1.get_output()
    assert slot1.in_use is True

    # o2 completes normally and releases its slot.
    slot2 = o2._d2h_slot
    assert o2.get_output().sampled_token_ids == [[2]]
    assert slot2.in_use is False


def test_async_output_poll_sleep_avoids_synchronize_and_respects_fallback(monkeypatch):
    created_events: list[_FakeEvent] = []

    def _event_factory(*, blocking: bool = False, enable_timing: bool = False):
        ev = _FakeEvent(blocking=blocking, enable_timing=enable_timing)
        created_events.append(ev)
        return ev

    monkeypatch.setattr(async_utils_mod.torch, "Event", _event_factory)
    monkeypatch.setattr(
        async_utils_mod, "stream", lambda *args: contextlib.nullcontext()
    )
    monkeypatch.setattr(async_utils_mod, "async_copy_to_np", lambda t: t.numpy().copy())
    monkeypatch.setenv("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", "0")

    out = async_utils_mod.AsyncOutput(
        ModelRunnerOutput(req_ids=["r0"]),
        _make_sampler_output(
            torch.tensor([[42]], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
        ),
        torch.tensor([1], dtype=torch.int32),
        main_stream=_FakeStream("main"),
        copy_stream=_FakeStream("copy"),
        check_ep_fault=False,
        pending_aux_output=None,
    )
    out.copy_event.ready_after_queries = 3

    res = out.get_output()
    assert res.sampled_token_ids == [[42]]
    assert out.copy_event.query_calls == 3
    assert out.copy_event.sync_calls == 0

    # Timeout fallback path: if event stays unready past deadline, synchronize runs.
    monkeypatch.setattr(async_utils_mod, "_ASYNC_OUTPUT_POLL_FALLBACK_S", 0.001)
    out2 = async_utils_mod.AsyncOutput(
        ModelRunnerOutput(req_ids=["r0"]),
        _make_sampler_output(
            torch.tensor([[7]], dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
        ),
        torch.tensor([1], dtype=torch.int32),
        main_stream=_FakeStream("main"),
        copy_stream=_FakeStream("copy"),
        check_ep_fault=False,
        pending_aux_output=None,
    )
    out2.copy_event.ready = False
    res2 = out2.get_output()
    assert res2.sampled_token_ids == [[7]]
    assert out2.copy_event.sync_calls == 1


def test_async_output_object_new_compat():
    """Tests like test_aux_objects.py instantiate AsyncOutput via object.__new__."""
    out = object.__new__(async_utils_mod.AsyncOutput)
    out.copy_event = Mock()
    out.take_kv_transfer_results = None
    out.sampled_token_ids = np.array([[9, 10]], dtype=np.int64)
    out.num_sampled_tokens_np = np.array([1], dtype=np.int32)
    out.model_runner_output = ModelRunnerOutput(req_ids=["r0"])
    out.num_drafted_tokens_per_req_np = None
    out.num_verified_tokens_per_req_np = None
    out.sampling_mask_tensors = None
    out.num_nans = None
    out.logprobs_tensors = None
    out.prompt_logprobs_dict = {}
    out.prompt_token_id_logprobs_dict = {}
    out.pending_aux_output = None
    out._has_fault = None

    res = out.get_output()
    assert res.sampled_token_ids == [[9]]
    out.copy_event.synchronize.assert_called_once()


def test_uniproc_polling_future_overlaps_inputs_and_skips_sync(monkeypatch):
    monkeypatch.setattr(
        async_utils_mod.torch,
        "Event",
        lambda *, blocking=False, enable_timing=False: _FakeEvent(
            blocking=blocking, enable_timing=enable_timing
        ),
    )
    monkeypatch.setattr(
        async_utils_mod, "stream", lambda *args: contextlib.nullcontext()
    )
    monkeypatch.setattr(async_utils_mod, "async_copy_to_np", lambda t: t.numpy().copy())
    monkeypatch.delenv("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", raising=False)

    def _build_output():
        return async_utils_mod.AsyncOutput(
            ModelRunnerOutput(req_ids=["r0"]),
            _make_sampler_output(
                torch.tensor([[99]], dtype=torch.int64),
                torch.tensor([1], dtype=torch.int32),
            ),
            torch.tensor([1], dtype=torch.int32),
            main_stream=_FakeStream("main"),
            copy_stream=_FakeStream("copy"),
            check_ep_fault=False,
            pending_aux_output=None,
        )

    executor = object.__new__(uniproc_mod.UniProcExecutor)

    # Disabled by default -> plain AsyncOutputFuture without poll/wait_briefly.
    monkeypatch.delenv("VLLM_UNIPROC_ASYNC_OUTPUT_POLL", raising=False)
    out_off = _build_output()
    executor.driver_worker = SimpleNamespace(sample_tokens=lambda: out_off)
    fut_off = executor.collective_rpc(
        "sample_tokens", non_block=True, single_value=True
    )
    assert type(fut_off) is uniproc_mod.AsyncOutputFuture
    assert not hasattr(fut_off, "poll")
    assert fut_off.result().sampled_token_ids == [[99]]

    # Enabled -> returns _PollingAsyncOutputFuture, also through _WithIterationRecords.
    monkeypatch.setenv("VLLM_UNIPROC_ASYNC_OUTPUT_POLL", "1")
    monkeypatch.setenv("VLLM_ASYNC_OUTPUT_POLL_SLEEP_US", "0")
    out_on = _build_output()
    out_on.copy_event.ready = False
    wrapped = _WithIterationRecords(out_on, [])
    executor.driver_worker = SimpleNamespace(sample_tokens=lambda: wrapped)
    fut_on = executor.collective_rpc("sample_tokens", non_block=True, single_value=True)
    assert isinstance(fut_on, uniproc_mod.AsyncOutputFuture)
    assert hasattr(fut_on, "poll") and hasattr(fut_on, "wait_briefly")

    # Drive through real EngineCoreProc._handle_inputs_while_waiting().
    core = object.__new__(EngineCoreProc)
    core.input_queue = queue.Queue()
    core._deferred_inputs = deque()
    handled: list[tuple[EngineCoreRequestType, str]] = []

    def _handle_req(req_type, payload):
        handled.append((req_type, payload))
        # Flip event ready after handling the second in-flight input.
        if len(handled) == 2:
            out_on.copy_event.ready = True

    core._handle_client_request = _handle_req
    core.input_queue.put((EngineCoreRequestType.ADD, "req-add-1"))
    core.input_queue.put((EngineCoreRequestType.ABORT, "req-abort-1"))

    core._handle_inputs_while_waiting(fut_on)
    assert handled == [
        (EngineCoreRequestType.ADD, "req-add-1"),
        (EngineCoreRequestType.ABORT, "req-abort-1"),
    ]
    assert fut_on.done()
    assert fut_on.result().sampled_token_ids == [[99]]
    # Resolved via query() alone -> ZERO cudaEventSynchronize calls!
    assert out_on.copy_event.sync_calls == 0

    # Custom AsyncModelRunnerOutput without is_ready stays on plain AsyncOutputFuture.
    class _PlainAsync(AsyncModelRunnerOutput):
        def get_output(self) -> ModelRunnerOutput:
            return ModelRunnerOutput(req_ids=[])

        def get_kv_connector_output(self) -> KVConnectorOutput | None:
            return None

    executor.driver_worker = SimpleNamespace(sample_tokens=lambda: _PlainAsync())
    fut_plain = executor.collective_rpc(
        "sample_tokens", non_block=True, single_value=True
    )
    assert type(fut_plain) is uniproc_mod.AsyncOutputFuture
