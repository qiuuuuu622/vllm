# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.engine.async_batch_queue import AsyncBatchQueue, BatchWakeup, QueuedBatch
from vllm.v1.engine.core import EngineCore


@pytest.mark.parametrize(
    "pp_admission,num_tokens,should_schedule,waits",
    [
        (True, 0, False, True),  # PP: scheduler idle -> wait for arrivals
        (True, 0, True, False),  # PP: scheduler wants more steps -> keep stepping
        (False, 0, False, False),  # no PP: upstream loop
        (True, 100, False, False),  # step with tokens: keep filling the queue
    ],
)
def test_free_slot_admission(pp_admission, num_tokens, should_schedule, waits):
    core = MagicMock()
    core.batch_queue_size = 5
    core.batch_queue = AsyncBatchQueue(
        5, wake_on=BatchWakeup.REQUEST if pp_admission else BatchWakeup.NONE
    )
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.num_executed_steps = 0
    core._should_throttle_prefills.return_value = False
    core.deferred_step = None
    core._wait_for_batch_admission = partial(EngineCore._wait_for_batch_admission, core)
    core.scheduler.should_schedule.side_effect = [True, should_schedule]
    core.scheduler.schedule.return_value = SimpleNamespace(
        total_num_scheduled_tokens=num_tokens,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
    )
    core.model_executor.execute_model.return_value = Future()
    core.model_executor.sample_tokens.return_value = Future()
    # A request arrives while waiting on the oldest batch.
    core._handle_inputs_while_waiting.return_value = True
    core._wait_for_output.side_effect = RuntimeError("blocked")

    if not (waits or should_schedule or num_tokens):
        # Without PP admission, block on the oldest batch.
        with pytest.raises(RuntimeError, match="blocked"):
            EngineCore.step_with_batch_queue(core)
        return
    assert EngineCore.step_with_batch_queue(core) == (None, num_tokens > 0)
    assert len(core.batch_queue) == 1
    if waits:
        core._handle_inputs_while_waiting.assert_called_once_with(
            core.batch_queue.oldest.output_future, wake_on=BatchWakeup.REQUEST
        )
    else:
        core._handle_inputs_while_waiting.assert_not_called()


def test_zero_token_step_does_not_clog_async_batch_queue():
    """With batch_queue_size=2, a 0-token step behind a running compute step
    must leave a compute slot free so an arrival or early KV recv schedules
    before the running compute step finishes."""
    core = MagicMock()
    core.batch_queue_size = 2
    core.batch_queue = AsyncBatchQueue(
        2, admission_slots=1, wake_on=BatchWakeup.KV_READY
    )
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core._enable_early_recv = False
    core.num_executed_steps = 0
    core._should_throttle_prefills.return_value = False
    core.deferred_step = None
    core._wait_for_batch_admission = partial(EngineCore._wait_for_batch_admission, core)
    core._handle_inputs_while_waiting.return_value = True
    core._wait_for_output.side_effect = RuntimeError("blocked")

    step0 = SimpleNamespace(
        total_num_scheduled_tokens=16384,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
    )
    step1_empty = SimpleNamespace(
        total_num_scheduled_tokens=0,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
    )
    step2 = SimpleNamespace(
        total_num_scheduled_tokens=16384,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
    )

    # Pre-load Step 0 (compute) into batch_queue.
    core.batch_queue.append(QueuedBatch(Future(), step0, Future()))

    # Call 1: schedules 0-token step, sees idle scheduler, waits and wakes on
    # early_recv without blocking on Step 0.
    core.scheduler.should_schedule.side_effect = [True, False]
    core.scheduler.schedule.return_value = step1_empty
    core.model_executor.execute_model.return_value = Future()
    assert EngineCore.step_with_batch_queue(core) == (None, False)
    assert len(core.batch_queue) == 2
    core._handle_inputs_while_waiting.assert_called_once_with(
        core.batch_queue.oldest.output_future, wake_on=BatchWakeup.KV_READY
    )

    # Call 2: schedules Step 2 (compute) into the free compute slot, filling
    # the queue to 2 compute + 1 empty (= 3) and blocking on Step 0.
    core.scheduler.should_schedule.side_effect = [True, True]
    core.scheduler.schedule.return_value = step2
    core.model_executor.execute_model.return_value = Future()
    core.model_executor.sample_tokens.return_value = Future()
    with pytest.raises(RuntimeError, match="blocked"):
        EngineCore.step_with_batch_queue(core)
    assert len(core.batch_queue) == 2  # popped Step 0 before _wait_for_output


def _queued_batch(num_tokens: int) -> QueuedBatch:
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

    scheduled = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={"request": num_tokens} if num_tokens else {},
        total_num_scheduled_tokens=num_tokens,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    return QueuedBatch(Future(), scheduled, Future())


def test_compute_slots_and_control_admission_preserve_fifo():
    queue = AsyncBatchQueue(2, admission_slots=1)
    batches = [_queued_batch(n) for n in (16, 0, 16)]
    for batch in batches:
        assert queue.has_capacity
        queue.append(batch)
    assert not queue.has_capacity
    assert list(queue) == batches
    assert queue.oldest is batches[0]
    with pytest.raises(RuntimeError, match="full"):
        queue.append(_queued_batch(0))
    assert [queue.pop() for _ in batches] == batches
    assert not queue
    assert queue.has_capacity


@pytest.mark.parametrize("compute_capacity", [1, 2, 5])
@pytest.mark.parametrize("num_tokens", [0, 16])
def test_async_queue_bounds_both_compute_and_control_backlog(
    compute_capacity, num_tokens
):
    queue = AsyncBatchQueue(compute_capacity, admission_slots=1)
    count = compute_capacity + (num_tokens == 0)
    for _ in range(count):
        queue.append(_queued_batch(num_tokens))
    assert not queue.has_capacity
    assert len(queue) == count
    queue.clear()
    assert not queue
    assert queue.has_capacity
    queue.append(_queued_batch(16))
    assert queue.pop().uses_compute
    assert not queue
