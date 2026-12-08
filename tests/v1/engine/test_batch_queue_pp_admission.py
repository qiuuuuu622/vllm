# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import RequestStatus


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
    core.batch_queue = deque(maxlen=core.batch_queue_size)
    core._pp_admission = pp_admission
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.num_executed_steps = 0
    core._should_throttle_prefills.return_value = False
    core.deferred_step = None
    core._wait_for_new_request = partial(EngineCore._wait_for_new_request, core)
    core._settle_oldest_batch = partial(EngineCore._settle_oldest_batch, core)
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
            core.batch_queue[-1][0], stop_on_add=True
        )
    else:
        core._handle_inputs_while_waiting.assert_not_called()


@pytest.mark.parametrize("settles", [True, False])
def test_kv_load_admitted_the_step_after_it_starts(settles):
    """A KV load that finishes in the step starting it is admitted by the next
    schedule() only when that step is settled first; otherwise a step later."""
    vllm_config = create_vllm_config()
    vllm_config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    local = create_request(block_size=block_size, num_tokens=block_size)
    remote = create_request(
        block_size=block_size, num_tokens=block_size * 2, do_remote_prefill=True
    )
    scheduler.add_request(local)
    scheduler.add_request(remote)

    core = MagicMock()
    core.scheduler = scheduler
    core.batch_queue = deque()
    core.batch_queue_size = 2
    core.deferred_step = None
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.num_executed_steps = 0
    core._pp_admission = False
    core._settles_kv_load_steps = settles
    core._should_throttle_prefills.return_value = False
    core._wait_for_new_request = partial(EngineCore._wait_for_new_request, core)
    core._settle_oldest_batch = partial(EngineCore._settle_oldest_batch, core)
    core._wait_for_output.side_effect = lambda future: future.result()
    # `local` keeps the queue busy; the load finishes within its step.
    load_step: Future = Future()
    load_step.set_result(
        create_model_runner_output(reqs=[local], finished_recving={remote.request_id})
    )
    core.model_executor.sample_tokens.side_effect = [load_step, Future()]

    EngineCore.step_with_batch_queue(core)
    assert remote.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    EngineCore.step_with_batch_queue(core)
    next_step = core.batch_queue[0][1]
    assert (remote.request_id in next_step.num_scheduled_tokens) == settles


def test_kv_load_settling_does_not_stall_when_no_loads_started():
    """When _settles_kv_load_steps is enabled (e.g. SimpleCPUOffloadConnector),
    steps with starts_async_kv_loads=False keep full async batch-queue overlap
    and never settle early."""
    core = MagicMock()
    core.batch_queue_size = 2
    core.batch_queue = deque(maxlen=2)
    core.deferred_step = None
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.num_executed_steps = 0
    core._pp_admission = False
    core._settles_kv_load_steps = True
    core._should_throttle_prefills.return_value = False
    core._wait_for_new_request = partial(EngineCore._wait_for_new_request, core)
    core._settle_oldest_batch = partial(EngineCore._settle_oldest_batch, core)

    step0_out = SimpleNamespace(
        total_num_scheduled_tokens=8,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
        starts_async_kv_loads=False,
    )
    step1_out = SimpleNamespace(
        total_num_scheduled_tokens=8,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
        starts_async_kv_loads=False,
    )
    core.scheduler.should_schedule.return_value = True
    core.scheduler.schedule.side_effect = [step0_out, step1_out]
    fut0: Future = Future()
    fut0.set_result(MagicMock())
    fut1: Future = Future()
    core.model_executor.execute_model.return_value = Future()
    core.model_executor.sample_tokens.side_effect = [fut0, fut1]
    core._wait_for_output.side_effect = lambda f: f.result()

    # Step 0 fills slot 1 without blocking.
    res0, exec0 = EngineCore.step_with_batch_queue(core)
    assert res0 is None and exec0 is True
    assert len(core.batch_queue) == 1
    core.scheduler.update_from_output.assert_not_called()

    # Step 1 schedules BEFORE settling step 0 (full async overlap preserved).
    call_order: list[str] = []
    orig_update = core.scheduler.update_from_output

    def _record_schedule(*args, **kwargs):
        call_order.append("schedule")
        return step1_out

    def _record_update(*args, **kwargs):
        call_order.append("update")
        return orig_update(*args, **kwargs)

    core.scheduler.schedule.side_effect = _record_schedule
    core.scheduler.update_from_output.side_effect = _record_update
    EngineCore.step_with_batch_queue(core)
    assert call_order == ["schedule", "update"]
    assert len(core.batch_queue) == 1
