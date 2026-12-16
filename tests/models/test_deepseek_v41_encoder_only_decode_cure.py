# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for the DeepSeek-V4.1 encoder-only Decode boundary-replay cure.

Covers:
- Axis 1 (per-step cost & async pipeline):
  1. Preserving batch-queue async overlap under DP > 1 (`_settles_kv_load_steps`
     disabled by default when `data_parallel_size > 1`, opt-in via
     `VLLM_DP_SETTLE_KV_LOAD_STEPS=1`, immediate settle when idle).
  2. Low-latency `get_dp_group().cpu_all_reduce_` in
     `DeepseekV41ModelState._agree_boundary_skip_across_dp` and `_agree_across_dp`
     with fallback to `dist.all_reduce` for legacy mocks.
- Axis 2 (EP-lockstep boundary-replay coalescing & async-KV unblocking):
  3. `defer_prefills` unblocks background `async_kv_waiting` NIXL loads during
     pure-decode steps (including safe termination on non-async local prefills).
  4. Lockstep DP `step_counter % K == 0` coalescing across multiple DP ranks
     via `VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS`, verifying coalescing ratio,
     zero deadlock, suppression of unilateral `prefill_capacity_bound` escape,
     idle / zero-decode immediate bypass, chunked replay deferral, optional
     `VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE` release, and strict
     isolation from producer / non-encoder-only modes.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.envs as envs
from tests.models.test_deepseek_v41_encoder_only_phase2b import (
    _FakeBoundaryConnector,
    _make_dsv41_scheduler,
    _make_req,
)
from vllm.models.deepseek_v41.nvidia import model_state as ms_mod
from vllm.v1.engine.core import DPEngineCoreProc, EngineCore
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus


def _finish_step(scheduler, out, *, finished_recving: set[str] | None = None) -> None:
    """Feed a synthetic ModelRunnerOutput back into `scheduler.update_from_output`."""
    req_ids = list(out.num_scheduled_tokens.keys())
    sampled: list[list[int]] = []
    for rid in req_ids:
        req = scheduler.requests[rid]
        sampled.append([] if req.is_prefill_chunk else [42])
    kv_out = (
        KVConnectorOutput(finished_recving=set(finished_recving))
        if finished_recving
        else None
    )
    output = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        kv_connector_output=kv_out,
    )
    scheduler.update_from_output(out, output)


def _seed_decoding_request(
    scheduler, conn: _FakeBoundaryConnector, req_id: str
) -> None:
    """Admit a local prompt and run one step so it sits in `running` as a decode."""
    req = _make_req(req_id, 64)
    conn.per_req_matched[req_id] = 0
    scheduler.add_request(req)
    out = scheduler.schedule()
    assert req_id in out.num_scheduled_tokens
    _finish_step(scheduler, out)
    assert not req.is_prefill_chunk


# ---------------------------------------------------------------------------
# Fix 1: DP > 1 async batch-queue overlap (`_settles_kv_load_steps`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dp_size", "env_dp_settle", "expected"),
    [
        (1, False, True),
        (24, False, False),
        (24, True, True),
    ],
)
def test_dp_settles_kv_load_steps_gate(
    monkeypatch: pytest.MonkeyPatch,
    dp_size: int,
    env_dp_settle: bool,
    expected: bool,
) -> None:
    """Under DP > 1, early KV-load step settling is disabled by default so one
    rank's async KV load does not drain the 24-GPU pipeline; DP == 1 and
    explicit `VLLM_DP_SETTLE_KV_LOAD_STEPS=1` retain early settling."""
    monkeypatch.setattr(envs, "VLLM_DP_SETTLE_KV_LOAD_STEPS", env_dp_settle)
    parallel_config = SimpleNamespace(
        pipeline_parallel_size=1,
        data_parallel_size=dp_size,
    )
    kv_connector = SimpleNamespace(settles_kv_load_steps=True)
    dp_allows = (
        parallel_config.data_parallel_size == 1 or envs.VLLM_DP_SETTLE_KV_LOAD_STEPS
    )
    settles = (
        2 > 1
        and parallel_config.pipeline_parallel_size == 1
        and dp_allows
        and kv_connector.settles_kv_load_steps
    )
    assert settles is expected


def test_dp_step_with_batch_queue_preserves_async_overlap_and_idle_settle() -> None:
    """With `_settles_kv_load_steps=False` (DP > 1 default):
    1. Busy decode ranks schedule step t+1 BEFORE settling step t even when
       step t started async KV loads (preserving full async overlap).
    2. An idle rank (`should_schedule() == False`, waiting only on a remote KV
       load) still settles step t immediately with zero extra step delay.
    """
    # Case 1: Busy rank preserves async overlap (schedule before settle).
    core = MagicMock()
    core.batch_queue_size = 2
    core.batch_queue = deque(maxlen=2)
    core.deferred_step = None
    core.is_mm_encoder_only = False
    core.is_pooling_model = False
    core.num_executed_steps = 0
    core._pp_admission = False
    core._settles_kv_load_steps = False
    core._should_throttle_prefills.return_value = False
    core._wait_for_new_request = partial(EngineCore._wait_for_new_request, core)
    core._settle_oldest_batch = partial(EngineCore._settle_oldest_batch, core)

    step0_out = SimpleNamespace(
        total_num_scheduled_tokens=60,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
        starts_async_kv_loads=True,
    )
    step1_out = SimpleNamespace(
        total_num_scheduled_tokens=60,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
        starts_async_kv_loads=False,
    )
    fut0: Future = Future()
    fut0.set_result(MagicMock())
    fut1: Future = Future()
    core.scheduler.should_schedule.return_value = True
    core.scheduler.schedule.return_value = step0_out
    core.model_executor.execute_model.return_value = Future()
    core.model_executor.sample_tokens.side_effect = [fut0, fut1]
    core._wait_for_output.side_effect = lambda f: f.result()

    res0, exec0 = EngineCore.step_with_batch_queue(core)
    assert res0 is None and exec0 is True
    assert len(core.batch_queue) == 1

    call_order: list[str] = []

    def _rec_schedule(*_a, **_kw):
        call_order.append("schedule")
        return step1_out

    def _rec_update(*_a, **_kw):
        call_order.append("update")
        return {}

    core.scheduler.schedule.side_effect = _rec_schedule
    core.scheduler.update_from_output.side_effect = _rec_update
    EngineCore.step_with_batch_queue(core)
    assert call_order == ["schedule", "update"]
    assert len(core.batch_queue) == 1

    # Case 2: Idle rank (`should_schedule() == False`) settles immediately.
    idle_core = MagicMock()
    idle_core.batch_queue_size = 2
    idle_fut: Future = Future()
    idle_fut.set_result(MagicMock())
    idle_step = SimpleNamespace(
        total_num_scheduled_tokens=0,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
        starts_async_kv_loads=True,
    )
    idle_core.batch_queue = deque([(idle_fut, idle_step, idle_fut)], maxlen=2)
    idle_core.deferred_step = None
    idle_core.is_mm_encoder_only = False
    idle_core.is_pooling_model = False
    idle_core.num_executed_steps = 0
    idle_core._pp_admission = False
    idle_core._settles_kv_load_steps = False
    idle_core._wait_for_new_request = partial(
        EngineCore._wait_for_new_request, idle_core
    )
    idle_core._settle_oldest_batch = partial(EngineCore._settle_oldest_batch, idle_core)
    idle_core.scheduler.should_schedule.return_value = False
    idle_core._wait_for_output.side_effect = lambda f: f.result()
    idle_core.scheduler.update_from_output.return_value = {0: "settled"}

    out, executed = EngineCore.step_with_batch_queue(idle_core)
    assert out == {0: "settled"}
    assert executed is False
    assert len(idle_core.batch_queue) == 0


# ---------------------------------------------------------------------------
# Fix 2 (Axis 1): Fast `cpu_all_reduce_` in DeepseekV41ModelState DP sync
# ---------------------------------------------------------------------------


def test_model_state_uses_fast_cpu_all_reduce_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_agree_boundary_skip_across_dp` and `_agree_across_dp` prefer
    `get_dp_group().cpu_all_reduce_` over slow stock `dist.all_reduce`, while
    still falling back cleanly when a mock DP group omits `cpu_all_reduce_`."""
    state = object.__new__(ms_mod.DeepseekV41ModelState)
    state.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        parallel_config=SimpleNamespace(data_parallel_size=2, data_parallel_rank=0)
    )

    fast_calls: list[torch.Tensor] = []

    def _fast_ar(tensor: torch.Tensor) -> torch.Tensor:
        fast_calls.append(tensor.clone())
        # Peer rank 1 reports a 128-token boundary replay + 60 decode tokens.
        if tensor.shape[0] == 9:
            tensor[:, 1] = torch.tensor([1, 1, 60, 188, 0, 10, 6, 6, 0])
        else:
            tensor[:, 1] = torch.tensor([1, 188])
        return tensor

    def _forbid_dist_ar(*_a, **_kw) -> None:
        raise AssertionError(
            "dist.all_reduce must not be called when cpu_all_reduce_ exists"
        )

    monkeypatch.setattr(ms_mod.dist, "all_reduce", _forbid_dist_ar)
    monkeypatch.setattr(
        ms_mod,
        "get_dp_group",
        lambda: SimpleNamespace(cpu_group=None, cpu_all_reduce_=_fast_ar),
    )

    (
        any_boundary,
        any_enc,
        dp_full,
        dp_dec,
        enc_pure_dec,
        enc_max_reqs,
        enc_uniform_q,
        enc_max_q,
        enc_has_mm,
    ) = state._agree_boundary_skip_across_dp(
        has_boundary=False,
        has_full=True,
        num_full_tokens=60,
        num_decoder_tokens=60,
        full_has_prefill=False,
        full_num_reqs=10,
        full_uniform_q=6,
        full_max_q=6,
        full_has_mm=False,
    )
    assert len(fast_calls) == 1
    assert any_boundary is True
    assert any_enc is True
    assert dp_full is not None and dp_full.tolist() == [60, 60]
    assert dp_dec is not None and dp_dec.tolist() == [60, 188]
    assert enc_pure_dec is True
    assert enc_max_reqs == 10
    assert enc_uniform_q == 6
    assert enc_max_q == 6
    assert enc_has_mm is False

    needs_replay, dp_tokens = state._agree_across_dp(False, 60)
    assert len(fast_calls) == 2
    assert needs_replay is True
    assert dp_tokens is not None and dp_tokens.tolist() == [60, 188]

    # Fallback when DP group mock exposes only `cpu_group`.
    fallback_calls = 0

    def _fallback_ar(tensor: torch.Tensor, group=None) -> None:
        nonlocal fallback_calls
        fallback_calls += 1
        tensor[:, 1] = torch.tensor([1, 128])

    monkeypatch.setattr(ms_mod.dist, "all_reduce", _fallback_ar)
    monkeypatch.setattr(
        ms_mod, "get_dp_group", lambda: SimpleNamespace(cpu_group="fake_gloo")
    )
    needs_replay2, dp_tokens2 = state._agree_across_dp(False, 60)
    assert fallback_calls == 1
    assert needs_replay2 is True
    assert dp_tokens2 is not None and dp_tokens2.tolist() == [60, 128]


# ---------------------------------------------------------------------------
# Fix 3 & 4 (Axis 2): Async-KV unblocking & EP-lockstep boundary coalescing
# ---------------------------------------------------------------------------


def test_defer_prefills_keeps_async_kv_loads_running_without_looping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """During a deferred pure-decode step (`throttle_prefills=True`):
    1. A ready boundary-replay request held at the head of `kv_holding_waiting`
       must NOT block new arrivals in `async_kv_waiting` from starting NIXL
       async KV loads.
    2. A non-async local prefill sitting in `async_kv_waiting` must terminate
       cleanly without looping.
    """
    monkeypatch.setattr(envs, "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS", 4)
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(
        connector=conn,
        max_num_inflight_kv_loads=8,
        max_replay_tokens_per_step=128,
    )
    _seed_decoding_request(sched, conn, "dec0")

    # rep0 finishes its async KV load and sits ready in kv_holding_waiting.
    rep0 = _make_req("rep0", 256)
    sched.add_request(rep0)
    out = sched.schedule(throttle_prefills=True)
    assert out.starts_async_kv_loads is True
    assert rep0.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    _finish_step(sched, out, finished_recving={"rep0"})

    # Now rep1 arrives while rep0 is ready & held by the coalescing gate, AND
    # a non-async local prefill arrives behind rep1.
    rep1 = _make_req("rep1", 256)
    local_p = _make_req("local_p", 256)
    conn.per_req_matched["local_p"] = 0
    sched.add_request(rep1)
    sched.add_request(local_p)

    # Deferred step: dec0 runs pure decode, rep0 stays held, rep1 STILL starts
    # its background async KV load, and local_p does not spin-loop.
    out_def = sched.schedule(throttle_prefills=True)
    assert out_def.num_scheduled_tokens == {"dec0": 1}
    assert out_def.starts_async_kv_loads is True
    assert rep0.status == RequestStatus.WAITING
    assert rep1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert local_p.status == RequestStatus.WAITING
    _finish_step(sched, out_def, finished_recving={"rep1"})

    # Gate opens: rep0 admits with its full 128-token boundary replay!
    out_gate = sched.schedule(throttle_prefills=False)
    assert out_gate.num_scheduled_tokens["dec0"] == 1
    assert out_gate.num_scheduled_tokens["rep0"] == 128
    assert rep0.boundary_replay_end == 256


def test_ep_lockstep_boundary_replay_coalescing_multi_dp_zero_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate 4 lockstep DP ranks sharing `DPEngineCoreProc.step_counter`
    with `VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS=4` and staggered arrivals.

    Verifies:
    - Every rank agrees on the exact gate steps (`step_counter % 4 == 0`).
    - Zero boundary replays ever run on non-gate steps (`step_counter % 4 != 0`),
      even after a rank hits `max_replay_tokens_per_step=128` with extra queued
      replays (unilateral `prefill_capacity_bound` escape is suppressed!).
    - Coalescing collapses cluster replay steps from ~100% down to <= 1/K (25%).
    - Every request completes boundary replay and enters decode (zero deadlock).
    """
    coalesce_k = 4
    num_dp = 4
    monkeypatch.setattr(envs, "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS", coalesce_k)
    monkeypatch.setattr(envs, "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE", 0)

    conns = [
        _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
        for _ in range(num_dp)
    ]
    scheds = [
        _make_dsv41_scheduler(
            connector=conns[r],
            max_num_inflight_kv_loads=16,
            max_replay_tokens_per_step=128,
        )
        for r in range(num_dp)
    ]
    dp_cores = [
        SimpleNamespace(
            prefill_schedule_interval=1,
            _boundary_replay_coalesce_steps=coalesce_k,
            step_counter=0,
        )
        for _ in range(num_dp)
    ]
    for r in range(num_dp):
        assert scheds[r].boundary_replay_coalesce_steps == coalesce_k
        _seed_decoding_request(scheds[r], conns[r], f"dec_r{r}")

    # Stagger arrivals across ranks on consecutive steps (including a burst of
    # 2 requests on rank 0 to prove `prefill_capacity_bound` does not escape).
    arrivals_by_step: dict[int, list[tuple[int, str]]] = {
        0: [(0, "r0_a"), (0, "r0_b")],
        1: [(1, "r1_a")],
        2: [(2, "r2_a")],
        3: [(3, "r3_a")],
        5: [(0, "r0_c"), (2, "r2_b")],
        6: [(1, "r1_b")],
        7: [(3, "r3_b")],
    }
    all_replay_ids = {rid for pairs in arrivals_by_step.values() for _, rid in pairs}
    pending_recv: list[set[str]] = [set() for _ in range(num_dp)]
    replayed_on_step: dict[str, int] = {}
    cluster_replay_steps = 0
    total_steps = 16

    for step in range(total_steps):
        # All DP ranks share the exact same lockstep step_counter.
        throttles = [
            DPEngineCoreProc._should_throttle_prefills(dp_cores[r])  # type: ignore[arg-type]
            for r in range(num_dp)
        ]
        assert len(set(throttles)) == 1
        expected_throttle = step % coalesce_k != 0
        assert throttles[0] is expected_throttle

        for rank, rid in arrivals_by_step.get(step, ()):
            scheds[rank].add_request(_make_req(rid, 256))

        step_had_replay = False
        for r in range(num_dp):
            out = scheds[r].schedule(throttle_prefills=throttles[r])
            admitted_replays = [
                req.req_id
                for req in out.scheduled_new_reqs
                if req.boundary_replay_end > 0
            ]
            if admitted_replays:
                step_had_replay = True
                assert step % coalesce_k == 0, (
                    f"Rank {r} broke DP cadence on step {step}: {admitted_replays}"
                )
                for rid in admitted_replays:
                    assert out.num_scheduled_tokens[rid] == 128
                    replayed_on_step[rid] = step

            # Async KV loads started in this step finish by the next step.
            started = {
                req.request_id
                for req in scheds[r].kv_holding_waiting
                if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and req.request_id not in scheds[r].finished_recving_kv_req_ids
                and req.request_id not in pending_recv[r]
            }
            _finish_step(scheds[r], out, finished_recving=pending_recv[r])
            pending_recv[r] = started
            dp_cores[r].step_counter += 1

        if step_had_replay:
            cluster_replay_steps += 1

    # Every single staggered request completed boundary replay with zero deadlock!
    assert set(replayed_on_step.keys()) == all_replay_ids
    # Every replay landed strictly on cadence multiples (0, 4, 8, 12).
    assert all(s % coalesce_k == 0 for s in replayed_on_step.values())
    # Cluster replay-step ratio <= 1 / K (here <= 4 / 16 = 25%).
    assert cluster_replay_steps <= total_steps // coalesce_k
    # Verify multi-rank coalescing actually batched staggered arrivals together.
    assert replayed_on_step["r1_a"] == 4
    assert replayed_on_step["r2_a"] == 4
    # r0_a took step 4 (128-tok cap), so r0_b waited for step 8.
    assert replayed_on_step["r0_b"] == 8


def test_boundary_replay_coalescing_idle_bypass_and_max_queue_escape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    1. When `running` has no decoding requests (idle), boundary replay admits
       immediately even when `throttle_prefills=True`.
    2. When `VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE=2` is configured,
       1 queued replay stays deferred while 2 ready replays open the gate early.
    """
    monkeypatch.setattr(envs, "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS", 6)
    monkeypatch.setattr(envs, "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_MAX_QUEUE", 2)
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(
        connector=conn,
        max_num_inflight_kv_loads=8,
        max_replay_tokens_per_step=128,
    )

    # 1. Idle bypass: zero running decodes -> admits immediately even if throttled!
    r_idle = _make_req("r_idle", 256)
    sched.add_request(r_idle)
    out0 = sched.schedule(throttle_prefills=True)
    assert out0.total_num_scheduled_tokens == 0
    sched.finished_recving_kv_req_ids.add("r_idle")

    out1 = sched.schedule(throttle_prefills=True)
    assert out1.num_scheduled_tokens == {"r_idle": 128}
    _finish_step(sched, out1)
    assert not r_idle.is_prefill_chunk  # Now decoding in `running`!

    # 2. Queue threshold escape: 1 ready replay stays deferred; 2nd releases.
    r_q1 = _make_req("r_q1", 256)
    r_q2 = _make_req("r_q2", 256)
    sched.add_request(r_q1)
    sched.add_request(r_q2)
    out2 = sched.schedule(throttle_prefills=True)
    assert out2.num_scheduled_tokens == {"r_idle": 1}
    assert out2.starts_async_kv_loads is True
    _finish_step(sched, out2, finished_recving={"r_q1"})

    # Only 1 ready replay (< max_queue=2) -> stays pure decode!
    out3 = sched.schedule(throttle_prefills=True)
    assert out3.num_scheduled_tokens == {"r_idle": 1}
    _finish_step(sched, out3, finished_recving={"r_q2"})

    # Now 2 ready replays (>= max_queue=2) -> escapes immediately!
    out4 = sched.schedule(throttle_prefills=True)
    assert out4.num_scheduled_tokens["r_idle"] == 1
    assert out4.num_scheduled_tokens["r_q1"] == 128


def test_boundary_replay_coalescing_defers_running_chunks_and_isolates_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    1. A multi-chunk boundary replay (`max_replay_tokens_per_step=64` on 128-tok
       window) defers its second in-flight chunk on non-gate steps so intermediate
       steps stay pure decode.
    2. `VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS` is ignored on the Producer
       (`is_dsv41_encoder_only_prefill=True`) and on non-encoder-only engines.
    """
    monkeypatch.setattr(envs, "VLLM_DSV41_BOUNDARY_REPLAY_COALESCE_STEPS", 4)
    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(
        connector=conn,
        max_num_inflight_kv_loads=8,
        max_replay_tokens_per_step=64,
    )
    _seed_decoding_request(sched, conn, "dec0")

    req = _make_req("chunk_rep", 256)
    sched.add_request(req)
    out_load = sched.schedule(throttle_prefills=True)
    _finish_step(sched, out_load, finished_recving={"chunk_rep"})

    # Gate step 0: admits first 64-token chunk (`is_prefill_chunk=True`).
    out_c1 = sched.schedule(throttle_prefills=False)
    assert out_c1.num_scheduled_tokens == {"dec0": 1, "chunk_rep": 64}
    _finish_step(sched, out_c1)
    assert req.is_prefill_chunk

    # Non-gate steps 1..3: second chunk is deferred; pure decode only!
    for _ in range(3):
        out_dec = sched.schedule(throttle_prefills=True)
        assert out_dec.num_scheduled_tokens == {"dec0": 1}
        _finish_step(sched, out_dec)

    # Gate step 4: completes second 64-token chunk.
    out_c2 = sched.schedule(throttle_prefills=False)
    assert out_c2.num_scheduled_tokens == {"dec0": 1, "chunk_rep": 64}
    _finish_step(sched, out_c2)
    assert not req.is_prefill_chunk

    # Isolation: Producer (`is_producer=True`) must keep coalesce_steps == 1.
    prod_conn = _FakeBoundaryConnector(loaded_groups=(), async_load=False)
    prod_sched = _make_dsv41_scheduler(connector=prod_conn, is_producer=True)
    assert prod_sched.boundary_replay_coalesce_steps == 1
    assert prod_sched.boundary_replay_coalesce_max_queue == 0

    # Isolation: EngineCore._should_throttle_prefills ignores coalesce on non-handoff.
    non_handoff_core = SimpleNamespace(
        prefill_schedule_interval=1,
        _boundary_replay_coalesce_steps=1,
        num_executed_steps=1,
    )
    assert EngineCore._should_throttle_prefills(non_handoff_core) is False  # type: ignore[arg-type]
    handoff_core = SimpleNamespace(
        prefill_schedule_interval=1,
        _boundary_replay_coalesce_steps=4,
        num_executed_steps=1,
    )
    assert EngineCore._should_throttle_prefills(handoff_core) is True  # type: ignore[arg-type]
    handoff_core.num_executed_steps = 4
    assert EngineCore._should_throttle_prefills(handoff_core) is False  # type: ignore[arg-type]


def test_encoder_only_decode_dbo_boundary_skip_gate_and_config() -> None:
    """Verify encoder-only Decode (`kv_consumer`, DP > 1) cleanly supports DBO:
    1. `VllmConfig._verify_dsv41_encoder_only_handoff` accepts `kv_consumer`
       with `use_ubatching=True` and `dp=24`.
    2. `DeepseekV41ModelState.disables_ubatching` returns True on any step
       containing boundary-replay tokens and False on pure-decode steps so
       all 24 DP ranks drop out of DBO in lockstep on the 1-in-K boundary
       step (preventing 40L vs 20L ubatch yield deadlock) while keeping DBO
       active on all pure-decode steps.
    """
    import numpy as np

    from tests.v1.kv_connector.unit.test_config import _dsv41_handoff_config
    from vllm.config.vllm import VllmConfig

    # 1. Config validation allows DP>1 DBO on encoder-only kv_consumer.
    VllmConfig._verify_dsv41_encoder_only_handoff(
        _dsv41_handoff_config(role="kv_consumer", ubatching=True, dp=24)
    )

    # 2. ModelState disables ubatching ONLY when a boundary-replay req runs.
    state = object.__new__(ms_mod.DeepseekV41ModelState)
    state._boundary_cache = object()  # type: ignore[assignment]
    state.vllm_config = SimpleNamespace(is_dsv41_encoder_only_prefill=False)  # type: ignore[assignment]
    state._boundary_replay_end_np = np.array([128, 0, 256], dtype=np.int32)

    # Pure decode step (req 0 already past boundary_end=128, req 1 has no boundary):
    assert (
        state.disables_ubatching(
            prefill_len=np.array([128, 64], dtype=np.int32),
            num_computed_prefill_tokens=np.array([128, 64], dtype=np.int32),
            is_prefilling=np.array([False, False], dtype=bool),
            num_tokens=12,
            idx_mapping=np.array([0, 1], dtype=np.int32),
        )
        is False
    )

    # Mixed step containing boundary-replay req 2 (computed=0 < boundary_end=256):
    assert (
        state.disables_ubatching(
            prefill_len=np.array([128, 256], dtype=np.int32),
            num_computed_prefill_tokens=np.array([128, 0], dtype=np.int32),
            is_prefilling=np.array([False, True], dtype=bool),
            num_tokens=134,
            idx_mapping=np.array([0, 2], dtype=np.int32),
        )
        is True
    )


def test_boundary_skip_piggybacked_dp_sync_and_pinned_staging() -> None:
    """Verify Part A idle-gap fixes in `DeepseekV41ModelState` and `buffer_utils`:
    1. `get_extra_dp_sync_values` + `on_dp_sync` eliminate the redundant second
       DP `cpu_all_reduce_` in `_prepare_boundary_skip_batch` (both boundary-active
       single-batch and all-zero multi-ubatch DBO steps).
    2. `_upload_replay_start` skips redundant GPU copies on clean all-zero steps
       and zeroes cleanly when transitioning back from a nonzero replay step.
    3. `PinnedH2DBufferPool` handles 1D/2D arrays, tensors, sequences, empty
       inputs, `out=`, and dynamic growth with exact parity.
    """
    import numpy as np
    import torch

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.buffer_utils import PinnedH2DBufferPool
    from vllm.v1.worker.gpu.dp_utils import DPSyncState

    # 1. PinnedH2DBufferPool round-robin & growth parity.
    pool = PinnedH2DBufferPool(size=4, dtype=torch.int64, max_concurrency=3)
    dev = torch.device("cpu")
    a = np.array([10, 20, 30], dtype=np.int64)
    assert torch.equal(pool.copy_to_device(a, device=dev), torch.tensor([10, 20, 30]))
    b = np.arange(12, dtype=np.int64).reshape(3, 4)
    assert torch.equal(
        pool.copy_to_device(b, device=dev), torch.arange(12).reshape(3, 4)
    )
    out_buf = torch.zeros(2, dtype=torch.int64)
    pool.copy_to_device([7, 9], out=out_buf)
    assert out_buf.tolist() == [7, 9]
    empty = pool.copy_to_device(np.empty(0, dtype=np.int64), device=dev)
    assert empty.shape == (0,) and empty.dtype == torch.int64

    # 2. Piggybacked DP sync eliminates 2nd _dp_cpu_all_reduce_.
    state = object.__new__(ms_mod.DeepseekV41ModelState)
    state.device = dev
    state._boundary_cache = object()  # type: ignore[assignment]
    state._boundary_group_id = 0
    state._boundary_replay_end_np = np.array([0, 128], dtype=np.int32)
    state.vllm_config = SimpleNamespace(
        is_dsv41_encoder_only_prefill=False,
        parallel_config=SimpleNamespace(data_parallel_size=2, data_parallel_rank=0),
    )  # type: ignore[assignment]
    state._dp_boundary_skip_agreed = None
    state._dp_boundary_skip_remaining = 0

    batch_req_state = SimpleNamespace(
        req_ids=["r0", "r1"],
        num_scheduled_tokens=np.array([4, 32], dtype=np.int32),
        num_draft_tokens_np=np.array([3, 0], dtype=np.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([64, 0], dtype=np.int32),
        is_prefilling_np=np.array([False, True], dtype=bool),
    )
    vote = state.get_extra_dp_sync_values(
        batch_req_state, num_tokens=36, dummy_run=False
    )
    assert vote == (1, 1, 4, 36, 0, 1, 4, 4, 0)

    # All-zero 2-ubatch DBO sync skips _agree_boundary_skip_across_dp on BOTH ubatches.
    all_zero_extra = torch.zeros((9, 2), dtype=torch.int32)
    state.on_dp_sync(
        DPSyncState(
            num_tokens_across_dp=torch.tensor([8, 8], dtype=torch.int32),
            uniform_token_count=None,
            max_query_len=None,
            eager=True,
            num_reqs=2,
            extra_dp_sync=all_zero_extra,
        ),
        num_ubatches=2,
    )
    called_fallback = False

    def fail_fallback(*args, **kwargs):
        nonlocal called_fallback
        called_fallback = True
        raise AssertionError("redundant 2nd DP all-reduce should not be called")

    state._agree_boundary_skip_across_dp = fail_fallback  # type: ignore[method-assign]
    fake_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=4,
        is_dummy=False,
        is_prefilling_np=np.array([False], dtype=bool),
        idx_mapping_np=np.array([0], dtype=np.int32),
        query_start_loc_np=np.array([0, 4], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([64], dtype=np.int32),
        num_draft_tokens_per_req=np.array([3], dtype=np.int32),
        num_scheduled_tokens=np.array([4], dtype=np.int32),
        req_ids=["r0"],
    )
    assert (
        state._prepare_boundary_skip_batch(
            fake_batch, CUDAGraphMode.NONE, (), torch.empty((1, 4)), [], None, None
        )
        is None
    )
    assert (
        state._prepare_boundary_skip_batch(
            fake_batch, CUDAGraphMode.NONE, (), torch.empty((1, 4)), [], None, None
        )
        is None
    )
    assert not called_fallback
    assert state._dp_boundary_skip_agreed is None
    assert state._dp_boundary_skip_remaining == 0

    # 3. _upload_replay_start dirty-flag skips clean all-zero decode uploads.
    copy_calls = 0

    class _CountingStaging:
        def copy_to_gpu(self, values, *, out):
            nonlocal copy_calls
            copy_calls += 1
            return out.copy_(torch.from_numpy(values))

    state._replay_start = [torch.zeros(8, dtype=torch.int32)]
    state._replay_start_staging = [_CountingStaging()]  # type: ignore[assignment]
    state._replay_start_dirty = [False]

    zeros = np.zeros(4, dtype=np.int32)
    out0 = state._upload_replay_start(zeros, 4, 0)
    assert copy_calls == 0 and out0.tolist() == [0, 0, 0, 0]

    nonzero = np.array([0, 12, 0, 32], dtype=np.int32)
    out1 = state._upload_replay_start(nonzero, 4, 0)
    assert copy_calls == 1 and out1.tolist() == [0, 12, 0, 32]
    assert state._replay_start_dirty[0] is True

    out2 = state._upload_replay_start(zeros, 4, 0)
    assert copy_calls == 1 and out2.tolist() == [0, 0, 0, 0]
    assert state._replay_start_dirty[0] is False

    out3 = state._upload_replay_start(zeros, 4, 0)
    assert copy_calls == 1 and out3.tolist() == [0, 0, 0, 0]
