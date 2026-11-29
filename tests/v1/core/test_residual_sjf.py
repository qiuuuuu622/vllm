# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time

import pytest

from vllm.config import SchedulerConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import ResidualSJFRequestQueue
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _finish_step(scheduler, output, finished_recving=None):
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [] if scheduler.requests[rid].is_prefill_chunk else [0]
                for rid in req_ids
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            kv_connector_output=KVConnectorOutput(finished_recving=finished_recving),
        ),
    )


def test_residual_sjf_queue_orders_recovery_aging_cost_and_ties():
    requests = create_requests(
        num_requests=4,
        req_ids=["recovery", "aged", "short", "same_cost"],
    )
    costs = {"recovery": 100, "aged": 100, "short": 1, "same_cost": 1}
    recovery, aged, short, same_cost = requests
    recovery.arrival_time = 95.0
    recovery.num_computed_tokens = 1
    aged.arrival_time = 90.0
    short.arrival_time = 99.0
    same_cost.arrival_time = 99.0

    queue = ResidualSJFRequestQueue(
        lambda request: costs[request.request_id], max_wait_ms=5_000, clock=lambda: 100
    )
    for request in requests:
        queue.add_request(request)

    assert queue.peek_request() is recovery
    assert queue.pop_request() is recovery
    assert queue.peek_request() is aged
    assert queue.pop_request() is aged
    assert queue.peek_request() is same_cost
    assert queue.pop_request() is same_cost
    assert queue.pop_request() is short


def test_residual_sjf_queue_pins_peeked_request_and_supports_removal():
    requests = create_requests(num_requests=3, req_ids=["a", "b", "c"])
    for request in requests:
        request.arrival_time = 100.0
    costs = {"a": 10, "b": 20, "c": 30}
    queue = ResidualSJFRequestQueue(
        lambda request: costs[request.request_id], max_wait_ms=60_000, clock=lambda: 100
    )
    for request in requests:
        queue.add_request(request)

    assert queue.peek_request() is requests[0]
    costs["b"] = 1
    assert queue.pop_request() is requests[0]
    assert queue.peek_request() is requests[1]
    queue.remove_request(requests[1])
    assert queue.pop_request() is requests[2]


def test_residual_sjf_prefers_warm_long_prompt_over_cold_short_prompt():
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        enable_prefix_caching=True,
        max_num_seqs=1,
        max_num_batched_tokens=64,
        block_size=16,
    )
    # Both residuals fit in one KV block. The older cold request needs
    # 15 tokens; the longer cached turn needs just one.
    cold = create_requests(1, num_tokens=15, req_ids=["cold"])[0]
    warm, cached = create_requests(
        num_requests=2,
        num_tokens=33,
        same_prompt=True,
        max_tokens=1,
        req_ids=["warm", "cached"],
    )

    scheduler.add_request(warm)
    _finish_step(scheduler, scheduler.schedule())

    assert scheduler.kv_cache_manager.get_num_cached_tokens(cached) == 32
    assert scheduler.kv_cache_manager.get_num_cached_tokens(cold) == 0

    scheduler.add_request(cold)
    scheduler.add_request(cached)

    output = scheduler.schedule()
    assert [request.req_id for request in output.scheduled_new_reqs] == ["cached"]


def test_residual_sjf_config_and_cli_validation():
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--scheduling-policy",
            "residual_sjf",
            "--residual-sjf-max-wait-ms",
            "1234",
            "--residual-sjf-preempt-prefills",
            "--residual-sjf-aged-budget-fraction",
            "0.25",
        ]
    )
    assert args.scheduling_policy == "residual_sjf"
    assert args.residual_sjf_max_wait_ms == 1234
    assert args.residual_sjf_preempt_prefills
    assert args.residual_sjf_aged_budget_fraction == pytest.approx(0.25)

    # Multimodal-capable decoder-only models are allowed.
    cfg = SchedulerConfig(
        max_model_len=64,
        max_num_batched_tokens=64,
        max_num_seqs=2,
        is_multimodal_model=True,
        is_encoder_decoder=False,
        policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
    )
    assert cfg.policy == "residual_sjf"

    with pytest.raises(ValueError, match="requires residual_sjf"):
        SchedulerConfig(
            max_model_len=32,
            max_num_batched_tokens=32,
            max_num_seqs=1,
            is_encoder_decoder=False,
            residual_sjf_preempt_prefills=True,
        )

    with pytest.raises(ValueError, match="decoder-only"):
        SchedulerConfig(
            max_model_len=32,
            max_num_batched_tokens=32,
            max_num_seqs=1,
            is_encoder_decoder=True,
            policy="residual_sjf",
        )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_residual_sjf_chunk_yield_keeps_kv_and_resumes(enabled, async_scheduling):
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=enabled,
        async_scheduling=async_scheduling,
        enable_chunked_prefill=True,
        block_size=128,  # The resident and waiting residuals fit in the same block.
        max_num_batched_tokens=32,
        max_num_seqs=2,
    )
    long_req = create_requests(1, num_tokens=129, req_ids=["long"])[0]
    scheduler.add_request(long_req)
    _finish_step(scheduler, scheduler.schedule())
    blocks = scheduler.kv_cache_manager.get_block_ids("long")

    short_req = create_requests(1, num_tokens=17, max_tokens=1, req_ids=["short"])[0]
    scheduler.add_request(short_req)

    output = scheduler.schedule()
    if enabled:
        # The short prefill gets all it needs first; the long one keeps its KV
        # and takes only the budget left over.
        assert output.num_scheduled_tokens == {"short": 17, "long": 15}
        assert long_req.num_computed_tokens == 47
        assert (
            scheduler.kv_cache_manager.get_block_ids("long")[0][: len(blocks[0])]
            == (blocks[0])
        )
        _finish_step(scheduler, output)
        assert scheduler.schedule().num_scheduled_tokens == {"long": 32}
    else:
        assert output.num_scheduled_tokens == {"long": 32}
    assert long_req.num_preemptions == 0


@pytest.mark.parametrize("guard", ["full_slots", "paused_new"])
def test_residual_sjf_chunk_yield_respects_admission(guard):
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=32,
        max_num_seqs=1 if guard == "full_slots" else 2,
    )
    long_req = create_requests(1, num_tokens=129, req_ids=["long"])[0]
    scheduler.add_request(long_req)
    _finish_step(scheduler, scheduler.schedule())
    scheduler.add_request(create_requests(1, num_tokens=17, req_ids=["short"])[0])
    if guard == "paused_new":
        scheduler.set_pause_state(PauseState.PAUSED_NEW)
    assert scheduler.schedule().num_scheduled_tokens == {"long": 32}


def test_residual_sjf_aged_prefill_makes_steady_progress_under_hot_flood(monkeypatch):
    """Once a multi-chunk cold prefill ages past max_wait_ms, the aged progress
    lane advances it on every step instead of resetting the wait after each
    chunk, while keeping the express lane open for incoming short prefills."""
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        residual_sjf_max_wait_ms=10_000,
        residual_sjf_aged_budget_fraction=0.25,
        long_prefill_token_threshold=16,
        max_num_batched_tokens=64,
        max_num_seqs=16,
        max_model_len=512,
        num_blocks=256,
        block_size=16,
    )
    cold = create_requests(1, num_tokens=160, max_tokens=1, req_ids=["cold"])[0]
    scheduler.add_request(cold)
    _finish_step(scheduler, scheduler.schedule())
    assert cold.num_computed_tokens == 64

    # Before max_wait_ms, a continuous flood of short prefills takes the full
    # budget without preempting the resident cold KV.
    now += 5
    short_batch = create_requests(
        4, num_tokens=16, max_tokens=1, req_ids=[f"pre-{i}" for i in range(4)]
    )
    for req in short_batch:
        scheduler.add_request(req)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens.get("cold", 0) == 0
    assert out.total_num_scheduled_tokens == 64
    _finish_step(scheduler, out)

    # Once aged (>=10 s since arrival), every step reserves 25% (16 tokens =
    # 1 full chunk) for cold while the remaining 75% (48 tokens) completes
    # three 16-token hot requests per step immediately.
    now += 6
    steps = 0
    while not cold.is_finished():
        now += 1
        hot_wave = create_requests(
            3,
            num_tokens=16,
            max_tokens=1,
            req_ids=[f"hot-{steps}-{i}" for i in range(3)],
        )
        for req in hot_wave:
            scheduler.add_request(req)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens["cold"] == 16
        assert all(
            output.num_scheduled_tokens[req.request_id] == 16 for req in hot_wave
        )
        assert output.total_num_scheduled_tokens == 64
        _finish_step(scheduler, output)
        assert all(req.is_finished() for req in hot_wave)
        steps += 1
    assert steps == 6
    assert cold.num_preemptions == 0


def test_residual_sjf_dual_lane_is_work_conserving_and_protects_short_turns(
    monkeypatch,
):
    """Unused express-lane budget flows back to aged prefills, while fresh
    cached turns still finish in one step even under multiple aged cold prompts."""
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        residual_sjf_max_wait_ms=10_000,
        residual_sjf_aged_budget_fraction=0.25,
        long_prefill_token_threshold=16,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=256,
        num_blocks=128,
        block_size=16,
    )
    colds = create_requests(
        4, num_tokens=160, max_tokens=1, req_ids=[f"c{i}" for i in range(4)]
    )
    for req in colds:
        scheduler.add_request(req)
    _finish_step(scheduler, scheduler.schedule())

    now += 15
    # Only one 5-token fresh turn arrives: it runs in the express lane while
    # the 4 aged colds consume the remaining 59 tokens (work-conserving).
    hot = create_requests(1, num_tokens=5, max_tokens=1, req_ids=["hot"])[0]
    scheduler.add_request(hot)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["hot"] == 5
    assert output.num_scheduled_tokens["c0"] == 16
    assert sum(output.num_scheduled_tokens.values()) == 64
    _finish_step(scheduler, output)
    assert hot.is_finished()


def test_residual_sjf_aged_lane_orders_by_srpt_not_fifo(monkeypatch):
    """Within the aged progress lane, shorter aged prefills overtake older giant
    prefills instead of suffering FIFO head-of-line blocking."""
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        residual_sjf_max_wait_ms=10_000,
        residual_sjf_aged_budget_fraction=0.25,
        long_prefill_token_threshold=0,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=256,
        num_blocks=128,
        block_size=16,
    )
    giant = create_requests(1, num_tokens=200, max_tokens=1, req_ids=["giant"])[0]
    scheduler.add_request(giant)
    _finish_step(scheduler, scheduler.schedule())  # giant gets 64, 136 remaining

    # Make both giant (136 rem) and aged_med (80 rem, arrived later) aged;
    # three 16-token fresh turns keep the express lane busy at 48 tokens/step so
    # the aged lane has 16 tokens/step and must serve aged_med before giant.
    now += 15
    short_aged = create_requests(1, num_tokens=80, max_tokens=1, req_ids=["aged_med"])[
        0
    ]
    short_aged.arrival_time = giant.arrival_time + 1
    scheduler.add_request(short_aged)
    hots = create_requests(3, num_tokens=16, max_tokens=1, req_ids=["h0", "h1", "h2"])
    for req in hots:
        scheduler.add_request(req)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["aged_med"] == 16
    assert output.num_scheduled_tokens.get("giant", 0) == 0
    assert all(output.num_scheduled_tokens[req.request_id] == 16 for req in hots)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_residual_sjf_resident_tail_overtakes_served_aged_prefills(
    monkeypatch, async_scheduling
):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        residual_sjf_max_wait_ms=10_000,
        long_prefill_token_threshold=16,
        max_num_batched_tokens=64,
        max_num_seqs=5,
        async_scheduling=async_scheduling,
    )
    cold = create_requests(4, num_tokens=129, max_tokens=1)
    for request in cold:
        scheduler.add_request(request)
    _finish_step(scheduler, scheduler.schedule())

    now += 1
    tail = create_requests(1, num_tokens=17, max_tokens=1, req_ids=["tail"])[0]
    scheduler.add_request(tail)
    partial = scheduler.schedule()
    assert partial.num_scheduled_tokens["tail"] == 16

    now += 30
    _finish_step(scheduler, partial)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens.get("tail", 0) == 1
    _finish_step(scheduler, output)
    assert tail.is_finished()
    assert all(request.num_preemptions == 0 for request in cold)


def test_residual_sjf_reserves_the_same_waiting_head_that_admission_will_pick():
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        max_num_batched_tokens=32,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    scheduler.scheduler_config.max_async_kv_loads_per_step = 1
    scheduler.add_request(create_requests(1, num_tokens=96, req_ids=["resident"])[0])
    _finish_step(scheduler, scheduler.schedule())
    scheduler.add_request(create_requests(1, num_tokens=129, req_ids=["cold"])[0])
    short = create_requests(1, num_tokens=16, req_ids=["short"])[0]
    short.kv_transfer_params = {"do_remote_prefill": True}
    scheduler.add_request(short)
    assert scheduler.schedule().num_scheduled_tokens == {"short": 16, "resident": 16}


def test_residual_sjf_yield_preserves_decode_budget():
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=32,
        max_num_seqs=3,
    )
    long_req = create_requests(1, num_tokens=129, req_ids=["long"])[0]
    decode_req = create_requests(1, num_tokens=1, max_tokens=4, req_ids=["decode"])[0]
    scheduler.add_request(long_req)
    _finish_step(scheduler, scheduler.schedule())
    scheduler.add_request(decode_req)
    _finish_step(scheduler, scheduler.schedule())

    short_req = create_requests(1, num_tokens=31, max_tokens=1, req_ids=["short"])[0]
    scheduler.add_request(short_req)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"decode": 1, "short": 31}
    assert long_req.num_preemptions == 0


def test_decode_preemption_does_not_reserve_budget_for_blocked_admission():
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        scheduler_reserve_full_isl=False,
        max_num_batched_tokens=34,
        num_blocks=9,
        max_num_seqs=3,
        max_model_len=128,
    )
    for name, prompt, output_len in [
        ("decode", 30, 64),
        ("resident", 114, 8),
        ("victim", 65, 8),
    ]:
        scheduler.add_request(
            create_requests(
                1, num_tokens=prompt, max_tokens=output_len, req_ids=[name]
            )[0]
        )
        _finish_step(scheduler, scheduler.schedule())
    assert scheduler.schedule().num_scheduled_tokens == {"decode": 1, "resident": 33}
    assert scheduler.requests["victim"].num_preemptions == 1
    assert scheduler.requests["resident"].num_preemptions == 0


def test_kv_holder_reservation_precedes_ordinary_preempted_request():
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        max_num_batched_tokens=32,
        max_num_seqs=2,
    )
    scheduler.add_request(create_requests(1, num_tokens=129, req_ids=["resident"])[0])
    _finish_step(scheduler, scheduler.schedule())
    holder = create_requests(1, num_tokens=64, req_ids=["holder"])[0]
    assert scheduler.kv_cache_manager.allocate_slots(holder, 32) is not None
    holder.num_computed_tokens = 32
    scheduler.add_request(holder)
    ordinary = create_requests(1, num_tokens=1, req_ids=["ordinary"])[0]
    ordinary.status = RequestStatus.PREEMPTED
    ordinary.num_preemptions = 1
    ordinary.arrival_time = holder.arrival_time - 0.01
    scheduler.add_request(ordinary)
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 32}


def test_cached_short_delta_cuts_ahead_of_multiple_long_cold_chunks():
    """Models a multi-turn burst: 4 concurrent long cold prefills saturate the
    chunk budget, then a cached turn>0 request with a small uncached delta
    arrives and completes immediately while the long cold prefills keep KV."""
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=16,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=256,
        num_blocks=128,
        block_size=16,
    )
    # Warm a 48-token prefix in local KV cache; turn_cached has only 5 uncached tokens.
    warm, turn_cached = create_requests(
        2,
        num_tokens=53,
        max_tokens=1,
        same_prompt=True,
        req_ids=["warm", "turn_cached"],
    )
    scheduler.add_request(warm)
    while not warm.is_finished():
        _finish_step(scheduler, scheduler.schedule())

    # Admit 4 long cold prefills that together consume the full 4 * 16 = 64 budget.
    cold_reqs = create_requests(
        4,
        num_tokens=160,
        max_tokens=1,
        req_ids=["cold0", "cold1", "cold2", "cold3"],
    )
    for req in cold_reqs:
        scheduler.add_request(req)
    first_step = scheduler.schedule()
    assert sum(first_step.num_scheduled_tokens.values()) == 64
    _finish_step(scheduler, first_step)

    # Cached turn>0 request arrives mid-chunk and cuts ahead in one step.
    assert scheduler.kv_cache_manager.get_num_cached_tokens(turn_cached) == 48
    scheduler.add_request(turn_cached)

    second_step = scheduler.schedule()
    assert second_step.num_scheduled_tokens["turn_cached"] == 5
    assert all(req.num_preemptions == 0 for req in cold_reqs)
    _finish_step(scheduler, second_step)
    assert turn_cached.is_finished()


def test_waiting_reservation_uses_residual_tokens_not_blocks():
    """A cached turn with 5 uncached tokens reserves 5 tokens of the chunk
    budget, not a whole block, so the long cold prefills fill the rest."""
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=16,
        max_num_batched_tokens=64,
        max_num_seqs=8,
        max_model_len=256,
        num_blocks=128,
        block_size=16,
    )
    warm, turn_cached = create_requests(
        2,
        num_tokens=53,
        max_tokens=1,
        same_prompt=True,
        req_ids=["warm", "turn_cached"],
    )
    scheduler.add_request(warm)
    while not warm.is_finished():
        _finish_step(scheduler, scheduler.schedule())
    cold_reqs = create_requests(
        4, num_tokens=160, max_tokens=1, req_ids=["cold0", "cold1", "cold2", "cold3"]
    )
    for req in cold_reqs:
        scheduler.add_request(req)
    _finish_step(scheduler, scheduler.schedule())

    scheduler.add_request(turn_cached)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens["turn_cached"] == 5
    assert sum(output.num_scheduled_tokens.values()) == 64


def test_residual_sjf_queue_reranks_on_every_peek():
    requests = create_requests(num_requests=2, req_ids=["a", "b"])
    for request in requests:
        request.arrival_time = 100.0
    costs = {"a": 10, "b": 20}
    queue = ResidualSJFRequestQueue(
        lambda request: costs[request.request_id], max_wait_ms=60_000, clock=lambda: 100
    )
    for request in requests:
        queue.add_request(request)

    assert queue.peek_request() is requests[0]
    costs["b"] = 1
    assert queue.peek_request() is requests[1]
    assert queue.pop_request() is requests[1]


def test_residual_sjf_orders_kv_holders_by_their_uncached_tail():
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        enable_prefix_caching=True,
        max_num_batched_tokens=128,
        max_num_seqs=1,
        block_size=64,
        use_kv_connector=mock_kv(matched_tokens=80, is_async=True),
    )
    for name, length in (("long", 100), ("short", 81)):
        scheduler.add_request(create_requests(1, num_tokens=length, req_ids=[name])[0])
    loads = scheduler.schedule()
    assert not loads.num_scheduled_tokens
    _finish_step(scheduler, loads, finished_recving={"long", "short"})
    assert scheduler.schedule().num_scheduled_tokens == {"short": 1}


def test_residual_sjf_failed_reservation_does_not_stall_resident_prefill():
    """When a shorter waiting request cannot fit KV on the reserved step, the
    next step skips waiting reservations so the resident prefill progresses."""
    scheduler = create_scheduler(
        scheduling_policy="residual_sjf",
        residual_sjf_preempt_prefills=True,
        scheduler_reserve_full_isl=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=32,
        max_num_seqs=3,
        max_model_len=256,
        num_blocks=12,  # 11 usable blocks (block 0 is null block)
        block_size=16,
    )
    # long_req (161 tok = 11 blocks) fits at admission and allocates 2 blocks/step.
    long_req = create_requests(1, num_tokens=161, req_ids=["long"])[0]
    scheduler.add_request(long_req)
    _finish_step(scheduler, scheduler.schedule())
    # long_req now holds 2 blocks (32 computed, 129 left = 9 blocks); 9 blocks free.
    # Add decode_req (64 tok = 4 blocks < 9), which cuts ahead and finishes prefill.
    decode_req = create_requests(1, num_tokens=64, max_tokens=10, req_ids=["decode"])[0]
    scheduler.add_request(decode_req)
    while decode_req.num_computed_tokens < 64:
        _finish_step(scheduler, scheduler.schedule())
    # Advance long_req one step: decode holds 5 blocks (65 tok), long holds 4 (63 tok),
    # leaving 2 free blocks while long_req has 98 tok (7 blocks) remaining.
    _finish_step(scheduler, scheduler.schedule())

    # short_req (65 tok = 5 blocks < 7) beats long_req on residual cost, yet fails
    # full-ISL admission because fewer than 5 blocks are free.
    short_req = create_requests(1, num_tokens=65, req_ids=["short"])[0]
    scheduler.add_request(short_req)

    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens == {"decode": 1}
    assert scheduler._residual_sjf_retry_running
    _finish_step(scheduler, out1)

    # Next step omits waiting reservations so resident long_req progresses.
    out2 = scheduler.schedule()
    assert out2.num_scheduled_tokens == {"decode": 1, "long": 31}
    assert long_req.num_preemptions == 0
