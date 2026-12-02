# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import random
import time
from dataclasses import dataclass
from typing import cast

import pytest

from vllm.config import SchedulerConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.core.sched.request_queue import SlackSRPTRequestQueue
from vllm.v1.core.sched.residual_sjf import (
    get_prefill_token_limits,
    residual_sjf_key,
)
from vllm.v1.core.sched.slack_srpt import (
    PrefillRateEstimator,
    get_slack_srpt_prefill_limits,
    partition_moore_hodgson,
    rank_requests_moore_hodgson,
    smith_laxity_key,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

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


def _calibrated_estimator(peak_rate: float = 8500.0) -> PrefillRateEstimator:
    est = PrefillRateEstimator()
    est.record_step(16_384, 16_384 / peak_rate, token_budget=16_384)
    return est


def test_prefill_rate_estimator_cold_start_and_degenerate_filtering():
    est = PrefillRateEstimator()
    assert not est.initialized
    assert est.total_rate is None
    assert est.peak_rate is None

    # Degenerate steps (< 256 tokens or <= 1 ms) must be ignored.
    est.record_step(255, 0.1, token_budget=16_384)
    est.record_step(10_000, 1e-3, token_budget=16_384)
    est.record_step(10_000, 0.0, token_budget=16_384)
    est.record_step(10_000, -0.5, token_budget=16_384)
    assert not est.initialized

    # Saturated step initializes peak_rate exactly.
    est.record_step(8_500, 1.0, token_budget=16_384)
    assert est.initialized
    assert est.peak_rate == pytest.approx(8_500.0)
    assert est.total_rate == pytest.approx(8_500.0)


def test_prefill_rate_estimator_ewma_convergence_and_outlier_clamping():
    est = PrefillRateEstimator()
    est.record_step(10_000, 1.0, token_budget=16_384)  # init at 10_000 tok/s

    # Saturated GC stall (1000 tok/s = 0.1x) clamps to 0.2x (2000 tok/s).
    est.record_step(10_000, 10.0, token_budget=16_384)
    assert est.peak_rate == pytest.approx(0.8 * 10_000 + 0.2 * 2_000)

    # Saturated extreme high outlier (200x) clamps to 5.0x.
    prev = est.peak_rate
    assert prev is not None
    est.record_step(1_000_000, 0.002, token_budget=16_384)
    assert est.peak_rate == pytest.approx(0.8 * prev + 0.2 * (5.0 * prev))

    # Converges smoothly to steady-state 8,500 tok/s.
    for _ in range(40):
        est.record_step(10_000, 10_000 / 8_500.0, token_budget=16_384)
    assert est.peak_rate == pytest.approx(8_500.0, rel=1e-2)


def test_prefill_rate_estimator_ignores_unsaturated_small_batches():
    """Unsaturated 1K-6K batches out of 16K budget must not drag down peak_rate."""
    est = PrefillRateEstimator()
    budget = 16_384

    # Cold start with unsaturated batches uses conservative max_observed_rate.
    est.record_step(2_000, 0.5, token_budget=budget)  # 4000 tok/s
    assert est.initialized
    assert est.peak_rate is None
    assert est.total_rate == pytest.approx(4_000.0)

    # Slower tiny step does not drag down cold-start fallback.
    est.record_step(1_000, 0.4, token_budget=budget)  # 2500 tok/s
    assert est.total_rate == pytest.approx(4_000.0)

    # First near-saturated step (>= 8,192 tokens) locks in peak_rate = 8,500 tok/s.
    est.record_step(10_000, 10_000 / 8_500.0, token_budget=budget)
    assert est.peak_rate == pytest.approx(8_500.0)

    # 100 unsaturated small batches at 3,000-5,000 tok/s leave peak_rate untouched.
    for _ in range(100):
        est.record_step(2_000, 0.5, token_budget=budget)
    assert est.peak_rate == pytest.approx(8_500.0)
    assert est.total_rate == pytest.approx(8_500.0)


def test_moore_hodgson_cold_start_keeps_all_on_time_with_recovery():
    reqs = create_requests(3, req_ids=["recover", "short", "long"])
    recover, short, long_req = reqs
    recover.num_computed_tokens = 16
    for r in reqs:
        r.arrival_time = 100.0

    rec, on_time, tardy = partition_moore_hodgson(
        [(recover, 50_000), (short, 1_000), (long_req, 80_000)],
        now=100.0,
        ttft_slo_s=30.0,
        rate=None,
    )
    assert [r.request_id for r, _ in rec] == ["recover"]
    assert {r.request_id for r, _ in on_time} == {"short", "long"}
    assert tardy == []

    ranked = rank_requests_moore_hodgson(
        reqs,
        lambda r: {"recover": 50_000, "short": 1_000, "long": 80_000}[r.request_id],
        now=100.0,
        ttft_slo_s=30.0,
        rate=None,
    )
    assert [r.request_id for r, _, _ in ranked] == ["recover", "short", "long"]


def test_moore_hodgson_maximizes_ontime_cardinality_and_counts_recovering():
    """Exact Moore-Hodgson drops the single largest job to maximize |A|,
    and counts recovering KV-holder compute upfront."""
    rate = 1_000.0
    now = 100.0
    # Three ordinary jobs with deadline t+30: giant (p=25s) + two mediums (p=8s each).
    # Total p=41s > 30s -> Moore-Hodgson drops giant (p=25s), keeping both 8s jobs!
    reqs = create_requests(3, req_ids=["giant", "m1", "m2"])
    for r in reqs:
        r.arrival_time = now
    rec, on_time, tardy = partition_moore_hodgson(
        [(reqs[0], 25_000), (reqs[1], 8_000), (reqs[2], 8_000)],
        now=now,
        ttft_slo_s=30.0,
        rate=rate,
    )
    assert rec == []
    assert {r.request_id for r, _ in on_time} == {"m1", "m2"}
    assert [r.request_id for r, _ in tardy] == ["giant"]

    # Add a recovering KV-holder (p=20s): remaining budget before t+30 is only 10s,
    # so only one 8s medium fits alongside the recovering KV-holder.
    holder = create_requests(1, req_ids=["holder"])[0]
    holder.arrival_time = now
    holder.num_computed_tokens = 16
    rec2, on_time2, tardy2 = partition_moore_hodgson(
        [(holder, 20_000), (reqs[1], 8_000), (reqs[2], 6_000)],
        now=now,
        ttft_slo_s=30.0,
        rate=rate,
    )
    assert [r.request_id for r, _ in rec2] == ["holder"]
    assert [r.request_id for r, _ in on_time2] == ["m2"]  # 20 + 6 <= 30
    assert [r.request_id for r, _ in tardy2] == ["m1"]  # 8s dropped (larger than 6s)


def test_smith_laxity_key_srpt_when_fresh_smooth_rescue_and_tardy_srpt():
    rate = 10_000.0
    now = 100.0
    reqs = create_requests(
        6,
        req_ids=[
            "recover",
            "tight_med",
            "fresh_short",
            "fresh_med",
            "tardy_small",
            "tardy_giant",
        ],
    )
    by_id = {r.request_id: r for r in reqs}
    by_id["recover"].num_computed_tokens = 16
    by_id["recover"].arrival_time = now
    # tight_med: p=10s, wait=19.8s -> slack=0.2s -> p*slack = 2.0 s^2!
    by_id["tight_med"].arrival_time = now - 19.8
    # fresh_short: p=0.3s, wait=0s -> slack=29.7s -> p*slack = 8.91 s^2 (> 2.0!)
    by_id["fresh_short"].arrival_time = now
    # fresh_med: p=5.0s, wait=0s -> slack=25.0s -> p*slack = 125.0 s^2
    by_id["fresh_med"].arrival_time = now
    by_id["tardy_small"].arrival_time = now - 5.0
    by_id["tardy_giant"].arrival_time = now - 25.0

    keys = {
        "recover": smith_laxity_key(by_id["recover"], 100_000, now, 30.0, rate),
        "tight_med": smith_laxity_key(by_id["tight_med"], 100_000, now, 30.0, rate),
        "fresh_short": smith_laxity_key(by_id["fresh_short"], 3_000, now, 30.0, rate),
        "fresh_med": smith_laxity_key(by_id["fresh_med"], 50_000, now, 30.0, rate),
        "tardy_small": smith_laxity_key(
            by_id["tardy_small"], 160_000, now, 30.0, rate, is_tardy=True
        ),
        "tardy_giant": smith_laxity_key(
            by_id["tardy_giant"], 300_000, now, 30.0, rate, is_tardy=True
        ),
    }

    assert keys["recover"][0] == -1
    assert keys["tight_med"][0] == 0
    assert keys["fresh_short"][0] == 0
    assert keys["fresh_med"][0] == 0
    assert keys["tardy_small"][0] == 1
    assert keys["tardy_giant"][0] == 1

    ordered = sorted(keys, key=lambda rid: keys[rid])
    assert ordered == [
        "recover",
        "tight_med",  # smooth WSPT rescue: p*slack = 2.0 < 8.91
        "fresh_short",  # fresh SRPT: 8.91 < 125.0
        "fresh_med",
        "tardy_small",  # tardy SRPT: 160K < 300K (drains warmup fast!)
        "tardy_giant",
    ]


def test_smith_laxity_hardware_scale_invariance_6000d_vs_b300():
    """Exact bit-for-bit invariance across 6000D (8.5K tok/s) and 10x faster
    B300 (85K tok/s) when prompt sizes scale 10x, plus automatic reclassification
    of a fixed 264K prompt (tardy on 6000D, saveable on B300)."""
    now = 100.0
    reqs_6000d = create_requests(3, req_ids=["a", "b", "c"])
    reqs_b300 = create_requests(3, req_ids=["a", "b", "c"])
    waits = [0.0, 12.0, 0.0]
    lens_6000d = [3_000, 100_000, 264_000]
    for r6, rb, w in zip(reqs_6000d, reqs_b300, waits):
        r6.arrival_time = now - w
        rb.arrival_time = now - w

    # 10x scaled tokens on 10x faster GPU produces identical p*slack and partition.
    ranked_6000d = rank_requests_moore_hodgson(
        reqs_6000d,
        lambda r: dict(zip(["a", "b", "c"], lens_6000d))[r.request_id],
        now,
        30.0,
        8_500.0,
    )
    ranked_b300_scaled = rank_requests_moore_hodgson(
        reqs_b300,
        lambda r: dict(zip(["a", "b", "c"], [x * 10 for x in lens_6000d]))[
            r.request_id
        ],
        now,
        30.0,
        85_000.0,
    )
    assert [r.request_id for r, _, _ in ranked_6000d] == [
        r.request_id for r, _, _ in ranked_b300_scaled
    ]
    for (_, _, k6), (_, _, kb) in zip(ranked_6000d, ranked_b300_scaled):
        assert k6[0] == kb[0]
        if k6[0] == 0:
            assert k6[1] == pytest.approx(kb[1])

    # Fixed 264K prompt: tardy on 6000D (31.1s > 30s), on-time on B300 (3.3s < 30s).
    p264 = create_requests(1, num_tokens=264_000, req_ids=["p264"])[0]
    p264.arrival_time = now
    _, on_6, tardy_6 = partition_moore_hodgson([(p264, 264_000)], now, 30.0, 8_500.0)
    _, on_b, tardy_b = partition_moore_hodgson([(p264, 264_000)], now, 30.0, 80_000.0)
    assert len(tardy_6) == 1 and len(on_6) == 0
    assert len(on_b) == 1 and len(tardy_b) == 0


def test_slack_srpt_queue_standalone_and_step_ranks_override():
    est = _calibrated_estimator(peak_rate=10_000.0)
    now = 100.0
    reqs = create_requests(3, req_ids=["short", "med", "tardy"])
    for r in reqs:
        r.arrival_time = now
    costs = {"short": 2_000, "med": 50_000, "tardy": 400_000}
    step_ranks: dict[str, int] = {}

    queue = SlackSRPTRequestQueue(
        residual_cost_fn=lambda r: costs[r.request_id],
        ttft_slo_s=30.0,
        rate_estimator=est,
        step_ranks=step_ranks,
        clock=lambda: now,
    )
    for r in reqs:
        queue.add_request(r)

    # Standalone mode uses Moore-Hodgson + Smith-Laxity directly.
    assert [r.request_id for r in queue] == ["short", "med", "tardy"]
    assert queue.peek_request() is reqs[0]
    # Mutating cost after peek keeps the peeked item pinned for pop.
    costs["med"] = 500
    assert queue.pop_request() is reqs[0]

    # Joint step_ranks hint overrides standalone order immediately.
    step_ranks.update({"tardy": 0, "med": 1})
    assert [r.request_id for r in queue] == ["tardy", "med"]
    assert queue.peek_request() is reqs[2]
    queue.remove_request(reqs[2])
    assert queue.pop_request() is reqs[1]


def test_slack_srpt_config_and_cli_validation():
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(
        ["--scheduling-policy", "slack_srpt", "--ttft-slo-s", "25.0"]
    )
    assert args.scheduling_policy == "slack_srpt"
    assert args.ttft_slo_s == pytest.approx(25.0)

    default_args = parser.parse_args(["--scheduling-policy", "slack_srpt"])
    assert default_args.ttft_slo_s == pytest.approx(30.0)

    cfg = SchedulerConfig(
        max_model_len=64,
        max_num_batched_tokens=64,
        max_num_seqs=2,
        is_multimodal_model=True,
        is_encoder_decoder=False,
        policy="slack_srpt",
        ttft_slo_s=20.0,
    )
    assert cfg.policy == "slack_srpt"
    assert cfg.ttft_slo_s == pytest.approx(20.0)

    with pytest.raises(ValueError, match="chunked prefill"):
        SchedulerConfig(
            max_model_len=64,
            max_num_batched_tokens=64,
            max_num_seqs=2,
            enable_chunked_prefill=False,
            is_encoder_decoder=False,
            policy="slack_srpt",
        )

    with pytest.raises(ValueError, match="decoder-only"):
        SchedulerConfig(
            max_model_len=32,
            max_num_batched_tokens=32,
            max_num_seqs=1,
            is_encoder_decoder=True,
            policy="slack_srpt",
        )

    with pytest.raises(ValueError, match="generate runner"):
        SchedulerConfig(
            max_model_len=32,
            max_num_batched_tokens=32,
            max_num_seqs=1,
            is_encoder_decoder=False,
            runner_type="pooling",
            policy="slack_srpt",
        )

    with pytest.raises(ValueError):
        SchedulerConfig(
            max_model_len=32,
            max_num_batched_tokens=32,
            max_num_seqs=1,
            is_encoder_decoder=False,
            policy="slack_srpt",
            ttft_slo_s=0.0,
        )


def test_slack_srpt_work_conserving_tardy_only_and_free_slots_overflow():
    est = _calibrated_estimator(peak_rate=10_000.0)
    now = 100.0

    # Running tardy giant alone gets 100% of budget.
    giant = create_requests(1, num_tokens=400_000, req_ids=["giant"])[0]
    giant.status = RequestStatus.RUNNING
    giant.is_prefill_chunk = True
    giant.arrival_time = now - 5.0

    limits, reserved, _ = get_slack_srpt_prefill_limits(
        running=[giant],
        waiting=[],
        residual_tokens_fn=lambda r: r.num_tokens - r.num_computed_tokens,
        ttft_slo_s=30.0,
        rate_estimator=est,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=4,
        draft_slots=0,
        now=now,
    )
    assert limits == {"giant": 8192}
    assert not reserved

    # Waiting tardy giant alone gets 100% of budget.
    giant_wait = create_requests(1, num_tokens=400_000, req_ids=["giant_wait"])[0]
    giant_wait.arrival_time = now - 5.0
    limits_w, reserved_w, _ = get_slack_srpt_prefill_limits(
        running=[],
        waiting=[giant_wait],
        residual_tokens_fn=lambda r: r.num_tokens - r.num_computed_tokens,
        ttft_slo_s=30.0,
        rate_estimator=est,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=4,
        draft_slots=0,
        now=now,
    )
    assert limits_w == {"giant_wait": 8192}
    assert reserved_w

    # When free_slots=1 admits w_short (2K), remaining 6192 flows to running giant
    # even though another waiting request sits ahead of giant in rank order!
    w1, w2 = create_requests(2, num_tokens=2_000, req_ids=["w1", "w2"])
    w1.arrival_time = now
    w2.arrival_time = now
    limits_slot, reserved_slot, _ = get_slack_srpt_prefill_limits(
        running=[giant],
        waiting=[w1, w2],
        residual_tokens_fn=lambda r: r.num_tokens - r.num_computed_tokens,
        ttft_slo_s=30.0,
        rate_estimator=est,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=1,
        draft_slots=0,
        now=now,
    )
    assert limits_slot == {"w1": 2000, "giant": 6192}
    assert reserved_slot


def test_slack_srpt_scheduler_joint_moore_hodgson_prevents_waiting_hol_blocking(
    monkeypatch,
):
    """Critical real-Scheduler integration test for joint partition + queue alignment:
    - Running R1 (120K remaining, deadline t+15s -> p=14.1s, tight)
    - Waiting W1 (135K, deadline t+18s -> p=15.9s, slack=2.1s alone -> would beat W2
      in a standalone waiting queue!)
    - Waiting W2 (3K, deadline t+30s -> p=0.35s, slack=29.65s)
    Joint Moore-Hodgson across {R1, W1, W2} sees R1+W1 = 30s > 18s, drops W1 (largest)
    into tardy T, keeps {R1, W2} in on-time A, and aligns SlackSRPTRequestQueue so
    W2 is admitted cleanly instead of being HOL-blocked behind W1!"""
    now = 1000.0
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")

    scheduler = create_scheduler(
        scheduling_policy="slack_srpt",
        ttft_slo_s=30.0,
        enable_chunked_prefill=True,
        max_num_batched_tokens=16_384,
        max_num_seqs=16,
        max_model_len=200_000,
        num_blocks=30_000,
        block_size=16,
    )
    # Admit R1 (136,384 tokens -> after 1 step of 16,384, 120,000 remaining).
    r1 = create_requests(1, num_tokens=136_384, max_tokens=1, req_ids=["r1"])[0]
    r1.arrival_time = now - 15.0
    scheduler.add_request(r1)
    _finish_step(scheduler, scheduler.schedule())
    assert r1.num_tokens - r1.num_computed_tokens == 120_000

    # Pin mock calibrated rate after R1's instantaneous CPU step.
    scheduler._prefill_rate_estimator.peak_rate = 8_500.0

    # Add W1 (135K, tight individual slack 2.1s -> p*slack = 33.4) and W2 (3K, 10.4).
    # Even tighter: give W1 deadline t+16.5s so W1 alone has p*slack = 9.5 < W2's 10.4!
    w1 = create_requests(1, num_tokens=135_000, max_tokens=1, req_ids=["w1"])[0]
    w1.arrival_time = now - 13.5  # deadline = now + 16.5s -> p=15.88s, slack=0.62s
    w2 = create_requests(1, num_tokens=3_000, max_tokens=1, req_ids=["w2"])[0]
    w2.arrival_time = now  # deadline = now + 30.0s -> p=0.35s, slack=29.65s
    scheduler.add_request(w1)
    scheduler.add_request(w2)

    # Verify standalone waiting queue WOULD put W1 ahead of W2 (9.8 < 10.4),
    # proving that joint Moore-Hodgson step_ranks is essential!
    standalone_order = [r.request_id for r in scheduler.waiting]
    assert standalone_order == ["w1", "w2"]

    # Joint schedule drops W1 into tardy T, serves W2 (3K) + R1 (13,384)!
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"w2": 3_000, "r1": 13_384}
    assert "w1" not in out.num_scheduled_tokens
    assert out.total_num_scheduled_tokens == 16_384


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_slack_srpt_scheduler_online_calibration_sync_and_async(
    monkeypatch, async_scheduling
):
    mono_now = 10.0
    monkeypatch.setattr(time, "monotonic", lambda: mono_now)

    scheduler = create_scheduler(
        scheduling_policy="slack_srpt",
        ttft_slo_s=30.0,
        async_scheduling=async_scheduling,
        enable_chunked_prefill=True,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        max_model_len=2048,
        num_blocks=256,
        block_size=16,
    )
    assert not scheduler._prefill_rate_estimator.initialized

    req = create_requests(1, num_tokens=1024, max_tokens=2, req_ids=["r0"])[0]
    scheduler.add_request(req)

    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens == {"r0": 512}

    if async_scheduling:
        mono_now = 10.01
        out2 = scheduler.schedule()
        assert out2.num_scheduled_tokens == {"r0": 512}

        mono_now = 10.5
        _finish_step(scheduler, out1)
        assert scheduler._prefill_rate_estimator.peak_rate == pytest.approx(512 / 0.5)

        # Overlapped step 2 completes at 11.0; dt = 11.0 - max(10.01, 10.5) = 0.5s.
        mono_now = 11.0
        _finish_step(scheduler, out2)
        assert scheduler._prefill_rate_estimator.peak_rate == pytest.approx(512 / 0.5)
    else:
        mono_now = 10.5
        _finish_step(scheduler, out1)
        assert scheduler._prefill_rate_estimator.peak_rate == pytest.approx(512 / 0.5)

        mono_now = 12.5
        out2 = scheduler.schedule()
        mono_now = 13.0
        _finish_step(scheduler, out2)
        assert scheduler._prefill_rate_estimator.peak_rate == pytest.approx(512 / 0.5)


def test_slack_srpt_scheduler_preserves_decode_budget_and_keeps_kv():
    scheduler = create_scheduler(
        scheduling_policy="slack_srpt",
        ttft_slo_s=30.0,
        enable_chunked_prefill=True,
        max_num_batched_tokens=32,
        max_num_seqs=3,
        max_model_len=256,
    )
    long_req = create_requests(1, num_tokens=129, req_ids=["long"])[0]
    decode_req = create_requests(1, num_tokens=1, max_tokens=4, req_ids=["decode"])[0]
    scheduler.add_request(long_req)
    _finish_step(scheduler, scheduler.schedule())
    blocks = scheduler.kv_cache_manager.get_block_ids("long")

    scheduler.add_request(decode_req)
    _finish_step(scheduler, scheduler.schedule())

    short_req = create_requests(1, num_tokens=31, max_tokens=1, req_ids=["short"])[0]
    scheduler.add_request(short_req)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"decode": 1, "short": 31}
    assert long_req.num_preemptions == 0
    assert (
        scheduler.kv_cache_manager.get_block_ids("long")[0][: len(blocks[0])]
        == blocks[0]
    )


def test_slack_srpt_failed_reservation_does_not_stall_resident_prefill():
    scheduler = create_scheduler(
        scheduling_policy="slack_srpt",
        ttft_slo_s=30.0,
        scheduler_reserve_full_isl=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=32,
        max_num_seqs=3,
        max_model_len=256,
        num_blocks=12,
        block_size=16,
    )
    long_req = create_requests(1, num_tokens=161, req_ids=["long"])[0]
    scheduler.add_request(long_req)
    _finish_step(scheduler, scheduler.schedule())

    decode_req = create_requests(1, num_tokens=64, max_tokens=10, req_ids=["decode"])[0]
    scheduler.add_request(decode_req)
    while decode_req.num_computed_tokens < 64:
        _finish_step(scheduler, scheduler.schedule())
    _finish_step(scheduler, scheduler.schedule())

    short_req = create_requests(1, num_tokens=65, req_ids=["short"])[0]
    scheduler.add_request(short_req)

    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens == {"decode": 1}
    assert scheduler._prefill_plan_retry_running
    _finish_step(scheduler, out1)

    out2 = scheduler.schedule()
    assert out2.num_scheduled_tokens == {"decode": 1, "long": 31}
    assert long_req.num_preemptions == 0


def test_slack_srpt_async_kv_waiting_selection_and_kv_holder_priority():
    scheduler = create_scheduler(
        scheduling_policy="slack_srpt",
        ttft_slo_s=30.0,
        max_num_batched_tokens=32,
        max_model_len=256,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
    )
    scheduler.scheduler_config.max_async_kv_loads_per_step = 1
    scheduler.add_request(create_requests(1, num_tokens=96, req_ids=["resident"])[0])
    _finish_step(scheduler, scheduler.schedule())

    scheduler.add_request(create_requests(1, num_tokens=129, req_ids=["cold"])[0])
    short = create_requests(1, num_tokens=16, req_ids=["short"])[0]
    short.kv_transfer_params = {"do_remote_prefill": True}
    scheduler.add_request(short)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"short": 16, "resident": 16}

    # Verify KV-holder precedes ordinary preempted request even with larger residual.
    sched2 = create_scheduler(
        scheduling_policy="slack_srpt",
        ttft_slo_s=30.0,
        max_num_batched_tokens=32,
        max_num_seqs=2,
        max_model_len=256,
    )
    sched2.add_request(create_requests(1, num_tokens=129, req_ids=["res"])[0])
    _finish_step(sched2, sched2.schedule())
    holder = create_requests(1, num_tokens=64, req_ids=["holder"])[0]
    assert sched2.kv_cache_manager.allocate_slots(holder, 32) is not None
    holder.num_computed_tokens = 32
    sched2.add_request(holder)
    preempted = create_requests(1, num_tokens=1, req_ids=["preempted"])[0]
    preempted.status = RequestStatus.PREEMPTED
    preempted.num_preemptions = 1
    sched2.add_request(preempted)
    assert sched2.schedule().num_scheduled_tokens == {"holder": 32}


@dataclass
class _SimReq:
    request_id: str
    arrival_time: float
    num_tokens: int
    kind: str
    num_computed_tokens: int = 0
    num_preemptions: int = 0
    status: RequestStatus = RequestStatus.WAITING
    is_prefill_chunk: bool = False
    finish_time: float = -1.0

    @property
    def residual(self) -> int:
        return max(0, self.num_tokens - self.num_computed_tokens)


def _run_prefill_simulation(
    arrivals: list[tuple[float, int, str]],
    policy: str,
    *,
    gpu_rate: float = 8_500.0,
    unsaturated_curve: bool = False,
    token_budget: int = 8192,
    ttft_slo_s: float = 30.0,
    rj_max_wait_ms: int = 6_000,
    rj_aged_frac: float = 0.4,
    max_num_seqs: int = 64,
) -> dict[str, float]:
    reqs = [
        _SimReq(f"{kind}_{i}", arr_t, toks, kind)
        for i, (arr_t, toks, kind) in enumerate(sorted(arrivals))
    ]
    idx = 0
    running: list[_SimReq] = []
    waiting: list[_SimReq] = []
    done: list[_SimReq] = []
    est = PrefillRateEstimator()
    now = 0.0

    def cost_fn(r: Request) -> int:
        return cast(_SimReq, r).residual

    while idx < len(reqs) or running or waiting:
        while idx < len(reqs) and reqs[idx].arrival_time <= now + 1e-9:
            waiting.append(reqs[idx])
            idx += 1
        if not running and not waiting:
            now = reqs[idx].arrival_time
            continue

        free_slots = max(0, max_num_seqs - len(running))
        run_reqs = cast(list[Request], running)
        wait_reqs = cast(list[Request], waiting)
        if policy == "slack_srpt":
            limits, _, step_ranks = get_slack_srpt_prefill_limits(
                running=run_reqs,
                waiting=wait_reqs,
                residual_tokens_fn=cost_fn,
                ttft_slo_s=ttft_slo_s,
                rate_estimator=est,
                token_budget=token_budget,
                input_budget=token_budget,
                chunk_limit=0,
                free_slots=free_slots,
                draft_slots=0,
                now=now,
            )
            fallback = len(step_ranks)
            waiting.sort(key=lambda r: step_ranks.get(r.request_id, fallback))
        else:
            waiting.sort(
                key=lambda r: residual_sjf_key(
                    cast(Request, r), cost_fn, now, rj_max_wait_ms / 1000.0
                )
            )
            orig_time = time.time

            def _sim_time(t: float = now) -> float:
                return t

            time.time = _sim_time
            try:
                limits, _ = get_prefill_token_limits(
                    running=run_reqs,
                    waiting=wait_reqs,
                    residual_tokens_fn=cost_fn,
                    max_wait_ms=rj_max_wait_ms,
                    token_budget=token_budget,
                    input_budget=token_budget,
                    chunk_limit=0,
                    free_slots=free_slots,
                    draft_slots=0,
                    aged_budget_fraction=rj_aged_frac,
                )
            finally:
                time.time = orig_time

        budget = token_budget
        scheduled_toks = 0
        for r in list(running):
            want = r.residual
            if limits:
                want = min(want, limits.get(r.request_id, want))
            grant = min(want, budget)
            if grant > 0:
                r.num_computed_tokens += grant
                budget -= grant
                scheduled_toks += grant

        next_waiting: list[_SimReq] = []
        for r in waiting:
            if len(running) >= max_num_seqs or budget <= 0:
                next_waiting.append(r)
                continue
            rem_before = r.residual
            want = (
                min(rem_before, limits[r.request_id])
                if r.request_id in limits
                else rem_before
            )
            grant = min(want, budget)
            if grant > 0:
                r.status = RequestStatus.RUNNING
                r.num_computed_tokens += grant
                r.is_prefill_chunk = r.residual > 0
                running.append(r)
                budget -= grant
                scheduled_toks += grant
            else:
                next_waiting.append(r)
        waiting = next_waiting

        assert scheduled_toks > 0
        if unsaturated_curve:
            eff_rate = gpu_rate * (
                0.38 + 0.62 * min(1.0, scheduled_toks / (token_budget / 2.0))
            )
        else:
            eff_rate = gpu_rate
        dt = scheduled_toks / eff_rate
        now += dt
        if policy == "slack_srpt":
            est.record_step(scheduled_toks, dt, token_budget=token_budget)

        still_running: list[_SimReq] = []
        for r in running:
            if r.residual == 0:
                r.finish_time = now
                done.append(r)
            else:
                r.is_prefill_chunk = True
                still_running.append(r)
        running = still_running

    ttfts = sorted(r.finish_time - r.arrival_time for r in done)
    saveable = [r.finish_time - r.arrival_time for r in done if r.kind != "giant"]
    by_tokens = {r.num_tokens: r.finish_time - r.arrival_time for r in done}

    def pct(p: float) -> float:
        return ttfts[min(len(ttfts) - 1, int(math.ceil(p / 100.0 * len(ttfts))) - 1)]

    result: dict[str, float] = {
        "p50": pct(50),
        "p75": pct(75),
        "p90": pct(90),
        "p99": pct(99),
        "max": ttfts[-1],
        "saveable_max": max(saveable) if saveable else ttfts[-1],
    }
    for tok, lat in by_tokens.items():
        result[f"tok_{tok}"] = lat
    return result


def test_slack_srpt_warmup_burst_drains_40k_59k_before_307k_giant():
    """During a cold warmup burst (93 sessions at once), Moore-Hodgson + tardy
    SRPT drains 40K < 59K strictly before a 307K giant that arrived earlier."""
    warmup = [(0.0, 307_000, "giant"), (0.1, 40_000, "med"), (0.2, 59_000, "med")] + [
        (0.01 * i, 12_000 + (i % 5) * 3_000, "short") for i in range(3, 93)
    ]
    res = _run_prefill_simulation(
        warmup, "slack_srpt", unsaturated_curve=True, token_budget=16_384
    )
    assert res["tok_40000"] < res["tok_59000"] < res["tok_307000"]


def test_slack_srpt_discrete_event_simulations():
    """Verify Exact Moore-Hodgson + Smith-Laxity across OFFSET=656 (92.8%-util),
    OFFSET=560, 74%-util, high short-turn burst, and B300 80K tok/s."""
    # 1. OFFSET=656 92.8%-util stress (8,576 tok/s, ~4,020 tok/s short + 7 bigs).
    rng656 = random.Random(656)
    workload_656 = [
        (i / 1.86, rng656.randint(1200, 3100), "short") for i in range(600)
    ] + [
        (20.0, 372_000, "giant"),
        (35.0, 135_000, "med"),
        (75.0, 92_000, "med"),
        (105.0, 211_000, "giant"),
        (125.0, 157_000, "giant"),
        (175.0, 377_000, "giant"),
        (210.0, 192_000, "giant"),
    ]
    s656 = _run_prefill_simulation(
        workload_656,
        "slack_srpt",
        gpu_rate=8_576.0,
        unsaturated_curve=True,
        token_budget=16_384,
    )
    r656 = _run_prefill_simulation(
        workload_656,
        "residual_sjf",
        gpu_rate=8_576.0,
        unsaturated_curve=True,
        token_budget=16_384,
    )
    assert s656["p50"] < 4.0
    assert s656["p75"] < 8.0
    assert s656["p90"] < 15.0
    assert s656["p99"] < 30.0
    assert s656["tok_92000"] < 30.0
    assert s656["tok_135000"] < 30.0
    assert s656["tok_192000"] < r656["tok_192000"]
    assert s656["tok_211000"] < r656["tok_211000"]
    assert s656["p99"] < r656["p99"]
    assert r656["tok_135000"] > 30.0

    # 2. OFFSET=560 high-hit mix (553 reqs, 1.96 QPS, ~7,450 tok/s uncached).
    rng560 = random.Random(560)
    workload_560 = [
        (i / 1.96, rng560.randint(300, 1450), "short") for i in range(545)
    ] + [
        (25.0, 145_000, "med"),
        (60.0, 153_000, "med"),
        (95.0, 290_000, "giant"),
        (115.0, 179_000, "med"),
        (155.0, 186_000, "med"),
        (190.0, 222_000, "giant"),
        (220.0, 207_000, "giant"),
        (255.0, 224_000, "giant"),
    ]
    s560 = _run_prefill_simulation(
        workload_560, "slack_srpt", unsaturated_curve=True, token_budget=16_384
    )
    r560 = _run_prefill_simulation(
        workload_560, "residual_sjf", unsaturated_curve=True, token_budget=16_384
    )
    assert s560["p50"] < 4.0
    assert s560["p75"] < 8.0
    assert s560["p90"] < 12.0
    assert s560["p99"] < 30.0
    assert s560["saveable_max"] < 30.0
    assert s560["p99"] < r560["p99"]
    assert r560["p99"] > 30.0

    # 3. 74%-util heavy-tailed mix at 8,500 tok/s.
    specials = [
        (15.0, 264_000, "giant"),
        (18.0, 62_000, "med"),
        (40.0, 64_000, "med"),
        (70.0, 71_000, "med"),
        (75.0, 229_000, "giant"),
        (105.0, 104_000, "med"),
        (145.0, 133_000, "med"),
        (150.0, 268_000, "giant"),
        (195.0, 64_000, "med"),
        (225.0, 71_000, "med"),
    ]
    workload_74 = [(i / 1.2, 3_000, "short") for i in range(420)] + specials
    s74 = _run_prefill_simulation(workload_74, "slack_srpt")
    r74 = _run_prefill_simulation(workload_74, "residual_sjf")
    assert s74["saveable_max"] < 30.0
    assert s74["p50"] < 4.0
    assert s74["p90"] < 12.0
    assert s74["p99"] < 30.0
    assert s74["p99"] < r74["p99"]
    assert r74["saveable_max"] > 30.0

    # 4. High short-turn burst (2.0 req/s x 3K = 6,000 tok/s short).
    workload_burst = [(i * 0.5, 3_000, "short") for i in range(500)] + [
        (15.0, 264_000, "giant"),
        (20.0, 62_000, "med"),
        (55.0, 64_000, "med"),
        (95.0, 229_000, "giant"),
        (140.0, 62_000, "med"),
        (180.0, 64_000, "med"),
        (185.0, 268_000, "giant"),
    ]
    sb = _run_prefill_simulation(workload_burst, "slack_srpt")
    rb = _run_prefill_simulation(workload_burst, "residual_sjf")
    assert sb["saveable_max"] < 30.0
    assert sb["p50"] < 4.0
    assert sb["p90"] < 12.0
    assert sb["p99"] < 30.0
    assert sb["p50"] < rb["p50"]
    assert sb["p99"] < rb["p99"]
    assert rb["saveable_max"] > 30.0

    # 5. B300 (80,000 tok/s) with identical --ttft-slo-s=30.0.
    workload_b300 = [(i / 11.3, 3_000, "short") for i in range(1800)] + [
        (t, int(toks * 9.4), kind) for t, toks, kind in specials
    ]
    sb300 = _run_prefill_simulation(
        workload_b300, "slack_srpt", gpu_rate=80_000.0, token_budget=32_768
    )
    assert sb300["saveable_max"] < 30.0
    assert sb300["p50"] < 4.0
    assert sb300["p90"] < 12.0
    assert sb300["p99"] < 30.0


def test_slack_srpt_step_ranks_skips_residual_cost_fn_for_ranked_requests():
    est = _calibrated_estimator(peak_rate=10_000.0)
    now = 100.0
    reqs = create_requests(3, req_ids=["r0", "r1", "unranked"])
    for r in reqs:
        r.arrival_time = now
    calls: list[str] = []

    def cost_fn(req: Request) -> int:
        calls.append(req.request_id)
        return 1000

    step_ranks = {"r1": 0, "r0": 1}
    queue = SlackSRPTRequestQueue(
        residual_cost_fn=cost_fn,
        ttft_slo_s=30.0,
        rate_estimator=est,
        step_ranks=step_ranks,
        clock=lambda: now,
    )
    for r in reqs:
        queue.add_request(r)

    assert queue.peek_request() is reqs[1]
    assert calls == ["unranked"]
    assert [r.request_id for r in queue] == ["r1", "r0", "unranked"]
    assert calls == ["unranked", "unranked"]


def test_kv_cache_manager_get_num_cached_tokens_memoization_and_invalidation():
    scheduler = create_scheduler(
        scheduling_policy="slack_srpt",
        num_blocks=64,
        block_size=16,
        enable_prefix_caching=True,
    )
    kv_mgr = scheduler.kv_cache_manager
    orig_find = kv_mgr.coordinator.find_longest_cache_hit
    calls = 0

    def counting_find(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_find(*args, **kwargs)

    kv_mgr.coordinator.find_longest_cache_hit = counting_find  # type: ignore[method-assign]

    req = create_requests(1, num_tokens=48, block_size=16, req_ids=["p0"])[0]
    assert kv_mgr.get_num_cached_tokens(req) == 0
    assert kv_mgr.get_num_cached_tokens(req) == 0
    assert kv_mgr.get_num_cached_tokens(req) == 0
    assert calls == 1

    # Populating prefix cache bumps BlockPool version and invalidates memo.
    blocks = kv_mgr.allocate_slots(req, num_new_tokens=48)
    assert blocks is not None
    kv_mgr.free(req)
    req2 = create_requests(1, num_tokens=48, block_size=16, req_ids=["p1"])[0]
    assert kv_mgr.get_num_cached_tokens(req2) == 32
    assert kv_mgr.get_num_cached_tokens(req2) == 32
    assert calls == 2

    # Resetting prefix cache bumps version again.
    assert kv_mgr.reset_prefix_cache()
    assert kv_mgr.get_num_cached_tokens(req2) == 0
    assert calls == 3
