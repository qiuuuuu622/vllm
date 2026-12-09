# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import time

import pytest
from pydantic import ValidationError

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import SchedulerConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.core.sched.itl_prefill_budget import (
    _MAX_DEFER_STEPS,
    _MAX_DT_CLAMP_MS,
    _MIN_PAYDOWN_FRAC,
    PrefillItlBudgetController,
)
from vllm.v1.outputs import ModelRunnerOutput


def _feed_step(
    scheduler,
    output,
    *,
    tokens_per_req: dict[str, list[int]] | None = None,
) -> None:
    """Feed a synthetic ModelRunnerOutput for all scheduled requests."""
    req_ids = list(output.num_scheduled_tokens)
    sampled = []
    for rid in req_ids:
        if tokens_per_req is not None and rid in tokens_per_req:
            sampled.append(tokens_per_req[rid])
        elif scheduler.requests[rid].is_prefill_chunk:
            sampled.append([])
        else:
            sampled.append([0])
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def test_fast_warm_prefill_zero_debt_never_defers():
    ctrl = PrefillItlBudgetController(target_tpot_ms=96.9, num_spec_tokens=0)
    t = 100.0
    assert not ctrl.on_step_start(t, has_decoding_reqs=True)
    ctrl.on_step_scheduled(t, total_scheduled_tokens=256, prefill_scheduled=True)

    # Fast/warm prefill finishes in 60ms (< 96.9ms target) -> zero debt.
    t += 0.060
    assert not ctrl.on_step_start(t, has_decoding_reqs=True)
    assert ctrl.debt_ms == 0.0

    # Consecutive fast prefills remain completely unthrottled.
    for _ in range(5):
        ctrl.on_step_scheduled(t, total_scheduled_tokens=128, prefill_scheduled=True)
        t += 0.080
        assert not ctrl.on_step_start(t, has_decoding_reqs=True)
        assert ctrl.debt_ms == 0.0


def test_slow_prefill_debt_and_exact_decode_paydown():
    ctrl = PrefillItlBudgetController(target_tpot_ms=96.9, num_spec_tokens=0)
    assert ctrl.target_step_ms == pytest.approx(96.9)

    t = 10.0
    assert not ctrl.on_step_start(t, has_decoding_reqs=True)
    ctrl.on_step_scheduled(t, total_scheduled_tokens=6144, prefill_scheduled=True)

    # 240ms prefill vs 96.9ms budget -> 143.1ms debt.
    t += 0.240
    assert ctrl.on_step_start(t, has_decoding_reqs=True)
    assert ctrl.debt_ms == pytest.approx(143.1, abs=1e-6)

    # At 55ms pure-decode, paydown per step = 96.9 - 55.0 = 41.9ms.
    # ceil(143.1 / 41.9) = 4 pure-decode steps before debt reaches 0.
    expected_decode_steps = math.ceil(143.1 / (96.9 - 55.0))
    assert expected_decode_steps == 4

    for step in range(expected_decode_steps):
        ctrl.on_step_scheduled(t, total_scheduled_tokens=16, prefill_scheduled=False)
        t += 0.055
        defer = ctrl.on_step_start(t, has_decoding_reqs=True)
        if step < expected_decode_steps - 1:
            assert defer
            assert ctrl.debt_ms > 0.0
        else:
            assert not defer
            assert ctrl.debt_ms == 0.0


def test_no_decoding_reqs_never_defers_and_resets_debt():
    ctrl = PrefillItlBudgetController(target_tpot_ms=50.0, num_spec_tokens=0)
    t = 1.0
    assert not ctrl.on_step_start(t, has_decoding_reqs=True)
    ctrl.on_step_scheduled(t, total_scheduled_tokens=4096, prefill_scheduled=True)

    # Accumulate 200ms debt while decodes are active.
    t += 0.250
    assert ctrl.on_step_start(t, has_decoding_reqs=True)
    assert ctrl.debt_ms == pytest.approx(200.0)

    # Once no decoding requests remain, debt resets and prefills run freely.
    assert not ctrl.on_step_start(t, has_decoding_reqs=False)
    assert ctrl.debt_ms == 0.0


def test_idle_step_gap_never_adds_prefill_debt():
    ctrl = PrefillItlBudgetController(target_tpot_ms=30.0, num_spec_tokens=0)
    t = 10.0
    assert not ctrl.on_step_start(t, has_decoding_reqs=True)
    # Idle step (0 scheduled tokens) -> last_step_kind = "none".
    ctrl.on_step_scheduled(t, total_scheduled_tokens=0, prefill_scheduled=False)
    assert ctrl.last_step_kind == "none"

    # 30-second idle pause must produce zero debt.
    t += 30.0
    assert not ctrl.on_step_start(t, has_decoding_reqs=True)
    assert ctrl.debt_ms == 0.0


def test_overload_liveness_floor_and_debt_cap():
    ctrl = PrefillItlBudgetController(target_tpot_ms=96.9, num_spec_tokens=0)
    t = 5.0
    assert not ctrl.on_step_start(t, has_decoding_reqs=True)
    ctrl.on_step_scheduled(t, total_scheduled_tokens=8192, prefill_scheduled=True)

    # Extreme 5s JIT/stall outlier gets clamped to _MAX_DT_CLAMP_MS and debt
    # is capped at target_step_ms * _MAX_DEFER_STEPS.
    t += 5.0
    assert ctrl.on_step_start(t, has_decoding_reqs=True)
    expected_cap = min(
        _MAX_DT_CLAMP_MS - ctrl.target_step_ms,
        ctrl.target_step_ms * _MAX_DEFER_STEPS,
    )
    assert ctrl.debt_ms == pytest.approx(expected_cap)

    # Even when pure-decode takes 120ms > target_step_ms (96.9ms), the liveness
    # floor (_MIN_PAYDOWN_FRAC * target_step_ms) pays down debt monotonically
    # and unblocks prefills in bounded steps (<= ceil(8 / 0.25) = 32).
    max_bound = math.ceil(_MAX_DEFER_STEPS / _MIN_PAYDOWN_FRAC)
    steps = 0
    while True:
        ctrl.on_step_scheduled(t, total_scheduled_tokens=64, prefill_scheduled=False)
        t += 0.120
        steps += 1
        if not ctrl.on_step_start(t, has_decoding_reqs=True):
            break
        assert steps <= max_bound

    assert steps == max_bound
    assert ctrl.debt_ms == 0.0


def test_ema_tokens_per_step_spec_and_non_spec_and_clamping():
    # Non-speculative: fixed at 1.0 even if outliers are passed.
    non_spec = PrefillItlBudgetController(target_tpot_ms=28.0, num_spec_tokens=0)
    assert non_spec.ema_tokens_per_step == pytest.approx(1.0)
    assert non_spec.max_tokens_per_step == pytest.approx(1.0)
    non_spec.on_decode_tokens_observed(num_decoding_reqs=4, total_generated_tokens=20)
    assert non_spec.ema_tokens_per_step == pytest.approx(1.0)
    assert non_spec.target_step_ms == pytest.approx(28.0)

    # Speculative (k=4 -> max=5.0, init=3.0): converges smoothly toward tau=3.46.
    spec = PrefillItlBudgetController(target_tpot_ms=28.0, num_spec_tokens=4)
    assert spec.max_tokens_per_step == pytest.approx(5.0)
    assert spec.ema_tokens_per_step == pytest.approx(3.0)

    for _ in range(100):
        spec.on_decode_tokens_observed(
            num_decoding_reqs=100, total_generated_tokens=346
        )
    assert spec.ema_tokens_per_step == pytest.approx(3.46, abs=1e-3)
    assert spec.target_step_ms == pytest.approx(28.0 * 3.46, abs=0.05)

    # Outliers above max_tokens_per_step or below 1.0 are clamped.
    before = spec.ema_tokens_per_step
    spec.on_decode_tokens_observed(num_decoding_reqs=1, total_generated_tokens=999)
    assert spec.ema_tokens_per_step == pytest.approx(0.9 * before + 0.1 * 5.0)

    # Zero counts are ignored cleanly.
    after = spec.ema_tokens_per_step
    spec.on_decode_tokens_observed(num_decoding_reqs=0, total_generated_tokens=10)
    spec.on_decode_tokens_observed(num_decoding_reqs=4, total_generated_tokens=0)
    assert spec.ema_tokens_per_step == after


def test_scheduler_config_and_cli_validation():
    default_cfg = SchedulerConfig.default_factory()
    assert default_cfg.prefill_target_tpot_ms is None

    cfg = SchedulerConfig.default_factory(prefill_target_tpot_ms=28.0)
    assert cfg.prefill_target_tpot_ms == 28.0
    # Must not affect torch.compile cache keys.
    assert cfg.compile_factors() == default_cfg.compile_factors()

    for bad_val in (0.0, -1.0, -28.0):
        with pytest.raises(ValidationError):
            SchedulerConfig.default_factory(prefill_target_tpot_ms=bad_val)

    with pytest.raises(ValueError, match="prefill_schedule_interval"):
        SchedulerConfig.default_factory(
            prefill_target_tpot_ms=28.0, prefill_schedule_interval=4
        )

    with pytest.raises(ValueError, match="enable_prefill_hold"):
        SchedulerConfig.default_factory(
            prefill_target_tpot_ms=28.0, enable_prefill_hold=True
        )

    with pytest.raises(ValueError, match="target_tpot_ms"):
        PrefillItlBudgetController(target_tpot_ms=0.0)

    # CLI wiring via EngineArgs.
    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(["--prefill-target-tpot-ms", "28"])
    assert args.prefill_target_tpot_ms == 28.0


def test_scheduler_integration_defers_and_releases_on_paydown(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=64,
        max_model_len=256,
        enable_chunked_prefill=True,
        prefill_target_tpot_ms=96.9,
    )
    assert scheduler.itl_prefill_budget is not None

    # Warm up one active decode request with a fast prefill (< 96.9ms).
    (dec,) = create_requests(
        num_requests=1, num_tokens=16, max_tokens=50, req_ids=["dec0"]
    )
    scheduler.add_request(dec)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"dec0": 16}
    clock[0] += 0.050
    _feed_step(scheduler, out)
    assert not dec.is_prefill_chunk
    assert scheduler.itl_prefill_budget.debt_ms == 0.0

    # Add a long chunked prompt `a` and a waiting prompt `b`.
    a, b = create_requests(
        num_requests=2, num_tokens=100, max_tokens=10, req_ids=["a", "b"]
    )
    scheduler.add_request(a)
    scheduler.add_request(b)

    # First mixed step admits chunk 1 of `a` alongside `dec0`; takes 240ms.
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"dec0": 1, "a": 63}
    assert a.is_prefill_chunk
    clock[0] += 0.240
    _feed_step(scheduler, out)
    assert scheduler.itl_prefill_budget.debt_ms == pytest.approx(143.1, abs=1e-6)

    # Next 4 steps must defer both in-flight chunk `a` and waiting `b`,
    # letting `dec0` decode uninterrupted at 55ms/step until debt hits 0.
    for _ in range(4):
        out = scheduler.schedule()
        assert out.num_scheduled_tokens == {"dec0": 1}
        assert "a" not in out.num_scheduled_tokens
        assert "b" not in out.num_scheduled_tokens
        clock[0] += 0.055
        _feed_step(scheduler, out)

    assert scheduler.itl_prefill_budget.debt_ms == 0.0

    # Debt paid down: next step immediately resumes chunk 2 of `a` and admits `b`.
    out = scheduler.schedule()
    assert out.num_scheduled_tokens["dec0"] == 1
    assert out.num_scheduled_tokens["a"] == 37
    assert out.num_scheduled_tokens["b"] == 26


def test_scheduler_integration_single_step_slow_prefill_accumulates_debt(monkeypatch):
    """Single-step new prompt prefill (completes without chunking) is still
    classified as a prefill step and throttles subsequent prefills if slow."""
    clock = [200.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=64,
        max_model_len=256,
        enable_chunked_prefill=True,
        prefill_target_tpot_ms=50.0,
    )
    assert scheduler.itl_prefill_budget is not None

    (dec,) = create_requests(
        num_requests=1, num_tokens=16, max_tokens=50, req_ids=["dec0"]
    )
    scheduler.add_request(dec)
    out = scheduler.schedule()
    clock[0] += 0.020
    _feed_step(scheduler, out)

    # Single-step prompt `p1` (20 tokens < 63 budget) completes in 1 step.
    (p1,) = create_requests(
        num_requests=1, num_tokens=20, max_tokens=10, req_ids=["p1"]
    )
    scheduler.add_request(p1)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"dec0": 1, "p1": 20}
    assert not p1.is_prefill_chunk
    clock[0] += 0.100  # 50ms over target -> 50ms debt
    _feed_step(scheduler, out)
    assert scheduler.itl_prefill_budget.debt_ms == pytest.approx(50.0)

    # Newly arriving `p2` must be deferred while `dec0` + `p1` decode.
    (p2,) = create_requests(
        num_requests=1, num_tokens=20, max_tokens=10, req_ids=["p2"]
    )
    scheduler.add_request(p2)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"dec0": 1, "p1": 1}
    assert "p2" not in out.num_scheduled_tokens


def test_async_scheduler_exact_attribution_and_spec_ema(monkeypatch):
    """Under async_scheduling=True (2-step pipeline), step durations are
    attributed to the exact completing step and spec-decode EMA tracks only
    decoding requests without breaking async placeholders."""
    clock = [300.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=64,
        max_model_len=256,
        enable_chunked_prefill=True,
        async_scheduling=True,
        num_speculative_tokens=3,
        prefill_target_tpot_ms=28.0,
    )
    ctrl = scheduler.itl_prefill_budget
    assert ctrl is not None
    # k=3 -> init ema = 1 + 0.5*3 = 2.5, max = 4.0
    assert ctrl.ema_tokens_per_step == pytest.approx(2.5)

    # Admit and settle one decode request `dec0`.
    (dec,) = create_requests(
        num_requests=1, num_tokens=16, max_tokens=100, req_ids=["dec0"]
    )
    scheduler.add_request(dec)
    out0 = scheduler.schedule()
    clock[0] += 0.030
    _feed_step(scheduler, out0, tokens_per_req={"dec0": [10]})
    # First token came from prefill (new req), so EMA must remain at init 2.5.
    assert ctrl.ema_tokens_per_step == pytest.approx(2.5)

    # Run a pure-decode step with 3 generated tokens (1 bonus + 2 accepted drafts).
    out_dec0 = scheduler.schedule()
    assert out_dec0.num_scheduled_tokens == {"dec0": 4}
    clock[0] += 0.040
    _feed_step(scheduler, out_dec0, tokens_per_req={"dec0": [11, 12, 13]})
    # EMA updated: 0.9 * 2.5 + 0.1 * 3.0 = 2.55.
    assert ctrl.ema_tokens_per_step == pytest.approx(2.55)

    # Now pipeline 2 steps asynchronously (depth=2):
    # Step A (chunk 1 of `la`, slow 200ms) is scheduled; Step B is scheduled
    # 1ms later before Step A settles (cold start: _last_prefill_excess_ms=0).
    long_a, long_b = create_requests(
        num_requests=2, num_tokens=200, max_tokens=20, req_ids=["la", "lb"]
    )
    scheduler.add_request(long_a)
    scheduler.add_request(long_b)

    step_a = scheduler.schedule()
    assert step_a.num_scheduled_tokens == {"dec0": 4, "la": 60}

    # Step B runs 1ms later while Step A is still in flight on GPU.
    clock[0] += 0.001
    step_b = scheduler.schedule()
    assert step_b.num_scheduled_tokens == {"dec0": 4, "la": 60}

    # Step A finishes on GPU after 200ms (t = 300.070 -> 300.270).
    clock[0] = 300.270
    _feed_step(scheduler, step_a, tokens_per_req={"dec0": [14, 15, 16], "la": []})
    expected_target = ctrl.target_step_ms
    # Step A's 200ms duration is attributed to Step A ("prefill"), NOT lost!
    assert ctrl.debt_ms == pytest.approx(200.0 - expected_target, abs=0.2)

    # Step C scheduled immediately after Step A settles MUST defer both
    # in-flight chunk `la` (80 tokens left) and waiting `lb`!
    step_c = scheduler.schedule()
    assert step_c.num_scheduled_tokens == {"dec0": 4}

    # Settle Step B (chunk 2 of `la`, 180ms) and Step C (pure decode, 45ms),
    # then pay down remaining debt to 0 with pure decode steps.
    clock[0] += 0.180
    _feed_step(scheduler, step_b, tokens_per_req={"dec0": [20, 21, 22], "la": []})
    assert dec.num_output_placeholders >= 0

    clock[0] += 0.045
    _feed_step(scheduler, step_c, tokens_per_req={"dec0": [23, 24, 25]})
    while ctrl.debt_ms > 0.0:
        out_pay = scheduler.schedule()
        assert out_pay.num_scheduled_tokens == {"dec0": 4}
        clock[0] += 0.045
        _feed_step(scheduler, out_pay, tokens_per_req={"dec0": [26, 27, 28]})

    # Once warmed up (_last_prefill_excess_ms > 0), scheduling chunk 3 of `la`
    # into the 2-deep async pipeline must provisionally defer the very next step
    # instead of double-tapping two prefills back-to-back.
    step_d = scheduler.schedule()
    assert step_d.num_scheduled_tokens == {"dec0": 4, "la": 60}
    clock[0] += 0.001
    step_e = scheduler.schedule()
    assert step_e.num_scheduled_tokens == {"dec0": 4}

    # Drain both in-flight steps cleanly.
    clock[0] += 0.180
    _feed_step(scheduler, step_d, tokens_per_req={"dec0": [29, 30, 31], "la": []})
    clock[0] += 0.045
    _feed_step(scheduler, step_e, tokens_per_req={"dec0": [32, 33, 34]})
    assert dec.num_output_placeholders >= 0
