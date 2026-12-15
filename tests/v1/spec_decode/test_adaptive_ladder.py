# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for AdaptiveSpecLadderController SM120 EP24/EP16 profiles,
positional AgentX acceptance calibration, static ladder calculator, and
multi-DP async safety guard."""

from __future__ import annotations

import pytest

from vllm.v1.spec_decode.dynamic.adaptive_ladder import (
    ADAPTIVE_SPEC_PROFILES,
    AGENTX_POSITIONAL_ACCEPT_RATES,
    AGENTX_TRACKC_EMPIRICAL_TAU,
    AGENTX_TRACKC_INITIAL_P,
    AdaptiveSpecCostModel,
    AdaptiveSpecLadderConfig,
    AdaptiveSpecLadderController,
    check_multi_dp_adaptive_safety,
    compute_optimal_spec_ladder,
    get_adaptive_spec_profile,
    parse_adaptive_spec_config,
    recommend_uniform_k,
)

pytestmark = pytest.mark.cpu_test


def test_default_config_preserves_pure_tp8_sm120() -> None:
    default_cfg = AdaptiveSpecLadderConfig()
    tp8_cfg = get_adaptive_spec_profile("pure_tp8_sm120")
    assert default_cfg == tp8_cfg
    assert tp8_cfg.cost_model == AdaptiveSpecCostModel(
        base_ms=12.0,
        req_ms=0.24,
        tok_ms=0.042,
        knee_ms=0.090,
        knee_tokens=136,
    )
    assert get_adaptive_spec_profile("tp8_sm120") == tp8_cfg
    assert get_adaptive_spec_profile("pure_tp8") == tp8_cfg
    assert parse_adaptive_spec_config("") == default_cfg


def test_named_profiles_and_overrides_parsing() -> None:
    assert {"pure_tp8_sm120", "ep24_sm120", "ep16_sm120"} <= set(
        ADAPTIVE_SPEC_PROFILES
    )
    ep24 = get_adaptive_spec_profile("ep24_sm120")
    ep16 = get_adaptive_spec_profile("ep16_sm120")
    assert get_adaptive_spec_profile("ep24") == ep24
    assert get_adaptive_spec_profile("EP16") == ep16

    parsed_kv = parse_adaptive_spec_config(
        "profile=ep24_sm120,base_ms=15.0,dwell_steps=10,allow_multi_dp_async=1"
    )
    assert parsed_kv.cost_model.base_ms == pytest.approx(15.0)
    assert parsed_kv.cost_model.knee_tokens == ep24.cost_model.knee_tokens
    assert parsed_kv.dwell_steps == 10
    assert parsed_kv.allow_multi_dp_async is True

    parsed_json = parse_adaptive_spec_config(
        '{"profile":"ep16_sm120","tok_ms":0.05,"margin":0.04,"allow_multi_dp_async":false}'
    )
    assert parsed_json.cost_model.tok_ms == pytest.approx(0.05)
    assert parsed_json.cost_model.base_ms == ep16.cost_model.base_ms
    assert parsed_json.shrink_margin == pytest.approx(0.04)
    assert parsed_json.expand_margin == pytest.approx(0.04)
    assert parsed_json.allow_multi_dp_async is False

    with pytest.raises(
        ValueError, match="Unknown VLLM_ADAPTIVE_SPEC_LADDER_CONFIG profile"
    ):
        get_adaptive_spec_profile("ep64_bogus")
    with pytest.raises(
        ValueError, match="Unknown VLLM_ADAPTIVE_SPEC_LADDER_CONFIG keys"
    ):
        parse_adaptive_spec_config("profile=ep24_sm120,not_a_key=1")
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_adaptive_spec_config("allow_multi_dp_async=maybe")


def test_ep24_and_ep16_sm120_calibration_anchors() -> None:
    ep24 = get_adaptive_spec_profile("ep24_sm120")
    ep16 = get_adaptive_spec_profile("ep16_sm120")

    # SM120 c33 EP24 anchors: B=1 -> ~15ms/step, B=68 K=5 (M=408) -> 43.7ms/step.
    assert ep24.cost_model.step_ms(1, 5) == pytest.approx(14.96, abs=0.5)
    assert ep24.cost_model.step_ms(68, 5) == pytest.approx(43.67, abs=0.5)

    # SM120 c33 EP16 anchors: B=1 -> ~14.2ms/step, B=64 K=5 (M=384) -> ~44ms/step.
    assert ep16.cost_model.step_ms(1, 5) == pytest.approx(14.19, abs=0.5)
    assert ep16.cost_model.step_ms(64, 5) == pytest.approx(44.01, abs=0.5)

    # AgentX geometric prior matches live c33 block tau=3.348 & positional rates.
    assert ep24.cost_model.expected_tokens(5, AGENTX_TRACKC_INITIAL_P) == pytest.approx(
        AGENTX_TRACKC_EMPIRICAL_TAU, abs=0.02
    )
    assert ep24.cost_model.expected_tokens_positional(
        5, AGENTX_POSITIONAL_ACCEPT_RATES
    ) == pytest.approx(1.0 + sum(AGENTX_POSITIONAL_ACCEPT_RATES), abs=1e-9)
    assert (
        ep24.cost_model.expected_tokens_positional(0, AGENTX_POSITIONAL_ACCEPT_RATES)
        == 1.0
    )


def test_static_optimal_ladder_and_uniform_k_recommendations() -> None:
    # Pure-TP8 aggressively shrinks K at B=48, whereas EP24 keeps K=5 through B=48.
    tp8_k48, _ = recommend_uniform_k(
        "pure_tp8_sm120", target_batch_size=48, p=AGENTX_TRACKC_INITIAL_P
    )
    ep24_k48, _ = recommend_uniform_k("ep24_sm120", target_batch_size=48)
    assert tp8_k48 <= 3
    assert ep24_k48 == 5

    # Track C 4P+4D (2xEP16) low-to-mid per-GPU concurrency (B=4..32) keeps K=5.
    for bs in (4, 8, 16, 32):
        k_rec, tpot = recommend_uniform_k(
            "ep16_sm120",
            target_batch_size=bs,
            positional_accept_rates=AGENTX_POSITIONAL_ACCEPT_RATES,
        )
        assert k_rec == 5
        assert tpot > 0.0

    # High concurrency on EP16 shrinks K smoothly when token knee dominates.
    k_heavy, _ = recommend_uniform_k("ep16_sm120", target_batch_size=76)
    assert k_heavy < 5

    ladder = compute_optimal_spec_ladder(
        "ep16_sm120",
        max_batch_size=80,
        positional_accept_rates=AGENTX_POSITIONAL_ACCEPT_RATES,
    )
    assert ladder[0][0] == 1
    assert ladder[-1][1] == 80
    # Contiguous and monotone non-increasing K.
    for prev, nxt in zip(ladder, ladder[1:]):
        assert prev[1] + 1 == nxt[0]
        assert prev[2] > nxt[2]


def test_multi_dp_adaptive_safety_guard() -> None:
    # Single DP rank (TP8 or DP1): unconditionally safe and quiet.
    assert check_multi_dp_adaptive_safety(
        dp_size=1, async_scheduling=True, varlen_decode=False
    ) == (True, None)

    # Multi-DP + async scheduling: fail-closed by default to prevent cross-DP
    # uniform_token_count=None eager fallback.
    safe, msg = check_multi_dp_adaptive_safety(
        dp_size=24, async_scheduling=True, varlen_decode=False
    )
    assert safe is False
    assert msg is not None and "dp_size=24" in msg and "static schedule" in msg

    # Explicit opt-in override allows experimentation with warning.
    safe_opt, msg_opt = check_multi_dp_adaptive_safety(
        dp_size=16,
        async_scheduling=True,
        varlen_decode=True,
        allow_multi_dp_async=True,
    )
    assert safe_opt is True
    assert msg_opt is not None and "allow_multi_dp_async=1" in msg_opt

    # Synchronous multi-DP: CG-safe (min(K) synced pre-draft), advisory about min-bias.
    safe_sync, msg_sync = check_multi_dp_adaptive_safety(
        dp_size=16, async_scheduling=False, varlen_decode=False
    )
    assert safe_sync is True
    assert msg_sync is not None and "min(K)" in msg_sync


def test_controller_cg_invariant_hysteresis_and_ema() -> None:
    # Capture K=5 up to B=48, K=3 up to B=64, K=2 up to B=80.
    max_reqs_by_k = {5: 48, 3: 64, 2: 80}
    static_lookup = [0] + [5] * 48 + [3] * 16 + [2] * 16
    cfg = get_adaptive_spec_profile("ep16_sm120")
    ctrl = AdaptiveSpecLadderController(
        max_reqs_by_k=max_reqs_by_k,
        static_lookup=static_lookup,
        max_batch_size=80,
        config=cfg,
    )

    # Low batch starts at K=5.
    assert ctrl.select_num_spec_tokens(16) == 5

    # Hard CG invariant: stepping above max_reqs_by_k[5]=48 clamps immediately to <=3.
    assert ctrl.select_num_spec_tokens(56) == 3

    # Dropping acceptance rate sharply lowers acceptance_p_ema.
    p_before = ctrl.acceptance_p_ema
    for _ in range(30):
        ctrl.observe_acceptance(num_accepted=10, num_drafted=100)
    assert ctrl.acceptance_p_ema < p_before
    # Zero-draft observation must not mutate EMA.
    p_frozen = ctrl.acceptance_p_ema
    ctrl.observe_acceptance(num_accepted=0, num_drafted=0)
    assert ctrl.acceptance_p_ema == p_frozen

    # At very low acceptance rate and B=32, controller shrinks from K=5 after dwell.
    ctrl2 = AdaptiveSpecLadderController(
        max_reqs_by_k=max_reqs_by_k,
        static_lookup=static_lookup,
        max_batch_size=80,
        config=cfg,
    )
    for _ in range(40):
        ctrl2.observe_acceptance(num_accepted=5, num_drafted=100)
    ks = [ctrl2.select_num_spec_tokens(32) for _ in range(cfg.dwell_steps + 3)]
    assert ks[-1] < 5
