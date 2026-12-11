# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative depth per batch size derived from the throughput model."""

import pytest

from vllm.config import SpeculativeConfig
from vllm.v1.spec_decode.dynamic.depth_model import (
    MAX_DERIVED_BATCH_SIZE,
    SpeculativeDepthModel,
)
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

# B300 Kimi-K3.1, 2026-12-10 A/B: acceptance per position of the K=4 steps of
# the production-profile replay, and the step time fitted to its measured
# steps at 1-24 running requests drafting 2-4 tokens.
B300_K31 = SpeculativeDepthModel(
    acceptance_rates=(0.747, 0.511, 0.342, 0.215),
    base_ms=7.311,
    expert_ms=0.01329,
    token_ms=0.1102,
    request_ms=0.1912,
    num_experts=896,
    topk=16,
)


def test_step_time_and_expected_tokens():
    model = B300_K31
    assert model.expected_tokens(0) == 1.0
    assert model.expected_tokens(4) == pytest.approx(2.815)
    # One expert per token until the experts saturate.
    assert model.step_ms(1, 0) == pytest.approx(7.311 + 0.01329 * 16 + 0.1102 + 0.1912)
    assert model.step_ms(10_000, 0) == pytest.approx(
        7.311 + 0.01329 * 896 + (0.1102 + 0.1912) * 10_000
    )


def test_schedule_reproduces_b300_ab_winners():
    # The depth that won at each concurrency the A/B measured: K=4 over K=2
    # at 4, K=3 over K=4 and K=2 at 8, K=3 over K=2 at 13 and 24.
    schedule = B300_K31.schedule(min_k=1, max_k=4)
    assert schedule == [(1, 5, 4), (6, 124, 3), (125, MAX_DERIVED_BATCH_SIZE, 2)]
    lookup = build_dynamic_sd_schedule_lookup(
        schedule, vllm_max_batch_size=160, vllm_num_speculative_tokens=4
    )
    assert [lookup[b] for b in (1, 4, 8, 13, 24)] == [4, 4, 3, 3, 3]


def test_depth_within_margin_keeps_the_deeper_draft():
    # At 4 requests K=3 and K=4 predict the same rate within 0.1%.
    assert B300_K31.rate(4, 3) > B300_K31.rate(4, 4)
    assert B300_K31.best_k(4, 1, 4) == 4
    assert B300_K31.best_k(8, 1, 4) == 3


def test_schedule_never_raises_depth_with_batch_size():
    # Without per-token or per-request costs, the step time saturates with the
    # experts and the optimum of a large batch climbs back to the largest K.
    model = SpeculativeDepthModel(
        acceptance_rates=(0.654, 0.412, 0.261, 0.164),
        base_ms=5.718,
        expert_ms=0.03454,
        token_ms=0.0,
        num_experts=896,
        topk=16,
    )
    assert model.best_k(64, 1, 4) == 4
    lookup = build_dynamic_sd_schedule_lookup(
        model.schedule(min_k=1, max_k=4),
        vllm_max_batch_size=64,
        vllm_num_speculative_tokens=4,
    )
    assert lookup[64] == 2


def test_dense_schedule_stops_at_min_k():
    model = SpeculativeDepthModel(
        acceptance_rates=(0.7, 0.4), base_ms=4.0, expert_ms=0.0, token_ms=0.5
    )
    schedule = model.schedule(min_k=1, max_k=2)
    assert schedule[0] == (1, schedule[0][1], 2)
    assert schedule[-1] == (schedule[-1][0], MAX_DERIVED_BATCH_SIZE, 1)


def _ngram_config(**kwargs) -> SpeculativeConfig:
    return SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=2,
        prompt_lookup_min=1,
        prompt_lookup_max=1,
        **kwargs,
    )


DENSE_MODEL = {
    "acceptance_rates": [0.7, 0.4],
    "base_ms": 4.0,
    "token_ms": 0.5,
    "request_ms": 2.0,
}


def test_speculative_config_derives_schedule():
    config = _ngram_config(num_speculative_tokens_model=DENSE_MODEL)
    expected = SpeculativeDepthModel(
        acceptance_rates=(0.7, 0.4),
        base_ms=4.0,
        expert_ms=0.0,
        token_ms=0.5,
        request_ms=2.0,
    ).schedule(min_k=1, max_k=2)
    assert config.num_speculative_tokens_per_batch_size == expected
    assert config.uses_dynamic_speculative_decoding()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_speculative_tokens_per_batch_size": [(1, 8, 2), (9, 64, 1)]},
        {"dynamic_speculative_tokens": True},
    ],
)
def test_speculative_config_rejects_a_second_schedule(kwargs):
    with pytest.raises(ValueError, match="num_speculative_tokens_model"):
        _ngram_config(num_speculative_tokens_model=DENSE_MODEL, **kwargs)


@pytest.mark.parametrize(
    "rates", [[0.7], [0.4, 0.7], [1.2, 0.4]], ids=["short", "rising", "range"]
)
def test_speculative_config_rejects_bad_acceptance_rates(rates):
    with pytest.raises(ValueError):
        _ngram_config(
            num_speculative_tokens_model={**DENSE_MODEL, "acceptance_rates": rates}
        )
