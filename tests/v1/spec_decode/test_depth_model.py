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

# B300 Kimi-K3.1 production, 7 days to 2026-12-10: per-position acceptance and
# the decode step time fitted to the measured steps at 1-17 running requests.
B300_K31 = SpeculativeDepthModel(
    acceptance_rates=(0.6541, 0.4120, 0.2612, 0.1638),
    base_ms=5.718,
    expert_ms=0.03454,
    token_ms=0.0,
    num_experts=896,
    topk=16,
)


def test_depth_maximizes_tokens_per_step_time():
    model = B300_K31
    for batch_size in (1, 2, 3, 12, 64):
        rates = {
            k: model.expected_tokens(k) / model.step_ms(batch_size * (1 + k))
            for k in range(1, 5)
        }
        assert model.best_k(batch_size, 1, 4) == max(rates, key=rates.get)
    assert model.expected_tokens(0) == 1.0
    assert model.expected_tokens(4) == pytest.approx(2.4911)
    # One expert per token until the experts saturate.
    assert model.step_ms(1) == pytest.approx(5.718 + 0.03454 * 16)
    assert model.step_ms(100_000) == pytest.approx(5.718 + 0.03454 * 896)


def test_b300_schedule():
    schedule = B300_K31.schedule(min_k=1, max_k=4)
    assert schedule == [(1, 1, 4), (2, 2, 3), (3, MAX_DERIVED_BATCH_SIZE, 2)]
    lookup = build_dynamic_sd_schedule_lookup(
        schedule, vllm_max_batch_size=256, vllm_num_speculative_tokens=4
    )
    assert lookup[1:4] == [4, 3, 2] and lookup[256] == 2


def test_schedule_never_raises_depth_with_batch_size():
    # Without a per-token cost, the step time saturates with the experts and
    # the optimum of a large batch climbs back to the largest depth.
    assert B300_K31.best_k(64, 1, 4) == 4
    lookup = build_dynamic_sd_schedule_lookup(
        B300_K31.schedule(min_k=1, max_k=4),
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
}


def test_speculative_config_derives_schedule():
    config = _ngram_config(num_speculative_tokens_model=DENSE_MODEL)
    expected = SpeculativeDepthModel(
        acceptance_rates=(0.7, 0.4), base_ms=4.0, expert_ms=0.0, token_ms=0.5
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
