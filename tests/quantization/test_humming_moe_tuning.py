# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 Humming MoE tuning config refinement."""

from enum import Enum
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _refine_sm120_grouped_masked_w4a16_tuning_config,
)


class _FakeGemmType(Enum):
    DENSE = "dense"
    INDEXED = "indexed"
    GROUPED_CONTIGUOUS = "grouped_contiguous"
    GROUPED_MASKED = "grouped_masked"


def _make_layer_config(
    *,
    num_experts: int = 17,
    a_bits: int = 16,
    b_bits: int = 4,
    weight_nbytes: int = 240_000_000,
    a_is_float: bool = True,
):
    return SimpleNamespace(
        num_experts=num_experts,
        a_dtype=SimpleNamespace(is_floating_point_type=a_is_float, num_bits=a_bits),
        b_dtype=SimpleNamespace(num_bits=b_bits),
        weight_nbytes=weight_nbytes,
    )


def _sample_heuristics_config(num_experts: int = 17) -> list[list]:
    """Representative SM120 grouped_masked W4A16 heuristic intervals."""
    bm8_64 = {
        "block_shape": (8, 64, 128),
        "warp_shape": (8, 32, 32),
        "num_stages": 4,
        "use_tma": True,
        "use_tma_b": True,
        "evict_weights_first": True,
    }
    bm8_256 = {
        "block_shape": (8, 256, 64),
        "warp_shape": (8, 32, 64),
        "num_stages": 4,
        "use_tma": True,
        "use_tma_b": True,
        "evict_weights_first": True,
    }
    bm16_256 = {
        "block_shape": (16, 256, 64),
        "warp_shape": (16, 32, 64),
        "num_stages": 4,
        "use_tma": True,
        "use_tma_b": True,
        "evict_weights_first": True,
    }
    bm32_256 = {
        "block_shape": (32, 256, 64),
        "warp_shape": (32, 32, 64),
        "num_stages": 4,
        "use_tma": True,
        "use_tma_b": True,
        "evict_weights_first": False,
    }
    bm128_256 = {
        "block_shape": (128, 256, 64),
        "warp_shape": (128, 32, 64),
        "num_stages": 3,
        "use_tma": True,
        "use_warp_spec": True,
        "evict_weights_first": False,
    }
    # Mirrors Humming's 0.9 * BM boundary around 7.2 * E and 14.4 * E.
    c8 = int(7.2 * num_experts)
    c16 = int(14.4 * num_experts)
    return [
        [0, 2, bm8_64],
        [2, 4 * num_experts, bm8_256],
        [4 * num_experts, c8, {**bm8_256, "evict_weights_first": False}],
        [c8, 8 * num_experts, bm16_256],
        [8 * num_experts, c16, {**bm16_256, "evict_weights_first": False}],
        [c16, 1600, bm32_256],
        [1600, 1 << 30, bm128_256],
    ]


def _lookup(tuning_config: list[list], m: int) -> dict:
    for lo, hi, cfg in tuning_config:
        if lo < m <= hi:
            return cfg
    raise AssertionError(f"No interval matched valid_shape_m={m}: {tuning_config}")


def _assert_contiguous(tuning_config: list[list]) -> None:
    assert tuning_config[0][0] == 0
    assert tuning_config[-1][1] == 1 << 30
    for prev, nxt in zip(tuning_config, tuning_config[1:]):
        assert prev[1] == nxt[0]
        assert prev[0] < prev[1]
        assert prev[2] != nxt[2]


@pytest.mark.parametrize("num_experts", [8, 16, 17, 18, 32])
def test_sm120_grouped_masked_w4a16_large_weights_bm16_and_evict(
    monkeypatch, num_experts: int
):
    """Large-weight SM120 grouped_masked W4A16 promotes to BM=16 above 3.5*E
    and keeps evict_weights_first=True up to 24*E without mutating input."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    lc = _make_layer_config(num_experts=num_experts, weight_nbytes=240_000_000)
    raw = _sample_heuristics_config(num_experts)
    raw_snapshot = [(lo, hi, dict(cfg)) for lo, hi, cfg in raw]

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_device_capability_family",
            side_effect=lambda fam: fam == 120,
        ),
    ):
        refined = _refine_sm120_grouped_masked_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=117_440_512,
        )

    # Cached input list and dicts must never be mutated.
    assert [(lo, hi, dict(cfg)) for lo, hi, cfg in raw] == raw_snapshot
    _assert_contiguous(refined)

    bm16_cutoff = int(3.5 * num_experts)
    # Very small M keeps BM=8 with evict=True.
    assert _lookup(refined, 1)["block_shape"][0] == 8
    assert _lookup(refined, bm16_cutoff)["block_shape"][0] == 8
    assert _lookup(refined, bm16_cutoff)["evict_weights_first"] is True

    # Above 3.5*E through 24*E gets BM=16 with evict=True.
    for m in (bm16_cutoff + 1, 6 * num_experts, 8 * num_experts, 24 * num_experts):
        cfg = _lookup(refined, m)
        assert cfg["block_shape"][0] == 16
        assert cfg["evict_weights_first"] is True

    # Above 24*E keeps BM=16 with evict=False.
    for m in (24 * num_experts + 1, 64 * num_experts, 4096):
        cfg = _lookup(refined, m)
        assert cfg["block_shape"][0] == 16
        assert cfg["evict_weights_first"] is False


def test_sm120_grouped_masked_w4a16_small_weights_keeps_half_bm_evict(monkeypatch):
    """Layers whose weights fit easily in L2 (<50% L2) evict only up to 8*E."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    lc = _make_layer_config(num_experts=16, weight_nbytes=28_000_000)
    raw = _sample_heuristics_config(16)

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_device_capability_family",
            side_effect=lambda fam: fam == 120,
        ),
    ):
        refined = _refine_sm120_grouped_masked_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=117_440_512,
        )

    _assert_contiguous(refined)
    assert _lookup(refined, 96)["block_shape"][0] == 16
    assert _lookup(refined, 96)["evict_weights_first"] is True
    assert _lookup(refined, 128)["evict_weights_first"] is True
    assert _lookup(refined, 129)["block_shape"][0] == 16
    assert _lookup(refined, 129)["evict_weights_first"] is False


def test_sm120_grouped_masked_w4a16_skips_narrow_block_n_shapes(monkeypatch):
    """Low-CTA shapes (e.g. E=1 or tiny N) whose BM=16 heuristic uses narrow
    block_n (<256) pass through unchanged to preserve Humming's narrow-N scaling."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    lc = _make_layer_config(num_experts=1, weight_nbytes=14_200_000)
    raw = [
        [
            0,
            4,
            {
                "block_shape": (8, 64, 128),
                "use_tma_b": True,
                "evict_weights_first": True,
            },
        ],
        [
            4,
            8,
            {
                "block_shape": (16, 64, 128),
                "use_tma_b": True,
                "evict_weights_first": True,
            },
        ],
        [
            8,
            1 << 30,
            {
                "block_shape": (128, 256, 64),
                "use_tma_b": False,
                "evict_weights_first": False,
            },
        ],
    ]

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_device_capability_family",
            side_effect=lambda fam: fam == 120,
        ),
    ):
        refined = _refine_sm120_grouped_masked_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=117_440_512,
        )

    assert refined is raw


@pytest.mark.parametrize(
    ("cc_family", "gemm_type", "a_bits", "b_bits", "f16_acc", "batch_inv"),
    [
        (100, _FakeGemmType.GROUPED_MASKED, 16, 4, False, False),
        (120, _FakeGemmType.GROUPED_CONTIGUOUS, 16, 4, False, False),
        (120, _FakeGemmType.INDEXED, 16, 4, False, False),
        (120, _FakeGemmType.GROUPED_MASKED, 16, 8, False, False),
        (120, _FakeGemmType.GROUPED_MASKED, 8, 4, False, False),
        (120, _FakeGemmType.GROUPED_MASKED, 16, 4, True, False),
        (120, _FakeGemmType.GROUPED_MASKED, 16, 4, False, True),
    ],
)
def test_sm120_refinement_skips_other_configs(
    monkeypatch, cc_family, gemm_type, a_bits, b_bits, f16_acc, batch_inv
):
    """Non-SM120, non-grouped_masked, non-W4A16, f16_accum, and batch_invariant
    configs pass through unchanged."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    lc = _make_layer_config(a_bits=a_bits, b_bits=b_bits)
    raw = _sample_heuristics_config(17)

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "current_platform.is_device_capability_family",
            side_effect=lambda fam: fam == cc_family,
        ),
    ):
        refined = _refine_sm120_grouped_masked_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=gemm_type,
            use_f16_accum=f16_acc,
            use_batch_invariant=batch_inv,
            l2_cache_size=117_440_512,
        )

    assert refined is raw
