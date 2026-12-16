# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 Humming MoE tuning config refinement."""

from enum import Enum
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _fit_sm120_indexed_tma_b_config,
    _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config,
    _refine_sm120_grouped_masked_w4a16_tuning_config,
    _refine_sm120_indexed_w4a16_tuning_config,
    _refine_sm120_w4a16_tuning_config,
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
    shape_n: int = 576,
    shape_k: int = 5120,
):
    return SimpleNamespace(
        num_experts=num_experts,
        shape_n=shape_n,
        shape_k=shape_k,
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


def _sample_indexed_w13_heuristics_config(num_experts: int = 384) -> list[list]:
    """Representative SM120 indexed W4A16 w13 (576x5120) heuristic intervals."""
    base_tma_off = {
        "use_tma": False,
        "use_warp_spec": False,
        "use_tma_a": False,
        "use_tma_c": False,
        "use_tma_as": False,
        "use_tma_as2": False,
        "use_pdl": True,
        "num_sms": 188,
        "num_stages": 4,
        "use_stream_k": True,
        "output_chunk_rows": 0,
        "mma_type": "mma",
    }
    bm8_small = {
        **base_tma_off,
        "block_shape": (8, 64, 128),
        "warp_shape": (8, 32, 32),
        "num_ctas_per_sm": 1,
        "evict_weights_first": True,
    }
    bm8 = {
        **base_tma_off,
        "block_shape": (8, 64, 128),
        "warp_shape": (8, 64, 32),
        "num_ctas_per_sm": 3,
        "evict_weights_first": True,
    }
    bm16 = {
        **base_tma_off,
        "block_shape": (16, 64, 128),
        "warp_shape": (16, 64, 32),
        "num_ctas_per_sm": 2,
        "evict_weights_first": True,
    }
    bm32 = {
        **base_tma_off,
        "block_shape": (32, 64, 128),
        "warp_shape": (32, 32, 32),
        "num_ctas_per_sm": 1,
        "use_tma": True,
        "evict_weights_first": True,
    }
    c8 = int(7.17 * num_experts)
    c16 = int(14.34 * num_experts)
    return [
        [0, 8, bm8_small],
        [8, 4 * num_experts, bm8],
        [4 * num_experts, c8, {**bm8, "evict_weights_first": False}],
        [c8, 8 * num_experts, bm16],
        [8 * num_experts, c16, {**bm16, "evict_weights_first": False}],
        [c16, 16 * num_experts, bm32],
        [16 * num_experts, 1 << 30, {**bm32, "evict_weights_first": False}],
    ]


def _sample_indexed_w2_heuristics_config(num_experts: int = 384) -> list[list]:
    """Representative SM120 indexed W4A16 w2 (5120x288) heuristic intervals."""
    base_tma_off = {
        "use_tma": False,
        "use_warp_spec": False,
        "use_tma_a": False,
        "use_tma_c": False,
        "use_tma_as": False,
        "use_tma_as2": False,
        "use_pdl": True,
        "num_sms": 188,
        "num_stages": 4,
        "use_stream_k": False,
        "num_ctas_per_sm": 1,
        "output_chunk_rows": 0,
        "mma_type": "mma",
    }
    bm8_small = {
        **base_tma_off,
        "block_shape": (8, 64, 32),
        "warp_shape": (8, 32, 32),
        "evict_weights_first": True,
    }
    bm8 = {
        **base_tma_off,
        "block_shape": (8, 256, 32),
        "warp_shape": (8, 32, 32),
        "evict_weights_first": True,
    }
    bm16 = {
        **base_tma_off,
        "block_shape": (16, 256, 32),
        "warp_shape": (16, 32, 32),
        "evict_weights_first": True,
    }
    bm32 = {
        **base_tma_off,
        "block_shape": (32, 256, 32),
        "warp_shape": (32, 32, 32),
        "use_tma": True,
        "evict_weights_first": True,
    }
    c8 = int(7.17 * num_experts)
    c16 = int(14.34 * num_experts)
    return [
        [0, 8, bm8_small],
        [8, 4 * num_experts, bm8],
        [4 * num_experts, c8, {**bm8, "evict_weights_first": False}],
        [c8, 8 * num_experts, bm16],
        [8 * num_experts, c16, {**bm16, "evict_weights_first": False}],
        [c16, 16 * num_experts, bm32],
        [16 * num_experts, 1 << 30, {**bm32, "evict_weights_first": False}],
    ]


def test_sm120_indexed_w4a16_refines_w13_and_w2_and_aligns_block_m(monkeypatch):
    """Large-weight SM120 indexed W4A16 promotes (64, bm16_hi] to TMA-B with
    evict_weights_first=True (warp-spec on deep-K w13, 2 CTAs/SM plain TMA-B on
    shallow-K w2) while keeping w13/w2 block_m aligned and input unmutated."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    lc_w13 = _make_layer_config(
        num_experts=384, shape_n=576, shape_k=5120, weight_nbytes=637_009_920
    )
    lc_w2 = _make_layer_config(
        num_experts=384, shape_n=5120, shape_k=288, weight_nbytes=318_504_960
    )
    raw_w13 = _sample_indexed_w13_heuristics_config(384)
    raw_w2 = _sample_indexed_w2_heuristics_config(384)
    raw_w13_snap = [(lo, hi, dict(cfg)) for lo, hi, cfg in raw_w13]
    raw_w2_snap = [(lo, hi, dict(cfg)) for lo, hi, cfg in raw_w2]
    l2_128m = 134_217_728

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
        ref_w13 = _refine_sm120_w4a16_tuning_config(
            lc_w13,
            raw_w13,
            gemm_type=_FakeGemmType.INDEXED,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=l2_128m,
            num_sms=188,
        )
        ref_w2 = _refine_sm120_w4a16_tuning_config(
            lc_w2,
            raw_w2,
            gemm_type=_FakeGemmType.INDEXED,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=l2_128m,
            num_sms=188,
        )

    assert [(lo, hi, dict(cfg)) for lo, hi, cfg in raw_w13] == raw_w13_snap
    assert [(lo, hi, dict(cfg)) for lo, hi, cfg in raw_w2] == raw_w2_snap
    _assert_contiguous(ref_w13)
    _assert_contiguous(ref_w2)

    # Tiny decode batches (<=64 routed tokens) keep Humming's BM=8 cp.async.
    for m in (6, 24, 48, 64):
        assert _lookup(ref_w13, m)["block_shape"][0] == 8
        assert _lookup(ref_w13, m)["use_tma"] is False
        assert _lookup(ref_w2, m)["block_shape"][0] == 8
        assert _lookup(ref_w2, m)["use_tma"] is False

    # Decode M=16..900 (96..5504 routed tokens) gets BM=16 TMA-B evict_first.
    c16 = int(14.34 * 384)
    for m in (65, 96, 384, 768, 1536, 3072, c16):
        c13 = _lookup(ref_w13, m)
        c2 = _lookup(ref_w2, m)
        assert c13["block_shape"] == (16, 64, 128)
        assert c13["use_tma"] is True
        assert c13["use_tma_b"] is True
        assert c13["use_tma_a"] is False
        assert c13["use_tma_bs"] is False
        assert c13["use_warp_spec"] is True
        assert c13["num_ctas_per_sm"] == 2
        assert c13["evict_weights_first"] is True

        assert c2["block_shape"] == (16, 256, 32)
        assert c2["use_tma"] is True
        assert c2["use_tma_b"] is True
        assert c2["use_tma_a"] is False
        assert c2["use_tma_bs"] is False
        assert c2["use_warp_spec"] is False
        assert c2["num_ctas_per_sm"] == 2
        assert c2["evict_weights_first"] is True

    # Above BM=16 range, Humming's BM=32+ prefill intervals remain intact.
    for m in (c16 + 1, 6144, 12288):
        assert _lookup(ref_w13, m)["block_shape"][0] == 32
        assert _lookup(ref_w2, m)["block_shape"][0] == 32

    # w13 and w2 always share block_m to avoid a second moe_align_block_size.
    for m in (1, 6, 48, 64, 65, 96, 384, 768, 1536, 3072, c16, c16 + 1, 12288):
        assert (
            _lookup(ref_w13, m)["block_shape"][0]
            == _lookup(ref_w2, m)["block_shape"][0]
        )


def test_sm120_indexed_w4a16_skips_small_weights_and_already_tma(monkeypatch):
    """Layers whose weights fit in half of L2, zero L2, tiny expert counts, or
    already-TMA BM=16 configs pass through unchanged."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    raw = _sample_indexed_w13_heuristics_config(384)
    small_lc = _make_layer_config(
        num_experts=32, shape_n=512, shape_k=2048, weight_nbytes=18_900_000
    )
    large_lc = _make_layer_config(
        num_experts=384, shape_n=576, shape_k=5120, weight_nbytes=637_009_920
    )
    tiny_e_lc = _make_layer_config(
        num_experts=4, shape_n=576, shape_k=5120, weight_nbytes=637_009_920
    )
    already_tma = [
        [lo, hi, {**cfg, "use_tma": True}]
        if cfg["block_shape"][0] == 16
        else [lo, hi, cfg]
        for lo, hi, cfg in raw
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
        assert (
            _refine_sm120_indexed_w4a16_tuning_config(
                small_lc,
                raw,
                gemm_type=_FakeGemmType.INDEXED,
                use_f16_accum=False,
                use_batch_invariant=False,
                l2_cache_size=134_217_728,
            )
            is raw
        )
        assert (
            _refine_sm120_indexed_w4a16_tuning_config(
                large_lc,
                raw,
                gemm_type=_FakeGemmType.INDEXED,
                use_f16_accum=False,
                use_batch_invariant=False,
                l2_cache_size=0,
            )
            is raw
        )
        tiny_raw = _sample_indexed_w13_heuristics_config(4)
        assert (
            _refine_sm120_indexed_w4a16_tuning_config(
                tiny_e_lc,
                tiny_raw,
                gemm_type=_FakeGemmType.INDEXED,
                use_f16_accum=False,
                use_batch_invariant=False,
                l2_cache_size=134_217_728,
            )
            is tiny_raw
        )
        assert (
            _refine_sm120_indexed_w4a16_tuning_config(
                large_lc,
                already_tma,
                gemm_type=_FakeGemmType.INDEXED,
                use_f16_accum=False,
                use_batch_invariant=False,
                l2_cache_size=134_217_728,
            )
            is already_tma
        )


def test_sm120_indexed_w4a16_fit_and_ws_fallback(monkeypatch):
    """Warp-spec falls back to plain TMA-B when registers/SMEM reject warp-spec,
    and refinement returns raw unchanged when no TMA-B config fits."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    lc = _make_layer_config(
        num_experts=384, shape_n=576, shape_k=5120, weight_nbytes=637_009_920
    )
    raw = _sample_indexed_w13_heuristics_config(384)
    bm16_cfg = raw[3][2]

    # Exercise SMEM/register fallback inside _fit_sm120_indexed_tma_b_config.
    monkeypatch.setattr(
        "vllm.utils.humming.LayerConfig", SimpleNamespace, raising=False
    )
    monkeypatch.setattr(
        "vllm.utils.humming.TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.estimate_smem_size_layer",
        lambda *args, **kwargs: 40_000,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.get_register_budget_error",
        lambda _lc, tc, _f16, _regs: "too many regs" if tc.use_warp_spec else None,
        raising=False,
    )
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe.has_humming",
        return_value=True,
    ):
        fitted = _fit_sm120_indexed_tma_b_config(
            lc, bm16_cfg, use_warp_spec=True, target_ctas=2
        )
    assert fitted is not None
    assert fitted["use_tma"] is True
    assert fitted["use_tma_b"] is True
    assert fitted["use_warp_spec"] is False
    assert fitted["num_ctas_per_sm"] == 2

    # When fitting returns None, refinement passes through raw unchanged.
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
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "_fit_sm120_indexed_tma_b_config",
            return_value=None,
        ),
    ):
        refined = _refine_sm120_indexed_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.INDEXED,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=134_217_728,
        )
    assert refined is raw


@pytest.mark.parametrize(
    ("cc_family", "gemm_type", "a_bits", "b_bits", "f16_acc", "batch_inv"),
    [
        (100, _FakeGemmType.INDEXED, 16, 4, False, False),
        (120, _FakeGemmType.GROUPED_CONTIGUOUS, 16, 4, False, False),
        (120, _FakeGemmType.GROUPED_MASKED, 16, 4, False, False),
        (120, _FakeGemmType.INDEXED, 16, 8, False, False),
        (120, _FakeGemmType.INDEXED, 8, 4, False, False),
        (120, _FakeGemmType.INDEXED, 16, 4, True, False),
        (120, _FakeGemmType.INDEXED, 16, 4, False, True),
    ],
)
def test_sm120_indexed_refinement_skips_other_configs(
    monkeypatch, cc_family, gemm_type, a_bits, b_bits, f16_acc, batch_inv
):
    """Non-SM120, non-indexed, non-W4A16, f16_accum, and batch_invariant
    configs pass through unchanged."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    lc = _make_layer_config(
        num_experts=384,
        a_bits=a_bits,
        b_bits=b_bits,
        weight_nbytes=637_009_920,
    )
    raw = _sample_indexed_w13_heuristics_config(384)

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
        refined = _refine_sm120_indexed_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=gemm_type,
            use_f16_accum=f16_acc,
            use_batch_invariant=batch_inv,
            l2_cache_size=134_217_728,
        )

    assert refined is raw


def test_sm120_grouped_masked_mxfp8_mxfp4_large_m_s6_sk0(monkeypatch) -> None:
    """SM120 GROUPED_MASKED MXFP8xMXFP4 promotes valid_shape_m > 8192 to
    num_stages=6 and use_stream_k=False while leaving <=8192 (Decode) intact."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        "vllm.utils.humming.estimate_smem_size_layer",
        lambda *args, **kwargs: 98_000,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.get_register_budget_error",
        lambda *_args: None,
        raising=False,
    )

    lc = SimpleNamespace(
        num_experts=100,
        shape_n=4608,
        shape_k=5120,
        a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
        b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        weight_nbytes=1_000_000_000,
    )
    small_cfg = {
        "mma_type": "mxmma",
        "block_shape": (48, 256, 64),
        "warp_shape": (48, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
    }
    large_cfg = {
        "mma_type": "mxmma",
        "block_shape": (64, 256, 64),
        "warp_shape": (64, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
        "use_tma": True,
    }
    raw: list[list] = [
        [0, 4096, small_cfg],
        [4096, 1 << 30, large_cfg],
    ]
    raw_snapshot = [(lo, hi, dict(cfg)) for lo, hi, cfg in raw]

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=True,
        ),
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
        refined = _refine_sm120_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=134_217_728,
            num_sms=188,
        )

    assert [(lo, hi, dict(cfg)) for lo, hi, cfg in raw] == raw_snapshot
    _assert_contiguous(refined)
    # Decode range (<=8192) is untouched.
    assert _lookup(refined, 2048)["num_stages"] == 4
    assert _lookup(refined, 2048)["use_stream_k"] is True
    assert _lookup(refined, 8192)["num_stages"] == 4
    assert _lookup(refined, 8192)["use_stream_k"] is True
    # Large-M prefill (>8192) splits and promotes to num_stages=6, stream_k=False.
    assert _lookup(refined, 17600)["num_stages"] == 6
    assert _lookup(refined, 17600)["use_stream_k"] is False

    # SMEM overflow falls back to original num_stages=4 while keeping stream_k=False.
    monkeypatch.setattr(
        "vllm.utils.humming.estimate_smem_size_layer",
        lambda *args, **kwargs: 120_000,
        raising=False,
    )
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=True,
        ),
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
        fallback = _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
        )
    assert _lookup(fallback, 17600)["num_stages"] == 4
    assert _lookup(fallback, 17600)["use_stream_k"] is False


@pytest.mark.parametrize(
    ("num_experts", "poison_bs", "sample_m"),
    [
        (2, (64, 64, 256), 96),
        (2, (64, 128, 128), 192),
        (3, (32, 128, 128), 64),
        (3, (48, 128, 128), 112),
        (3, (64, 128, 128), 144),
        (4, (32, 128, 128), 80),
        (4, (48, 128, 128), 144),
        (4, (64, 128, 128), 192),
    ],
)
def test_sm120_grouped_masked_mxfp8_mxfp4_eliminates_small_e_ksplit(
    monkeypatch,
    num_experts: int,
    poison_bs: tuple[int, int, int],
    sample_m: int,
) -> None:
    """SM120 GROUPED_MASKED MXFP8xMXFP4 replaces intra-CTA K-split tiles
    (block_k > warp_k, bm >= 32) on small E (e.g. 2-wave Draft E=2/3/4) with
    (bm, 256, 64) ws=(bm, 32, 64) stg=6 while keeping Stream-K enabled."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        "vllm.utils.humming.estimate_smem_size_layer",
        lambda *args, **kwargs: 96_000,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.get_register_budget_error",
        lambda *_args: None,
        raising=False,
    )
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")

    bm = poison_bs[0]
    lc = SimpleNamespace(
        num_experts=num_experts,
        shape_n=4608,
        shape_k=5120,
        a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
        b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        weight_nbytes=100_000_000,
    )
    bm16_cfg = {
        "mma_type": "mxmma",
        "block_shape": (16, 128, 128),
        "warp_shape": (16, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
        "use_tma": True,
        "evict_weights_first": True,
    }
    poison_cfg = {
        "mma_type": "mxmma",
        "block_shape": poison_bs,
        "warp_shape": (bm, 32, 64),
        "num_stages": 3 if poison_bs[2] == 256 else 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
        "use_tma": True,
        "evict_weights_first": False,
    }
    wide_cfg = {
        "mma_type": "mxmma",
        "block_shape": (64, 256, 64),
        "warp_shape": (64, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
        "use_tma": True,
        "evict_weights_first": False,
    }
    raw: list[list] = [
        [0, 33, bm16_cfg],
        [33, max(sample_m + 16, num_experts * bm), poison_cfg],
        [max(sample_m + 16, num_experts * bm), 1 << 30, wide_cfg],
    ]

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=True,
        ),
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
        refined = _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
        )

    _assert_contiguous(refined)
    cfg = _lookup(refined, sample_m)
    assert cfg["block_shape"] == (bm, 256, 64)
    assert cfg["warp_shape"] == (bm, 32, 64)
    assert cfg["block_shape"][2] == cfg["warp_shape"][2]
    assert cfg["use_warp_spec"] is True
    assert cfg["use_tma"] is True
    assert cfg["use_stream_k"] is True
    assert cfg["num_stages"] == 6
    if sample_m <= num_experts * bm:
        assert cfg["evict_weights_first"] is True

    # Narrow-N shapes (not divisible by 256) fall back to matching warp_k=block_k.
    lc_narrow = SimpleNamespace(**{**lc.__dict__, "shape_n": 384})
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=True,
        ),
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
        refined_narrow = _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
            lc_narrow,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
        )
    if poison_bs[1] in (64, 128) and 384 % poison_bs[1] == 0:
        narrow_cfg = _lookup(refined_narrow, sample_m)
        assert narrow_cfg["block_shape"] == poison_bs
        assert narrow_cfg["warp_shape"] == (bm, 32, poison_bs[2])
        assert narrow_cfg["use_warp_spec"] is False


def test_sm120_grouped_masked_mxfp8_mxfp4_e6_preserves_single_wave_sk0(
    monkeypatch,
) -> None:
    """E=6 (Target 3-wave) still disables Stream-K in the single-wave low-skew
    regime (<= 0.75 * E * bm), ensuring zero regression on Target layers."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        "vllm.utils.humming.estimate_smem_size_layer",
        lambda *args, **kwargs: 96_000,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.get_register_budget_error",
        lambda *_args: None,
        raising=False,
    )
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")

    lc = SimpleNamespace(
        num_experts=6,
        shape_n=4608,
        shape_k=5120,
        a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
        b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        weight_nbytes=200_000_000,
    )
    wide_cfg = {
        "mma_type": "mxmma",
        "block_shape": (64, 256, 64),
        "warp_shape": (64, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
        "use_tma": True,
        "evict_weights_first": False,
    }
    raw: list[list] = [[0, 1 << 30, wide_cfg]]
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
            "has_humming",
            return_value=True,
        ),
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
        refined = _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
        )
    # 0.75 * 6 * 64 + 1 = 289 -> M<=289 disables Stream-K, M=290 keeps Stream-K.
    assert _lookup(refined, 288)["use_stream_k"] is False
    assert _lookup(refined, 288)["num_stages"] == 6
    assert _lookup(refined, 289)["use_stream_k"] is False
    assert _lookup(refined, 290)["use_stream_k"] is True
    assert _lookup(refined, 290)["num_stages"] == 6
