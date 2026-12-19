# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 Humming MoE tuning config refinement."""

from enum import Enum
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _SM120_MAX_SMEM_BYTES,
    _disable_pdl_in_tuning_config,
    _fit_sm120_indexed_tma_b_config,
    _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config,
    _refine_sm120_grouped_masked_w4a16_tuning_config,
    _refine_sm120_indexed_mxfp8_mxfp4_tuning_config,
    _refine_sm120_indexed_w4a16_tuning_config,
    _refine_sm120_w4a16_tuning_config,
    _select_indexed_multi_cta_candidate,
    _validate_sm120_mxfp8_mxfp4_cfg,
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
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "0")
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


def _exact_humming_mxfp8_mxfp4_smem_bytes(
    layer_config,
    block_shape: tuple[int, int, int],
    gemm_type: _FakeGemmType,
    num_stages: int,
    *,
    warp_shape: tuple[int, int, int] | None = None,
    smem_reuse_mode: str = "all_stages",
    use_tma: bool = False,
    use_warp_spec: bool = False,
    use_tma_c: bool = False,
) -> int:
    """Faithful replica of humming.utils.smem.estimate_smem_size_layer for
    SM120 MXFP8xMXFP4 (group=32, UE8M0) grouped MoE kernels."""

    def _ceil_div(a: int, b: int) -> int:
        return (a + b - 1) // b

    def _round_up(a: int, b: int) -> int:
        return _ceil_div(a, b) * b

    def _struct_size(fields: list[tuple[int, int]], align: int) -> int:
        off = 0
        for nbytes, a in fields:
            if nbytes <= 0:
                continue
            off = _round_up(off, a) + nbytes
        return 0 if off == 0 else _round_up(off, align)

    bm, bn, bk = block_shape
    is_grouped = gemm_type in (
        _FakeGemmType.GROUPED_CONTIGUOUS,
        _FakeGemmType.GROUPED_MASKED,
    )
    scale_bm = bm + (4 if is_grouped else 0)
    ng_a = _ceil_div(bk, 32)
    as_bytes = _round_up(_round_up(ng_a, 4) * scale_bm, 16)
    bs_bytes = _ceil_div(bk, 32) * bn
    stage_bytes = _struct_size(
        [
            (bm * bk, 1024),
            (bn * bk // 2, 128),
            (as_bytes, 128),
            (bs_bytes, 128),
        ],
        1024,
    )
    stage_storage = stage_bytes * num_stages

    n_warps_k = (bk // warp_shape[2]) if warp_shape else 1
    warp_reduce = 0
    if warp_shape and n_warps_k >= 2:
        m_warps = bm // warp_shape[0]
        red_bufs = n_warps_k - 1 if n_warps_k <= 4 else n_warps_k // 2
        warp_reduce = m_warps * 16 * bn * 32 // 128 * red_bufs
    reduce_bytes = max(warp_reduce, bm * bn // 8) * 16

    skipped = {
        "none": num_stages,
        "last_stage": num_stages - 1,
        "all_stages": 0,
    }[smem_reuse_mode]
    union_bytes = _round_up(
        max(stage_storage, stage_bytes * skipped + reduce_bytes), 1024
    )
    offset = union_bytes

    def _add(nbytes: int, align: int) -> None:
        nonlocal offset
        if nbytes <= 0:
            return
        offset = _round_up(offset, align) + nbytes

    if is_grouped:
        _add(128, 64)  # tensor_map_buffer[1]
        _add(layer_config.num_experts * 4, 4)  # expert_tokens
        _add(4, 4)  # total_m_blocks
        if gemm_type == _FakeGemmType.GROUPED_CONTIGUOUS:
            _add((layer_config.num_experts + 1) * 4, 4)  # expert_offset
    if use_warp_spec or use_tma:
        _add((num_stages + 2) * 8, 128)  # load_mbar
    if use_warp_spec:
        _add((num_stages + 1) * 8, 8)  # math_mbar
    return _round_up(offset, 1024)


def _exact_humming_register_budget_error(
    _layer_config, tuning_cfg, use_f16_accum: bool = False, regs_per_sm: int = 65536
) -> str | None:
    bm, bn, bk = tuning_cfg.block_shape
    wm, wn, wk = tuning_cfg.warp_shape
    num_math = (bm // wm) * (bn // wn) * (bk // wk) * 32
    num_threads = num_math + (128 if tuning_cfg.use_warp_spec else 0)
    launch = regs_per_sm // (num_threads * tuning_cfg.num_ctas_per_sm) // 8 * 8
    if launch < 56:
        return f"launch budget {launch} < 56"
    math_budget = min(255, launch)
    if tuning_cfg.use_warp_spec:
        prod_regs = 40 if (tuning_cfg.num_ctas_per_sm == 1 or num_math > 256) else 24
        avail = launch * num_threads - prod_regs * 128
        math_budget = min(248, avail // num_math // 8 * 8)
    acc = wm * wn / (64 if use_f16_accum else 32)
    buf = (wm + wn) / 4
    if acc + buf >= math_budget - 8:
        return f"demand {acc + buf} >= {math_budget - 8}"
    return None


@pytest.mark.parametrize("num_experts", [96, 100, 104])
@pytest.mark.parametrize(
    ("shape_n", "shape_k"),
    [(4608, 5120), (5120, 2304), (2304, 5120)],
)
def test_sm120_grouped_contiguous_5p_prefill_2cta_smem_and_tail_stg6(
    monkeypatch, num_experts: int, shape_n: int, shape_k: int
) -> None:
    """Compact GROUPED_CONTIGUOUS 5P Prefill (E=96/100/104) falls back cleanly
    to 8-warp 80x256x128 w80x32 stg=3 c=1 TMA when 48x256x128 TMA c=2 exceeds
    50,688 B/CTA (never picking the VETO'd cp.async 48x256 c=2), while clearing
    stale use_tma_* keys and preserving sub-prefill_cut tail-chunk stg=6."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        "vllm.utils.humming.estimate_smem_size_layer",
        _exact_humming_mxfp8_mxfp4_smem_bytes,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.get_register_budget_error",
        _exact_humming_register_budget_error,
        raising=False,
    )
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_PREFILL_2CTA", "1")

    lc = SimpleNamespace(
        num_experts=num_experts,
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
        b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        weight_nbytes=1_000_000_000,
    )

    # Confirm why Tier 1 TMA 48x256x128 c=2 does not fit GC at E>=96.
    smem_tma = _exact_humming_mxfp8_mxfp4_smem_bytes(
        lc,
        (48, 256, 128),
        _FakeGemmType.GROUPED_CONTIGUOUS,
        2,
        warp_shape=(48, 64, 128),
        smem_reuse_mode="last_stage",
        use_tma=True,
        use_warp_spec=False,
        use_tma_c=False,
    )
    assert smem_tma == 51_200
    assert smem_tma * 2 > _SM120_MAX_SMEM_BYTES

    bm48_ws = {
        "mma_type": "mxmma",
        "block_shape": (48, 256, 64),
        "warp_shape": (48, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": False,
        "use_warp_spec": True,
        "use_tma": True,
        "use_tma_b": True,
        "use_tma_bs": True,
        "use_pdl": True,
        "evict_weights_first": False,
    }
    bm64_ws = {
        **bm48_ws,
        "block_shape": (64, 256, 64),
        "warp_shape": (64, 32, 64),
    }
    raw: list[list] = [
        [0, 6000, bm48_ws],
        [6000, 1 << 30, bm64_ws],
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
        refined = _refine_sm120_w4a16_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.GROUPED_CONTIGUOUS,
            use_f16_accum=False,
            use_batch_invariant=False,
            l2_cache_size=134_217_728,
            num_sms=188,
        )

    _assert_contiguous(refined)

    # Full 5P chunks (3471*6=20826, 3840*6=23040, 4480*6=26880, 11151*6=66906)
    # must fall back cleanly to 8-warp 80x256x128 w80x32 stg=3 c=1 TMA.
    for vm in (20_826, 23_040, 26_880, 66_906):
        cfg = _lookup(refined, vm)
        assert cfg["block_shape"] == (80, 256, 128)
        assert cfg["warp_shape"] == (80, 32, 128)
        assert cfg["num_ctas_per_sm"] == 1
        assert cfg["num_stages"] == 3
        assert cfg["use_tma"] is True
        assert "use_tma_b" not in cfg
        assert "use_tma_bs" not in cfg
        assert "use_tma_c" not in cfg
        smem = _exact_humming_mxfp8_mxfp4_smem_bytes(
            lc,
            cfg["block_shape"],
            _FakeGemmType.GROUPED_CONTIGUOUS,
            cfg["num_stages"],
            warp_shape=cfg["warp_shape"],
            smem_reuse_mode=cfg["smem_reuse_mode"],
            use_tma=cfg["use_tma"],
            use_warp_spec=cfg["use_warp_spec"],
            use_tma_c=cfg.get("use_tma_c", True),
        )
        assert smem * cfg["num_ctas_per_sm"] <= _SM120_MAX_SMEM_BYTES

    # Sub-prefill_cut tail chunks (vm=3840/4480/11151 <= 128*E+1) recover stg=6
    # and evict_weights_first=True when tokens/expert <= bm.
    for vm in (3_840, 4_480):
        tail_cfg = _lookup(refined, vm)
        assert tail_cfg["block_shape"] == (48, 256, 64)
        assert tail_cfg["num_stages"] == 6
        assert tail_cfg["evict_weights_first"] is True
    mid_cfg = _lookup(refined, 11_151)
    assert mid_cfg["block_shape"] == (64, 256, 64)
    assert mid_cfg["num_stages"] == 6


def test_sm120_grouped_contiguous_prefill_2cta_e_tiers_and_gm_unchanged(
    monkeypatch,
) -> None:
    """Verify Tier 1 2-CTA TMA gating and clean 80x256x128 fallback:
    - GROUPED_MASKED (E=104) and GROUPED_CONTIGUOUS (E=64) keep Tier 1 TMA 48x256x128;
    - GROUPED_CONTIGUOUS (E=104, E=128) fall back cleanly to 80x256x128 c=1 TMA
      (no cp.async Tier 2 and no 32x256 Tier 3);
    - VLLM_HUMMING_MASKED_PREFILL_2CTA=0 keeps 80x256x128 c=1;
    - GROUPED_CONTIGUOUS E=4 does not apply Track 1B GROUPED_MASKED low-M template."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        "vllm.utils.humming.estimate_smem_size_layer",
        _exact_humming_mxfp8_mxfp4_smem_bytes,
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
        raising=False,
    )
    monkeypatch.setattr(
        "vllm.utils.humming.get_register_budget_error",
        _exact_humming_register_budget_error,
        raising=False,
    )
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_PREFILL_2CTA", "1")

    base_cfg = {
        "mma_type": "mxmma",
        "block_shape": (64, 256, 64),
        "warp_shape": (64, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": False,
        "use_warp_spec": True,
        "use_tma": True,
        "use_pdl": True,
        "evict_weights_first": False,
    }
    raw: list[list] = [
        [0, 4, base_cfg],
        [4, 1 << 30, base_cfg],
    ]

    def _run(num_experts: int, gemm_type: _FakeGemmType) -> list[list]:
        lc = SimpleNamespace(
            num_experts=num_experts,
            shape_n=4608,
            shape_k=5120,
            a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
            b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
            weight_nbytes=1_000_000_000,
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
            return _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
                lc,
                raw,
                gemm_type=gemm_type,
                use_f16_accum=False,
                use_batch_invariant=False,
            )

    # GROUPED_MASKED E=104 keeps Tier 1 TMA 48x256x128 c=2 unchanged.
    gm_104 = _lookup(_run(104, _FakeGemmType.GROUPED_MASKED), 23_040)
    assert gm_104["block_shape"] == (48, 256, 128)
    assert gm_104["num_ctas_per_sm"] == 2
    assert gm_104["use_tma"] is True
    assert gm_104["use_tma_c"] is False

    # PDL stays enabled for Tier 1 TMA c=2 since use_tma_c=False.
    pdl_guarded = _disable_pdl_in_tuning_config(
        _run(104, _FakeGemmType.GROUPED_MASKED), only_tma_c=True
    )
    assert _lookup(pdl_guarded, 23_040)["use_pdl"] is True

    # GROUPED_CONTIGUOUS E=19 (Kimi-K3.1 EP48) and E=64 (<=95) both fit
    # Tier 1 TMA 48x256x128 c=2.
    for e_cnt, vm in ((19, 8_192), (64, 23_040)):
        gc_c2 = _lookup(_run(e_cnt, _FakeGemmType.GROUPED_CONTIGUOUS), vm)
        assert gc_c2["block_shape"] == (48, 256, 128)
        assert gc_c2["warp_shape"] == (48, 64, 128)
        assert gc_c2["num_ctas_per_sm"] == 2
        assert gc_c2["num_stages"] == 2
        assert gc_c2["use_tma"] is True
        assert gc_c2["use_tma_c"] is False

    # GROUPED_CONTIGUOUS E=104 and E=128 fall back to 80x256x128 w80x32 stg=3 c=1 TMA.
    for e_cnt, vm in ((104, 23_040), (128, 30_000)):
        gc_fb = _lookup(_run(e_cnt, _FakeGemmType.GROUPED_CONTIGUOUS), vm)
        assert gc_fb["block_shape"] == (80, 256, 128)
        assert gc_fb["warp_shape"] == (80, 32, 128)
        assert gc_fb["num_ctas_per_sm"] == 1
        assert gc_fb["num_stages"] == 3
        assert gc_fb["use_tma"] is True

    # GROUPED_CONTIGUOUS E=4 does not apply GROUPED_MASKED low-M template.
    gc_4_low = _lookup(_run(4, _FakeGemmType.GROUPED_CONTIGUOUS), 16)
    assert gc_4_low["block_shape"] == (64, 256, 64)
    gm_4_low = _lookup(_run(4, _FakeGemmType.GROUPED_MASKED), 16)
    assert gm_4_low["block_shape"] == (16, 128, 128)

    # Disabling VLLM_HUMMING_MASKED_PREFILL_2CTA falls back to 80x256x128 c=1.
    monkeypatch.setenv("VLLM_HUMMING_MASKED_PREFILL_2CTA", "0")
    for e_cnt, vm in ((19, 8_192), (104, 23_040)):
        gc_off = _lookup(_run(e_cnt, _FakeGemmType.GROUPED_CONTIGUOUS), vm)
        assert gc_off["block_shape"] == (80, 256, 128)
        assert gc_off["num_ctas_per_sm"] == 1
        assert gc_off["num_stages"] == 3


def test_fused_w13_disables_pdl_and_keeps_co_live_workspaces_disjoint():
    """Verify fused W13 SiLU+MXFP8 disables PDL and never aliases
    quanted_gate_up_input(+scales) with quanted_down_input(+scales) when
    auto-gate bypass keeps gate_up_output in required_buffers."""
    import torch

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        BatchedHummingGroupedExperts,
        HummingGroupedExperts,
        _adapt_tuning_config_for_fused_silu_mxfp8,
    )

    adapted = _adapt_tuning_config_for_fused_silu_mxfp8(
        [
            [
                0,
                1 << 30,
                {
                    "block_shape": (64, 256, 64),
                    "use_stream_k": True,
                    "use_tma_c": True,
                    "use_pdl": True,
                    "output_chunk_rows": 32,
                },
            ]
        ]
    )
    cfg = adapted[0][2]
    assert cfg["use_stream_k"] is False
    assert cfg["use_tma_c"] is False
    assert cfg["use_pdl"] is False
    assert cfg["output_chunk_rows"] == 0

    def _byte_range(t: torch.Tensor) -> tuple[int, int]:
        ptr = t.data_ptr()
        return ptr, ptr + t.numel() * t.element_size()

    def _disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
        a0, a1 = _byte_range(a)
        b0, b1 = _byte_range(b)
        return a1 <= b0 or b1 <= a0

    for cls in (BatchedHummingGroupedExperts, HummingGroupedExperts):
        inst = object.__new__(cls)
        inst.num_experts = 8
        inst.global_num_experts = 64
        inst.max_num_tokens = 16
        inst.num_dispatchers = 2
        inst._ep_size = 8
        inst._gate_up_dim = 512
        inst._intermediate_dim = 256
        inst._hidden_dim = 384
        inst._indexed_input = False
        inst._gate_up_input_width = 384
        inst._down_input_width = 256
        inst._a_torch_dtype = torch.float8_e4m3fn
        inst._c_torch_dtype = torch.bfloat16
        inst._down_a_torch_dtype = torch.float8_e4m3fn
        inst._w13_group_scale = (3, torch.int32)
        inst._w2_group_scale = (2, torch.int32)
        inst._w13_fused_silu_mxfp8 = True
        inst._w13_fused_can_bypass = True
        inst._w13_fused_auto_gate = True
        inst._w13_fused_activation = MoEActivation.SILU
        inst.skip_w13_input_quant_workspace = False
        inst._compact_grouped_contiguous = False
        inst._compact_max_rows = None
        inst.moe_config = SimpleNamespace(
            in_dtype=torch.bfloat16, experts_per_token=2
        )

        ws1_s, ws2_s, _ = inst._workspace_shapes(16, 2, MoEActivation.SILU)
        ws1 = torch.zeros(ws1_s, dtype=torch.bfloat16)
        ws2 = torch.zeros(ws2_s, dtype=torch.bfloat16)
        bufs = inst.prepare_buffers(ws1, ws2, 16, 2, MoEActivation.SILU)

        in_tensors = (bufs["quanted_gate_up_input"], bufs["w13_group_scales"])
        out_tensors = (bufs["quanted_down_input"], bufs["w2_group_scales"])
        gu_out = bufs["gate_up_output"]

        for t in (*in_tensors, *out_tensors):
            assert t.data_ptr() % 16 == 0
            assert _disjoint(t, gu_out)
        for ti in in_tensors:
            for to in out_tensors:
                assert _disjoint(ti, to), (
                    f"{cls.__name__} aliased fused W13 input and output buffers"
                )
        assert _disjoint(in_tensors[0], in_tensors[1])
        assert _disjoint(out_tensors[0], out_tensors[1])

        # Functional corruption check: overwriting fused outputs must not touch inputs.
        bufs["quanted_gate_up_input"].view(torch.uint8).fill_(0x5A)
        bufs["w13_group_scales"].fill_(0x12345678)
        bufs["quanted_down_input"].view(torch.uint8).fill_(0xA5)
        bufs["w2_group_scales"].fill_(0x76543210)
        assert bool((bufs["quanted_gate_up_input"].view(torch.uint8) == 0x5A).all())
        assert bool((bufs["w13_group_scales"] == 0x12345678).all())


def test_sm120_block2c_gates_bm16_to_gt_18_experts(monkeypatch):
    """Block 2c must skip (16, 256, 64) for E <= 18 so multi-node EP24/EP28
    decode (5 <= E <= 8) never disables Stream-K on bm=16, while preserving
    num_stages=6 upgrade for E > 18 (e.g., single-node EP8 / 5P EP4)."""
    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "all")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")

    bm16_cfg = {
        "block_shape": (16, 256, 64),
        "warp_shape": (16, 32, 64),
        "num_stages": 4,
        "use_warp_spec": True,
        "use_stream_k": True,
        "use_tma": True,
    }

    def _run(num_experts: int) -> dict:
        lc = SimpleNamespace(
            num_experts=num_experts,
            shape_n=4096,
            shape_k=5120,
            a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
            b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
            weight_nbytes=1_000_000_000,
        )
        raw = [[0, 128, dict(bm16_cfg)]]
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
            mock.patch(
                "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe."
                "_validate_sm120_mxfp8_mxfp4_cfg",
                return_value=True,
            ),
        ):
            refined = _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
                lc,
                raw,
                gemm_type=_FakeGemmType.GROUPED_MASKED,
                use_f16_accum=False,
                use_batch_invariant=False,
            )
        return _lookup(refined, 64)

    # Multi-node EP24/EP28 decode (E=8): (16, 256, 64) keeps Stream-K ON & stg=4
    cfg_e8 = _run(8)
    assert cfg_e8["block_shape"] == (16, 256, 64)
    assert cfg_e8["use_stream_k"] is True
    assert cfg_e8["num_stages"] == 4

    # Single-node EP8 / 5P EP4 (E=48): (16, 256, 64) still gets stg=6 upgrade
    cfg_e48 = _run(48)
    assert cfg_e48["block_shape"] == (16, 256, 64)
    assert cfg_e48["use_stream_k"] is True
    assert cfg_e48["num_stages"] == 6


def test_sm120_indexed_w2_exact_pad_k288_selects_2cta(monkeypatch):
    """Exact-K W2 (`K=288`, `VLLM_HUMMING_W2_EXACT_PAD_K=1`) must select the
    2-CTA/SM `w2_bn128_wn16_c2_s4` candidate via `_select_indexed_multi_cta_candidate`
    and pass `_validate_sm120_mxfp8_mxfp4_cfg` while preserving raw/flat/off guards."""
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as fhm

    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(fhm._hm, "GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        fhm._hm,
        "estimate_smem_size_layer",
        lambda *a, **kw: 40_000,
        raising=False,
    )
    monkeypatch.setattr(
        fhm._hm,
        "TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
        raising=False,
    )
    monkeypatch.setattr(
        fhm._hm,
        "get_register_budget_error",
        lambda *a, **kw: None,
        raising=False,
    )
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W2_2CTA", "auto")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_PROFILE", "")

    tma_base = {
        "mma_type": "mxmma",
        "block_shape": (16, 128, 64),
        "warp_shape": (16, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_tma": True,
        "use_tma_a": False,
        "use_tma_b": True,
        "use_tma_c": False,
        "use_tma_as": False,
        "use_tma_as2": False,
        "use_warp_spec": False,
        "use_stream_k": False,
        "output_chunk_rows": 0,
    }

    def _w2_lc(
        shape_k: int = 288,
        *,
        use_raw_weight: bool = False,
        use_flat_weight: bool = False,
    ):
        return SimpleNamespace(
            num_experts=256,
            shape_n=5120,
            shape_k=shape_k,
            a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
            b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
            weight_nbytes=1_000_000_000,
            use_raw_weight=use_raw_weight,
            use_flat_weight=use_flat_weight,
        )

    # 1. Exact K=288 with VLLM_HUMMING_W2_EXACT_PAD_K=1 -> w2_bn128_wn16_c2_s4.
    monkeypatch.setenv("VLLM_HUMMING_W2_EXACT_PAD_K", "1")
    lc_288 = _w2_lc(288)
    cand = _select_indexed_multi_cta_candidate(
        lc_288,
        _FakeGemmType.INDEXED,
        tma_base,
        bm=16,
        bn=128,
        shape_n=5120,
        shape_k=288,
        disable_sk=True,
    )
    assert cand is not None
    assert cand["block_shape"] == (16, 128, 64)
    assert cand["warp_shape"] == (16, 16, 64)
    assert cand["num_ctas_per_sm"] == 2
    assert cand["num_stages"] == 4
    assert cand["use_tma_b"] is True
    assert cand["use_stream_k"] is False
    assert _validate_sm120_mxfp8_mxfp4_cfg(lc_288, _FakeGemmType.INDEXED, cand)

    # End-to-end refinement picks the 2-CTA/SM candidate on high-tile interval.
    with (
        mock.patch.object(fhm, "has_humming", return_value=True),
        mock.patch.object(fhm.current_platform, "is_cuda", return_value=True),
        mock.patch.object(
            fhm.current_platform,
            "is_device_capability_family",
            side_effect=lambda fam: fam == 120,
        ),
    ):
        refined = _refine_sm120_indexed_mxfp8_mxfp4_tuning_config(
            lc_288,
            [[0, 1024, dict(tma_base)]],
            gemm_type=_FakeGemmType.INDEXED,
            use_f16_accum=False,
            use_batch_invariant=False,
            num_sms=188,
        )
    hi_cfg = _lookup(refined, 512)
    assert hi_cfg["block_shape"] == (16, 128, 64)
    assert hi_cfg["warp_shape"] == (16, 16, 64)
    assert hi_cfg["num_ctas_per_sm"] == 2
    assert hi_cfg["num_stages"] == 4

    # 2. Ceiling stage bound: K=160 -> ceil(160/64) = 3 stages (not floor 2).
    cand_160 = _select_indexed_multi_cta_candidate(
        _w2_lc(160),
        _FakeGemmType.INDEXED,
        tma_base,
        bm=16,
        bn=128,
        shape_n=5120,
        shape_k=160,
        disable_sk=True,
    )
    assert cand_160 is not None
    assert cand_160["num_stages"] == 3
    assert cand_160["num_ctas_per_sm"] == 2

    # 3. Guards: raw/flat weights, PAD_N=128 (K=384), and env=0 must NOT match.
    for lc_bad in (
        _w2_lc(288, use_raw_weight=True),
        _w2_lc(288, use_flat_weight=True),
        _w2_lc(384),
    ):
        assert (
            _select_indexed_multi_cta_candidate(
                lc_bad,
                _FakeGemmType.INDEXED,
                tma_base,
                bm=16,
                bn=128,
                shape_n=5120,
                shape_k=lc_bad.shape_k,
                disable_sk=True,
            )
            is None
        )

    monkeypatch.setenv("VLLM_HUMMING_W2_EXACT_PAD_K", "0")
    assert (
        _select_indexed_multi_cta_candidate(
            lc_288,
            _FakeGemmType.INDEXED,
            tma_base,
            bm=16,
            bn=128,
            shape_n=5120,
            shape_k=288,
            disable_sk=True,
        )
        is None
    )
    assert not _validate_sm120_mxfp8_mxfp4_cfg(lc_288, _FakeGemmType.INDEXED, cand)


@pytest.mark.parametrize(
    "n,k,block,expected",
    [
        (576, 5120, (64, 64, 128), (16, 64, 128)),
        (5120, 288, (80, 256, 64), (16, 128, 64)),
    ],
)
def test_indexed_prefill_large_tiles(monkeypatch, n, k, block, expected):
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as fhm

    monkeypatch.setitem(vars(fhm._hm), "GemmType", _FakeGemmType)
    monkeypatch.setattr(fhm, "has_humming", lambda: True)
    monkeypatch.setattr(fhm.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        fhm.current_platform, "is_device_capability_family", lambda x: x == 120
    )
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W2_2CTA", "auto")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M", "768")
    monkeypatch.setenv("VLLM_HUMMING_W2_EXACT_PAD_K", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_PROFILE", "")
    layer = _make_layer_config(num_experts=384, a_bits=8, shape_n=n, shape_k=k)
    layer.b_dtype.is_floating_point_type = True
    tile = dict(
        mma_type="mxmma", block_shape=block, warp_shape=(block[0], 32, block[2])
    )

    def refine(allowed):
        monkeypatch.setattr(fhm, "_validate_sm120_mxfp8_mxfp4_cfg", lambda *_: allowed)
        return _refine_sm120_indexed_mxfp8_mxfp4_tuning_config(
            layer,
            [[0, 1 << 30, tile]],
            gemm_type=_FakeGemmType.INDEXED,
            use_f16_accum=False,
            use_batch_invariant=False,
            num_sms=188,
        )

    result = refine(True)
    _assert_contiguous(result)
    assert _lookup(result, 6144)["block_shape"] == block
    for m in (6145, 18432, 24576):
        cfg = _lookup(result, m)
        assert cfg["block_shape"] == expected
        assert cfg["use_tma_b"] and not cfg["use_stream_k"]
        assert not cfg["evict_weights_first"]
    assert _lookup(refine(False), 18432)["block_shape"] == block
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA", "0")
    assert _lookup(refine(True), 18432)["block_shape"] == block


@pytest.mark.parametrize("shape_k", [288, 320])
def test_sm120_indexed_w2_prefill_bm32_48_64_avoids_r255_spill(
    monkeypatch, shape_k: int
):
    """SM120 INDEXED W2 (`N=5120, K=288|320`) at `bm in (32, 48, 64)` must be
    replaced by 0-spill 2-CTA/SM `(16, 128, 64)` (`warp_shape=(16, 16, 64)`)
    with `evict_weights_first=True` for `valid_shape_m <= 16*E` and `False` above,
    while W13 at `bm >= 32` stays untouched."""
    from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe as fhm

    monkeypatch.setattr("vllm.utils.humming.GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(fhm._hm, "GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        fhm._hm, "estimate_smem_size_layer", lambda *a, **kw: 26_624, raising=False
    )
    monkeypatch.setattr(
        fhm._hm, "TuningConfig", lambda **kw: SimpleNamespace(**kw), raising=False
    )
    monkeypatch.setattr(
        fhm._hm, "get_register_budget_error", lambda *a, **kw: None, raising=False
    )
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W2_2CTA", "auto")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_PROFILE", "")
    monkeypatch.setenv("VLLM_HUMMING_W2_EXACT_PAD_K", "1" if shape_k == 288 else "0")

    lc_w2 = SimpleNamespace(
        num_experts=384,
        shape_n=5120,
        shape_k=shape_k,
        a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
        b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        weight_nbytes=1_000_000_000,
        use_raw_weight=False,
        use_flat_weight=False,
    )
    raw = [
        [0, 3000, {"mma_type": "mxmma", "block_shape": (16, 256, 64), "warp_shape": (16, 32, 64), "num_stages": 4, "num_ctas_per_sm": 1, "use_tma": False}],
        [3000, 9000, {"mma_type": "mxmma", "block_shape": (32, 256, 64), "warp_shape": (32, 32, 64), "num_stages": 4, "num_ctas_per_sm": 1, "use_tma": False}],
        [9000, 18000, {"mma_type": "mxmma", "block_shape": (48, 256, 64), "warp_shape": (48, 32, 64), "num_stages": 4, "num_ctas_per_sm": 1, "use_tma": False}],
        [18000, 1 << 30, {"mma_type": "mxmma", "block_shape": (64, 256, 64), "warp_shape": (64, 32, 64), "num_stages": 3, "num_ctas_per_sm": 1, "use_tma": False}],
    ]
    with (
        mock.patch.object(fhm, "has_humming", return_value=True),
        mock.patch.object(fhm.current_platform, "is_cuda", return_value=True),
        mock.patch.object(
            fhm.current_platform,
            "is_device_capability_family",
            side_effect=lambda fam: fam == 120,
        ),
    ):
        refined = _refine_sm120_indexed_mxfp8_mxfp4_tuning_config(
            lc_w2,
            raw,
            gemm_type=_FakeGemmType.INDEXED,
            use_f16_accum=False,
            use_batch_invariant=False,
            num_sms=188,
        )

    _assert_contiguous(refined)
    # Decode & low-prefill (<= 16 * 384 = 6144): evict_weights_first=True
    for m in (432, 3072, 6144):
        cfg = _lookup(refined, m)
        assert cfg["block_shape"] == (16, 128, 64), f"m={m}: {cfg}"
        assert cfg["warp_shape"] == (16, 16, 64)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 4
        assert cfg["evict_weights_first"] is True
    # Large prefill (> 16 * 384 = 6144): same 0-spill tile with evict=False (L2 reuse)
    for m in (6145, 12288, 24576):
        cfg = _lookup(refined, m)
        assert cfg["block_shape"] == (16, 128, 64), f"m={m}: {cfg}"
        assert cfg["warp_shape"] == (16, 16, 64)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 4
        assert cfg["evict_weights_first"] is False

    # W13 at bm=32/48 must NOT be reshaped by the W13 2-CTA selector.
    lc_w13 = SimpleNamespace(
        num_experts=384,
        shape_n=576,
        shape_k=5120,
        a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
        b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        weight_nbytes=1_000_000_000,
        use_raw_weight=False,
        use_flat_weight=False,
    )
    for bm_w13 in (32, 48):
        assert (
            _select_indexed_multi_cta_candidate(
                lc_w13,
                _FakeGemmType.INDEXED,
                raw[2][2],
                bm=bm_w13,
                bn=64,
                shape_n=576,
                shape_k=5120,
                disable_sk=True,
                hi=12288,
            )
            is None
        )
