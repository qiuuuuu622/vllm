# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Super-Patch #57:
1. Humming GROUPED_MASKED low-M narrow-BN 2-CTA/SM override
   (`VLLM_HUMMING_MASKED_LOW_M_OPT=1|bn64|bn128`, `valid_shape_m <= 192`, `E <= 64`),
   including fused W13 SiLU+MXFP8 and W2 PDL preservation (`use_tma_c=False`).
2. Track B/C TP1 `decode_gemv` 1-wave/2-wave pins for `shared_w13` `(4608, 5120, True)`
   and `shared_w2` `(5120, 2304, False)` under `VLLM_DECODE_GEMV_TP8_PINS=1`.
3. Verification that DSpark 3 draft layers
   (`VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE=auto`) already share the 1-wave
   low-M RDMA bypass at `M <= 32`.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

from tests.quantization.test_humming_moe_tuning import (
    _exact_humming_mxfp8_mxfp4_smem_bytes,
    _exact_humming_register_budget_error,
    _FakeGemmType,
)
from vllm.model_executor.kernels.linear.cute_dsl._fp8_gemv_layout import (
    GROUP,
    MAX_SPLIT_READ,
    TILE_ROWS,
    X_TILE,
    GemvConfig,
    GemvLayout,
)
from vllm.model_executor.kernels.linear.decode_gemv import SM12X_DECODE_GEMV
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    _plan_expert_pipeline_waves,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    _adapt_tuning_config_for_fused_silu_mxfp8,
    _disable_pdl_in_tuning_config,
    _humming_masked_low_m_opt_mode,
    _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config,
)

pytestmark = pytest.mark.cpu_test


def _lookup(intervals: list[list], valid_shape_m: int) -> dict:
    for lo, hi, cfg in intervals:
        if lo <= valid_shape_m < hi:
            return cfg
    raise AssertionError(f"valid_shape_m={valid_shape_m} not covered by {intervals}")


def _patch_humming_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.utils.humming as humming_utils

    monkeypatch.setitem(humming_utils.__dict__, "GemmType", _FakeGemmType)
    monkeypatch.setitem(
        humming_utils.__dict__,
        "estimate_smem_size_layer",
        _exact_humming_mxfp8_mxfp4_smem_bytes,
    )
    monkeypatch.setitem(
        humming_utils.__dict__,
        "TuningConfig",
        lambda **kw: SimpleNamespace(**kw),
    )
    monkeypatch.setitem(
        humming_utils.__dict__,
        "get_register_budget_error",
        _exact_humming_register_budget_error,
    )
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")


def _run_refine(
    *,
    num_experts: int,
    shape_n: int,
    shape_k: int,
    gemm_type: _FakeGemmType = _FakeGemmType.GROUPED_MASKED,
) -> list[list]:
    base_low = {
        "mma_type": "mxmma",
        "block_shape": (16, 256, 64),
        "warp_shape": (16, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
        "use_tma": True,
        "use_tma_c": True,
        "use_pdl": True,
        "evict_weights_first": False,
    }
    base_mid = {
        **base_low,
        "block_shape": (64, 256, 64),
        "warp_shape": (64, 32, 64),
    }
    raw: list[list] = [
        [0, 1024, dict(base_low)],
        [1024, 1 << 30, dict(base_mid)],
    ]
    lc = SimpleNamespace(
        num_experts=num_experts,
        shape_n=shape_n,
        shape_k=shape_k,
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


def test_humming_masked_low_m_opt_mode_parsing(monkeypatch):
    for raw, expected in (
        ("", "off"),
        ("0", "off"),
        ("off", "off"),
        ("false", "off"),
        ("1", "bn64"),
        ("bn64", "bn64"),
        ("BN128", "bn128"),
    ):
        monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", raw)
        assert _humming_masked_low_m_opt_mode() == expected

    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", "bn32")
    with pytest.raises(ValueError, match="VLLM_HUMMING_MASKED_LOW_M_OPT"):
        _humming_masked_low_m_opt_mode()


@pytest.mark.parametrize("num_experts", [48, 50, 64])
def test_humming_masked_low_m_opt_bn64_w13_w2_and_high_m_unchanged(
    monkeypatch, num_experts
):
    _patch_humming_sm120(monkeypatch)

    # Default OFF preserves stock (16, 256, 64) for E=48..64.
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", "0")
    off_w13 = _run_refine(num_experts=num_experts, shape_n=4608, shape_k=5120)
    assert _lookup(off_w13, 32)["block_shape"] == (16, 256, 64)
    assert _lookup(off_w13, 48)["block_shape"] == (16, 256, 64)
    assert _lookup(off_w13, 192)["block_shape"] == (16, 256, 64)

    # Opt-in bn64 ("1") enables narrow-BN 2-CTA/SM up to default MAX_M=48 only.
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", "1")
    monkeypatch.delenv("VLLM_HUMMING_MASKED_LOW_M_MAX_M", raising=False)
    w13 = _run_refine(num_experts=num_experts, shape_n=4608, shape_k=5120)
    for vm in (1, 32, 48):
        cfg = _lookup(w13, vm)
        assert cfg["block_shape"] == (16, 64, 128)
        assert cfg["warp_shape"] == (16, 16, 128)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 6
        assert cfg["use_stream_k"] is False
        assert cfg["use_warp_spec"] is False
        assert cfg["use_tma"] is True
        assert cfg["use_tma_c"] is False
        assert cfg["evict_weights_first"] is True
    # Mid/High-C (valid_shape_m >= 49, incl. C=96 72..144) is 100% untouched!
    for vm in (49, 64, 72, 144, 192, 256):
        assert _lookup(w13, vm)["block_shape"] == (16, 256, 64)

    # Fused W13 SiLU+MXFP8 keeps (16, 64, 128) c=2 stg=6 while clearing PDL/tma_c.
    fused_w13 = _adapt_tuning_config_for_fused_silu_mxfp8(w13)
    fused_cfg = _lookup(fused_w13, 48)
    assert fused_cfg["block_shape"] == (16, 64, 128)
    assert fused_cfg["num_ctas_per_sm"] == 2
    assert fused_cfg["num_stages"] == 6
    assert fused_cfg["use_stream_k"] is False
    assert fused_cfg["use_tma_c"] is False
    assert fused_cfg["use_pdl"] is False

    # W2 (N=5120, K=2304): (16, 128, 128) c=2 stg=4 use_tma_c=False -> keeps PDL!
    w2 = _run_refine(num_experts=num_experts, shape_n=5120, shape_k=2304)
    w2_pdl = _disable_pdl_in_tuning_config(w2, only_tma_c=True)
    for vm in (1, 32, 48):
        cfg = _lookup(w2_pdl, vm)
        assert cfg["block_shape"] == (16, 128, 128)
        assert cfg["warp_shape"] == (16, 32, 128)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 4
        assert cfg["use_tma_c"] is False
        assert cfg["use_pdl"] is True
    for vm in (49, 72, 144, 256):
        assert _lookup(w2, vm)["block_shape"] == (16, 256, 64)


def test_humming_masked_low_m_opt_bn128_and_gates(monkeypatch):
    _patch_humming_sm120(monkeypatch)
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", "bn128")

    # bn128 uses (16, 128, 128) c=2 stg=4 on W13 as well as W2.
    w13 = _run_refine(num_experts=50, shape_n=4608, shape_k=5120)
    cfg = _lookup(w13, 48)
    assert cfg["block_shape"] == (16, 128, 128)
    assert cfg["warp_shape"] == (16, 32, 128)
    assert cfg["num_ctas_per_sm"] == 2
    assert cfg["num_stages"] == 4
    assert cfg["use_tma_c"] is False
    assert _lookup(w13, 256)["block_shape"] == (16, 256, 64)

    # E > 64 does not apply low-M narrow-BN override.
    w13_e96 = _run_refine(num_experts=96, shape_n=4608, shape_k=5120)
    assert _lookup(w13_e96, 48)["block_shape"] == (16, 256, 64)

    # GROUPED_CONTIGUOUS (Track C HummingGroupedExperts) receives the same
    # low-M narrow-BN override for valid_shape_m <= MAX_M and stays stock above.
    gc_e48 = _run_refine(
        num_experts=48,
        shape_n=4608,
        shape_k=5120,
        gemm_type=_FakeGemmType.GROUPED_CONTIGUOUS,
    )
    assert _lookup(gc_e48, 32)["block_shape"] == (16, 128, 128)
    assert _lookup(gc_e48, 48)["block_shape"] == (16, 128, 128)
    assert _lookup(gc_e48, 49)["block_shape"] == (16, 256, 64)

    # INDEXED does not apply GROUPED_MASKED/GROUPED_CONTIGUOUS low-M override.
    idx_e48 = _run_refine(
        num_experts=48,
        shape_n=4608,
        shape_k=5120,
        gemm_type=_FakeGemmType.INDEXED,
    )
    assert _lookup(idx_e48, 48)["block_shape"] == (16, 256, 64)

    # Fallback when shape_k % 128 != 0: lo <= 32 is NOT skipped for stg=6 upgrade.
    w2_k192 = _run_refine(num_experts=48, shape_n=5120, shape_k=192)
    assert _lookup(w2_k192, 16)["block_shape"] == (16, 256, 64)
    assert _lookup(w2_k192, 16)["num_stages"] == 6

    # Custom VLLM_HUMMING_MASKED_LOW_M_MAX_M splits cleanly at MAX_M + 1.
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_MAX_M", "64")
    w13_m64 = _run_refine(num_experts=50, shape_n=4608, shape_k=5120)
    assert _lookup(w13_m64, 64)["block_shape"] == (16, 64, 128)
    assert _lookup(w13_m64, 65)["block_shape"] == (16, 256, 64)
    assert _lookup(w13_m64, 72)["block_shape"] == (16, 256, 64)

    # VLLM_HUMMING_MASKED_LOW_M_MAX_M=0 disables the narrow-BN override.
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_MAX_M", "0")
    w13_m0 = _run_refine(num_experts=50, shape_n=4608, shape_k=5120)
    assert _lookup(w13_m0, 32)["block_shape"] == (16, 256, 64)
    assert _lookup(w13_m0, 48)["block_shape"] == (16, 256, 64)

    # Multi-bucket input ([0,33), [33,65), [65,129), [129,257)): default MAX_M=48
    # splits [33,65) cleanly at cut=49 with zero leak into [49,65) or [65,129).
    monkeypatch.delenv("VLLM_HUMMING_MASKED_LOW_M_MAX_M", raising=False)
    base_cfg = {
        "mma_type": "mxmma",
        "block_shape": (16, 256, 64),
        "warp_shape": (16, 32, 64),
        "num_stages": 4,
        "num_ctas_per_sm": 1,
        "use_stream_k": True,
        "use_warp_spec": True,
        "use_tma": True,
        "use_tma_c": True,
        "use_pdl": True,
        "evict_weights_first": False,
    }
    raw_multi = [
        [0, 33, dict(base_cfg)],
        [33, 65, dict(base_cfg)],
        [65, 129, dict(base_cfg)],
        [129, 257, dict(base_cfg)],
    ]
    lc = SimpleNamespace(
        num_experts=50,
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
        refined_multi = _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
            lc,
            raw_multi,
            gemm_type=_FakeGemmType.GROUPED_MASKED,
            use_f16_accum=False,
            use_batch_invariant=False,
        )
    assert refined_multi[0][0] == 0 and refined_multi[0][1] == 49
    assert refined_multi[0][2]["block_shape"] == (16, 64, 128)
    assert refined_multi[1][0] == 49 and refined_multi[1][1] == 257
    assert refined_multi[1][2]["block_shape"] == (16, 256, 64)


def test_decode_gemv_tp1_shared_pins_and_geometry(monkeypatch):
    assert SM12X_DECODE_GEMV.max_weight_bytes == 32 << 20

    # Default OFF: TP1 shared shapes defer to model() (return None).
    monkeypatch.setenv("VLLM_DECODE_GEMV_TP8_PINS", "0")
    for n, k, gated in ((4608, 5120, True), (5120, 2304, False)):
        for rows in (1, 6, 8, 12, 16, 24):
            takes, cfg = SM12X_DECODE_GEMV.split(
                n, k, rows, gated, lambda: GemvConfig(4, 4, 2)
            )
            assert takes and cfg is None

    # Opt-in ON: TP1 shared shapes receive 1-wave/2-wave pins with zero TP8 conflict.
    monkeypatch.setenv("VLLM_DECODE_GEMV_TP8_PINS", "1")
    for rows in range(1, 9):
        takes, cfg = SM12X_DECODE_GEMV.split(
            4608, 5120, rows, True, lambda: GemvConfig(4, 4, 8)
        )
        assert takes and cfg == GemvConfig(8, 2, 10)
        takes2, cfg2 = SM12X_DECODE_GEMV.split(
            5120, 2304, rows, False, lambda: GemvConfig(4, 4, 2)
        )
        assert takes2 and cfg2 == GemvConfig(4, 4, 9)
    for rows in range(9, 17):
        takes, cfg = SM12X_DECODE_GEMV.split(
            5120, 2304, rows, False, lambda: GemvConfig(4, 4, 2)
        )
        assert takes and cfg == GemvConfig(8, 2, 9)
    for rows in range(17, 25):
        takes1, cfg1 = SM12X_DECODE_GEMV.split(
            4608, 5120, rows, True, lambda: GemvConfig(4, 4, 4)
        )
        assert takes1 and cfg1 == GemvConfig(4, 4, 5)
        takes2, cfg2 = SM12X_DECODE_GEMV.split(
            5120, 2304, rows, False, lambda: GemvConfig(4, 4, 3)
        )
        assert takes2 and cfg2 == GemvConfig(4, 2, 9)

    # Validate EVERY pin in tp8_opt_pins against exact GemvLayout & SM120 SMEM limits.
    for (n, k, gated), pins in SM12X_DECODE_GEMV.tp8_opt_pins.items():
        assert n * k <= SM12X_DECODE_GEMV.max_weight_bytes
        for pin in pins:
            cfg = pin.tactic
            assert cfg is not None
            assert (n // TILE_ROWS) % cfg.warps_n == 0
            assert (k // GROUP) % (cfg.warps_k * cfg.groups) == 0
            assert cfg.warps_n * cfg.warps_k <= 16
            if gated:
                assert cfg.warps_n % 4 == 0
            for rows in range(pin.first, pin.last + 1):
                x_tiles = (rows + X_TILE - 1) // X_TILE
                layout = GemvLayout(n, k, x_tiles, cfg, block_scales=False)
                assert layout.smem_bytes() <= 101_376
                split_read = layout.splits * layout.cta_rows * layout.x_rows * 4
                if layout.splits > 1:
                    assert split_read <= MAX_SPLIT_READ


def test_dspark_draft_expert_pipeline_auto_shares_low_m_1wave_bypass():
    """Verify DSpark 3 draft layers with DRAFT_EXPERT_PIPELINE=auto produce a
    valid 2-wave plan (entering `all2all_utils.py:956` low_m_single_wave_buffer
    allocation) and take the 1-wave bypass at M <= 32."""
    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        FlashInferRdmaPrepareAndFinalize,
    )

    # DSpark draft E=64/128 on EP8 -> E_local=8/16 -> 2-wave plan with draft_mode="auto"
    for num_experts in (64, 128):
        waves = _plan_expert_pipeline_waves(
            num_local_experts=num_experts // 8,
            num_experts=num_experts,
            world_size=8,
            experts_per_token=6,
            target_waves=2,
            draft_mode="auto",
            allow_uneven_target=False,
        )
        assert waves == (num_experts // 16, num_experts // 16)

    # Confirm `_should_use_low_m_single_wave` activates at M <= 32, off at M > 32.
    pf = object.__new__(FlashInferRdmaPrepareAndFinalize)
    pf._low_m_single_wave_buffer = SimpleNamespace()
    pf._low_m_single_wave_max_tokens = 32
    assert pf._should_use_low_m_single_wave(5) is True
    assert pf._should_use_low_m_single_wave(32) is True
    assert pf._should_use_low_m_single_wave(33) is False
