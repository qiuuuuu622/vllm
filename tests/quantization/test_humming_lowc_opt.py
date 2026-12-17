# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 Low-C (C=1, 4, 8) Engram & Humming MoE wins:
1. Engram ultra-low-M `block_r` selection (`rows<=16 -> 1`, `17<=rows<=32 -> 2`,
   `33<=rows<=256 -> 8`) + `rows==0` and override safety.
2. Track A `Humming INDEXED` low-M SM saturation (`bn=64` + Stream-K on low-M
   W13, `bn=64`/`128` on low-M W2) + prefill-only `W13_2CTA` gating.
3. Track B/C `VLLM_HUMMING_MASKED_PDL` TMA-C-safe & fused-W13-safe PDL
   dispatch + `VLLM_HUMMING_MASKED_LOW_M_OPT=bn64_all` and `mr-85` PDL audit.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
import vllm.models.deepseek_v41.common.engram as engram_mod
from tests.models.deepseek_v41.nvidia.test_mxfp4_humming_sm120 import (
    _make_batched_experts,
    _make_grouped_experts,
    _patch_sm120_humming,
)
from tests.quantization.test_humming_moe_tuning import (
    _assert_contiguous,
    _exact_humming_mxfp8_mxfp4_smem_bytes,
    _exact_humming_register_budget_error,
    _FakeGemmType,
    _lookup,
)
from vllm import envs
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import (
    fused_humming_moe as fhm,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
    HummingGroupedExperts,
    _adapt_tuning_config_for_fused_silu_mxfp8,
    _humming_masked_low_m_opt_mode,
    _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config,
    _refine_sm120_indexed_mxfp8_mxfp4_tuning_config,
    _tuning_interval_allows_pdl,
)
from vllm.models.deepseek_v41.nvidia.quantization import DeferringHummingExperts

pytestmark = pytest.mark.cpu_test


def _patch_indexed_humming_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr(fhm._hm, "GemmType", _FakeGemmType, raising=False)
    monkeypatch.setattr(
        fhm._hm,
        "estimate_smem_size_layer",
        _exact_humming_mxfp8_mxfp4_smem_bytes,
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
        _exact_humming_register_budget_error,
        raising=False,
    )


def _make_mxfp8_mxfp4_lc(
    *,
    num_experts: int = 384,
    shape_n: int = 576,
    shape_k: int = 5120,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=num_experts,
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=8),
        b_dtype=SimpleNamespace(is_floating_point_type=True, num_bits=4),
        weight_nbytes=1_000_000_000,
        use_raw_weight=False,
        use_flat_weight=False,
    )


def _run_indexed_refine(
    lc: SimpleNamespace, raw: list[list], *, num_sms: int = 188
) -> list[list]:
    with (
        mock.patch.object(fhm, "has_humming", return_value=True),
        mock.patch.object(fhm.current_platform, "is_cuda", return_value=True),
        mock.patch.object(
            fhm.current_platform,
            "is_device_capability_family",
            side_effect=lambda fam: fam == 120,
        ),
    ):
        return _refine_sm120_indexed_mxfp8_mxfp4_tuning_config(
            lc,
            raw,
            gemm_type=_FakeGemmType.INDEXED,
            use_f16_accum=False,
            use_batch_invariant=False,
            num_sms=num_sms,
        )


# ---------------------------------------------------------------------------
# 1. Engram Low-M PCIe MLP (`block_r = 1 / 2 / 8`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (0, (0, 1, 4)),
        (1, (1, 1, 4)),
        (6, (6, 1, 4)),
        (16, (16, 1, 4)),
        (17, (9, 2, 4)),
        (24, (12, 2, 4)),
        (32, (16, 2, 4)),
        (33, (5, 8, 4)),
        (64, (8, 8, 4)),
        (256, (16, 8, 4)),
        (512, (8, 16, 4)),
        (2048, (8, 32, 8)),
    ],
)
def test_engram_ultra_low_m_block_r_selection(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    expected: tuple[int, int, int],
) -> None:
    """SM120 background host-offload Engram lookups use block_r=1 (rows<=16),
    block_r=2 (17<=rows<=32), and block_r=8 (33<=rows<=256) with cap>=16."""
    monkeypatch.setattr(
        engram_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_rocm=lambda: False,
            is_device_capability_family=lambda fam, *_a: fam == 120,
        ),
    )
    monkeypatch.setattr(engram_mod, "_is_multinode_distributed", lambda: False)
    monkeypatch.delenv("VLLM_ENGRAM_PREFETCH_MAX_CTAS", raising=False)
    monkeypatch.setenv("VLLM_ENGRAM_PREFETCH_BLOCK_R", "auto")
    monkeypatch.setenv("VLLM_ENGRAM_LOW_M_MLP_OPT", "1")

    got = engram_mod._engram_lookup_launch_config(
        rows=rows, num_sms=188, cpu_offload=True, background=True
    )
    assert got == expected
    assert got[0] <= 16


# ---------------------------------------------------------------------------
# 2. Track A `Humming INDEXED` Low-M Saturation + Prefill-Only W13 2-CTA
# ---------------------------------------------------------------------------


def test_sm120_indexed_low_m_w13_bn64_streamk_and_prefill_only_2cta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`VLLM_HUMMING_INDEXED_LOW_M_OPT=1` saturates low-M (`<=48`) INDEXED W13
    with `bn=64`, `num_ctas_per_sm=1`, and `use_stream_k=True`, disables W13
    2-CTA across decode (`<768`), and preserves W13 2-CTA for prefill (`>=768`)."""
    _patch_indexed_humming_sm120(monkeypatch)
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W2_2CTA", "auto")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_PROFILE", "")
    monkeypatch.delenv("VLLM_HUMMING_INDEXED_LOW_M_MAX_M", raising=False)
    monkeypatch.delenv("VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M", raising=False)

    # Case A: PAD_N=128 W13 (N=640, K=5120, stock bn=128)
    lc_640 = _make_mxfp8_mxfp4_lc(num_experts=384, shape_n=640, shape_k=5120)
    raw_640 = [
        [
            0,
            3072,
            {
                "mma_type": "mxmma",
                "block_shape": (16, 128, 128),
                "warp_shape": (16, 32, 128),
                "num_stages": 4,
                "num_ctas_per_sm": 1,
                "use_tma": False,
                "use_stream_k": False,
            },
        ],
        [
            3072,
            1 << 30,
            {
                "mma_type": "mxmma",
                "block_shape": (32, 128, 128),
                "warp_shape": (32, 32, 128),
                "num_stages": 4,
                "num_ctas_per_sm": 1,
                "use_tma": False,
                "use_stream_k": False,
            },
        ],
    ]

    # Default OFF keeps legacy all-M W13 2-CTA once past Stream-K cut (82).
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_LOW_M_OPT", "0")
    off_640 = _run_indexed_refine(lc_640, raw_640)
    assert _lookup(off_640, 36)["block_shape"] == (16, 128, 128)
    assert _lookup(off_640, 288)["num_ctas_per_sm"] == 2

    # Opt-in ON: low-M (<=48) gets bn=64, ctas=1, Stream-K=True; mid decode
    # (49..767) keeps ctas=1 (no W13 2-CTA regression); prefill (>=768) keeps 2-CTA.
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_LOW_M_OPT", "1")
    opt_640 = _run_indexed_refine(lc_640, raw_640)
    _assert_contiguous(opt_640)
    for vm in (6, 24, 36, 48):
        cfg = _lookup(opt_640, vm)
        assert cfg["block_shape"] == (16, 64, 128)
        assert cfg["warp_shape"] == (16, 16, 128)
        assert cfg["num_ctas_per_sm"] == 1
        assert cfg["use_stream_k"] is True
        assert cfg["use_tma_b"] is True
        assert cfg["evict_weights_first"] is True
    for vm in (49, 144, 288, 767):
        cfg = _lookup(opt_640, vm)
        assert cfg["num_ctas_per_sm"] == 1
    for vm in (768, 1536, 3072):
        cfg = _lookup(opt_640, vm)
        assert cfg["block_shape"] == (16, 128, 128)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["use_stream_k"] is False

    # Fused W13 SiLU+MXFP8 preserves bn=64 ctas=1 while clearing Stream-K & PDL.
    fused_640 = _adapt_tuning_config_for_fused_silu_mxfp8(opt_640)
    fcfg = _lookup(fused_640, 48)
    assert fcfg["block_shape"] == (16, 64, 128)
    assert fcfg["num_ctas_per_sm"] == 1
    assert fcfg["use_stream_k"] is False
    assert fcfg["use_pdl"] is False

    # Case B: PAD_N=64 W13 (N=576, K=5120, stock bn=64 bk=512 ctas=1)
    lc_576 = _make_mxfp8_mxfp4_lc(num_experts=384, shape_n=576, shape_k=5120)
    raw_576 = [
        [
            0,
            3072,
            {
                "mma_type": "mxmma",
                "block_shape": (16, 64, 512),
                "warp_shape": (16, 64, 128),
                "num_stages": 3,
                "num_ctas_per_sm": 1,
                "use_tma": False,
                "use_stream_k": False,
            },
        ],
        [
            3072,
            1 << 30,
            {
                "mma_type": "mxmma",
                "block_shape": (32, 64, 128),
                "warp_shape": (32, 32, 128),
                "num_stages": 4,
                "num_ctas_per_sm": 1,
                "use_tma": False,
                "use_stream_k": False,
            },
        ],
    ]
    opt_576 = _run_indexed_refine(lc_576, raw_576)
    _assert_contiguous(opt_576)
    # Valid_shape_m=44..48 stays Stream-K=True & ctas=1 (not prematurely cut at 44).
    for vm in (6, 36, 44, 48):
        cfg = _lookup(opt_576, vm)
        assert cfg["block_shape"] == (16, 64, 512)
        assert cfg["num_ctas_per_sm"] == 1
        assert cfg["use_stream_k"] is True
    # Mid decode (49..767) keeps 1-CTA bk512 (D20 96.5% BW roof).
    for vm in (49, 288, 512, 767):
        cfg = _lookup(opt_576, vm)
        assert cfg["block_shape"] == (16, 64, 512)
        assert cfg["num_ctas_per_sm"] == 1
        assert cfg["use_stream_k"] is False
    # Prefill (>=768) engages W13 2-CTA bk128_c2_s6.
    for vm in (768, 1536, 3072):
        cfg = _lookup(opt_576, vm)
        assert cfg["block_shape"] == (16, 64, 128)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 6

    # Explicit VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M works even with LOW_M_OPT=0.
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_LOW_M_OPT", "0")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M", "1024")
    minm_576 = _run_indexed_refine(lc_576, raw_576)
    assert _lookup(minm_576, 768)["num_ctas_per_sm"] == 1
    assert _lookup(minm_576, 1024)["num_ctas_per_sm"] == 2


@pytest.mark.parametrize("shape_k", [288, 320])
def test_sm120_indexed_low_m_w2_saturates_m1_and_aligns_bm16(
    monkeypatch: pytest.MonkeyPatch, shape_k: int
) -> None:
    """`VLLM_HUMMING_INDEXED_LOW_M_OPT=1` saturates ultra-low-M W2 (`M=1`,
    `valid_shape_m<=10`) with verified `bn=64`, closes the `11..19` underfill
    gap with `w2_bn128_wn16_c2_s4`, and preserves `bm=16` alignment & prefill."""
    _patch_indexed_humming_sm120(monkeypatch)
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W13_2CTA", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_W2_2CTA", "auto")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_LOW_M_OPT", "1")
    monkeypatch.setenv("VLLM_HUMMING_INDEXED_PROFILE", "")
    monkeypatch.setenv("VLLM_HUMMING_W2_EXACT_PAD_K", "1" if shape_k == 288 else "0")

    lc_w2 = _make_mxfp8_mxfp4_lc(num_experts=384, shape_n=5120, shape_k=shape_k)
    raw_w2 = [
        [
            0,
            3000,
            {
                "mma_type": "mxmma",
                "block_shape": (16, 256, 64),
                "warp_shape": (16, 32, 64),
                "num_stages": 4,
                "num_ctas_per_sm": 1,
                "use_tma": False,
            },
        ],
        [
            3000,
            1 << 30,
            {
                "mma_type": "mxmma",
                "block_shape": (48, 256, 64),
                "warp_shape": (48, 32, 64),
                "num_stages": 4,
                "num_ctas_per_sm": 1,
                "use_tma": False,
            },
        ],
    ]
    refined = _run_indexed_refine(lc_w2, raw_w2)
    _assert_contiguous(refined)

    # M=1 (6..8 routed tokens): bn=64 (80 N-tiles -> 480+ CTAs), bm=16 aligned.
    for vm in (1, 6, 8, 10):
        cfg = _lookup(refined, vm)
        assert cfg["block_shape"] == (16, 64, 64)
        assert cfg["warp_shape"] == (16, 16, 64)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 4
        assert cfg["evict_weights_first"] is True

    # 11..6144 (incl. 11..19 gap): w2_bn128_wn16_c2_s4, evict=True.
    for vm in (11, 16, 18, 36, 48, 512, 6144):
        cfg = _lookup(refined, vm)
        assert cfg["block_shape"] == (16, 128, 64)
        assert cfg["warp_shape"] == (16, 16, 64)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["evict_weights_first"] is True

    # Prefill (> 6144): 0-spill w2_bn128_wn16_c2_s4 with evict=False.
    for vm in (6145, 12288):
        cfg = _lookup(refined, vm)
        assert cfg["block_shape"] == (16, 128, 64)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["evict_weights_first"] is False


# ---------------------------------------------------------------------------
# 3. Humming MoE PDL (`mr-85`) Audit & `VLLM_HUMMING_MASKED_PDL` Safety Guards
# ---------------------------------------------------------------------------


def test_humming_moe_pdl_audit_and_masked_pdl_safety_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify:
    - DeferringHummingExperts (Track A) already has use_pdl=True.
    - BatchedHummingGroupedExperts & HummingGroupedExperts default use_pdl=None.
    - VLLM_HUMMING_MASKED_PDL=1 enables use_pdl=True on monolithic W2 ONLY when
      the active interval has use_tma_c=False (and on process_input("w2")),
      while strictly forcing use_pdl=False on TMA-C intervals, 2-wave slices,
      and fused W13."""
    assert DeferringHummingExperts.use_pdl is True
    assert BatchedHummingGroupedExperts.use_pdl is None
    assert HummingGroupedExperts.use_pdl is None

    # Interval helper respects both use_tma_c and use_pdl flags.
    tc = [
        [0, 48, {"use_tma": True, "use_tma_c": False, "use_pdl": True}],
        [48, 256, {"use_tma": True, "use_tma_c": True, "use_pdl": True}],
        [256, 1024, {"use_tma": True, "use_tma_c": False, "use_pdl": False}],
    ]
    assert _tuning_interval_allows_pdl(tc, 6) is True
    assert _tuning_interval_allows_pdl(tc, 48) is True
    assert _tuning_interval_allows_pdl(tc, 49) is False
    assert _tuning_interval_allows_pdl(tc, 128) is False
    assert _tuning_interval_allows_pdl(tc, 512) is False

    # Exercise BatchedHummingGroupedExperts._apply_experts under MASKED_PDL=1.
    _patch_sm120_humming(monkeypatch)
    import vllm.utils.humming as humming_utils

    monkeypatch.setitem(
        humming_utils.__dict__,
        "get_heuristics_config",
        lambda **_kw: [list(row) for row in tc],
    )
    monkeypatch.setattr(
        fhm, "_refine_sm120_w4a16_tuning_config", lambda _lc, cfg, **_kw: cfg
    )
    monkeypatch.setenv("VLLM_HUMMING_MASKED_PDL", "1")
    experts = _make_batched_experts()
    experts._device_l2_and_sms = lambda: (96 * 1024 * 1024, 188)  # type: ignore[method-assign]
    experts.use_pdl = None
    experts.w2_tuning_config = tc
    experts._w13_fused_silu_mxfp8 = False
    experts._w13_fused_can_bypass = False
    experts.w13_unfused_tuning_config = tc
    experts.w13_unfused_tuning_config_str = "[]"
    experts.w13_fused_tuning_config = tc
    experts.w13_fused_tuning_config_str = "[]"
    experts.w2_tuning_config_str = "[]"
    experts._sliced_tuning_config_strs = {}
    experts._sliced_humming_configs = {}

    fwd_calls: list[tuple[str, dict[str, Any]]] = []
    proc_pdl_calls: list[tuple[str, bool | None]] = []

    def _spy_fwd(sub: str, **kw: Any):
        fwd_calls.append((sub, kw))

    def _spy_proc(sub: str, **kw: Any):
        proc_pdl_calls.append((sub, kw.get("use_pdl")))
        return kw["quanted_input"], kw.get("group_scales"), None

    experts.humming_forward = _spy_fwd  # type: ignore[method-assign]
    experts.process_input = _spy_proc  # type: ignore[method-assign]

    num_experts, rows, hidden = 4, 8, 256
    ws1_s, ws2_s, out_s = experts._workspace_shapes(rows, 2, MoEActivation.SILU)
    a1q = torch.zeros((num_experts, rows, hidden), dtype=torch.float8_e4m3fn)
    a1q_scale = torch.zeros(
        (num_experts, rows, hidden // 32), dtype=torch.uint8
    )
    meta = mk.ExpertTokensMetadata(
        expert_num_tokens=torch.tensor([2, 0, 1, 0], dtype=torch.int32),
        expert_num_tokens_cpu=None,
    )

    def _run_batched(vm: int, *, expert_slice: tuple[int, int] | None = None):
        fwd_calls.clear()
        proc_pdl_calls.clear()
        experts.estimate_local_valid_shape_m = (  # type: ignore[method-assign]
            lambda topk_ids, num_experts=None, _vm=vm: _vm
        )
        if expert_slice is None:
            w_inp = a1q
            w_sc = a1q_scale
            w_out = torch.empty(out_s, dtype=torch.bfloat16)
            w1, w2 = torch.empty((4, 1)), torch.empty((4, 1))
            m = meta
        else:
            s, e = expert_slice
            n_sl = e - s
            w_inp = a1q[:n_sl]
            w_sc = a1q_scale[:n_sl]
            w_out = torch.empty((n_sl, rows, hidden), dtype=torch.bfloat16)
            w1, w2 = torch.empty((4, 1)), torch.empty((4, 1))
            m = mk.ExpertTokensMetadata(
                expert_num_tokens=meta.expert_num_tokens[:n_sl],
                expert_num_tokens_cpu=None,
            )
        experts._apply_experts(
            output=w_out,
            hidden_states=w_inp,
            w1=w1,
            w2=w2,
            topk_ids=torch.zeros((rows, 2), dtype=torch.int32),
            activation=MoEActivation.SILU,
            a1q_scale=w_sc,
            workspace13=torch.empty(ws1_s, dtype=torch.bfloat16),
            workspace2=torch.empty(ws2_s, dtype=torch.bfloat16),
            expert_tokens_meta=m,
            apply_router_weight_on_input=False,
            expert_slice=expert_slice,
        )

    # 1) Low-M non-TMA-C monolithic: w2 gets use_pdl=True, process_input("w2") True.
    _run_batched(24)
    assert fwd_calls[1][0] == "w2"
    assert fwd_calls[1][1]["use_pdl"] is True
    assert ("w2", True) in proc_pdl_calls

    # 2) Mid-M TMA-C monolithic: w2 strictly forced use_pdl=False (both kwarg & JSON)!
    _run_batched(128)
    assert fwd_calls[1][0] == "w2"
    assert fwd_calls[1][1]["use_pdl"] is False
    mono_w2_tc = json.loads(fwd_calls[1][1]["tuning_config"])
    assert mono_w2_tc[0][2]["use_pdl"] is True
    assert mono_w2_tc[1][2]["use_pdl"] is False

    # 3) 2-wave sliced launch even at low-M: NEVER enables PDL (kwarg OR JSON)!
    _run_batched(24, expert_slice=(0, 2))
    assert fwd_calls[1][0] == "w2"
    assert "use_pdl" not in fwd_calls[1][1]  # humming_forward forces False on slice
    assert ("w2", None) in proc_pdl_calls
    for _, sub_kw in fwd_calls:
        sliced_tc = json.loads(sub_kw["tuning_config"])
        assert all(row[2]["use_pdl"] is False for row in sliced_tc)

    # 4) Fused W13 strictly forces use_pdl=False on W13 while W2 keeps safe PDL.
    experts._w13_fused_silu_mxfp8 = True
    experts._w13_fused_activation = MoEActivation.SILU
    experts._w13_fused_compute_config_str = "{}"
    _run_batched(24)
    assert fwd_calls[0][0] == "w13" and fwd_calls[0][1]["use_pdl"] is False
    assert fwd_calls[1][0] == "w2" and fwd_calls[1][1]["use_pdl"] is True

    # 5) HummingGroupedExperts (Track C): safe W2 PDL on non-TMA-C, False on TMA-C.
    grouped = _make_grouped_experts(hidden_dim=256, intermediate_dim=128, num_experts=4)
    grouped.use_pdl = None
    grouped.w2_tuning_config = tc
    assert grouped._resolve_masked_w2_pdl(24) is True
    assert grouped._resolve_masked_w2_pdl(128) is False
    monkeypatch.setenv("VLLM_HUMMING_MASKED_PDL", "0")
    assert grouped._resolve_masked_w2_pdl(24) is None


def test_masked_low_m_opt_bn64_all_for_w13_and_w2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`VLLM_HUMMING_MASKED_LOW_M_OPT=bn64_all` uses `(16, 64, 128) c=2 stg=6`
    with `use_tma_c=False, use_pdl=True` on BOTH W13 and W2 for E=50."""
    _patch_indexed_humming_sm120(monkeypatch)
    monkeypatch.setenv("VLLM_HUMMING_SM120_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_TUNE", "1")
    monkeypatch.setenv("VLLM_HUMMING_MASKED_LOW_M_OPT", "bn64_all")
    assert _humming_masked_low_m_opt_mode() == "bn64_all"

    base = {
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
    for gt in (_FakeGemmType.GROUPED_MASKED, _FakeGemmType.GROUPED_CONTIGUOUS):
        lc_w2 = _make_mxfp8_mxfp4_lc(num_experts=50, shape_n=5120, shape_k=2304)
        with (
            mock.patch.object(fhm, "has_humming", return_value=True),
            mock.patch.object(fhm.current_platform, "is_cuda", return_value=True),
            mock.patch.object(
                fhm.current_platform,
                "is_device_capability_family",
                side_effect=lambda fam: fam == 120,
            ),
        ):
            ref = _refine_sm120_grouped_masked_mxfp8_mxfp4_tuning_config(
                lc_w2,
                [[0, 1024, dict(base)]],
                gemm_type=gt,
                use_f16_accum=False,
                use_batch_invariant=False,
            )
        cfg = _lookup(ref, 24)
        assert cfg["block_shape"] == (16, 64, 128)
        assert cfg["warp_shape"] == (16, 16, 128)
        assert cfg["num_ctas_per_sm"] == 2
        assert cfg["num_stages"] == 6
        assert cfg["use_tma_c"] is False
        assert cfg["use_pdl"] is True
        assert _lookup(ref, 64)["block_shape"] == (16, 256, 64)


def test_new_lowc_envs_registered_in_compile_factors() -> None:
    for name in (
        "VLLM_HUMMING_INDEXED_LOW_M_OPT",
        "VLLM_HUMMING_INDEXED_LOW_M_MAX_M",
        "VLLM_HUMMING_INDEXED_W13_2CTA_MIN_M",
        "VLLM_HUMMING_MASKED_PDL",
    ):
        assert name in envs.environment_variables
        assert name in COMPILE_FACTORS
