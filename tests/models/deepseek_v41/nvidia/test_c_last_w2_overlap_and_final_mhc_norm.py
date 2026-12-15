# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for D28-B (engine/vllm#23): SM120 P+D Optimizations.

Covers:
1. Env var registration (`VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS`,
   `VLLM_DSV41_FUSED_FINAL_MHC_NORM`) in `vllm/envs.py` & `envs_compile_factors.py`
   with default-OFF zero-behavior-change semantics.
2. Decode W2 combine tail overlap with Disjoint Comm GreenCtx
   (`VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS=1` + `VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS>0`):
   - `C(last)` runs on primary-context `c_last_stream` while `DISJOINT_COMM_GREEN_CTX=1`
     stays intact for W0/W1 (`C0` on `comb`, `C1` on `disp`, `C2` on `c_last`).
   - `shared_experts.w2` overlaps concurrently on `compute_stream` or `moe_stream`.
   - Exact event synchronization (`_ev_wave_c[0..2]`, `_ev_shared_w2_done`),
     chained mode (`UNCHAIN_COMBINE=0`), deferred QKV combine, non-GreenCtx
     prev-wave sync, CUDA Graph zero dynamic alloc, numerical parity, and
     complete safe fallback matrix.
   - `all2all_utils.py` `full_sms` override gating.
3. Decode `B=72/80` (`max_num_seqs > 64`) perf cliff fix in `fused_markov.py`:
   - `_sm120_fused_markov_tile_config` keeps `grid_m == 1` up to `num_reqs = 128`
     via `BLOCK_M=64, M_SUBS=2` (L1 `w2` reuse, SM120 zero-spill `REG:206 STACK:0`)
     in both `nvidia/ops/fused_markov.py` and `v1/.../dspark/fused_markov.py`.
   - `FusedMarkovSampler.__call__` launches `(sm120_num_blocks, 1)` with
     `M_SUBS=2` at `num_reqs in (72, 80, 128)` and `(sm120_num_blocks, 2)` at `130`.
   - Sub-tile indexing equivalence vs PyTorch BF16 reference across `B=72, 80, 128, 130`.
4. Target + DSpark final `mhc_post + hc_collapse + self.norm` fusion
   (`VLLM_DSV41_FUSED_FINAL_MHC_NORM=1`):
   - `supports_sm120_mhc_post_collapse_norm_final` gating matrix.
   - Target `DeepseekV4Model._collapse` + `_can_fuse_final_mhc_norm` (fused 2D
     output + optional aux, safe fallback on non-last PP / `_mtp_hidden_buffer` / OFF).
   - DSpark `DSparkDeepseekV4Model` + `DSparkDeepseekV4ForCausalLM.compute_logits` /
     `compute_logits_local` static post-norm contract when `use_confidence_head=False`,
     safe fallback when `use_confidence_head=True` or flag OFF.
   - BF16 reference parity (CPU + optional SM120 CUDA test).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from tests.models.deepseek_v41.nvidia.test_split_shared_experts_overlap import (
    _as_cuda_like,
    _build_mock_pipeline,
    _make_shared_experts_wrapper,
    _SplitTrackingMLP,
)
from vllm import envs
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.envs_compile_factors import COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    flashinfer_rdma as rdma_mod,
)
from vllm.model_executor.layers.layernorm import RMSNorm

_REPO_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def _vllm_config_ctx():
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


# ---------------------------------------------------------------------------
# 1. Env var registration & compile factors
# ---------------------------------------------------------------------------


def test_env_vars_registered_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_src = (_REPO_ROOT / "vllm" / "envs.py").read_text(encoding="utf-8")
    assert '"VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS"' in envs_src
    assert '"VLLM_DSV41_FUSED_FINAL_MHC_NORM"' in envs_src
    assert "VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS" in COMPILE_FACTORS
    assert "VLLM_DSV41_FUSED_FINAL_MHC_NORM" in COMPILE_FACTORS

    monkeypatch.delenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", raising=False)
    monkeypatch.delenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", raising=False)
    assert envs.VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS == 0
    assert envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM is False

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "64")
    assert envs.VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS == 64
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "-8")
    assert envs.VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS == 0

    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", truthy)
        assert envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM is True
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", falsy)
        assert envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM is False


# ---------------------------------------------------------------------------
# 2. Decode W2 Combine Tail Overlap with Disjoint GreenCtx
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split_sms", [64, 80])
@pytest.mark.parametrize("c_last_mode", ["auto", "primary", "comm"])
def test_3wave_disjoint_greenctx_c_last_split_overlap_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    split_sms: int,
    c_last_mode: str,
) -> None:
    """With DISJOINT_COMM_GREEN_CTX=1 (`comm_disjoint=True`), setting
    VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS=1 + VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS=64/80
    keeps C0 on comb and C1 on disp, runs C2 on primary `c_last_stream` (NOT
    moe_stream), overlaps shared_experts.w2 on compute_stream, and produces
    exact numerical equivalence to baseline."""
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        hidden_size=4096,
        num_tokens=8,
        comb_sms=16,
        last_comb_sms=split_sms,
        comm_green_sms=32,
        moe_green_sms=156,
        comm_disjoint=True,
        unchain_mode="auto",
        d0_before_shared_mode="off",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", c_last_mode)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")

    torch.manual_seed(2801)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    topk_ids = torch.zeros((8, 2), dtype=torch.int32)
    topk_w = torch.ones((8, 2), dtype=torch.float32)

    # Baseline (VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS=0 -> disjoint falls back to unsplit full shared).
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "0")
    mlp_base = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se_base = _make_shared_experts_wrapper(mlp_base)
    out_base = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se_base,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )
    assert mlp_base.full_calls == 1
    assert mlp_base.w13_calls == 0 and mlp_base.w2_calls == 0

    # D28-B active: VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS = 64 / 80
    env.timeline.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", str(split_sms))
    mlp_split = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se_split = _make_shared_experts_wrapper(mlp_split)
    out_split = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=topk_w,
        topk_ids=topk_ids,
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se_split,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )

    assert mlp_split.full_calls == 0
    assert mlp_split.w13_calls == 1
    assert mlp_split.w2_calls == 1
    assert se_split.pop_ready_output() is None

    tl = env.timeline
    # W0/W1 stay on disjoint comm GreenCtx streams (C0 on comb, C1 on disp).
    assert ("comb", "C0:acc=0") in tl
    assert ("disp", "C1:acc=0") in tl
    # W2 tail combine runs on primary `c_last` stream (NOT moe_stream or disp).
    c2_idx = tl.index(("c_last", "C2:acc=0"))
    assert ("moe", "C2:acc=0") not in tl
    assert ("disp", "C2:acc=0") not in tl
    # C2 waits on m2 and does NOT serialize behind c0/c1 since moe_green_sms=156 >= split_sms.
    assert tl.index(("c_last", "wait:m2")) < c2_idx
    assert ("c_last", "wait:c0") not in tl
    assert ("c_last", "wait:c1") not in tl
    # shared_experts.w2 runs concurrently on compute AFTER C2 enqueue & wait:m2,
    # and STRICTLY BEFORE compute waits on c2 -> true overlap with C2!
    comp_wait_m2 = tl.index(("compute", "wait:m2"))
    w2_idx = tl.index(("compute", "shared_w2"))
    comp_wait_c0 = tl.index(("compute", "wait:c0"))
    comp_wait_c1 = tl.index(("compute", "wait:c1"))
    comp_wait_c2 = tl.index(("compute", "wait:c2"))
    merge_idx = tl.index(("compute", "add_merge:3"))
    assert c2_idx < comp_wait_m2 < w2_idx < comp_wait_c2 < merge_idx
    assert comp_wait_c0 < merge_idx and comp_wait_c1 < merge_idx

    # Exact FP32-accumulated BF16 parity.
    shared_ref = mlp_split.forward_down_proj(mlp_split.forward_gate_up_act(a1_cpu))
    ref_f32 = (
        env.wave_routed[0].float()
        + env.wave_routed[1].float()
        + env.wave_routed[2].float()
        + shared_ref.float()
    )
    torch.testing.assert_close(out_split.float(), ref_f32, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(
        out_split.float(), out_base.float(), atol=2e-2, rtol=1e-2
    )


def test_disjoint_greenctx_d0_before_shared_moe_stream_and_cg_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When D0_BEFORE_SHARED=always puts shared_experts.w2 on `moe_stream`
    (156-SM compute GreenCtx), C2 runs on distinct `c_last` stream so w2 and C2
    execute truly concurrently, with zero dynamic Event/Stream alloc during CG."""
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        comb_sms=16,
        last_comb_sms=64,
        comm_green_sms=32,
        moe_green_sms=156,
        comm_disjoint=True,
        unchain_mode="auto",
        d0_before_shared_mode="always",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "auto")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "64")
    monkeypatch.setattr(rdma_mod, "_is_current_stream_capturing", lambda: True)

    class _Forbidden:
        def __init__(self, *a, **kw) -> None:
            pytest.fail("Dynamic CUDA Event/Stream allocated during CG capture")

    monkeypatch.setattr(torch.cuda, "Event", _Forbidden)
    monkeypatch.setattr(torch.cuda, "Stream", _Forbidden)

    torch.manual_seed(2802)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )

    tl = env.timeline
    w13_idx = tl.index(("moe", "shared_w13"))
    c2_idx = tl.index(("c_last", "C2:acc=0"))
    w2_idx = tl.index(("moe", "shared_w2"))
    w2_rec = tl.index(("moe", "record:shared_w2_done"))
    wait_c2 = tl.index(("compute", "wait:c2"))
    wait_w2 = tl.index(("compute", "wait:shared_w2_done"))
    merge_idx = tl.index(("compute", "add_merge:3"))
    assert w13_idx < c2_idx < w2_idx < w2_rec < wait_c2
    assert wait_w2 < merge_idx

    shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
    ref = (
        env.wave_routed[0].float()
        + env.wave_routed[1].float()
        + env.wave_routed[2].float()
        + shared_ref.float()
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)


def test_disjoint_chained_and_deferred_qkv_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # --- Chained mode (UNCHAIN_COMBINE=0) ---
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        comb_sms=16,
        last_comb_sms=64,
        comm_green_sms=32,
        moe_green_sms=156,
        comm_disjoint=True,
        unchain_mode="off",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "auto")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "64")

    torch.manual_seed(2803)
    a1_cpu = (torch.randn((8, 4096), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)
    out = env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )
    tl = env.timeline
    c2_idx = tl.index(("c_last", "C2:acc=1"))
    assert tl.index(("c_last", "wait:c1")) < c2_idx
    assert (
        c2_idx < tl.index(("compute", "shared_w2")) < tl.index(("compute", "wait:c2"))
    )
    assert ("compute", "add_merge:1") in tl
    shared_ref = mlp.forward_down_proj(mlp.forward_gate_up_act(a1_cpu))
    ref = (
        env.wave_routed[0].float()
        + env.wave_routed[1].float()
        + env.wave_routed[2].float()
        + shared_ref.float()
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=1e-2)

    # --- Deferred QKV combine mode ---
    env2 = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        comb_sms=16,
        last_comb_sms=64,
        comm_green_sms=32,
        moe_green_sms=156,
        comm_disjoint=True,
        unchain_mode="auto",
        accumulate_shared=True,
        defer_last_combine=True,
    )
    monkeypatch.setenv("VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", "1")
    mlp2 = _SplitTrackingMLP(4096, 256, env2.timeline, env2.cur_stream)
    se2 = _make_shared_experts_wrapper(mlp2)
    try:
        out2 = env2.pf.run_expert_pipeline(
            fused_experts=env2.experts,  # type: ignore[arg-type]
            output=torch.zeros((8, 4096), dtype=torch.bfloat16),
            a1=_as_cuda_like(a1_cpu.clone()),
            w1=torch.zeros(6, 1, 1),
            w2=torch.zeros(6, 1, 1),
            topk_weights=torch.ones((8, 2), dtype=torch.float32),
            topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            activation=rdma_mod.MoEActivation.SILU,
            global_num_experts=12,
            local_num_experts=6,
            expert_map=None,
            shared_experts=se2,
            shared_experts_input=_as_cuda_like(a1_cpu.clone()),
        )
        assert rdma_mod.has_pending_chunk_combine()
        assert ("c_last", "C2:acc=0") in env2.timeline
        assert ("compute", "shared_w2") in env2.timeline
        assert ("compute", "add_merge:3") not in env2.timeline
        rdma_mod.flush_pending_chunk_combine()
        assert ("compute", "add_merge:3") in env2.timeline
        torch.testing.assert_close(out2.float(), ref, atol=2e-2, rtol=1e-2)
    finally:
        rdma_mod.flush_pending_chunk_combine()


def test_non_greenctx_c_last_split_serializes_after_prior_combines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without compute GreenCtx (`moe_green_sms=None`), C2 on primary c_last
    waits on prior wave combines c0/c1 to prevent cooperative oversubscription."""
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        comb_sms=16,
        last_comb_sms=64,
        comm_green_sms=None,
        moe_green_sms=None,
        comm_disjoint=False,
        unchain_mode="auto",
        accumulate_shared=True,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_STREAM", "auto")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "64")

    a1_cpu = torch.randn((8, 4096), dtype=torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)
    env.pf.run_expert_pipeline(
        fused_experts=env.experts,  # type: ignore[arg-type]
        output=torch.zeros((8, 4096), dtype=torch.bfloat16),
        a1=_as_cuda_like(a1_cpu.clone()),
        w1=torch.zeros(6, 1, 1),
        w2=torch.zeros(6, 1, 1),
        topk_weights=torch.ones((8, 2), dtype=torch.float32),
        topk_ids=torch.zeros((8, 2), dtype=torch.int32),
        activation=rdma_mod.MoEActivation.SILU,
        global_num_experts=12,
        local_num_experts=6,
        expert_map=None,
        shared_experts=se,
        shared_experts_input=_as_cuda_like(a1_cpu.clone()),
    )
    tl = env.timeline
    c2_idx = tl.index(("c_last", "C2:acc=0"))
    assert tl.index(("c_last", "wait:c0")) < c2_idx
    assert tl.index(("c_last", "wait:c1")) < c2_idx
    assert (
        c2_idx < tl.index(("compute", "shared_w2")) < tl.index(("compute", "wait:c2"))
    )


@pytest.mark.parametrize(
    "case",
    [
        "split_shared_off",
        "c_last_split_sms_zero",
        "buf_sms_gt_c_last_split",
        "buf_sms_gt_moe_green",
        "c_last_mode_moe",
        "missing_c_last_stream",
        "engram_post_moe_ovl",
    ],
)
def test_c_last_split_safe_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    env = _build_mock_pipeline(
        monkeypatch,
        num_waves=3,
        comb_sms=16,
        last_comb_sms=(
            128
            if case == "buf_sms_gt_c_last_split"
            else (160 if case == "buf_sms_gt_moe_green" else 64)
        ),
        comm_green_sms=32,
        moe_green_sms=156,
        comm_disjoint=True,
        unchain_mode="auto",
        accumulate_shared=True,
    )
    if case == "missing_c_last_stream":
        env.pf._pipeline_last_combine_stream = None

    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS",
        "0" if case == "split_shared_off" else "1",
    )
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS",
        "0"
        if case == "c_last_split_sms_zero"
        else ("160" if case == "buf_sms_gt_moe_green" else "64"),
    )
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_C_LAST_STREAM",
        "moe" if case == "c_last_mode_moe" else "auto",
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ACCUMULATE_SHARED", "1")

    a1_cpu = torch.randn((8, 4096), dtype=torch.bfloat16)
    mlp = _SplitTrackingMLP(4096, 256, env.timeline, env.cur_stream)
    se = _make_shared_experts_wrapper(mlp)

    if case == "engram_post_moe_ovl":
        rdma_mod.register_pending_post_moe1_overlap(
            lambda: env.timeline.append(("compute", "engram_wkv"))
        )
    try:
        env.pf.run_expert_pipeline(
            fused_experts=env.experts,  # type: ignore[arg-type]
            output=torch.zeros((8, 4096), dtype=torch.bfloat16),
            a1=_as_cuda_like(a1_cpu.clone()),
            w1=torch.zeros(6, 1, 1),
            w2=torch.zeros(6, 1, 1),
            topk_weights=torch.ones((8, 2), dtype=torch.float32),
            topk_ids=torch.zeros((8, 2), dtype=torch.int32),
            activation=rdma_mod.MoEActivation.SILU,
            global_num_experts=12,
            local_num_experts=6,
            expert_map=None,
            shared_experts=se,
            shared_experts_input=_as_cuda_like(a1_cpu.clone()),
        )
    finally:
        rdma_mod.pop_pending_post_moe1_overlap()

    assert mlp.full_calls == 1
    assert mlp.w13_calls == 0 and mlp.w2_calls == 0


def test_all2all_utils_c_last_split_sms_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all2all_utils sets buf[N-1] combine_num_sms to
    VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS ONLY when BOTH VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS=1
    and VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS > 0, keeping DISJOINT_COMM_GREEN_CTX=1 intact."""
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm.utils import cuda_green_ctx

    class _FakeGreenCtx:
        def __init__(self, comm_sms: int, compute_sms: int, disjoint: tuple[int, int]):
            self.comm_sms = comm_sms
            self.compute_sms = compute_sms
            self.disjoint_comm_sms = disjoint
            self.has_disjoint_comm_ctxs = True
            self.disjoint_comm_streams = (object(), object())
            self.comm_stream = self.disjoint_comm_streams[0]
            self.compute_stream = object()

    captured_handles: list[dict[str, Any]] = []
    c_last_stream_obj = object()

    monkeypatch.setattr(
        cuda_green_ctx,
        "resolve_disjoint_comm_group_sms",
        lambda total, *, disp_sms=None, comb_sms=None, device=None: (16, 16),
    )
    monkeypatch.setattr(
        cuda_green_ctx,
        "maybe_create_comm_compute_green_ctx",
        lambda *, comm_sms, comm_group_sms=None, force_enable=False: _FakeGreenCtx(
            comm_sms, 188 - comm_sms, comm_group_sms or (16, 16)
        ),
    )
    monkeypatch.setattr(all2all_utils, "get_or_create_compute_aux_stream", lambda: None)
    monkeypatch.setattr(
        all2all_utils,
        "get_or_create_comm_green_streams",
        lambda count=2, priority=-1: (object(), object()),
    )
    monkeypatch.setattr(
        rdma_mod.FlashInferRdmaPrepareAndFinalize,
        "supports_combine_accumulate",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        all2all_utils,
        "get_current_vllm_config",
        lambda: SimpleNamespace(parallel_config=SimpleNamespace(use_ubatching=False)),
    )

    class _FakeA2A:
        world_size = 24

        def get_handle(self, args: dict[str, Any]) -> Any:
            captured_handles.append(dict(args))
            return SimpleNamespace(
                config=SimpleNamespace(
                    dispatch_num_sms=args["dispatch_num_sms"],
                    combine_num_sms=args["combine_num_sms"],
                ),
                communication_dtype="nvfp4",
                combine_reduction="nvfp4_local_partial_planned",
                dispatch_dtype="mxfp8",
                num_max_dispatch_tokens_per_rank=args[
                    "num_max_dispatch_tokens_per_rank"
                ],
            )

        def get_pipeline_comm_stream(self, priority: int = -1, slot: int = 0) -> Any:
            return c_last_stream_obj if slot == 2 else object()

    class _FakeMoe:
        use_fi_rdma_kernels = True
        max_num_tokens = 256
        hidden_dim = 5120
        num_experts = 432
        num_local_experts = 18
        experts_per_token = 8
        moe_parallel_config = SimpleNamespace(
            ep_rank=0,
            sp_size=1,
            is_sequence_parallel=False,
            use_passthrough_all2all=False,
            use_all2all_kernels=True,
        )

        def __getattr__(self, name: str) -> Any:
            if name.startswith("use_") and name.endswith("_kernels"):
                return False
            raise AttributeError(name)

    moe = _FakeMoe()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "3")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX", "32")
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX", "1"
    )
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_DISPATCH_SMS", "16")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_COMBINE_SMS", "16")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_PIPELINE_FULL_SMS", "128")

    # D27=0, D28=64 -> zero change (full_sms remains 128).
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "64")
    pf0 = all2all_utils.maybe_make_prepare_finalize(
        moe,  # type: ignore[arg-type]
        quant_config=None,
        allow_new_interface=True,
        all2all_manager=_FakeA2A(),
    )
    assert captured_handles[0]["combine_num_sms"] == 16
    assert captured_handles[2]["combine_num_sms"] == 128
    assert pf0._pipeline_comm_disjoint is True  # type: ignore[union-attr]

    # D27=1, D28=64 -> buf[2] combine_num_sms overridden to 64, disjoint stays True!
    captured_handles.clear()
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_SPLIT_SHARED_EXPERTS", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_C_LAST_SPLIT_SMS", "64")
    pf1 = all2all_utils.maybe_make_prepare_finalize(
        moe,  # type: ignore[arg-type]
        quant_config=None,
        allow_new_interface=True,
        all2all_manager=_FakeA2A(),
    )
    assert captured_handles[0]["dispatch_num_sms"] == 16
    assert captured_handles[0]["combine_num_sms"] == 16
    assert captured_handles[1]["combine_num_sms"] == 16
    assert captured_handles[2]["combine_num_sms"] == 64
    assert pf1._pipeline_comm_disjoint is True  # type: ignore[union-attr]
    assert pf1._pipeline_last_combine_stream is c_last_stream_obj  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 3. Decode B=72/80 (max_num_seqs > 64) Perf Cliff Fix (fused_markov.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_reqs", "expected"),
    [
        (1, (16, 1, 4, 1)),
        (16, (16, 1, 4, 1)),
        (17, (32, 1, 4, 1)),
        (32, (32, 1, 4, 1)),
        (33, (64, 1, 8, 1)),
        (64, (64, 1, 8, 1)),
        (65, (64, 2, 8, 1)),
        (72, (64, 2, 8, 1)),
        (80, (64, 2, 8, 1)),
        (96, (64, 2, 8, 1)),
        (128, (64, 2, 8, 1)),
        (129, (64, 2, 8, 2)),
        (192, (64, 2, 8, 2)),
        (256, (64, 2, 8, 2)),
    ],
)
def test_fused_markov_tile_config_eliminates_b64_cliff(
    num_reqs: int,
    expected: tuple[int, int, int, int],
) -> None:
    from vllm.models.deepseek_v41.nvidia.ops import fused_markov as nv_mk
    from vllm.v1.worker.gpu.spec_decode.dspark import fused_markov as v1_mk

    assert nv_mk._sm120_fused_markov_tile_config(num_reqs) == expected
    assert v1_mk._sm120_fused_markov_tile_config(num_reqs) == expected


@pytest.mark.parametrize("num_reqs", [64, 72, 80, 128, 130])
def test_fused_markov_sampler_launch_grid_and_subtile_math(
    monkeypatch: pytest.MonkeyPatch,
    num_reqs: int,
) -> None:
    """Verify FusedMarkovSampler launches grid_m=1 with M_SUBS=2 for B=72/80/128
    and verify sub-tile indexing produces bit-exact logits & greedy argmax."""
    from vllm.models.deepseek_v41.nvidia.ops import fused_markov as nv_mk
    from vllm.utils.math_utils import next_power_of_2

    if not hasattr(nv_mk.triton, "next_power_of_2"):
        monkeypatch.setattr(
            nv_mk.triton, "next_power_of_2", next_power_of_2, raising=False
        )
    monkeypatch.setenv("VLLM_DSPARK_FUSED_MARKOV", "1")
    vocab = 512
    rank = 64
    n_spec = 2
    max_reqs = 160
    sampler = nv_mk.FusedMarkovSampler(
        max_num_reqs=max_reqs,
        vocab_size=vocab,
        rank=rank,
        dtype=torch.bfloat16,
        num_steps=n_spec,
    )

    torch.manual_seed(2810 + num_reqs)
    w2_cpu = (torch.randn((vocab, rank), dtype=torch.float32) * 0.1).to(torch.bfloat16)
    base_cpu = (torch.randn((num_reqs * n_spec, vocab), dtype=torch.float32) * 0.2).to(
        torch.bfloat16
    )
    embed0_cpu = (torch.randn((num_reqs, rank), dtype=torch.float32) * 0.2).to(
        torch.bfloat16
    )
    w1_cpu = (torch.randn((vocab, rank), dtype=torch.float32) * 0.1).to(torch.bfloat16)

    launches: list[tuple[tuple[int, int], dict[str, Any]]] = []

    class _MockW2Kernel:
        def __getitem__(self, grid: tuple[int, int]):
            def _run(
                embed_t,
                _es,
                w2_t,
                _ws,
                base_t,
                _bs,
                step,
                n_reqs,
                _idx_map,
                _temp,
                _cache,
                partial_max,
                _partial_sum,
                partial_arg,
                **kw,
            ):
                launches.append((grid, kw))
                block_m = kw["BLOCK_M"]
                block_v = kw["BLOCK_V"]
                m_subs = kw["M_SUBS"]
                e_t = embed_t.as_subclass(torch.Tensor)
                w_t = w2_t.as_subclass(torch.Tensor)
                b_t = base_t.as_subclass(torch.Tensor)
                # Mirror exact kernel loop: pid_v x pid_m x m_sub
                for pid_v in range(grid[0]):
                    v0 = pid_v * block_v
                    v1 = min(v0 + block_v, vocab)
                    for pid_m in range(grid[1]):
                        for m_sub in range(m_subs):
                            row0 = (pid_m * m_subs + m_sub) * block_m
                            if row0 >= n_reqs:
                                continue
                            row1 = min(row0 + block_m, n_reqs)
                            bias = (
                                (e_t[row0:row1].float() @ w_t[v0:v1].float().t())
                                .to(torch.bfloat16)
                                .float()
                            )
                            rows_idx = torch.arange(row0, row1) * n_spec + step
                            logits = (b_t[rows_idx, v0:v1].float() + bias).to(
                                torch.bfloat16
                            )
                            vals, idxs = logits.float().max(dim=1)
                            partial_max[row0:row1, pid_v] = vals
                            partial_arg[row0:row1, pid_v] = (v0 + idxs).to(torch.int32)

            return _run

    class _MockSelectGreedy:
        def __getitem__(self, grid: tuple[int]):
            def _run(
                step,
                draft_tokens,
                _stride,
                w1_weight,
                embed_out,
                _step_embeds,
                partial_max,
                partial_arg,
                **kw,
            ):
                n_blks = (vocab + kw["BLOCK_SIZE"] - 1) // kw["BLOCK_SIZE"]
                for r in range(grid[0]):
                    w = int(partial_max[r, :n_blks].argmax().item())
                    tok = int(partial_arg[r, w].item())
                    draft_tokens[r, step] = tok
                    embed_out[r] = w1_weight[tok]

            return _run

    monkeypatch.setattr(nv_mk, "_sm120_fused_markov_w2_sample_kernel", _MockW2Kernel())
    monkeypatch.setattr(
        nv_mk, "_sm120_markov_select_greedy_kernel", _MockSelectGreedy()
    )

    model = SimpleNamespace(
        markov_bias_weight=lambda: _as_cuda_like(w2_cpu),
        compute_draft_logits=lambda _h: _as_cuda_like(base_cpu),
        markov_embed=lambda _ids: _as_cuda_like(embed0_cpu.clone()),
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1_cpu))
        ),
    )
    draft_tokens = torch.full((max_reqs, n_spec), -1, dtype=torch.int64)
    spec = SimpleNamespace(
        draft_logits=None,
        use_fp64_gumbel=False,
        acceptance_estimator=None,
        draft_watermarker=None,
        _d2t_scatter_index=None,
        model=model,
        num_speculative_steps=n_spec,
        sample_indices=torch.arange(num_reqs * n_spec),
        input_buffers=SimpleNamespace(input_ids=torch.arange(max_reqs)),
        _anchor_idx=torch.arange(max_reqs),
        use_confidence_head=False,
        sample_idx_mapping=torch.arange(num_reqs * n_spec, dtype=torch.int32),
        temperature=torch.zeros(max_reqs, dtype=torch.float32),
        draft_tokens=draft_tokens,
    )

    ok = sampler(spec, num_reqs, torch.zeros((num_reqs * n_spec, 16)))
    assert ok is True
    assert len(launches) == n_spec
    exp_grid_m = 1 if num_reqs <= 128 else 2
    exp_m_subs = 2 if num_reqs > 64 else 1
    for grid, kw in launches:
        assert grid == (sampler.sm120_num_blocks, exp_grid_m)
        assert kw["BLOCK_M"] == 64
        assert kw["M_SUBS"] == exp_m_subs
        assert kw["num_warps"] == 8

    # Compare against exact PyTorch BF16 sequential reference.
    cur_emb = embed0_cpu.clone()
    for step in range(n_spec):
        bias = (cur_emb.float() @ w2_cpu.float().t()).to(torch.bfloat16).float()
        rows_idx = torch.arange(num_reqs) * n_spec + step
        logits = (base_cpu[rows_idx].float() + bias).to(torch.bfloat16)
        ref_tok = logits.float().argmax(dim=1)
        assert torch.equal(draft_tokens[:num_reqs, step], ref_tok)
        cur_emb = w1_cpu[ref_tok]


# ---------------------------------------------------------------------------
# 4. Target + DSpark Final mhc_post + hc_collapse + self.norm Fusion
# ---------------------------------------------------------------------------


def _ref_mhc_post_collapse_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact BF16-rounded 3-stage reference:
    1) r' = bf16(post * x + comb @ r)
    2) collapsed = bf16(sum_j pre[j] * r'[j])
    3) out = bf16(collapsed * rsqrt(mean(collapsed^2) + eps) * norm_weight)
    plus aux = bf16(mean_j r'[j]).
    """
    post_3d = post_mix.reshape(x.shape[0], 4, 1)
    pre_3d = pre_mix.reshape(x.shape[0], 4, 1)
    r_post = (
        post_3d * x.float().unsqueeze(1)
        + torch.einsum("mjk,mjd->mkd", comb_mix, residual.float())
    ).to(torch.bfloat16)
    aux = r_post.float().mean(dim=1).to(torch.bfloat16)
    collapsed = (pre_3d * r_post.float()).sum(dim=1).to(torch.bfloat16)
    c_f32 = collapsed.float()
    rstd = torch.rsqrt(c_f32.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    out = (c_f32 * rstd * norm_weight.float()).to(torch.bfloat16)
    return out, aux


class _FakeTensorMeta:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: object,
        is_cuda: bool = True,
    ) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda


def test_supports_sm120_mhc_post_collapse_norm_final_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.deepseek_v41.nvidia.ops import mhc as mhc_ops

    bf16 = torch.bfloat16
    fp32 = torch.float32
    x = _FakeTensorMeta((32, 5120), dtype=bf16)
    res = _FakeTensorMeta((32, 4, 5120), dtype=bf16)
    post_3d = _FakeTensorMeta((32, 4, 1), dtype=fp32)
    post_2d = _FakeTensorMeta((32, 4), dtype=fp32)
    comb = _FakeTensorMeta((32, 4, 4), dtype=fp32)
    pre_2d = _FakeTensorMeta((32, 4), dtype=fp32)
    pre_3d = _FakeTensorMeta((32, 4, 1), dtype=fp32)
    nw = _FakeTensorMeta((5120,), dtype=bf16)

    sm120 = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )
    sm90 = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 90,
    )
    monkeypatch.setattr(mhc_ops, "current_platform", sm120)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Default OFF -> False.
    monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "0")
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_3d, comb, pre_2d, nw
    )

    # Enabled on SM120 -> True for both 2D/3D post and pre.
    monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "1")
    assert mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_3d, comb, pre_2d, nw
    )
    assert mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_2d, comb, pre_3d, nw
    )

    # Non-SM120 / compiling -> False.
    monkeypatch.setattr(mhc_ops, "current_platform", sm90)
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_3d, comb, pre_2d, nw
    )
    monkeypatch.setattr(mhc_ops, "current_platform", sm120)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_3d, comb, pre_2d, nw
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Missing pre_mix / norm_weight / wrong dtypes / misalignment / empty / CPU -> False.
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_3d, comb, None, nw
    )
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_3d, comb, pre_2d, None
    )
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x, res, post_3d, comb, pre_2d, _FakeTensorMeta((5120,), dtype=fp32)
    )
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        _FakeTensorMeta((32, 256), dtype=bf16),
        _FakeTensorMeta((32, 4, 256), dtype=bf16),
        post_3d,
        comb,
        pre_2d,
        _FakeTensorMeta((256,), dtype=bf16),
    )
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        _FakeTensorMeta((0, 5120), dtype=bf16),
        _FakeTensorMeta((0, 4, 5120), dtype=bf16),
        _FakeTensorMeta((0, 4, 1), dtype=fp32),
        _FakeTensorMeta((0, 4, 4), dtype=fp32),
        _FakeTensorMeta((0, 4), dtype=fp32),
        nw,
    )
    assert not mhc_ops.supports_sm120_mhc_post_collapse_norm_final(
        x,
        res,
        post_3d,
        comb,
        pre_2d,
        _FakeTensorMeta((5120,), dtype=bf16, is_cuda=False),
    )


@pytest.mark.parametrize("write_aux", [False, True])
def test_target_collapse_fuses_final_mhc_norm_and_guards(
    monkeypatch: pytest.MonkeyPatch,
    write_aux: bool,
) -> None:
    """Verify Target DeepseekV4Model._collapse fuses post+collapse+norm when
    PP=1 (is_last_rank), _mtp_hidden_buffer is None, and flag is ON, and
    cleanly falls back when _mtp_hidden_buffer is set, non-last PP, or flag OFF."""
    from vllm.models.deepseek_v41.nvidia import model as model_mod

    hidden = 512
    rows = 16
    torch.manual_seed(2820 + int(write_aux))
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4, 1), dtype=torch.float32) * 0.25
    comb = torch.randn((rows, 4, 4), dtype=torch.float32) * 0.25
    pre = torch.randn((rows, 4), dtype=torch.float32) * 0.25
    norm = RMSNorm(hidden, eps=1e-6).to(torch.bfloat16)
    norm.weight.data.copy_(torch.randn((hidden,), dtype=torch.bfloat16) * 0.2 + 1.0)

    # Build lightweight stub instance of DeepseekV4Model.
    m = model_mod.DeepseekV4Model.__new__(model_mod.DeepseekV4Model)
    nn.Module.__init__(m)
    m.fuse_mhc_all_reduce = False
    m.end_layer = 40
    m.aux_hidden_state_layers = (40,) if write_aux else ()
    m.use_sequence_parallel = False
    m._mtp_hidden_buffer = None
    m.norm = norm

    pp_state = {"is_last_rank": True}
    monkeypatch.setattr(
        model_mod,
        "get_pp_group",
        lambda: SimpleNamespace(is_last_rank=pp_state["is_last_rank"]),
    )
    monkeypatch.setattr(model_mod, "flush_pending_chunk_combine", lambda: None)

    fused_calls: list[bool] = []
    unfused_post_calls: list[int] = []

    monkeypatch.setattr(
        model_mod,
        "supports_sm120_mhc_post_collapse_norm_final",
        lambda *_a: bool(envs.VLLM_DSV41_FUSED_FINAL_MHC_NORM),
    )

    def _fake_fused(x_t, res_t, post_t, comb_t, pre_t, nw, eps, *, write_aux=False):
        fused_calls.append(write_aux)
        out, aux = _ref_mhc_post_collapse_norm(
            x_t, res_t, post_t, comb_t, pre_t, nw, eps
        )
        return out, (
            aux if write_aux else torch.empty((0, hidden), dtype=torch.bfloat16)
        )

    def _fake_post_tilelang(x_t, res_t, post_t, comb_t):
        unfused_post_calls.append(1)
        return (
            post_t.reshape(rows, 4, 1) * x_t.float().unsqueeze(1)
            + torch.einsum("mjk,mjd->mkd", comb_t, res_t.float())
        ).to(torch.bfloat16)

    monkeypatch.setattr(model_mod, "mhc_post_collapse_norm_final_cute", _fake_fused)
    monkeypatch.setattr(model_mod, "supports_sm120_mhc_post_cute", lambda *_a: False)
    monkeypatch.setattr(model_mod, "mhc_post_tilelang", _fake_post_tilelang)

    # 1. Flag OFF -> _can_fuse_final_mhc_norm() is False -> returns 3D [T, 4, H].
    monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "0")
    assert m._can_fuse_final_mhc_norm() is False
    aux_off: dict[int, torch.Tensor] = {}
    out_3d = m._collapse(
        x, res, post, comb, aux_off, rows, pre_mix=pre, fuse_final_norm=False
    )
    assert out_3d.shape == (rows, 4, hidden)
    assert len(fused_calls) == 0 and len(unfused_post_calls) == 1

    # 2. Flag ON, _mtp_hidden_buffer present -> False.
    monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "1")
    m._mtp_hidden_buffer = torch.empty((rows, 4 * hidden), dtype=torch.bfloat16)
    assert m._can_fuse_final_mhc_norm() is False
    m._mtp_hidden_buffer = None

    # 3. Flag ON, non-last PP rank -> False.
    pp_state["is_last_rank"] = False
    assert m._can_fuse_final_mhc_norm() is False
    pp_state["is_last_rank"] = True

    # 4. Flag ON, PP last rank, no _mtp_hidden_buffer -> fuses into 2D [T, H] + aux!
    assert m._can_fuse_final_mhc_norm() is True
    aux_on: dict[int, torch.Tensor] = {}
    out_2d = m._collapse(
        x,
        res,
        post,
        comb,
        aux_on,
        rows,
        pre_mix=pre,
        fuse_final_norm=m._can_fuse_final_mhc_norm(),
    )
    assert out_2d.shape == (rows, hidden)
    assert fused_calls == [write_aux]

    ref_out, ref_aux = _ref_mhc_post_collapse_norm(
        x, res, post, comb, pre, norm.weight, norm.variance_epsilon
    )
    assert torch.equal(out_2d, ref_out)
    if write_aux:
        assert torch.equal(aux_on[40], ref_aux)
        torch.testing.assert_close(
            aux_on[40].float(), aux_off[40].float(), atol=1e-2, rtol=1e-2
        )
    else:
        assert 40 not in aux_on


def test_dspark_fused_final_norm_and_compute_logits_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DSpark static contract: when fuse_final_mhc_norm=True
    (use_confidence_head=False), forward() emits post-norm hidden states in 1
    kernel and compute_logits/compute_logits_local skip self.model.norm() with
    0-ULP parity against the unfused path."""
    from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod

    hidden = 512
    vocab = 128
    rows = 12
    torch.manual_seed(2830)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16)
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16)
    post = torch.randn((rows, 4, 1), dtype=torch.float32) * 0.25
    comb = torch.randn((rows, 4, 4), dtype=torch.float32) * 0.25
    pre = torch.randn((rows, 4), dtype=torch.float32) * 0.25
    norm_w = (torch.randn((hidden,), dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()
    lm_w = (torch.randn((vocab, hidden), dtype=torch.bfloat16) * 0.05).contiguous()

    norm_calls: list[int] = []
    fused_calls: list[int] = []

    class _CountingRMSNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(norm_w.clone(), requires_grad=False)
            self.variance_epsilon = 1e-6

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            norm_calls.append(1)
            f = t.float()
            rstd = torch.rsqrt(
                f.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon
            )
            return (f * rstd * self.weight.float()).to(torch.bfloat16)

    class _StubLayer(nn.Module):
        def forward(self, *_a, **_kw):
            return x, res, post, comb, pre, None

    def _make_dspark(*, fuse_final: bool) -> dspark_mod.DSparkDeepseekV4ForCausalLM:
        inner = dspark_mod.DSparkDeepseekV4Model.__new__(
            dspark_mod.DSparkDeepseekV4Model
        )
        nn.Module.__init__(inner)
        inner.use_sequence_parallel = False
        inner.use_mega_gate = False
        inner.hc_mult = 4
        inner.fuse_mhc_all_reduce = False
        inner.layers = nn.ModuleList([_StubLayer()])
        inner.norm = _CountingRMSNorm()
        inner.confidence_head = None
        inner._use_confidence_head = False
        inner.fuse_final_mhc_norm = fuse_final

        dspark_cls: Any = dspark_mod.DSparkDeepseekV4ForCausalLM
        outer = dspark_cls.__new__(dspark_cls)
        nn.Module.__init__(outer)
        outer.model = inner
        outer.specialized_decode = None
        outer.lm_head = SimpleNamespace(weight=lm_w)
        outer.logits_processor = lambda head, hidden_in, skip_gather=False: (
            hidden_in @ head.weight.t()
        )
        return outer

    monkeypatch.setattr(dspark_mod, "hc_expand", lambda emb, _hc: emb)
    monkeypatch.setattr(dspark_mod, "supports_sm120_mhc_post_cute", lambda *_a: False)
    monkeypatch.setattr(
        dspark_mod,
        "mhc_post_tilelang",
        lambda x_t, r_t, p_t, c_t: (
            p_t.reshape(rows, 4, 1) * x_t.float().unsqueeze(1)
            + torch.einsum("mjk,mjd->mkd", c_t, r_t.float())
        ).to(torch.bfloat16),
    )
    monkeypatch.setattr(
        dspark_mod,
        "hc_collapse_triton",
        lambda r_t, pre_t: (
            (pre_t.reshape(rows, 4, 1) * r_t.float()).sum(dim=1).to(torch.bfloat16)
        ),
    )
    monkeypatch.setattr(
        dspark_mod,
        "supports_sm120_mhc_post_collapse_norm_final",
        lambda *_a: True,
    )

    def _fake_fused(x_t, r_t, p_t, c_t, pre_t, nw, eps, *, write_aux=False):
        fused_calls.append(1)
        return _ref_mhc_post_collapse_norm(x_t, r_t, p_t, c_t, pre_t, nw, eps)

    monkeypatch.setattr(dspark_mod, "mhc_post_collapse_norm_final_cute", _fake_fused)

    dummy_ids = torch.zeros((rows,), dtype=torch.int64)
    dummy_pos = torch.arange(rows, dtype=torch.int64)
    dummy_emb = torch.zeros((rows, hidden), dtype=torch.bfloat16)

    # Unfused baseline: forward() returns pre-norm, compute_logits calls self.model.norm.
    unfused = _make_dspark(fuse_final=False)
    h_unfused = unfused(dummy_ids, dummy_pos, inputs_embeds=dummy_emb)
    assert len(norm_calls) == 0 and len(fused_calls) == 0
    logits_unfused = unfused.compute_draft_logits(h_unfused)
    logits_local_unfused = unfused.compute_logits_local(h_unfused)
    assert len(norm_calls) == 2

    # Fused D28-B: forward() runs fused kernel once, compute_logits skips norm!
    norm_calls.clear()
    fused = _make_dspark(fuse_final=True)
    h_fused = fused(dummy_ids, dummy_pos, inputs_embeds=dummy_emb)
    assert len(fused_calls) == 1 and len(norm_calls) == 0
    logits_fused = fused.compute_draft_logits(h_fused)
    logits_local_fused = fused.compute_logits_local(h_fused)
    assert len(norm_calls) == 0

    assert torch.equal(logits_fused, logits_unfused)
    assert torch.equal(logits_local_fused, logits_local_unfused)


def _is_sm120_cuda() -> bool:
    try:
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability()
        return major == 12
    except Exception:
        return False


@pytest.mark.skipif(not _is_sm120_cuda(), reason="Requires SM120 CUDA GPU")
@pytest.mark.parametrize("rows", [1, 24, 80, 408])
@pytest.mark.parametrize("write_aux", [False, True])
def test_mhc_post_collapse_norm_final_sm120_cuda_parity(
    rows: int,
    write_aux: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.models.deepseek_v41.nvidia.ops.mhc import (
        mhc_post_collapse_norm_final_cute,
        supports_sm120_mhc_post_collapse_norm_final,
    )

    monkeypatch.setenv("VLLM_DSV41_FUSED_FINAL_MHC_NORM", "1")
    hidden = 5120
    eps = 1e-6
    torch.manual_seed(2840 + rows)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device="cuda")
    post = torch.randn((rows, 4, 1), dtype=torch.float32, device="cuda") * 0.25
    comb = torch.randn((rows, 4, 4), dtype=torch.float32, device="cuda") * 0.25
    pre = torch.randn((rows, 4), dtype=torch.float32, device="cuda") * 0.25
    nw = torch.randn((hidden,), dtype=torch.bfloat16, device="cuda") * 0.2 + 1.0

    assert supports_sm120_mhc_post_collapse_norm_final(x, res, post, comb, pre, nw)
    res_orig = res.clone()
    out, aux = mhc_post_collapse_norm_final_cute(
        x, res, post, comb, pre, nw, eps, write_aux=write_aux
    )
    # Input residual must remain untouched (write_residual=False).
    assert torch.equal(res, res_orig)
    ref_out, ref_aux = _ref_mhc_post_collapse_norm(x, res, post, comb, pre, nw, eps)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=1e-2)
    if write_aux:
        torch.testing.assert_close(aux, ref_aux, atol=1e-2, rtol=1e-2)
    else:
        assert aux.shape == (0, hidden)
