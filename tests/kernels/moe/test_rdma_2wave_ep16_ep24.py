# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for EP16 / EP24 2-Wave vs 3-Wave RDMA expert pipeline wave
planning and EPLB wave-cap alignment (`VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN`)."""

from __future__ import annotations

import pytest

from vllm.model_executor.layers.fused_moe.all2all_utils import (
    _plan_expert_pipeline_waves,
)

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    (
        "num_local_experts",
        "world_size",
        "experts_per_token",
        "target_waves",
        "draft_mode",
        "allow_uneven",
        "expected",
    ),
    [
        # EP24 Target (384+48)/24 = 18 local experts: symmetric 2-wave and 3-wave.
        (18, 24, 8, 2, "0", False, (9, 9)),
        (18, 24, 8, 3, "0", False, (6, 6, 6)),
        (18, 24, 8, 2, "1", False, (9, 9)),
        (18, 24, 8, 3, "1", False, (6, 6, 6)),
        # EP24 Draft (128+40)/24 = 7 local experts -> (4, 3) when draft_mode="1".
        (7, 24, 4, 3, "1", False, (4, 3)),
        (7, 24, 4, 3, "0", False, None),
        # EP16 Target (384+32)/16 = 26 local experts:
        # 2-wave is naturally symmetric (13, 13) with zero uneven flag needed.
        (26, 16, 8, 2, "0", False, (13, 13)),
        (26, 16, 8, 2, "1", False, (13, 13)),
        # EP16 Draft with draft_enable_eplb=False (128/16 = 8): symmetric (4, 4).
        (8, 16, 4, 2, "1", False, (4, 4)),
        (8, 16, 4, 3, "1", False, (4, 4)),
        # EP16 Target E_local=26 + WAVES=3:
        # Legacy default (allow_uneven=False) preserves exact prior behavior.
        (26, 16, 8, 3, "0", False, None),
        (26, 16, 8, 3, "1", False, (13, 13)),
        # Opt-in VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN=1 unlocks balanced 3-wave.
        (26, 16, 8, 3, "0", True, (9, 9, 8)),
        (26, 16, 8, 3, "1", True, (9, 9, 8)),
        # EP16 Target (384+48)/16 = 27 local experts:
        (27, 16, 8, 3, "0", False, (9, 9, 9)),
        (27, 16, 8, 2, "0", False, None),
        (27, 16, 8, 2, "0", True, (14, 13)),
        (27, 16, 8, 2, "1", True, (14, 13)),
    ],
)
def test_plan_expert_pipeline_waves_ep16_ep24(
    num_local_experts: int,
    world_size: int,
    experts_per_token: int,
    target_waves: int,
    draft_mode: str,
    allow_uneven: bool,
    expected: tuple[int, ...] | None,
) -> None:
    got = _plan_expert_pipeline_waves(
        num_local_experts=num_local_experts,
        num_experts=num_local_experts * world_size,
        world_size=world_size,
        experts_per_token=experts_per_token,
        target_waves=target_waves,
        draft_mode=draft_mode,
        allow_uneven_target=allow_uneven,
    )
    assert got == expected


def test_eplb_hierarchical_wave_alignment_ep16(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from vllm.distributed.eplb.policy.default import DefaultEplbPolicy

    # EP16 Target with 32 redundant experts -> 416 physical slots, 26 slots/GPU.
    num_layers = 1
    num_logical = 384
    num_replicas = 416
    num_groups = 1
    num_nodes = 2
    num_gpus = 16
    weights = torch.arange(1, num_logical + 1, dtype=torch.float32).unsqueeze(0)

    # 2-wave symmetric (13+13): works identically with default env (allow_uneven=0).
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "2")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN", "0")
    phy2log_2w, _, _ = DefaultEplbPolicy.rebalance_experts_hierarchical(
        weights, num_replicas, num_groups, num_nodes, num_gpus
    )
    assert phy2log_2w.shape == (num_layers, num_replicas)
    # Every logical expert appears at least once.
    assert torch.unique(phy2log_2w[0]).numel() == num_logical

    # 3-wave uneven (9+9+8) on E_local=26 with opt-in flag enabled.
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "3")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN", "1")
    phy2log_3w, _, _ = DefaultEplbPolicy.rebalance_experts_hierarchical(
        weights, num_replicas, num_groups, num_nodes, num_gpus
    )
    assert phy2log_3w.shape == (num_layers, num_replicas)
    assert torch.unique(phy2log_3w[0]).numel() == num_logical


def test_uneven_wave_combine_global_scale_reuses_prefix_without_realloc() -> None:
    """Uneven waves like (10, 9, 9) must reuse zero-copy slices of the
    max-wave preallocated _combine_global_scale without overwriting it with a
    smaller tensor during warmup or reallocating inside CUDA Graph capture."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
        FlashInferRdmaPrepareAndFinalize,
    )

    pf = FlashInferRdmaPrepareAndFinalize.__new__(FlashInferRdmaPrepareAndFinalize)
    pf.nvfp4_global_scale = 256.0
    pf._combine_global_scale = None
    pf._compact_dispatch = False
    pf.max_tokens_per_rank = 320
    pf.num_dispatchers_ = 32
    dev = torch.device("cpu")
    pf.buffers = tuple(
        SimpleNamespace(
            communication_dtype="nvfp4",
            combine_reduction="fp32",
            num_experts=ne,
            num_ranks=32,
            num_max_dispatch_tokens_per_rank=320,
            device=dev,
        )
        for ne in (288, 320, 288)
    )
    pf._maybe_preallocate_combine_global_scale()
    base = pf._combine_global_scale
    assert base is not None
    assert base.shape == (10, 32 * 320, 1)

    s10 = pf._get_combine_global_scale_for_shape((10, 32 * 320, 1), dev)
    s9 = pf._get_combine_global_scale_for_shape((9, 32 * 320, 1), dev)
    s10_again = pf._get_combine_global_scale_for_shape((10, 32 * 320, 1), dev)

    assert s10 is base
    assert s9.shape == (9, 32 * 320, 1)
    assert s9.data_ptr() == base.data_ptr()
    assert s9.is_contiguous()
    assert pf._combine_global_scale is base
    assert s10_again is base


def test_disjoint_fallback_clears_green_ctx_and_precheck_avoids_legacy_floor() -> None:
    """Verify all2all_utils.py resets ep_green_ctx/pipeline_comm_green_sms on
    disjoint fallback and downgrades disjoint comm GreenCtx upfront when legacy
    combine SM floor exceeds disjoint comb partition."""
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[3]
        / "vllm/model_executor/layers/fused_moe/all2all_utils.py"
    ).read_text()
    assert "_min_legacy_comb_sms = max(" in src
    marker = 'exceed "\n                            "disjoint comm GreenCtx partitions'
    idx = src.index(marker)
    snippet = src[idx : idx + 600]
    assert "ep_green_ctx = None" in snippet
    assert "pipeline_comm_green_sms = None" in snippet

