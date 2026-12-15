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
