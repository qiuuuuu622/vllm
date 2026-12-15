# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for D27-A Node-Locality-Aware EPLB (engine/vllm#21)."""

from contextlib import closing
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.distributed.eplb.eplb_state import (
    EplbLayerState,
    EplbModelState,
    EplbState,
    compute_logical_maps,
)
from vllm.distributed.eplb.node_locality import (
    EpNodeTopology,
    compute_local_logical_maps,
    estimate_cross_node_fraction,
    map_logical_to_physical_cpu,
    propagate_locality_layer_state,
    rebalance_experts_node_locality,
    should_rearrange_for_locality,
)
from vllm.distributed.eplb.policy import EplbStats
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.distributed.eplb.policy_process import EplbPolicyProcess
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll_kernels import (  # noqa: E501
    StageEpLlRoutingKernel,
    stage_ep_ll_routing,
)


def _zipf_weights(num_layers: int, num_experts: int, alpha: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = 1.0 / (np.arange(1, num_experts + 1, dtype=np.float64) ** alpha)
    base /= base.sum()
    rows = []
    for _ in range(num_layers):
        perm = rng.permutation(num_experts)
        row = np.empty_like(base)
        row[perm] = base
        rows.append(row * 100000.0)
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def _simulate_cluster_routing(
    phy2log_layer: torch.Tensor,
    weights_layer: np.ndarray,
    *,
    num_nodes: int,
    num_gpus: int,
    tokens_per_rank: int = 512,
    top_k: int = 6,
    use_local: bool = True,
    spillover_pct: int = 0,
    seed: int = 42,
) -> dict[str, float]:
    """Full multi-rank token-level routing simulation over all EP ranks."""
    num_logical = len(weights_layer)
    num_physical = int(phy2log_layer.numel())
    slots_per_gpu = num_physical // num_gpus
    gpus_per_node = num_gpus // num_nodes

    probs = weights_layer / weights_layer.sum()
    global_l2p, global_rc = compute_logical_maps(phy2log_layer, num_logical)

    rng = np.random.default_rng(seed)
    gpu_tokens = np.zeros(num_gpus, dtype=np.int64)
    logical_true = np.zeros(num_logical, dtype=np.int64)
    physical_recorded = torch.zeros(num_physical, dtype=torch.int64)
    record_enabled = torch.tensor(True)

    total_routed = 0
    cross_node_routed = 0

    for ep_rank in range(num_gpus):
        src_node = ep_rank // gpus_per_node
        if use_local:
            local_l2p, local_rc = compute_local_logical_maps(
                phy2log_layer, num_logical, ep_rank, num_gpus, num_nodes
            )
        else:
            local_l2p, local_rc = None, None

        # Sample distinct top_k logical experts per token according to probs.
        sampled = rng.choice(num_logical, size=(tokens_per_rank, top_k), p=probs)
        logical_ids = torch.from_numpy(sampled.astype(np.int64))
        np.add.at(logical_true, sampled.ravel(), 1)

        rank_load = torch.zeros(num_physical, dtype=torch.int64)
        phys_ids = map_logical_to_physical_cpu(
            logical_ids,
            global_l2p,
            global_rc,
            expert_load=rank_load,
            record_enabled=record_enabled,
            local_logical_to_physical=local_l2p,
            local_replica_count=local_rc,
            local_spillover_pct=spillover_pct,
        )
        physical_recorded += rank_load

        # Verify 100% legal physical -> logical mapping.
        mapped_logical = phy2log_layer[phys_ids]
        assert torch.equal(mapped_logical, logical_ids)

        phys_np = phys_ids.numpy().ravel()
        dst_gpus = phys_np // slots_per_gpu
        dst_nodes = dst_gpus // gpus_per_node
        np.add.at(gpu_tokens, dst_gpus, 1)
        total_routed += phys_np.size
        cross_node_routed += int(np.sum(dst_nodes != src_node))

    # Verify load recording aggregates back to exact global logical expert counts.
    recovered_logical = torch.zeros(num_logical, dtype=torch.int64)
    recovered_logical.scatter_add_(0, phy2log_layer, physical_recorded)
    assert np.array_equal(recovered_logical.numpy(), logical_true)

    return {
        "cross_node_frac": cross_node_routed / total_routed,
        "gpu_imbalance": float(gpu_tokens.max() / gpu_tokens.mean()),
        "max_gpu_tokens": float(gpu_tokens.max()),
        "mean_gpu_tokens": float(gpu_tokens.mean()),
    }


def test_env_registration_and_compile_factors(monkeypatch):
    """D27-A env vars are registered in vllm.envs, bounded, and default OFF."""
    for name in (
        "VLLM_EPLB_NODE_LOCALITY",
        "VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS",
        "VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT",
    ):
        assert name in envs.environment_variables

    assert "VLLM_EPLB_NODE_LOCALITY" in COMPILE_FACTORS
    assert "VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT" in COMPILE_FACTORS
    assert "VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS" in NOT_COMPILE_FACTORS

    monkeypatch.delenv("VLLM_EPLB_NODE_LOCALITY", raising=False)
    monkeypatch.delenv("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", raising=False)
    monkeypatch.delenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", raising=False)
    assert envs.VLLM_EPLB_NODE_LOCALITY is False
    assert envs.VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS == 0
    assert envs.VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT == 0

    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "1")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", "-5")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "150")
    assert envs.VLLM_EPLB_NODE_LOCALITY is True
    assert envs.VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS == 0
    assert envs.VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT == 100

    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "-10")
    assert envs.VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT == 0


def test_default_off_zero_behavior_change(monkeypatch):
    """When VLLM_EPLB_NODE_LOCALITY=0, placement and routing are unchanged."""
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "0")
    weights = _zipf_weights(2, 384, alpha=0.8, seed=7)
    policy = DefaultEplbPolicy()

    for num_replicas, num_nodes, num_gpus in ((416, 2, 16), (432, 3, 24)):
        stats = EplbStats(weights, num_replicas, 1, num_nodes, num_gpus)
        out = policy.rebalance_experts(stats)
        expected = torch.from_numpy(
            DefaultEplbPolicy.rebalance_experts_hierarchical(
                weights.numpy(), num_replicas, 1, 1, num_gpus
            )
        )
        assert torch.equal(out, expected)

    # EplbLayerState defaults have local fields unset (None / 0).
    ls = EplbLayerState()
    assert ls.local_logical_to_physical_map is None
    assert ls.local_replica_count is None
    assert ls.local_spillover_pct == 0

    # StageEpLlRoutingKernel warmup keys stay untouched when OFF.
    owner = StageEpLlRoutingKernel()
    keys_off = owner.get_warmup_keys(top_k=6, enable_eplb=True)
    assert all(not k.enable_local_eplb for k in keys_off)


@pytest.mark.parametrize(
    "num_logical, num_redundant, num_nodes, num_gpus",
    [
        (384, 32, 2, 16),  # 2n EP16, 26 experts/GPU
        (384, 48, 2, 16),  # 2n EP16, 27 experts/GPU
        (384, 48, 3, 24),  # 3n EP24, 18 experts/GPU (c33 5P+3D target)
    ],
)
@pytest.mark.parametrize("alpha", [0.7, 0.85, 1.0])
def test_node_locality_placement_and_rdma_reduction(
    monkeypatch, num_logical, num_redundant, num_nodes, num_gpus, alpha
):
    """Verify legal placement, 100% Top-K per-node coverage, >=20% RDMA cut,
    and controlled per-GPU load balance on 2n EP16 and 3n EP24 Zipf loads."""
    num_physical = num_logical + num_redundant
    slots_per_node = num_physical // num_nodes
    weights = _zipf_weights(2, num_logical, alpha=alpha, seed=11)
    stats = EplbStats(weights, num_physical, 1, num_nodes, num_gpus)
    policy = DefaultEplbPolicy()

    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "0")
    base_p2l = policy.rebalance_experts(stats)

    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "1")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", "0")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "0")
    loc_p2l = policy.rebalance_experts(stats)

    assert loc_p2l.shape == (2, num_physical)
    assert int(loc_p2l.min()) >= 0 and int(loc_p2l.max()) < num_logical

    _, logcnt = compute_logical_maps(loc_p2l, num_logical)
    assert torch.all(logcnt >= 1)
    assert torch.all(logcnt.sum(dim=1) == num_physical)

    expected_auto_k = min(
        num_logical, num_redundant // num_nodes, num_redundant // (num_nodes - 1)
    )
    for layer in range(2):
        w_np = weights[layer].numpy()
        row = loc_p2l[layer].numpy()
        top_k_experts = np.argsort(-w_np, kind="stable")[:expected_auto_k]
        node_sets = [
            set(row[n * slots_per_node : (n + 1) * slots_per_node].tolist())
            for n in range(num_nodes)
        ]
        # 100% of auto Top-K hot experts have >= 1 replica on every node.
        for e in top_k_experts:
            if w_np[e] > w_np.mean():
                for n in range(num_nodes):
                    assert int(e) in node_sets[n]

        # Every expert with >= num_nodes total replicas covers all nodes.
        for e in range(num_logical):
            c = int(logcnt[layer, e].item())
            if c >= num_nodes:
                for n in range(num_nodes):
                    assert e in node_sets[n]
            elif c >= 2:
                covered = sum(e in node_sets[n] for n in range(num_nodes))
                assert covered == c

        # Full multi-rank token-level routing simulation.
        base_metrics = _simulate_cluster_routing(
            base_p2l[layer],
            w_np,
            num_nodes=num_nodes,
            num_gpus=num_gpus,
            tokens_per_rank=384,
            use_local=False,
            seed=100 + layer,
        )
        loc_metrics = _simulate_cluster_routing(
            loc_p2l[layer],
            w_np,
            num_nodes=num_nodes,
            num_gpus=num_gpus,
            tokens_per_rank=384,
            use_local=True,
            spillover_pct=0,
            seed=100 + layer,
        )
        reduction = (
            base_metrics["cross_node_frac"] - loc_metrics["cross_node_frac"]
        ) / base_metrics["cross_node_frac"]
        assert reduction >= 0.20, (
            f"Expected >=20% cross-node reduction, got {reduction:.1%} "
            f"(base={base_metrics['cross_node_frac']:.3f}, "
            f"loc={loc_metrics['cross_node_frac']:.3f})"
        )
        # Single-GPU max load stays tightly controlled.
        assert loc_metrics["gpu_imbalance"] <= 1.15


def test_explicit_hot_experts_quota_and_edge_weights(monkeypatch):
    """Explicit VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS, extreme skew, and zeros."""
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "1")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", "20")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "0")

    weights = _zipf_weights(1, 384, alpha=0.8, seed=3)
    p2l = DefaultEplbPolicy().rebalance_experts(EplbStats(weights, 432, 1, 3, 24))
    top_20 = np.argsort(-weights[0].numpy(), kind="stable")[:20]
    row = p2l[0].numpy()
    for n in range(3):
        node_set = set(row[n * 144 : (n + 1) * 144].tolist())
        for e in top_20:
            assert int(e) in node_set

    # Extreme single-expert skew in auto mode must not starve the hot expert.
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", "0")
    extreme = torch.ones((1, 384), dtype=torch.float32)
    extreme[0, 5] = 50000.0
    p2l_ext = DefaultEplbPolicy().rebalance_experts(EplbStats(extreme, 432, 1, 3, 24))
    _, cnt_ext = compute_logical_maps(p2l_ext, 384)
    assert int(cnt_ext[0, 5].item()) >= 45
    for n in range(3):
        seg = p2l_ext[0, n * 144 : (n + 1) * 144]
        assert int((seg == 5).sum().item()) >= 15

    # All-zero and uniform weights must produce legal placements without errors.
    for w in (torch.zeros((1, 384)), torch.ones((1, 384))):
        p2l_edge = DefaultEplbPolicy().rebalance_experts(EplbStats(w, 432, 1, 3, 24))
        _, cnt_edge = compute_logical_maps(p2l_edge, 384)
        assert torch.all(cnt_edge >= 1) and int(cnt_edge.sum()) == 432


@pytest.mark.parametrize(
    "num_physical, num_nodes, num_gpus, waves, uneven",
    [
        (432, 3, 24, 2, False),  # 18 = 9 + 9
        (432, 3, 24, 3, False),  # 18 = 6 + 6 + 6
        (416, 2, 16, 3, True),  # 26 = 9 + 9 + 8
        (432, 2, 16, 2, True),  # 27 = 14 + 13
    ],
)
def test_wave_balancing_preserved_with_node_locality(
    monkeypatch, num_physical, num_nodes, num_gpus, waves, uneven
):
    """Wave-pipelined expert placement balances wave loads while preserving
    per-GPU expert multisets and 100% Top-K node coverage."""
    weights = _zipf_weights(1, 384, alpha=0.9, seed=19)
    slots_per_gpu = num_physical // num_gpus

    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "1")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", "0")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", str(waves))
    monkeypatch.setenv(
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN", "1" if uneven else "0"
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "0")
    p2l_nowave = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weights, num_physical, 1, num_nodes, num_gpus)
    )

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    p2l_wave = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weights, num_physical, 1, num_nodes, num_gpus)
    )

    # Pure intra-GPU bijection: same multiset of experts on every GPU.
    for g in range(num_gpus):
        s, e = g * slots_per_gpu, (g + 1) * slots_per_gpu
        assert sorted(p2l_wave[0, s:e].tolist()) == sorted(p2l_nowave[0, s:e].tolist())

    # Check wave balance is tightly equalized compared to un-waved LPT order.
    q, r = divmod(slots_per_gpu, waves)
    caps = [q + (1 if i < r else 0) for i in range(waves)]
    w_np = weights[0].numpy()
    _, logcnt = compute_logical_maps(p2l_wave, 384)
    cnt_np = logcnt[0].numpy()
    wave_spreads = []
    for g in range(num_gpus):
        s = g * slots_per_gpu
        off = 0
        w_loads = []
        for c in caps:
            exps = p2l_wave[0, s + off : s + off + c].numpy()
            w_loads.append(float(np.sum(w_np[exps] / cnt_np[exps])))
            off += c
        wave_spreads.append(max(w_loads) / max(float(np.mean(w_loads)), 1e-9))
    assert float(np.mean(wave_spreads)) <= 1.15


def test_per_rank_cyclic_rotation_balances_batch_size_one():
    """Cyclic rotation across ranks on the same node splits B=1 traffic evenly."""
    # 2 nodes, 8 GPUs/node (EP16), 2 slots/GPU -> 32 slots.
    # Expert 0 has 2 local replicas on Node 0 (slots 0 on GPU0 and 8 on GPU4).
    p2l = torch.arange(32, dtype=torch.long) % 16
    p2l[0] = 0
    p2l[8] = 0
    # Ensure no other slots on Node 0 have expert 0.
    for s in range(16):
        if s not in (0, 8) and int(p2l[s]) == 0:
            p2l[s] = 1

    global_l2p, global_rc = compute_logical_maps(p2l, 16)
    chosen_slots = []
    for rank in range(8):
        local_l2p, local_rc = compute_local_logical_maps(p2l, 16, rank, 16, 2)
        assert int(local_rc[0].item()) == 2
        # Single token (token_idx = 0 only)
        phys = map_logical_to_physical_cpu(
            torch.tensor([[0]], dtype=torch.int64),
            global_l2p,
            global_rc,
            local_logical_to_physical=local_l2p,
            local_replica_count=local_rc,
        )
        chosen_slots.append(int(phys[0, 0].item()))

    assert chosen_slots.count(0) == 4
    assert chosen_slots.count(8) == 4


def test_spillover_pct_controls_remote_overflow_and_burst_protection():
    """VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT controls local->global spillover."""
    # 3 nodes, 3 GPUs (1 GPU/node), 3 logical experts, 6 physical slots.
    # Expert 0 has 1 replica on every node: physical slots 0 (N0), 2 (N1), 4 (N2).
    p2l = torch.tensor([0, 1, 0, 2, 0, 1], dtype=torch.long)
    global_l2p, global_rc = compute_logical_maps(p2l, 3)
    local_l2p, local_rc = compute_local_logical_maps(
        p2l, 3, ep_rank=0, ep_size=3, num_nodes=3
    )
    assert int(local_rc[0].item()) == 1
    assert int(local_l2p[0, 0].item()) == 0

    logical_ids = torch.zeros((6000, 1), dtype=torch.int64)

    # 0% spillover -> 100% stay on local slot 0.
    phys_0 = map_logical_to_physical_cpu(
        logical_ids,
        global_l2p,
        global_rc,
        local_logical_to_physical=local_l2p,
        local_replica_count=local_rc,
        local_spillover_pct=0,
    )
    assert torch.all(phys_0 == 0)

    # 30% spillover -> ~30% go global (2/3 of those = ~20% remote slots {2, 4}).
    phys_30 = map_logical_to_physical_cpu(
        logical_ids,
        global_l2p,
        global_rc,
        local_logical_to_physical=local_l2p,
        local_replica_count=local_rc,
        local_spillover_pct=30,
    )
    assert torch.all(p2l[phys_30] == 0)
    remote_frac_30 = float((phys_30 != 0).float().mean().item())
    assert 0.16 <= remote_frac_30 <= 0.24

    # 100% spillover -> bit-exact match with pure global routing.
    phys_100 = map_logical_to_physical_cpu(
        logical_ids,
        global_l2p,
        global_rc,
        local_logical_to_physical=local_l2p,
        local_replica_count=local_rc,
        local_spillover_pct=100,
    )
    phys_global = map_logical_to_physical_cpu(logical_ids, global_l2p, global_rc)
    assert torch.equal(phys_100, phys_global)

    # Padding (-1) is preserved and never recorded.
    padded = torch.tensor([[0], [-1], [2], [-1]], dtype=torch.int64)
    load = torch.zeros(6, dtype=torch.int32)
    out = map_logical_to_physical_cpu(
        padded,
        global_l2p,
        global_rc,
        expert_load=load,
        record_enabled=torch.tensor(True),
        num_unpadded_tokens=torch.tensor(3, dtype=torch.int32),
        local_logical_to_physical=local_l2p,
        local_replica_count=local_rc,
        local_spillover_pct=0,
    )
    assert out[0, 0].item() == 0
    assert out[1, 0].item() == -1
    assert out[2, 0].item() == 3  # expert 2 has no local copy on N0 -> global slot 3
    assert out[3, 0].item() == -1
    assert int(load.sum().item()) == 2


def test_inplace_commit_preserves_static_tensor_addresses_cg_safe():
    """Sync and async EPLB commits refresh local tables in-place without
    changing data_ptr() on model state or any EplbLayerState view."""
    num_layers, num_logical, max_slots = 2, 12, 5
    ep_size, num_nodes, ep_rank = 8, 2, 1

    init_p2l = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 0, 1, 6, 7, 8, 9, 10, 11, 2, 3],
            [6, 7, 8, 9, 10, 11, 0, 1, 0, 1, 2, 3, 4, 5, 4, 5],
        ],
        dtype=torch.long,
    )
    global_l2p = torch.full((num_layers, num_logical, max_slots), -1, dtype=torch.long)
    global_rc = torch.zeros((num_layers, num_logical), dtype=torch.long)
    local_l2p = torch.full((num_layers, num_logical, max_slots), -1, dtype=torch.long)
    local_rc = torch.zeros((num_layers, num_logical), dtype=torch.long)
    loads = torch.zeros_like(init_p2l)

    layers = [SimpleNamespace(eplb_state=EplbLayerState()) for _ in range(num_layers)]
    for i, layer in enumerate(layers):
        layer.eplb_state.set_layer_state(i, loads, global_l2p, global_rc)
    fake_model = SimpleNamespace(moe_layers=layers)
    propagate_locality_layer_state(
        fake_model, local_l2p, local_rc, local_spillover_pct=15
    )

    ms = EplbModelState(
        physical_to_logical_map=init_p2l.clone(),
        physical_to_logical_map_buffer=init_p2l.clone(),
        logical_to_physical_map=global_l2p,
        logical_replica_count=global_rc,
        expert_load_pass=loads,
        expert_load_pass_buffer=loads,
        expert_load_window=loads.unsqueeze(0),
        last_expert_load=global_rc,
        model_name="cg-test",
        model=fake_model,
        expert_buffer=[],
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=MagicMock(),
        local_logical_to_physical_map=local_l2p,
        local_replica_count=local_rc,
        locality_ep_rank=ep_rank,
        locality_ep_size=ep_size,
        locality_num_nodes=num_nodes,
    )

    model_l2p_ptr = ms.local_logical_to_physical_map.data_ptr()
    model_rc_ptr = ms.local_replica_count.data_ptr()
    layer_ptrs = [
        (
            layer.eplb_state.local_logical_to_physical_map.data_ptr(),
            layer.eplb_state.local_replica_count.data_ptr(),
        )
        for layer in layers
    ]

    # 1) Full sync commit.
    ms._commit_eplb_maps(init_p2l)
    assert ms.local_logical_to_physical_map.data_ptr() == model_l2p_ptr
    assert ms.local_replica_count.data_ptr() == model_rc_ptr
    for i, layer in enumerate(layers):
        ls = layer.eplb_state
        assert ls.local_logical_to_physical_map.data_ptr() == layer_ptrs[i][0]
        assert ls.local_replica_count.data_ptr() == layer_ptrs[i][1]
        assert ls.local_spillover_pct == 15

    # Node 0 owns slots [0:8]; in layer 0, expert 0 is at slots 0 and 6.
    ls0 = layers[0].eplb_state
    ls1 = layers[1].eplb_state
    assert int(ls0.local_replica_count[0].item()) == 2
    assert set(ls0.local_logical_to_physical_map[0, :2].tolist()) == {0, 6}
    assert torch.all(ls0.local_logical_to_physical_map[0, 2:] == -1)
    # Expert 6 only exists on Node 1 in layer 0 -> local_replica_count == 0.
    assert int(ls0.local_replica_count[6].item()) == 0
    assert torch.all(ls0.local_logical_to_physical_map[6] == -1)

    # 2) Async per-layer commit on layer 0 only (layer 1 untouched).
    layer1_before = ls1.local_logical_to_physical_map.clone()
    new_layer0 = torch.tensor(
        [6, 7, 8, 9, 10, 11, 6, 7, 0, 1, 2, 3, 4, 5, 0, 1], dtype=torch.long
    )
    ms._commit_eplb_maps_for_layer(new_layer0, layer=0)
    assert ms.local_logical_to_physical_map.data_ptr() == model_l2p_ptr
    assert ms.local_replica_count.data_ptr() == model_rc_ptr
    assert ls0.local_logical_to_physical_map.data_ptr() == layer_ptrs[0][0]
    assert int(ls0.local_replica_count[6].item()) == 2
    assert int(ls0.local_replica_count[0].item()) == 0
    assert torch.equal(ls1.local_logical_to_physical_map, layer1_before)


def test_stage_ep_ll_routing_cpu_uses_local_eplb_state(monkeypatch):
    """End-to-end stage_ep_ll_routing CPU path honors local EPLB maps."""
    p2l = torch.tensor([0, 1, 2, 3, 0, 1, 4, 5], dtype=torch.long)
    global_l2p, global_rc = compute_logical_maps(p2l, 6)
    local_l2p, local_rc = compute_local_logical_maps(
        p2l, 6, ep_rank=0, ep_size=4, num_nodes=2
    )
    load = torch.zeros(8, dtype=torch.int32)
    ls = EplbLayerState(
        expert_load_view=load,
        logical_to_physical_map=global_l2p,
        logical_replica_count=global_rc,
        should_record_tensor=torch.tensor(True),
        num_unpadded_tokens_tensors=[torch.tensor(4, dtype=torch.int32)],
        local_logical_to_physical_map=local_l2p,
        local_replica_count=local_rc,
        local_spillover_pct=0,
    )
    src_ids = torch.tensor([[0, 4], [1, 5], [0, 1], [2, 4]], dtype=torch.int32)
    src_weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    dst_ids = torch.full((6, 2), -99, dtype=torch.int64)
    dst_weights = torch.full((6, 2), -1.0, dtype=torch.float32)

    stage_ep_ll_routing(src_ids, src_weights, dst_ids, dst_weights, eplb_state=ls)

    # Experts 0, 1, 2 live on Node 0 (slots 0..3) -> routed locally to slots < 4.
    assert int(dst_ids[0, 0].item()) == 0
    assert int(dst_ids[1, 0].item()) == 1
    assert int(dst_ids[2, 0].item()) == 0
    assert int(dst_ids[2, 1].item()) == 1
    assert int(dst_ids[3, 0].item()) == 2
    # Experts 4, 5 only live on Node 1 (slots 6, 7) -> global fallback.
    assert int(dst_ids[0, 1].item()) == 6
    assert int(dst_ids[1, 1].item()) == 7
    assert int(dst_ids[3, 1].item()) == 6
    # Tail padding preserved.
    assert torch.all(dst_ids[4:] == -1)
    assert torch.all(dst_weights[4:] == 0.0)
    assert int(load.sum().item()) == 8

    # Warmup keys include local EPLB specialization when D27-A is enabled.
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "1")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "10")
    owner = StageEpLlRoutingKernel()
    keys_on = owner.get_warmup_keys(top_k=6, enable_eplb=True)
    local_keys = [k for k in keys_on if k.enable_local_eplb]
    assert len(local_keys) == 2
    assert all(k.local_spillover_pct == 10 for k in local_keys)
    for k in local_keys:
        w = owner.warmup_inputs(k)
        assert "local_logical_to_physical" in w
        assert "local_replica_count" in w
        assert w["local_spillover_pct"] == 10


def test_should_rearrange_for_locality_and_policy_process_ipc(monkeypatch):
    """Locality rearrange gate triggers on non-local placement and settles
    once converged; EplbPolicyProcess IPC matches in-process placement."""
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "1")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS", "0")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "0")

    weights = _zipf_weights(2, 64, alpha=0.9, seed=5)
    num_replicas, num_nodes, num_gpus = 72, 3, 12

    # Build a globally balanced placement that lacks multi-node hot coverage.
    non_local = torch.from_numpy(
        DefaultEplbPolicy.rebalance_experts_hierarchical(
            weights.numpy(), num_replicas, 1, 1, num_gpus
        )
    )
    local_opt = torch.from_numpy(
        rebalance_experts_node_locality(
            weights.numpy(), num_replicas, num_nodes, num_gpus
        )
    )
    cross_before = estimate_cross_node_fraction(non_local, weights, num_nodes, num_gpus)
    cross_after = estimate_cross_node_fraction(local_opt, weights, num_nodes, num_gpus)
    assert cross_after < cross_before * 0.85

    assert should_rearrange_for_locality(
        non_local, weights, num_nodes, num_gpus, min_gain=0.05
    )
    assert not should_rearrange_for_locality(
        local_opt, weights, num_nodes, num_gpus, min_gain=0.05
    )

    # EplbPolicyProcess IPC matches in-process policy exactly.
    policy = DefaultEplbPolicy()
    stats = EplbStats(weights, num_replicas, 1, num_nodes, num_gpus)
    expected = policy.rebalance_experts(stats)
    with closing(EplbPolicyProcess(policy)) as process:
        actual = process.rebalance_experts(stats)
    assert torch.equal(actual, expected)


def test_eplb_state_add_model_and_update_mapping_lifecycle(monkeypatch):
    """EplbState.add_model allocates static local maps only when opted in and
    EplbState.update_mapping refreshes them in-place without changing pointers."""
    import vllm.distributed.eplb.eplb_state as eplb_state_mod
    import vllm.distributed.eplb.node_locality as node_locality_mod

    class _FakeLayer:
        def __init__(self) -> None:
            self.eplb_state = EplbLayerState()

        def set_eplb_state(self, idx, load_view, l2p, lrc) -> None:
            self.eplb_state.set_layer_state(idx, load_view, l2p, lrc)

    class _FakeModel:
        num_moe_layers = 2
        num_routed_experts = 12
        num_logical_experts = 12
        num_redundant_experts = 4
        num_physical_experts = 16
        num_local_physical_experts = 2
        num_expert_groups = 1

        def __init__(self) -> None:
            self.moe_layers = [_FakeLayer(), _FakeLayer()]
            self.expert_weights: list[Any] = []

        def set_eplb_state(self, load_view, l2p, lrc) -> None:
            for i, layer in enumerate(self.moe_layers):
                layer.set_eplb_state(i, load_view, l2p, lrc)

    def _make_parallel_cfg():
        cfg = MagicMock()
        cfg.enable_eplb = True
        cfg.enable_elastic_ep = False
        cfg.num_ubatches = 1
        cfg.eplb_config = MagicMock(
            use_async=False,
            rebalance=False,
            initial_placement=None,
            window_size=4,
            step_interval=8,
            initial_step_interval=None,
            policy="default",
            log_balancedness=False,
            communicator=None,
        )
        return cfg

    monkeypatch.setattr(eplb_state_mod, "hash_config_cached", lambda cfg: cfg.model)
    topo = EpNodeTopology(
        ep_rank=0, ep_size=8, num_nodes=2, node_rank=0, local_rank_in_node=0
    )
    monkeypatch.setattr(node_locality_mod, "resolve_ep_node_topology", lambda: topo)

    # 1) Default OFF: no local tables allocated.
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "0")
    model_off = _FakeModel()
    model_cfg = SimpleNamespace(model="fake-dsv41")
    state_off = EplbState(_make_parallel_cfg(), torch.device("cpu"))
    state_off.add_model(model_off, model_cfg)
    ms_off = state_off.model_states["fake-dsv41"]
    assert ms_off.local_logical_to_physical_map is None
    assert ms_off.local_replica_count is None
    assert model_off.moe_layers[0].eplb_state.local_logical_to_physical_map is None

    # 2) Opt-in ON: static local tables allocated, propagated, updated in-place.
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "1")
    monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT", "12")
    model_on = _FakeModel()
    state_on = EplbState(_make_parallel_cfg(), torch.device("cpu"))
    state_on.add_model(model_on, model_cfg)
    ms_on = state_on.model_states["fake-dsv41"]
    assert ms_on.local_logical_to_physical_map is not None
    assert ms_on.local_replica_count is not None
    ls0 = model_on.moe_layers[0].eplb_state
    assert ls0.local_logical_to_physical_map is not None
    assert ls0.local_replica_count is not None
    assert ls0.local_spillover_pct == 12

    l2p_ptr = ls0.local_logical_to_physical_map.data_ptr()
    rc_ptr = ls0.local_replica_count.data_ptr()
    # Initial placement puts [0..7] on Node 0 -> expert 10 is absent locally.
    assert int(ls0.local_replica_count[10].item()) == 0

    new_p2l = torch.tensor(
        [
            [10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3],
        ],
        dtype=torch.long,
    )
    state_on.update_mapping(model_cfg, new_p2l)
    assert ls0.local_logical_to_physical_map.data_ptr() == l2p_ptr
    assert ls0.local_replica_count.data_ptr() == rc_ptr
    assert int(ls0.local_replica_count[10].item()) == 1
    assert int(ls0.local_logical_to_physical_map[10, 0].item()) == 0
