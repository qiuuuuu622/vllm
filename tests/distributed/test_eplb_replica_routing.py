# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for rank-mixed and atomic round-robin EPLB replica routing."""

import inspect
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.distributed.eplb.eplb_state import (
    EplbLayerState,
    EplbState,
    compute_logical_maps,
    init_replica_rr_cursor,
)
from vllm.distributed.eplb.node_locality import (
    compute_local_logical_maps,
    map_logical_to_physical_cpu,
)
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.eplb_triton import (
    KNUTH_MULTIPLIER,
    REPLICA_ROUTING_ATOMIC_RR,
    REPLICA_ROUTING_LEGACY,
    REPLICA_ROUTING_RANK_HASH,
    eplb_map_and_record,
    parse_replica_routing_mode,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_ep_ll_kernels import (  # noqa: E501
    StageEpLlRoutingKernel,
    stage_ep_ll_routing,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    eplb_map_to_physical_and_record,
)
from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk_eplb_split


def _build_zipf_placement(
    num_logical: int,
    num_physical: int,
    ep_size: int,
    alpha: float = 0.85,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor]:
    """Build a greedy LPT EPLB placement for a single layer."""
    weights = 1.0 / (np.arange(1, num_logical + 1, dtype=np.float64) ** alpha)
    weights /= weights.sum()
    counts = np.ones(num_logical, dtype=np.int64)
    for _ in range(num_physical - num_logical):
        counts[int(np.argmax(weights / counts))] += 1

    slots_per_gpu = num_physical // ep_size
    items: list[tuple[float, int]] = []
    for expert_id in range(num_logical):
        rep_w = float(weights[expert_id] / counts[expert_id])
        for _ in range(int(counts[expert_id])):
            items.append((rep_w, expert_id))
    items.sort(key=lambda pair: (-pair[0], pair[1]))

    gpu_w = np.zeros(ep_size, dtype=np.float64)
    gpu_c = np.zeros(ep_size, dtype=np.int64)
    gpu_slots: list[list[int]] = [[] for _ in range(ep_size)]
    for rep_w, expert_id in items:
        rank = min(
            (r for r in range(ep_size) if gpu_c[r] < slots_per_gpu),
            key=lambda r: (gpu_w[r], r),
        )
        gpu_slots[rank].append(expert_id)
        gpu_w[rank] += rep_w
        gpu_c[rank] += 1

    p2l = torch.tensor(
        [e for rank_slots in gpu_slots for e in rank_slots], dtype=torch.int64
    )
    l2p, rc = compute_logical_maps(p2l, num_logical)
    return p2l, weights, l2p, rc


def test_env_registration_and_compile_factors(monkeypatch):
    """VLLM_EPLB_REPLICA_ROUTING is registered, validated, and a compile factor."""
    assert "VLLM_EPLB_REPLICA_ROUTING" in envs.environment_variables
    assert "VLLM_EPLB_REPLICA_ROUTING" in COMPILE_FACTORS
    assert "VLLM_EPLB_REPLICA_ROUTING" not in NOT_COMPILE_FACTORS

    monkeypatch.delenv("VLLM_EPLB_REPLICA_ROUTING", raising=False)
    assert envs.VLLM_EPLB_REPLICA_ROUTING == "legacy"

    for val, code in (
        ("legacy", REPLICA_ROUTING_LEGACY),
        ("rank_hash", REPLICA_ROUTING_RANK_HASH),
        ("RANK_HASH", REPLICA_ROUTING_RANK_HASH),
        ("atomic_rr", REPLICA_ROUTING_ATOMIC_RR),
        ("Atomic_RR", REPLICA_ROUTING_ATOMIC_RR),
    ):
        monkeypatch.setenv("VLLM_EPLB_REPLICA_ROUTING", val)
        assert parse_replica_routing_mode(envs.VLLM_EPLB_REPLICA_ROUTING) == code

    monkeypatch.setenv("VLLM_EPLB_REPLICA_ROUTING", "bogus_mode")
    with pytest.raises(ValueError, match="VLLM_EPLB_REPLICA_ROUTING"):
        _ = envs.VLLM_EPLB_REPLICA_ROUTING

    assert parse_replica_routing_mode(None) == REPLICA_ROUTING_LEGACY
    assert parse_replica_routing_mode(0) == REPLICA_ROUTING_LEGACY
    assert parse_replica_routing_mode(1) == REPLICA_ROUTING_RANK_HASH
    assert parse_replica_routing_mode(2) == REPLICA_ROUTING_ATOMIC_RR
    with pytest.raises(ValueError):
        parse_replica_routing_mode(99)
    with pytest.raises(ValueError):
        parse_replica_routing_mode(True)
    with pytest.raises(ValueError):
        parse_replica_routing_mode("unknown")


def test_legacy_mode_exact_backward_compat():
    """Legacy mode preserves exact Knuth modulo behavior and default state."""
    ls = EplbLayerState()
    assert ls.ep_rank == 0
    assert ls.replica_routing_mode == REPLICA_ROUTING_LEGACY
    assert ls.replica_rr_cursor is None

    # 4 logical experts with replica counts [2, 3, 1, 2].
    p2l = torch.tensor([0, 1, 2, 3, 0, 1, 3, 1], dtype=torch.int64)
    l2p, rc = compute_logical_maps(p2l, 4)
    logical_ids = torch.tensor(
        [[0, 1, 2], [0, 3, -1], [0, 1, 4], [0, 3, 1]], dtype=torch.int64
    )
    load = torch.zeros(p2l.numel(), dtype=torch.int32)
    out_r0 = map_logical_to_physical_cpu(
        logical_ids,
        l2p,
        rc,
        expert_load=load,
        record_enabled=torch.tensor(True),
        num_unpadded_tokens=torch.tensor(3, dtype=torch.int32),
        ep_rank=0,
        routing_mode="legacy",
    )
    out_r17 = map_logical_to_physical_cpu(
        logical_ids, l2p, rc, ep_rank=17, routing_mode="legacy"
    )
    # Legacy ignores ep_rank completely.
    assert torch.equal(out_r0, out_r17)

    # Exact formula check + documented flaws:
    # 1) token_idx=0 always hits replica slot 0 for every expert.
    assert out_r0[0, 0].item() == l2p[0, 0].item()
    assert out_r0[0, 1].item() == l2p[1, 0].item()
    # 2) replicas=2 parity lock: even tokens -> slot 0, odd tokens -> slot 1.
    for t in range(4):
        expected_slot = ((t * KNUTH_MULTIPLIER) & 0xFFFFFFFF) % 2
        assert expected_slot == (t % 2)
        assert out_r0[t, 0].item() == l2p[0, expected_slot].item()
    # Padding (-1) and out-of-range (4) map to -1; only first 3 tokens recorded.
    assert out_r0[1, 2].item() == -1
    assert out_r0[2, 2].item() == -1
    assert int(load.sum().item()) == 7


def test_rank_hash_decorrelation_and_uniformity():
    """rank_hash fixes parity lock, token=0 collision, and cross-rank lockstep."""
    # Expert 0 has 2 replicas; experts 1..5 have 3, 4, 5, 6, 8 replicas.
    rep_counts = [2, 3, 4, 5, 6, 8]
    p2l_list: list[int] = []
    for lid, r in enumerate(rep_counts):
        p2l_list.extend([lid] * r)
    p2l = torch.tensor(p2l_list, dtype=torch.int64)
    num_logical = len(rep_counts)
    l2p, rc = compute_logical_maps(p2l, num_logical)

    # 1) Even-only tokens on replicas=2 break parity lock (legacy gives 100% slot 0).
    even_tokens = torch.zeros((2048, 1), dtype=torch.int64)
    phys_all = map_logical_to_physical_cpu(
        even_tokens, l2p, rc, ep_rank=0, routing_mode="rank_hash"
    )
    even_phys = phys_all[::2, 0]
    counts_even = [
        int((even_phys == l2p[0, 0]).sum().item()),
        int((even_phys == l2p[0, 1]).sum().item()),
    ]
    assert min(counts_even) > 400  # ~512/512 vs legacy 1024/0

    # 2) token_idx=0 across 24 ranks spreads across all replicas for every expert.
    row0 = torch.arange(num_logical, dtype=torch.int64).unsqueeze(0)
    per_rank_row0 = torch.stack(
        [
            map_logical_to_physical_cpu(
                row0, l2p, rc, ep_rank=r, routing_mode="rank_hash"
            )[0]
            for r in range(24)
        ]
    )
    for lid, reps in enumerate(rep_counts):
        chosen = per_rank_row0[:, lid]
        # Every returned physical id maps back to lid.
        assert torch.all(p2l[chosen] == lid)
        # Distinct replicas visited across 24 ranks at token_idx=0.
        assert len(set(chosen.tolist())) >= min(reps, 2)

    # 3) Determinism & legal mapping with invalid/padding entries + load recording.
    g = torch.Generator().manual_seed(7)
    logical_ids = torch.randint(0, num_logical, (64, 4), generator=g)
    logical_ids[5, :] = -1
    logical_ids[9, 2] = num_logical + 3
    load1 = torch.zeros(p2l.numel(), dtype=torch.int32)
    out1 = map_logical_to_physical_cpu(
        logical_ids,
        l2p,
        rc,
        expert_load=load1,
        record_enabled=torch.tensor(True),
        num_unpadded_tokens=torch.tensor(50, dtype=torch.int32),
        ep_rank=11,
        routing_mode="rank_hash",
    )
    out2 = map_logical_to_physical_cpu(
        logical_ids, l2p, rc, ep_rank=11, routing_mode="rank_hash"
    )
    assert torch.equal(out1, out2)
    valid = (logical_ids >= 0) & (logical_ids < num_logical)
    assert torch.equal(p2l[out1[valid]], logical_ids[valid])
    assert torch.all(out1[~valid] == -1)
    # Recorded physical loads sum back to exact unpadded logical counts.
    recovered = torch.zeros(num_logical, dtype=torch.int64)
    recovered.scatter_add_(0, p2l, load1.to(torch.int64))
    unpadded_valid = valid[:50]
    expected_logical = torch.bincount(
        logical_ids[:50][unpadded_valid], minlength=num_logical
    )
    assert torch.equal(recovered, expected_logical)


def test_atomic_rr_exact_balance_and_cursor_invariants():
    """atomic_rr bounds imbalance to <=1, skips replicas==1, wraps int32 safely."""
    # Experts: 0 -> 3 replicas, 1 -> 2 replicas, 2 -> 1 replica, 3 -> 1 replica.
    p2l = torch.tensor([0, 1, 2, 3, 0, 1, 0], dtype=torch.int64)
    num_logical = 4
    l2p, rc = compute_logical_maps(p2l, num_logical)

    # 1) Cursor initialization formula and per-layer independence.
    cursors_r5 = init_replica_rr_cursor(
        num_moe_layers=3,
        num_logical_experts=num_logical,
        ep_rank=5,
        device=torch.device("cpu"),
    )
    assert cursors_r5.shape == (3, num_logical)
    assert cursors_r5.dtype == torch.int32
    expected_init = torch.tensor([35, 36, 37, 38], dtype=torch.int32)
    for layer_idx in range(3):
        assert torch.equal(cursors_r5[layer_idx], expected_init)

    # 2) Intra-rank imbalance <= 1 and replicas==1 / invalid lanes do NOT touch cursor.
    cursor = cursors_r5[0]
    cursor_ptr = cursor.data_ptr()
    logical_ids = torch.tensor(
        [
            [0, 1, 2],
            [0, 1, 3],
            [0, -1, 2],
            [0, 1, 99],
            [0, 0, 1],
        ],
        dtype=torch.int64,
    )
    out = map_logical_to_physical_cpu(
        logical_ids,
        l2p,
        rc,
        ep_rank=5,
        rr_cursor=cursor,
        routing_mode="atomic_rr",
    )
    assert cursor.data_ptr() == cursor_ptr
    # Expert 0 hit 6 times -> exact 2/2/2 split across its 3 replicas.
    e0_phys = out[logical_ids == 0]
    e0_counts = [int((e0_phys == l2p[0, s]).sum().item()) for s in range(3)]
    assert e0_counts == [2, 2, 2]
    # Expert 1 hit 4 times -> exact 2/2 split across its 2 replicas.
    e1_phys = out[logical_ids == 1]
    e1_counts = [int((e1_phys == l2p[1, s]).sum().item()) for s in range(2)]
    assert e1_counts == [2, 2]
    # Cursor incremented ONLY for replicated experts (0: +6, 1: +4; 2 & 3 unchanged!).
    assert cursor.tolist() == [35 + 6, 36 + 4, 37, 38]
    # Layer 1 cursor untouched (independent storage).
    assert torch.equal(cursors_r5[1], expected_init)

    # 3) Persistent rolling phase across steps (1 tok/step stays balanced over 6 steps).
    step_phys = []
    for _ in range(6):
        res = map_logical_to_physical_cpu(
            torch.tensor([[0]], dtype=torch.int64),
            l2p,
            rc,
            ep_rank=5,
            rr_cursor=cursor,
            routing_mode="atomic_rr",
        )
        step_phys.append(int(res[0, 0].item()))
    assert [step_phys.count(int(l2p[0, s].item())) for s in range(3)] == [2, 2, 2]

    # 4) Cross-24-rank staggered init: 1 token of expert 0 per rank -> 8/8/8 split!
    cross_phys = []
    for ep_rank in range(24):
        c = init_replica_rr_cursor(1, num_logical, ep_rank, torch.device("cpu"))[0]
        res = map_logical_to_physical_cpu(
            torch.tensor([[0, 1]], dtype=torch.int64),
            l2p,
            rc,
            ep_rank=ep_rank,
            rr_cursor=c,
            routing_mode="atomic_rr",
        )
        cross_phys.append(res[0].tolist())
    e0_cross = [row[0] for row in cross_phys]
    e1_cross = [row[1] for row in cross_phys]
    assert [e0_cross.count(int(l2p[0, s].item())) for s in range(3)] == [8, 8, 8]
    assert [e1_cross.count(int(l2p[1, s].item())) for s in range(2)] == [12, 12]

    # 5) Signed int32 wraparound across 0x7FFFFFFF -> -2147483648 never fails.
    wrap_cursor = torch.tensor([0x7FFFFFFE, -1, 0, 0], dtype=torch.int32)
    wrap_ids = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=torch.int64)
    wrap_out = map_logical_to_physical_cpu(
        wrap_ids, l2p, rc, rr_cursor=wrap_cursor, routing_mode="atomic_rr"
    )
    assert torch.equal(p2l[wrap_out], wrap_ids)
    # 0x7FFFFFFE -> 0x7FFFFFFF -> -2147483648 -> -2147483647 -> final -2147483646.
    assert int(wrap_cursor[0].item()) == -2147483646
    # -1 -> 0 -> 1 -> 2 -> final 3.
    assert int(wrap_cursor[1].item()) == 3

    # 6) Defensive fallback when rr_cursor is None: falls back cleanly to rank_hash.
    fallback = map_logical_to_physical_cpu(
        wrap_ids, l2p, rc, ep_rank=3, rr_cursor=None, routing_mode="atomic_rr"
    )
    expected_rh = map_logical_to_physical_cpu(
        wrap_ids, l2p, rc, ep_rank=3, routing_mode="rank_hash"
    )
    assert torch.equal(fallback, expected_rh)


@pytest.mark.parametrize("routing_mode", ["rank_hash", "atomic_rr"])
@pytest.mark.parametrize("spillover_pct", [0, 25, 100])
def test_node_locality_interop_all_modes(routing_mode: str, spillover_pct: int):
    """Both rank_hash and atomic_rr work seamlessly with local_logical_to_physical."""
    # 2 nodes, 4 GPUs (2 slots/GPU -> Node 0 owns slots 0..3, Node 1 owns slots 4..7).
    # Expert 0 has 2 local replicas on Node 0 (slots 0, 2) + 1 remote (slot 4).
    # Expert 1 has 1 local replica on Node 0 (slot 1) + 1 remote (slot 5).
    # Expert 2 has 0 local replicas on Node 0 + 2 remote (slots 6, 7).
    p2l = torch.tensor([0, 1, 0, 3, 0, 1, 2, 2], dtype=torch.int64)
    num_logical = 4
    global_l2p, global_rc = compute_logical_maps(p2l, num_logical)
    local_l2p, local_rc = compute_local_logical_maps(
        p2l, num_logical, ep_rank=0, ep_size=4, num_nodes=2
    )
    cursor = (
        init_replica_rr_cursor(1, num_logical, ep_rank=0, device=torch.device("cpu"))[0]
        if routing_mode == "atomic_rr"
        else None
    )
    cursor_before = cursor.clone() if cursor is not None else None

    logical_ids = torch.tensor(
        [[0, 1, 2, 3]] * 40,
        dtype=torch.int64,
    )
    load = torch.zeros(p2l.numel(), dtype=torch.int32)
    phys = map_logical_to_physical_cpu(
        logical_ids,
        global_l2p,
        global_rc,
        expert_load=load,
        record_enabled=torch.tensor(True),
        local_logical_to_physical=local_l2p,
        local_replica_count=local_rc,
        local_spillover_pct=spillover_pct,
        ep_rank=0,
        rr_cursor=cursor,
        routing_mode=routing_mode,
    )
    assert torch.equal(p2l[phys], logical_ids)
    assert int(load.sum().item()) == logical_ids.numel()

    if spillover_pct == 0:
        # Experts 0, 1, 3 stay strictly on Node 0 (slots < 4); expert 2 goes to Node 1.
        assert torch.all(phys[:, 0] < 4)
        assert torch.all(phys[:, 1] == 1)
        assert torch.all(phys[:, 2] >= 6)
        assert torch.all(phys[:, 3] == 3)
        if cursor is not None and cursor_before is not None:
            # Expert 0 has 2 local replicas (+40), expert 2 has 2 global replicas (+40),
            # experts 1 and 3 have 1 effective replica each (cursor unchanged!).
            assert int((cursor[0] - cursor_before[0]).item()) == 40
            assert int((cursor[1] - cursor_before[1]).item()) == 0
            assert int((cursor[2] - cursor_before[2]).item()) == 40
            assert int((cursor[3] - cursor_before[3]).item()) == 0
    elif spillover_pct == 100:
        # Full spillover routes through global tables; expert 0 can hit remote slot 4.
        assert int((phys[:, 0] == 4).sum().item()) > 0


def test_eplb_state_lifecycle_and_stage_ep_ll_routing(monkeypatch):
    """EplbState.add_model/update_mapping + stage_ep_ll_routing + warmup keys."""
    import vllm.distributed.eplb.eplb_state as eplb_state_mod

    class _FakeLayer:
        def __init__(self) -> None:
            self.eplb_state = EplbLayerState()

        def set_eplb_state(self, idx, load_view, l2p, lrc) -> None:
            self.eplb_state.set_layer_state(idx, load_view, l2p, lrc)

    class _FakeModel:
        num_moe_layers = 2
        num_routed_experts = 8
        num_logical_experts = 8
        num_redundant_experts = 4
        num_physical_experts = 12
        num_local_physical_experts = 3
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
            log_balancedness=True,
            log_balancedness_interval=1,
            communicator=None,
        )
        return cfg

    monkeypatch.setattr(eplb_state_mod, "hash_config_cached", lambda cfg: cfg.model)
    monkeypatch.setattr(eplb_state_mod, "_resolve_ep_rank", lambda: 7)
    model_cfg = SimpleNamespace(model="fake-moe")

    # 1) Legacy mode: no rr_cursor allocated.
    monkeypatch.setenv("VLLM_EPLB_REPLICA_ROUTING", "legacy")
    model_leg = _FakeModel()
    state_leg = EplbState(_make_parallel_cfg(), torch.device("cpu"))
    state_leg.add_model(model_leg, model_cfg)
    ms_leg = state_leg.model_states["fake-moe"]
    assert ms_leg.replica_rr_cursor is None
    assert model_leg.moe_layers[0].eplb_state.ep_rank == 7
    assert (
        model_leg.moe_layers[0].eplb_state.replica_routing_mode
        == REPLICA_ROUTING_LEGACY
    )
    assert model_leg.moe_layers[0].eplb_state.replica_rr_cursor is None

    # 2) rank_hash mode: ep_rank + mode set, still zero cursor allocation.
    monkeypatch.setenv("VLLM_EPLB_REPLICA_ROUTING", "rank_hash")
    model_rh = _FakeModel()
    state_rh = EplbState(_make_parallel_cfg(), torch.device("cpu"))
    state_rh.add_model(model_rh, model_cfg)
    ms_rh = state_rh.model_states["fake-moe"]
    assert ms_rh.replica_rr_cursor is None
    ls_rh = model_rh.moe_layers[0].eplb_state
    assert ls_rh.ep_rank == 7
    assert ls_rh.replica_routing_mode == REPLICA_ROUTING_RANK_HASH
    assert ls_rh.replica_rr_cursor is None

    # 3) atomic_rr mode: persistent cursor allocated, CG-safe across update_mapping.
    monkeypatch.setenv("VLLM_EPLB_REPLICA_ROUTING", "atomic_rr")
    model_rr = _FakeModel()
    state_rr = EplbState(_make_parallel_cfg(), torch.device("cpu"))
    state_rr.add_model(model_rr, model_cfg)
    ms_rr = state_rr.model_states["fake-moe"]
    assert ms_rr.replica_rr_cursor is not None
    assert ms_rr.replica_rr_cursor.shape == (2, 8)
    assert ms_rr.replica_rr_cursor.dtype == torch.int32
    ls_rr0 = model_rr.moe_layers[0].eplb_state
    ls_rr1 = model_rr.moe_layers[1].eplb_state
    assert ls_rr0.replica_rr_cursor is not None
    assert ls_rr1.replica_rr_cursor is not None
    ptr0 = ls_rr0.replica_rr_cursor.data_ptr()
    ptr1 = ls_rr1.replica_rr_cursor.data_ptr()
    assert ptr0 != ptr1
    assert ls_rr0.replica_rr_cursor.tolist() == [49 + i for i in range(8)]

    # End-to-end stage_ep_ll_routing CPU execution in rank_hash and atomic_rr modes.
    src_ids = torch.tensor([[0, 1], [0, 2], [0, 3], [0, 7]], dtype=torch.int32)
    src_weights = torch.full((4, 2), 0.5, dtype=torch.float32)
    state_rh.prepare_forward(model_cfg, num_unpadded_tokens=4)
    state_rr.prepare_forward(model_cfg, num_unpadded_tokens=4)
    for ls in (ls_rh, ls_rr0):
        dst_ids = torch.full((6, 2), -99, dtype=torch.int64)
        dst_weights = torch.full((6, 2), -1.0, dtype=torch.float32)
        stage_ep_ll_routing(src_ids, src_weights, dst_ids, dst_weights, eplb_state=ls)
        assert torch.all(dst_ids[4:] == -1)
        assert torch.all(dst_weights[4:] == 0.0)
        assert ls.expert_load_view is not None
        assert int(ls.expert_load_view.sum().item()) == 8

    # Expert 0 has 2 replicas (slots 0 and 8) -> 4 tokens split 2/2 and cursor +4.
    assert ls_rr0.replica_rr_cursor[0].item() == 49 + 4
    # Expert 7 has 1 replica -> cursor unchanged.
    assert ls_rr0.replica_rr_cursor[7].item() == 49 + 7

    # update_mapping preserves cursor pointers and values (no memset, CG-safe).
    snapshot_before = ls_rr0.replica_rr_cursor.clone()
    new_p2l = torch.tensor(
        [
            [7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4],
            [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3],
        ],
        dtype=torch.long,
    )
    state_rr.update_mapping(model_cfg, new_p2l)
    assert ls_rr0.replica_rr_cursor.data_ptr() == ptr0
    assert torch.equal(ls_rr0.replica_rr_cursor, snapshot_before)

    # 4) StageEpLlRoutingKernel warmup keys and spy binding check for all modes.
    for env_mode, expected_code in (
        ("legacy", REPLICA_ROUTING_LEGACY),
        ("rank_hash", REPLICA_ROUTING_RANK_HASH),
        ("atomic_rr", REPLICA_ROUTING_ATOMIC_RR),
    ):
        monkeypatch.setenv("VLLM_EPLB_REPLICA_ROUTING", env_mode)
        monkeypatch.setenv("VLLM_EPLB_NODE_LOCALITY", "0")
        owner = StageEpLlRoutingKernel()
        keys = owner.get_warmup_keys(top_k=6, enable_eplb=True)
        eplb_keys = [k for k in keys if k.enable_eplb]
        assert len(eplb_keys) == 2
        assert all(k.replica_routing_mode == expected_code for k in eplb_keys)
        for key in eplb_keys:
            w = owner.warmup_inputs(key)
            assert w["replica_routing_mode"] == expected_code
            assert ("rr_cursor" in w) is (expected_code == REPLICA_ROUTING_ATOMIC_RR)

        # Verify warmup and runtime launch kwargs match identically on a spy kernel.
        class _SpyKernel:
            arg_names = tuple(
                getattr(StageEpLlRoutingKernel.kernel, "arg_names", None)
                or inspect.signature(StageEpLlRoutingKernel.kernel).parameters
            )

            def __init__(self) -> None:
                self.warmup_calls: list[dict[str, Any]] = []
                self.runtime_calls: list[tuple[Any, dict[str, Any]]] = []

            def warmup(self, **kwargs: Any) -> None:
                self.warmup_calls.append(kwargs)

            def __getitem__(self, grid: Any) -> Any:
                return lambda **kwargs: self.runtime_calls.append((grid, kwargs))

        spy = _SpyKernel()
        owner.kernel = spy
        key0 = eplb_keys[0]
        owner.compile(key0)
        owner(
            torch.zeros((4, 6), dtype=key0.ids_dtype),
            torch.zeros((4, 6), dtype=torch.float32),
            torch.zeros((8, 6), dtype=torch.int64),
            torch.zeros((8, 6), dtype=torch.float32),
            torch.zeros((8, 2), dtype=torch.int64),
            torch.ones((8,), dtype=torch.int64),
            torch.zeros((10,), dtype=torch.int32),
            torch.tensor(True),
            torch.tensor(4, dtype=torch.int32),
            None,
            None,
            torch.zeros((8,), dtype=torch.int32)
            if expected_code == REPLICA_ROUTING_ATOMIC_RR
            else None,
            num_tokens=4,
            dst_tokens=8,
            num_logical=8,
            map_stride=2,
            num_physical=10,
            ep_rank=7,
            replica_routing_mode=expected_code,
            top_k=6,
            block_size=key0.block_size,
            launch_pdl=key0.launch_pdl,
        )
        w_call = dict(spy.warmup_calls[0])
        w_call.pop("grid")
        _, r_call = spy.runtime_calls[0]
        assert w_call.keys() == r_call.keys()
        assert w_call["REPLICA_ROUTING_MODE"] == expected_code
        assert r_call["REPLICA_ROUTING_MODE"] == expected_code
        assert (w_call["rr_cursor"] is None) is (r_call["rr_cursor"] is None)


def test_ep24_decode_imbalance_improvement():
    """EP24 M=232 decode simulation confirms rank_hash & atomic_rr beat legacy."""
    num_logical, num_physical, ep_size, top_k, num_tokens = 384, 432, 24, 6, 232
    slots_per_gpu = num_physical // ep_size
    p2l, weights, l2p, rc = _build_zipf_placement(
        num_logical, num_physical, ep_size, alpha=0.85
    )

    def _run_sim(mode: str, shared_prob: float, steps: int = 40) -> float:
        rng = np.random.default_rng(1234)
        cursors = (
            [
                init_replica_rr_cursor(1, num_logical, r, torch.device("cpu"))[0]
                for r in range(ep_size)
            ]
            if mode == "atomic_rr"
            else [None] * ep_size
        )
        imbs: list[float] = []
        for _ in range(steps):
            shared = rng.choice(num_logical, size=(num_tokens, top_k), p=weights)
            gpu_tok = np.zeros(ep_size, dtype=np.int64)
            for r in range(ep_size):
                arr = shared.copy()
                if shared_prob < 1.0:
                    diff_mask = rng.random((num_tokens, top_k)) > shared_prob
                    arr[diff_mask] = rng.choice(
                        num_logical, size=int(diff_mask.sum()), p=weights
                    )
                lids = torch.from_numpy(arr.astype(np.int64))
                phys = map_logical_to_physical_cpu(
                    lids,
                    l2p,
                    rc,
                    ep_rank=r,
                    rr_cursor=cursors[r],
                    routing_mode=mode,
                )
                # 100% legal physical -> logical mapping on every rank & step.
                assert torch.equal(p2l[phys], lids)
                np.add.at(gpu_tok, phys.numpy().ravel() // slots_per_gpu, 1)
            imbs.append(float(gpu_tok.max() / gpu_tok.mean()))
        return float(np.percentile(imbs, 95))

    # Shared-prefix / aligned decode: rank_hash & atomic_rr eliminate 24-rank lockstep.
    leg_p95 = _run_sim("legacy", shared_prob=0.6, steps=80)
    rh_p95 = _run_sim("rank_hash", shared_prob=0.6, steps=80)
    rr_p95 = _run_sim("atomic_rr", shared_prob=0.6, steps=80)
    assert rh_p95 < leg_p95 - 0.015, (
        f"expected rank_hash ({rh_p95:.4f}) < legacy ({leg_p95:.4f}) - 0.015"
    )
    assert rr_p95 < leg_p95 - 0.015, (
        f"expected atomic_rr ({rr_p95:.4f}) < legacy ({leg_p95:.4f}) - 0.015"
    )

    # Spec-correlated decode: atomic_rr beats both legacy and rank_hash.
    leg_spec = _run_sim("legacy", shared_prob=0.35, steps=80)
    rh_spec = _run_sim("rank_hash", shared_prob=0.35, steps=80)
    rr_spec = _run_sim("atomic_rr", shared_prob=0.35, steps=80)
    assert rh_spec < leg_spec
    assert rr_spec < rh_spec


def test_caller_signature_backward_compat():
    """All updated entrypoints keep new parameters optional with legacy defaults."""
    triton_fn = getattr(eplb_map_and_record, "fn", eplb_map_and_record)
    triton_params = inspect.signature(triton_fn).parameters
    assert triton_params["ep_rank"].default == 0
    assert triton_params["rr_cursor"].default is None
    assert triton_params["routing_mode"].default == REPLICA_ROUTING_LEGACY

    for fn in (eplb_map_to_physical_and_record, dsv4_topk_eplb_split):
        params = inspect.signature(fn).parameters
        assert params["ep_rank"].default == 0
        assert params["replica_routing_mode"].default == REPLICA_ROUTING_LEGACY
        assert params["replica_rr_cursor"].default is None

    cpu_params = inspect.signature(map_logical_to_physical_cpu).parameters
    assert cpu_params["ep_rank"].default == 0
    assert cpu_params["rr_cursor"].default is None
    assert cpu_params["routing_mode"].default == REPLICA_ROUTING_LEGACY

    dispatch_params = inspect.signature(StageEpLlRoutingKernel.dispatch).parameters
    assert dispatch_params["replica_routing_mode"].default == REPLICA_ROUTING_LEGACY
