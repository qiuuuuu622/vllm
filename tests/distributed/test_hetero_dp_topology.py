# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for heterogeneous multi-node DP/EP topologies such as
4-node EP28 with per-node counts (8, 8, 8, 4) where 28 % 4 == 0."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from vllm.distributed import parallel_state
from vllm.distributed.eplb import eplb_state as eplb_state_mod
from vllm.distributed.eplb import node_locality as node_locality_mod
from vllm.distributed.eplb.policy import EplbStats
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.model_executor.model_loader import weight_utils
from vllm.model_executor.warmup import scheduler as warmup_scheduler

EP28_NODE_RANKS = (
    tuple(range(0, 8)),
    tuple(range(8, 16)),
    tuple(range(16, 24)),
    tuple(range(24, 28)),
)

EP24_NODE_RANKS = (
    tuple(range(0, 8)),
    tuple(range(8, 16)),
    tuple(range(16, 24)),
)


def _fake_same_node(node_ranks: tuple[tuple[int, ...], ...]):
    rank_to_node = {r: nid for nid, grp in enumerate(node_ranks) for r in grp}
    world_size = sum(len(grp) for grp in node_ranks)

    def _fn(pg, source_rank: int = 0) -> list[bool]:
        src_node = rank_to_node[source_rank]
        return [rank_to_node[r] == src_node for r in range(world_size)]

    return _fn


def test_discover_node_ranks_ep28_hetero():
    pg = SimpleNamespace(world_size=28)
    with patch.object(
        parallel_state, "in_the_same_node_as", side_effect=_fake_same_node(EP28_NODE_RANKS)
    ):
        discovered = parallel_state._discover_node_ranks(pg)
        assert discovered == EP28_NODE_RANKS
        assert parallel_state._node_count(pg) == 4


def test_is_uniform_contiguous_node_layout():
    # EP28 (8,8,8,4): 28 % 4 == 0, MUST be detected as non-uniform!
    uniform, n_nodes, counts = parallel_state.is_uniform_contiguous_node_layout(
        list(range(28)), EP28_NODE_RANKS
    )
    assert uniform is False
    assert n_nodes == 4
    assert counts == (8, 8, 8, 4)

    # EP24 (8,8,8): uniform and contiguous.
    uniform, n_nodes, counts = parallel_state.is_uniform_contiguous_node_layout(
        list(range(24)), EP24_NODE_RANKS
    )
    assert uniform is True
    assert n_nodes == 3
    assert counts == (8, 8, 8)

    # Single-node EP4: uniform.
    uniform, n_nodes, counts = parallel_state.is_uniform_contiguous_node_layout(
        [0, 1, 2, 3], ((0, 1, 2, 3),)
    )
    assert uniform is True
    assert n_nodes == 1
    assert counts == (4,)

    # Interleaved equal counts across 2 nodes: non-contiguous -> False.
    uniform, n_nodes, counts = parallel_state.is_uniform_contiguous_node_layout(
        [0, 4, 1, 5, 2, 6, 3, 7], ((0, 1, 2, 3), (4, 5, 6, 7))
    )
    assert uniform is False
    assert n_nodes == 2
    assert counts == (4, 4)

    # Subset EP group spanning only the 3 full nodes of (8,8,8,4) -> uniform 3x8.
    uniform, n_nodes, counts = parallel_state.is_uniform_contiguous_node_layout(
        list(range(24)), EP28_NODE_RANKS
    )
    assert uniform is True
    assert n_nodes == 3
    assert counts == (8, 8, 8)


def test_resolve_ep_node_topology_rejects_hetero_unanimously():
    # Every rank in (8,8,8,4) must get None (never mis-grouped into 4x7).
    for ep_rank in range(28):
        ep_group = SimpleNamespace(
            world_size=28, rank_in_group=ep_rank, ranks=list(range(28))
        )
        world_group = SimpleNamespace(world_size=28, rank=ep_rank)
        with (
            patch.object(node_locality_mod, "get_ep_group", return_value=ep_group),
            patch.object(node_locality_mod, "get_node_count", return_value=4),
            patch.object(node_locality_mod, "get_node_ranks", return_value=EP28_NODE_RANKS),
            patch.object(node_locality_mod, "get_world_group", return_value=world_group),
        ):
            assert node_locality_mod.resolve_ep_node_topology() is None

    # (6, 6, 4, 8) has world_size=24, num_nodes=4, 24 // 4 = 6.
    # Ranks on the 6-GPU nodes MUST still return None to stay in consensus with 4/8-GPU nodes.
    skewed_nodes = (
        tuple(range(0, 6)),
        tuple(range(6, 12)),
        tuple(range(12, 16)),
        tuple(range(16, 24)),
    )
    for ep_rank in range(24):
        ep_group = SimpleNamespace(
            world_size=24, rank_in_group=ep_rank, ranks=list(range(24))
        )
        world_group = SimpleNamespace(world_size=24, rank=ep_rank)
        with (
            patch.object(node_locality_mod, "get_ep_group", return_value=ep_group),
            patch.object(node_locality_mod, "get_node_count", return_value=4),
            patch.object(node_locality_mod, "get_node_ranks", return_value=skewed_nodes),
            patch.object(node_locality_mod, "get_world_group", return_value=world_group),
        ):
            assert node_locality_mod.resolve_ep_node_topology() is None

    # Uniform EP24 (8,8,8) resolves exact topology on every rank.
    for ep_rank in range(24):
        ep_group = SimpleNamespace(
            world_size=24, rank_in_group=ep_rank, ranks=list(range(24))
        )
        world_group = SimpleNamespace(world_size=24, rank=ep_rank)
        with (
            patch.object(node_locality_mod, "get_ep_group", return_value=ep_group),
            patch.object(node_locality_mod, "get_node_count", return_value=3),
            patch.object(node_locality_mod, "get_node_ranks", return_value=EP24_NODE_RANKS),
            patch.object(node_locality_mod, "get_world_group", return_value=world_group),
        ):
            topo = node_locality_mod.resolve_ep_node_topology()
            assert topo is not None
            assert topo.num_nodes == 3
            assert topo.node_rank == ep_rank // 8
            assert topo.local_rank_in_node == ep_rank % 8
            assert topo.same_node_ep_ranks is None


def test_node_count_with_rank_mapping_hetero_vs_uniform():
    pg = SimpleNamespace(world_size=28)
    with patch.object(
        eplb_state_mod, "in_the_same_node_as", side_effect=_fake_same_node(EP28_NODE_RANKS)
    ):
        # All 28 ranks surviving across (8,8,8,4) -> non-uniform -> returns 1.
        all_alive = {r: r for r in range(28)}
        assert eplb_state_mod._node_count_with_rank_mapping(pg, all_alive) == 1

        # Scaling down by dropping the 4-GPU node -> uniform (8,8,8) -> returns 3.
        drop_last_node = {r: (r if r < 24 else -1) for r in range(28)}
        assert eplb_state_mod._node_count_with_rank_mapping(pg, drop_last_node) == 3

        # Scaling down to 4 GPUs per node across all 4 nodes -> uniform (4,4,4,4) -> returns 4.
        four_per_node: dict[int, int] = {}
        new_r = 0
        for grp in EP28_NODE_RANKS:
            for i, old_r in enumerate(grp):
                if i < 4:
                    four_per_node[old_r] = new_r
                    new_r += 1
                else:
                    four_per_node[old_r] = -1
        assert eplb_state_mod._node_count_with_rank_mapping(pg, four_per_node) == 4


def test_local_node_rank_and_size_weight_utils_and_warmup():
    with (
        patch.object(parallel_state, "_NODE_RANKS", EP28_NODE_RANKS),
        patch.object(parallel_state, "_NODE_COUNT", 4),
    ):
        # Nodes 0..2 have 8 ranks each -> (0..7, 8).
        for node_idx, base in enumerate((0, 8, 16)):
            seen = []
            for local in range(8):
                rank = base + local
                world = SimpleNamespace(world_size=28, rank=rank, local_rank=local)
                with (
                    patch.object(weight_utils, "get_world_group", return_value=world),
                    patch.object(parallel_state, "get_world_group", return_value=world),
                ):
                    assert weight_utils._node_rank() == (local, 8)
                    assert warmup_scheduler.get_local_rank_and_world_size() == (local, 8)
                seen.append(local)
            assert seen == list(range(8))

        # Node 3 (c33-179) has 4 ranks (24..27) -> (0..3, 4), covering 100% of shard slices.
        files = [f"shard-{i}.safetensors" for i in range(16)]
        covered = set()
        for local in range(4):
            rank = 24 + local
            world = SimpleNamespace(world_size=28, rank=rank, local_rank=local)
            with (
                patch.object(weight_utils, "get_world_group", return_value=world),
                patch.object(parallel_state, "get_world_group", return_value=world),
            ):
                lr, lws = weight_utils._node_rank()
                assert (lr, lws) == (local, 4)
                assert warmup_scheduler.get_local_rank_and_world_size() == (local, 4)
                covered.update(files[lr::lws])
        assert covered == set(files)


def test_eplb_global_policy_ep28_dsv41_target_and_draft():
    """Verify DefaultEplbPolicy with num_nodes=1 on EP28 handles DSv4.1-Flash
    Target (384+36=420 = 28x15, 3-wave 5+5+5) and Draft (128+40=168 = 28x6, 2-wave 3+3)
    with wave_minmax + min_migration_match enabled."""
    rng = np.random.default_rng(42)

    def _zipf(num_layers: int, num_experts: int) -> torch.Tensor:
        base = 1.0 / (np.arange(1, num_experts + 1, dtype=np.float64) ** 0.85)
        rows = []
        for _ in range(num_layers):
            perm = rng.permutation(num_experts)
            row = np.empty_like(base)
            row[perm] = base
            rows.append(row * 10000.0)
        return torch.tensor(np.stack(rows), dtype=torch.float32)

    policy = DefaultEplbPolicy()
    env_overrides = {
        "VLLM_EPLB_WAVE_MINMAX": "1",
        "VLLM_EPLB_MIN_MIGRATION_MATCH": "1",
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE": "1",
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES": "3",
        "VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE": "1",
    }
    with patch.dict("os.environ", env_overrides):
        # Target: 384 logical + 36 redundant = 420 physical = 28 * 15 (3 waves of 5).
        target_weights = _zipf(4, 384)
        old_target = torch.arange(420, dtype=torch.long) % 384
        old_target = old_target.unsqueeze(0).expand(4, -1).clone()
        target_map = policy.rebalance_experts(
            EplbStats(
                global_expert_load_window=target_weights,
                num_replicas=420,
                num_groups=1,
                num_nodes=1,
                num_gpus=28,
            ),
            old_target,
        )
        assert target_map.shape == (4, 420)
        for layer in range(4):
            present = set(target_map[layer].tolist())
            assert present == set(range(384))
            # Check no duplicate logical expert within the same GPU (15 slots/GPU).
            for gpu in range(28):
                gpu_slots = target_map[layer, gpu * 15 : (gpu + 1) * 15].tolist()
                assert len(gpu_slots) == 15

        # Draft: 128 logical + 40 redundant = 168 physical = 28 * 6 (2 waves of 3).
        draft_weights = _zipf(3, 128)
        old_draft = (torch.arange(168, dtype=torch.long) % 128).unsqueeze(0).expand(3, -1).clone()
        draft_map = policy.rebalance_experts(
            EplbStats(
                global_expert_load_window=draft_weights,
                num_replicas=168,
                num_groups=1,
                num_nodes=1,
                num_gpus=28,
            ),
            old_draft,
        )
        assert draft_map.shape == (3, 168)
        for layer in range(3):
            assert set(draft_map[layer].tolist()) == set(range(128))


def test_eplb_state_rearrange_downgrades_hetero_ep28_to_global():
    """End-to-end EplbState.rearrange check: EP28 (8,8,8,4) has 28 % 4 == 0
    but MUST pass num_nodes=1 to policy, while uniform EP24 (8,8,8) keeps
    num_nodes=3."""
    recorded_num_nodes: list[int] = []

    class _RecordingPolicy:
        def rebalance_experts(self, stats: EplbStats, old_map=None) -> torch.Tensor:
            recorded_num_nodes.append(stats.num_nodes)
            return old_map.clone()

    def _run_case(num_gpus: int, node_ranks: tuple[tuple[int, ...], ...]) -> int:
        recorded_num_nodes.clear()
        num_layers = 2
        num_logical = 384
        num_physical = num_gpus * 15
        p2l = (torch.arange(num_physical, dtype=torch.long) % num_logical).unsqueeze(0).expand(num_layers, -1).clone()
        model = SimpleNamespace(
            num_moe_layers=num_layers,
            num_logical_experts=num_logical,
            num_physical_experts=num_physical,
            num_expert_groups=1,
            expert_weights=[],
        )
        model_state = SimpleNamespace(
            model=model,
            model_name="dsv41",
            physical_to_logical_map=p2l,
            expert_load_window=torch.ones((1, num_layers, num_physical), dtype=torch.int64),
            last_expert_load=torch.ones((num_layers, num_logical), dtype=torch.int64),
            communicator=SimpleNamespace(),
            expert_buffer=[],
            _commit_eplb_maps=lambda **kw: None,
        )
        state = object.__new__(eplb_state_mod.EplbState)
        state.model_states = {"m": model_state}
        state.policy = _RecordingPolicy()
        state.is_async = False
        state.device = torch.device("cpu")
        state.expert_load_window_size = 1
        state.parallel_config = SimpleNamespace(
            eplb_config=SimpleNamespace(min_rearrange_gain=0.0)
        )
        state._allreduce_list = lambda xs: xs
        state.clear_initial_rearrangement = lambda: None
        state._diag_step = 0

        fake_pg = SimpleNamespace(size=lambda: num_gpus, rank=lambda: 0)
        fake_ep_group = SimpleNamespace(
            device_group=fake_pg,
            ranks=list(range(num_gpus)),
            rank_in_group=0,
            world_size=num_gpus,
        )
        with (
            patch.object(eplb_state_mod, "get_ep_group", return_value=fake_ep_group),
            patch.object(eplb_state_mod, "get_node_count", return_value=len(node_ranks)),
            patch.object(eplb_state_mod, "get_node_ranks", return_value=node_ranks),
            patch.object(eplb_state_mod, "rearrange_expert_weights_inplace"),
        ):
            state.rearrange(is_profile=True)
        assert len(recorded_num_nodes) == 1
        return recorded_num_nodes[0]

    assert _run_case(28, EP28_NODE_RANKS) == 1
    assert _run_case(24, EP24_NODE_RANKS) == 3

