# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Async EPLB optimization improvements:
1. Post-policy actual gain gate, per-layer gain filter, top-K worst layers,
   and `is_last_layer` lifecycle termination.
2. Step-paced commit polling (`VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL`).
3. Lossless Hungarian bin matching (`VLLM_EPLB_MIN_MIGRATION_MATCH`) and
   wave-local `preserve_intragpu_slots`.
4. Precomputed logical maps on the async worker and reusable staging buffers.
"""

import builtins
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

import vllm.distributed.eplb.async_worker as async_worker_module
import vllm.distributed.eplb.eplb_state as eplb_state_module
from vllm import envs
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb.async_worker import (
    _select_layers_to_migrate,
    _transfer_cycle,
)
from vllm.distributed.eplb.eplb_state import (
    EplbModelState,
    EplbState,
    compute_logical_maps,
    rank_load_imbalance,
)
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy import AbstractEplbPolicy, EplbStats
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.distributed.eplb.rebalance_execute import (
    AsyncEplbLayerResult,
    TransferMetadata,
)
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS


class _FakeCpuGroup:
    """In-process single-rank stand-in for a Gloo process group with ep_size >= 2."""

    def __init__(self, ep_size: int = 2, rank: int = 0):
        self._ep_size = ep_size
        self._rank = rank
        self.device_group = self
        self.cpu_group = self
        self.world_size = ep_size
        self.rank_in_group = rank

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._ep_size

    def cpu_all_reduce_(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


class _StaticPolicy(AbstractEplbPolicy):
    def __init__(self, target_map: torch.Tensor):
        self._target_map = target_map

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._target_map.clone()


class _FakeMultiLayerModel:
    def __init__(
        self,
        num_layers: int,
        num_logical: int,
        num_physical: int,
        ep_size: int = 2,
    ):
        self.num_moe_layers = num_layers
        self.num_routed_experts = num_logical
        self.num_logical_experts = num_logical
        self.num_redundant_experts = num_physical - num_logical
        self.num_physical_experts = num_physical
        self.num_local_physical_experts = num_physical // ep_size
        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.moe_layers = ()
        # Distinct values per (layer, local_slot) so we can detect weight updates.
        self.expert_weights = [
            [
                torch.arange(
                    layer * 100,
                    layer * 100 + self.num_local_physical_experts,
                    dtype=torch.float32,
                ).unsqueeze(-1)
            ]
            for layer in range(num_layers)
        ]


def _make_async_state(
    monkeypatch: pytest.MonkeyPatch,
    *,
    old_map: torch.Tensor,
    target_map: torch.Tensor,
    loads: torch.Tensor,
    ep_size: int = 2,
    min_rearrange_gain: float = 0.05,
    step_interval: int = 100,
) -> tuple[EplbState, EplbModelState, _FakeCpuGroup]:
    num_layers, num_physical = old_map.shape
    num_logical = loads.shape[1]
    num_redundant = num_physical - num_logical
    max_replicas = num_redundant + 1

    model = _FakeMultiLayerModel(
        num_layers=num_layers,
        num_logical=num_logical,
        num_physical=num_physical,
        ep_size=ep_size,
    )
    logical_cpu, replica_cpu = compute_logical_maps(old_map, num_logical)
    log2phy = torch.nn.functional.pad(
        logical_cpu, (0, max_replicas - logical_cpu.shape[-1]), value=-1
    )
    empty_loads = torch.zeros(num_layers, num_physical, dtype=torch.int32)

    fake_comm = MagicMock()
    model_state = EplbModelState(
        physical_to_logical_map=old_map.clone(),
        physical_to_logical_map_buffer=old_map.clone(),
        logical_to_physical_map=log2phy.clone(),
        logical_replica_count=replica_cpu.clone(),
        expert_load_pass=empty_loads.clone(),
        expert_load_pass_buffer=empty_loads.clone(),
        expert_load_window=torch.zeros(4, num_layers, num_physical, dtype=torch.int32),
        last_expert_load=loads.clone(),
        model_name="opt-test-model",
        model=model,  # type: ignore[arg-type]
        expert_buffer=[torch.empty_like(model.expert_weights[0][0])],
        rebalanced=True,
        eplb_stats=EplbStats(
            global_expert_load_window=loads.clone(),
            num_replicas=num_physical,
            num_groups=1,
            num_nodes=1,
            num_gpus=ep_size,
        ),
        device_index=None,
        communicator=fake_comm,
    )
    model_state._init_layer_staging_buffers()

    parallel_config = ParallelConfig(
        eplb_config=EPLBConfig(
            min_rearrange_gain=min_rearrange_gain,
            step_interval=step_interval,
            window_size=4,
            use_async=True,
        )
    )
    state = EplbState(parallel_config, torch.device("cpu"))
    state.is_async = True
    state.policy = _StaticPolicy(target_map)
    state.expert_load_window_size = 4
    state.expert_rearrangement_step_interval = step_interval
    state.expert_rearrangement_step = 0
    state.model_states = {"m": model_state}

    group = _FakeCpuGroup(ep_size=ep_size, rank=0)
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(async_worker_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)

    def _fake_all_reduce(tensor: torch.Tensor, group=None):
        # Single-process stand-in: scale rank 0's continue/error flags by ep_size.
        tensor.mul_(ep_size)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    return state, model_state, group


def _unchanged_metadata(num_local: int) -> TransferMetadata:
    return TransferMetadata(
        is_unchanged=np.ones(num_local, dtype=np.bool_),
        is_received_locally=np.zeros(num_local, dtype=np.bool_),
        recv_primary_mask=np.zeros(num_local, dtype=np.bool_),
        recv_count=0,
        recv_expert_ids=np.full(num_local, -1, dtype=np.int64),
        recv_dst_rows=np.full(num_local, -1, dtype=np.int32),
    )


def _gpu_load_sums(
    phy2log: np.ndarray,
    weights: np.ndarray,
    num_gpus: int,
) -> np.ndarray:
    """Return `(num_layers, num_gpus)` per-GPU load sums for a placement."""
    num_layers, num_logical = weights.shape
    out = np.zeros((num_layers, num_gpus), dtype=np.float64)
    slots_per_gpu = phy2log.shape[1] // num_gpus
    for layer in range(num_layers):
        counts = np.bincount(phy2log[layer], minlength=num_logical).astype(np.float64)
        eff = weights[layer] / np.maximum(counts, 1.0)
        slot_loads = eff[phy2log[layer]].reshape(num_gpus, slots_per_gpu)
        out[layer] = slot_loads.sum(axis=-1)
    return out


def _count_remote_and_cross_node_recvs(
    old_phy2log: np.ndarray,
    new_phy2log: np.ndarray,
    num_nodes: int,
    num_gpus: int,
) -> tuple[int, int]:
    """Count total unique remote GPU receives and cross-node receives."""
    num_layers, num_phy = old_phy2log.shape
    slots_per_gpu = num_phy // num_gpus
    gpus_per_node = num_gpus // num_nodes
    slots_per_node = gpus_per_node * slots_per_gpu
    remote_recvs = 0
    cross_node_recvs = 0
    for layer in range(num_layers):
        for gpu in range(num_gpus):
            node = gpu // gpus_per_node
            old_gpu_set = set(
                old_phy2log[layer, gpu * slots_per_gpu : (gpu + 1) * slots_per_gpu]
            )
            old_node_set = set(
                old_phy2log[layer, node * slots_per_node : (node + 1) * slots_per_node]
            )
            new_gpu_set = set(
                new_phy2log[layer, gpu * slots_per_gpu : (gpu + 1) * slots_per_gpu]
            )
            needed = new_gpu_set - old_gpu_set
            remote_recvs += len(needed)
            cross_node_recvs += len(needed - old_node_set)
    return remote_recvs, cross_node_recvs


# ---------------------------------------------------------------------------
# Improvement 1: Post-policy gain gate, per-layer filter, top-K, is_last_layer
# ---------------------------------------------------------------------------


def test_select_layers_post_policy_actual_gain_abort():
    """Post-policy gate aborts when actual gain < min_rearrange_gain even if
    the theoretical upper bound `(old_imb - 1) / old_imb` passed."""
    # 2 layers, 4 experts, 2 EP ranks.
    # Old map: [0, 1 | 2, 3], loads = [9, 1, 1, 1] -> rank loads [10, 2], imb = 1.667.
    # Proposed map swaps 1 and 2: [0, 2 | 1, 3] -> still [10, 2], actual_gain = 0.0.
    old_map = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long)
    new_map = torch.tensor([[0, 2, 1, 3], [0, 2, 1, 3]], dtype=torch.long)
    loads = torch.tensor([[9, 1, 1, 1], [9, 1, 1, 1]], dtype=torch.float32)

    selected = _select_layers_to_migrate(
        old_physical_to_logical_map=old_map,
        new_physical_to_logical_map=new_map,
        logical_loads=loads,
        ep_size=2,
        min_rearrange_gain=0.05,
        min_layer_gain=0.0,
        max_layers_per_cycle=0,
    )
    assert selected == []


def test_select_layers_per_layer_gain_filter_and_top_k_tie_break():
    """Per-layer gain filter skips unchanged & low-gain layers; top-K picks
    worst layers sorted descending by `old_imb - new_imb` with deterministic
    layer-index tie-break."""
    # 5 layers, 4 experts, 2 EP ranks:
    # L0: identical map -> always skipped
    # L1: old [11, 9] (1.10) -> new [10, 10] (1.00): rel=9.09%, diff=0.10
    # L2: old [15, 5] (1.50) -> new [10, 10] (1.00): rel=33.3%, diff=0.50
    # L3: old [13, 7] (1.30) -> new [10, 10] (1.00): rel=23.1%, diff=0.30
    # L4: old [15, 5] (1.50) -> new [10, 10] (1.00): rel=33.3%, diff=0.50 (tie L2)
    old_map = torch.tensor([[0, 1, 2, 3]] * 5, dtype=torch.long)
    new_map = torch.tensor(
        [
            [0, 1, 2, 3],  # L0 unchanged
            [0, 2, 1, 3],  # L1: (5+5, 6+4) = [10, 10]
            [0, 2, 1, 3],  # L2: (7+3, 8+2) = [10, 10]
            [0, 2, 1, 3],  # L3: (6+4, 7+3) = [10, 10]
            [0, 2, 1, 3],  # L4: (7+3, 8+2) = [10, 10]
        ],
        dtype=torch.long,
    )
    loads = torch.tensor(
        [
            [10, 10, 10, 10],  # L0
            [5, 6, 5, 4],  # L1: old [11, 9] -> new [10, 10]
            [7, 8, 3, 2],  # L2: old [15, 5] -> new [10, 10]
            [6, 7, 4, 3],  # L3: old [13, 7] -> new [10, 10]
            [7, 8, 3, 2],  # L4: old [15, 5] -> new [10, 10]
        ],
        dtype=torch.float32,
    )

    # min_layer_gain=0.0 skips L0 (unchanged) and keeps [1, 2, 3, 4] in layer order.
    assert _select_layers_to_migrate(
        old_map, new_map, loads, ep_size=2,
        min_rearrange_gain=0.05, min_layer_gain=0.0, max_layers_per_cycle=0,
    ) == [1, 2, 3, 4]

    # min_layer_gain=0.15 skips L0 (unchanged) and L1 (9.09% < 15%).
    assert _select_layers_to_migrate(
        old_map, new_map, loads, ep_size=2,
        min_rearrange_gain=0.05, min_layer_gain=0.15, max_layers_per_cycle=0,
    ) == [2, 3, 4]

    # top-K=2 picks L2 and L4 (both diff=0.50, deterministic tie-break L2 < L4).
    assert _select_layers_to_migrate(
        old_map, new_map, loads, ep_size=2,
        min_rearrange_gain=0.05, min_layer_gain=0.0, max_layers_per_cycle=2,
    ) == [2, 4]

    # top-K=3 picks L2, L4, then L3 (diff=0.30).
    assert _select_layers_to_migrate(
        old_map, new_map, loads, ep_size=2,
        min_rearrange_gain=0.05, min_layer_gain=0.0, max_layers_per_cycle=3,
    ) == [2, 4, 3]

    # Too-high min_layer_gain yields 0 qualifying layers -> clean abort.
    assert _select_layers_to_migrate(
        old_map, new_map, loads, ep_size=2,
        min_rearrange_gain=0.05, min_layer_gain=0.50, max_layers_per_cycle=0,
    ) == []


def test_select_layers_bypasses_top_k_cap_on_high_imbalance():
    """Cold-start / major regime shifts (cur_imb >= 1.5) bypass
    `max_layers_per_cycle` so all skewed layers heal in one cycle, while
    steady-state drift (cur_imb < 1.5) remains capped."""
    old_map = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.long)
    new_map = torch.tensor([[0, 2, 1, 3]] * 4, dtype=torch.long)

    # Severe skew on all 4 layers: rank loads [18, 2] -> imb = 1.80 >= 1.5.
    high_skew = torch.tensor([[9, 9, 1, 1]] * 4, dtype=torch.float32)
    assert _select_layers_to_migrate(
        old_map,
        new_map,
        high_skew,
        ep_size=2,
        min_rearrange_gain=0.05,
        min_layer_gain=0.08,
        max_layers_per_cycle=2,
    ) == [0, 1, 2, 3]

    # Mild steady-state drift: rank loads [13, 7] -> imb = 1.30 < 1.5 -> capped at 2.
    mild_skew = torch.tensor(
        [
            [6, 7, 4, 3],  # imb 1.30 -> 1.00 (diff 0.30)
            [6, 6, 4, 4],  # imb 1.20 -> 1.00 (diff 0.20)
            [7, 7, 3, 3],  # imb 1.40 -> 1.00 (diff 0.40)
            [6, 7, 4, 3],  # imb 1.30 -> 1.00 (diff 0.30)
        ],
        dtype=torch.float32,
    )
    assert _select_layers_to_migrate(
        old_map,
        new_map,
        mild_skew,
        ep_size=2,
        min_rearrange_gain=0.05,
        min_layer_gain=0.08,
        max_layers_per_cycle=2,
    ) == [2, 0]


def test_async_cycle_post_policy_abort_skips_transfers_and_resets_step(
    monkeypatch: pytest.MonkeyPatch,
):
    """End-to-end async worker + step() handshake on post-policy abort:
    zero transfers, rebalanced=False, expert_rearrangement_step reset to 0."""
    old_map = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long)
    # Proposed map achieves 0 actual gain (imb stays 1.5 -> 1.5).
    target_map = torch.tensor([[0, 2, 1, 3], [0, 2, 1, 3]], dtype=torch.long)
    loads = torch.tensor([[8, 2, 2, 1], [8, 2, 2, 1]], dtype=torch.float32)

    state, model_state, _ = _make_async_state(
        monkeypatch,
        old_map=old_map,
        target_map=target_map,
        loads=loads,
        ep_size=2,
        min_rearrange_gain=0.05,
    )
    state.expert_rearrangement_step = 5

    transfer_mock = MagicMock()
    monkeypatch.setattr(async_worker_module, "transfer_layer", transfer_mock)

    errors: list[Exception] = []

    def worker_fn() -> None:
        try:
            _transfer_cycle(state, None, False)  # type: ignore[arg-type]
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=worker_fn, daemon=True)
    worker.start()

    deadline = time.monotonic() + 5.0
    while model_state.rebalanced:
        assert time.monotonic() < deadline, "Timed out waiting for abort sentinel"
        state.step()
        time.sleep(0.002)

    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert not errors, errors
    transfer_mock.assert_not_called()
    assert model_state.rebalanced is False
    assert model_state.num_committed_layers == 0
    assert state.expert_rearrangement_step == 0
    assert torch.equal(model_state.physical_to_logical_map, old_map)


def test_async_partial_top_k_migration_and_is_last_layer_handshake(
    monkeypatch: pytest.MonkeyPatch,
):
    """Top-K migrating layers [3, 1] out of 4 layers sets is_last_layer=False on
    layer 3 (even though layer 3 == num_moe_layers - 1) and is_last_layer=True
    on layer 1, committing only those 2 layers and ending cleanly."""
    monkeypatch.setenv("VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE", "2")
    monkeypatch.setenv("VLLM_EPLB_ASYNC_MIN_LAYER_GAIN", "0.0")
    monkeypatch.setenv("VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL", "1")

    old_map = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.long)
    target_map = torch.tensor([[0, 2, 1, 3]] * 4, dtype=torch.long)
    # L0: diff=0.10, L1: diff=0.30, L2: diff=0.20, L3: diff=0.50 -> top-2 = [3, 1]
    loads = torch.tensor(
        [
            [5, 6, 5, 4],  # L0: 11 vs 9 -> 1.10 -> 1.00 (diff 0.10)
            [6, 7, 4, 3],  # L1: 13 vs 7 -> 1.30 -> 1.00 (diff 0.30)
            [5, 7, 5, 3],  # L2: 12 vs 8 -> 1.20 -> 1.00 (diff 0.20)
            [7, 8, 3, 2],  # L3: 15 vs 5 -> 1.50 -> 1.00 (diff 0.50)
        ],
        dtype=torch.float32,
    )

    state, model_state, _ = _make_async_state(
        monkeypatch,
        old_map=old_map,
        target_map=target_map,
        loads=loads,
        ep_size=2,
        min_rearrange_gain=0.05,
    )

    transferred_layers: list[int] = []
    published_flags: list[tuple[int, bool | None]] = []

    def fake_transfer_layer(**kwargs):
        layer_idx = kwargs["layer_idx"]
        transferred_layers.append(layer_idx)
        return _unchanged_metadata(model_state.model.num_local_physical_experts)

    monkeypatch.setattr(async_worker_module, "transfer_layer", fake_transfer_layer)

    orig_move = EplbModelState._move_to_workspace

    def spy_move(self: EplbModelState, ep_rank: int) -> None:
        res = self.pending_result
        assert res is not None
        published_flags.append((res.layer_idx, res.is_last_layer))
        orig_move(self, ep_rank)

    monkeypatch.setattr(EplbModelState, "_move_to_workspace", spy_move)

    errors: list[Exception] = []

    def worker_fn() -> None:
        try:
            _transfer_cycle(state, None, False)  # type: ignore[arg-type]
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=worker_fn, daemon=True)
    worker.start()

    deadline = time.monotonic() + 5.0
    while model_state.rebalanced:
        assert time.monotonic() < deadline, "Timed out waiting for partial cycle"
        state.step()
        time.sleep(0.002)

    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert not errors, errors
    assert transferred_layers == [3, 1]
    assert published_flags == [(3, False), (1, True)]
    assert model_state.num_committed_layers == 2
    assert model_state.rebalanced is False
    assert state.expert_rearrangement_step == 0

    # Only layers 1 and 3 got updated maps; layers 0 and 2 stayed at old_map.
    assert torch.equal(model_state.physical_to_logical_map[0], old_map[0])
    assert torch.equal(model_state.physical_to_logical_map[2], old_map[2])
    assert torch.equal(model_state.physical_to_logical_map[1], target_map[1])
    assert torch.equal(model_state.physical_to_logical_map[3], target_map[3])


def test_drain_async_honors_is_last_layer(monkeypatch: pytest.MonkeyPatch):
    """`drain_async()` exits on `is_last_layer=True` even when `layer_idx` is
    not `num_moe_layers - 1` (including no-op abort sentinel `layer_idx=-1`)."""
    old_map = torch.tensor([[0, 1, 2, 3]] * 4, dtype=torch.long)
    loads = torch.ones((4, 4), dtype=torch.float32)
    state, model_state, _ = _make_async_state(
        monkeypatch, old_map=old_map, target_map=old_map, loads=loads
    )

    ev = CpuGpuEvent()
    model_state.pending_result = AsyncEplbLayerResult(
        layer_idx=-1,
        new_physical_to_logical_map=None,
        transfer_metadata=None,
        consumed_event=ev,
        is_last_layer=True,
    )
    state.drain_async()
    assert model_state.rebalanced is False
    assert model_state.pending_result is None
    assert ev._recorded.is_set()


# ---------------------------------------------------------------------------
# Improvement 2: Step-paced commit polling
# ---------------------------------------------------------------------------


def test_commit_poll_interval_paces_gloo_barriers(monkeypatch: pytest.MonkeyPatch):
    """`_all_ranks_result_ready` is only invoked when
    `expert_rearrangement_step % VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL == 0`."""
    old_map = torch.tensor([[0, 1, 2, 3]] * 2, dtype=torch.long)
    loads = torch.ones((2, 4), dtype=torch.float32)
    state, model_state, _ = _make_async_state(
        monkeypatch, old_map=old_map, target_map=old_map, loads=loads, step_interval=200
    )

    poll_steps: list[int] = []
    orig_ready = state._all_ranks_result_ready

    def spy_ready(ms: EplbModelState) -> bool:
        poll_steps.append(state.expert_rearrangement_step)
        return orig_ready(ms)

    monkeypatch.setattr(state, "_all_ranks_result_ready", spy_ready)
    monkeypatch.setenv("VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL", "8")

    for _ in range(24):
        state.step()

    assert poll_steps == [8, 16, 24]

    # When a layer result becomes ready at step 26, it commits at step 32.
    state.step()  # step 25
    state.step()  # step 26
    model_state.pending_result = AsyncEplbLayerResult(
        layer_idx=0,
        new_physical_to_logical_map=old_map[0],
        transfer_metadata=_unchanged_metadata(2),
        consumed_event=CpuGpuEvent(),
        is_last_layer=True,
    )
    for _ in range(5):  # steps 27..31 -> no poll, still pending
        state.step()
    assert model_state.rebalanced is True
    assert model_state.pending_result is not None
    state.step()  # step 32 -> poll & commit!
    assert poll_steps == [8, 16, 24, 32]
    assert model_state.rebalanced is False
    assert model_state.num_committed_layers == 1
    assert state.expert_rearrangement_step == 0


# ---------------------------------------------------------------------------
# Improvement 3: Lossless Hungarian bin matching + wave-local preserve_slots
# ---------------------------------------------------------------------------


def test_hungarian_bin_matching_preserves_load_balance_and_cuts_migrations(
    monkeypatch: pytest.MonkeyPatch,
):
    """Hungarian node+GPU bin matching keeps per-GPU load sums bit-for-bit
    identical while substantially cutting cross-node and remote transfers."""
    rng = np.random.default_rng(42)
    num_layers, num_logical, num_replicas = 4, 32, 40
    num_groups, num_nodes, num_gpus = 4, 2, 8

    base_weights = rng.integers(10, 500, size=(num_layers, num_logical)).astype(
        np.float32
    )
    # Create an old placement from a slightly different load, with nodes & GPUs
    # permuted so naive LPT bin indices disagree with existing physical ranks.
    monkeypatch.setenv("VLLM_EPLB_MIN_MIGRATION_MATCH", "0")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "0")
    prev_map_np = DefaultEplbPolicy.rebalance_experts_hierarchical(
        base_weights, num_replicas, num_groups, num_nodes, num_gpus
    )
    slots_per_gpu = num_replicas // num_gpus
    gpus_per_node = num_gpus // num_nodes
    old_map_np = (
        prev_map_np.reshape(num_layers, num_nodes, gpus_per_node, slots_per_gpu)[
            :, [1, 0], :, :
        ][:, :, [3, 2, 1, 0], :]
        .reshape(num_layers, num_replicas)
        .copy()
    )

    # Small load drift so new rebalance keeps very similar bin compositions.
    new_weights = base_weights + rng.uniform(-5.0, 5.0, size=base_weights.shape).astype(
        np.float32
    )
    new_weights = np.maximum(new_weights, 1.0)
    stats = EplbStats(
        torch.from_numpy(new_weights), num_replicas, num_groups, num_nodes, num_gpus
    )
    old_map_t = torch.from_numpy(old_map_np)
    policy = DefaultEplbPolicy()

    monkeypatch.setenv("VLLM_EPLB_MIN_MIGRATION_MATCH", "0")
    unmatched = policy.rebalance_experts(stats, old_map_t).numpy()

    monkeypatch.setenv("VLLM_EPLB_MIN_MIGRATION_MATCH", "1")
    matched = policy.rebalance_experts(stats, old_map_t).numpy()

    # Exact lossless load balance: sorted per-GPU load sums are identical per layer.
    unmatched_loads = np.sort(_gpu_load_sums(unmatched, new_weights, num_gpus), axis=1)
    matched_loads = np.sort(_gpu_load_sums(matched, new_weights, num_gpus), axis=1)
    np.testing.assert_allclose(matched_loads, unmatched_loads, rtol=0.0, atol=1e-6)
    assert rank_load_imbalance(
        torch.from_numpy(matched), torch.from_numpy(new_weights), num_gpus
    ) == pytest.approx(
        rank_load_imbalance(
            torch.from_numpy(unmatched), torch.from_numpy(new_weights), num_gpus
        )
    )

    # Strict migration reduction (both remote GPU receives and cross-node traffic).
    rem_off, xnode_off = _count_remote_and_cross_node_recvs(
        old_map_np, unmatched, num_nodes, num_gpus
    )
    rem_on, xnode_on = _count_remote_and_cross_node_recvs(
        old_map_np, matched, num_nodes, num_gpus
    )
    assert rem_on < rem_off
    assert xnode_on < xnode_off


def test_hungarian_greedy_fallback_when_scipy_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    """Greedy fallback runs cleanly when scipy is unavailable and produces a
    valid lossless bin matching that eliminates migrations on permuted bins."""
    old_map = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
    # New map has exact same GPU bins as old_map, rotated across nodes and GPUs.
    new_map = np.array([[6, 7, 4, 5, 2, 3, 0, 1]], dtype=np.int64)

    real_import = builtins.__import__

    def no_scipy_import(name, *args, **kwargs):
        if name == "scipy.optimize" or name.startswith("scipy"):
            raise ImportError("simulated missing scipy")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", side_effect=no_scipy_import):
        matched = DefaultEplbPolicy.match_bins_min_migration(
            new_map, old_map, num_nodes=2, num_gpus=4
        )
    assert np.array_equal(matched, old_map)


@pytest.mark.parametrize("num_waves,slots_per_gpu", [(2, 8), (3, 12)])
def test_wave_local_preserve_intragpu_slots(
    monkeypatch: pytest.MonkeyPatch,
    num_waves: int,
    slots_per_gpu: int,
):
    """With RDMA expert pipeline enabled, `preserve_intragpu_slots_by_wave`
    preserves exact wave sets & wave load sums while keeping same-wave slots."""
    num_layers = 2
    num_gpus = 2
    num_replicas = num_gpus * slots_per_gpu
    num_logical = num_replicas
    wave_size = slots_per_gpu // num_waves

    rng = np.random.default_rng(123 + num_waves)
    weights = rng.integers(5, 1000, size=(num_layers, num_logical)).astype(np.float32)

    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", str(num_waves))
    monkeypatch.setenv("VLLM_EPLB_MIN_MIGRATION_MATCH", "0")

    policy = DefaultEplbPolicy()
    stats = EplbStats(torch.from_numpy(weights), num_replicas, 1, 1, num_gpus)
    no_old = policy.rebalance_experts(stats, None)

    # Construct old_map by reversing slots *inside each wave* of no_old.
    old_np = no_old.numpy().reshape(num_layers, num_gpus, num_waves, wave_size)[
        :, :, :, ::-1
    ].reshape(num_layers, num_replicas).copy()
    with_old = policy.rebalance_experts(stats, torch.from_numpy(old_np))

    # Every expert stayed in its exact old slot (100% intra-wave preservation)!
    assert np.array_equal(with_old.numpy(), old_np)

    # Every wave kept the exact same expert multiset and exact same wave weight!
    for layer in range(num_layers):
        for gpu in range(num_gpus):
            for w in range(num_waves):
                s = gpu * slots_per_gpu + w * wave_size
                e = s + wave_size
                assert sorted(with_old[layer, s:e].tolist()) == sorted(
                    no_old[layer, s:e].tolist()
                )
                assert float(weights[layer, with_old[layer, s:e].numpy()].sum()) == (
                    pytest.approx(
                        float(weights[layer, no_old[layer, s:e].numpy()].sum())
                    )
                )


# ---------------------------------------------------------------------------
# Improvement 4: Offloaded compute_logical_maps + staging buffer reuse
# ---------------------------------------------------------------------------


def test_async_worker_precomputes_logical_maps_skipping_main_thread_recompute(
    monkeypatch: pytest.MonkeyPatch,
):
    """Async worker precomputes `(logical_to_physical_map, logical_replica_count)`
    so `_move_to_workspace()` never calls `compute_logical_maps` on main thread."""
    # Old map puts both replicas of hot expert 0 on rank 0: [22, 6] (imb=1.57).
    # Target spreads 3 replicas of expert 0 across ranks: [15.33, 12.67] (imb=1.10).
    old_map = torch.tensor([[0, 0, 1, 2, 3, 1]], dtype=torch.long)
    target_map = torch.tensor([[0, 2, 0, 1, 3, 0]], dtype=torch.long)
    loads = torch.tensor([[20, 4, 2, 2]], dtype=torch.float32)

    state, model_state, _ = _make_async_state(
        monkeypatch,
        old_map=old_map,
        target_map=target_map,
        loads=loads,
        ep_size=2,
        min_rearrange_gain=0.0,
    )
    monkeypatch.setattr(
        async_worker_module,
        "transfer_layer",
        lambda **kw: _unchanged_metadata(model_state.model.num_local_physical_experts),
    )

    errors: list[Exception] = []

    def worker_fn() -> None:
        try:
            _transfer_cycle(state, None, False)  # type: ignore[arg-type]
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=worker_fn, daemon=True)
    worker.start()

    deadline = time.monotonic() + 5.0
    while model_state.pending_result is None:
        assert time.monotonic() < deadline
        time.sleep(0.002)

    res = model_state.pending_result
    assert res.new_logical_to_physical_map is not None
    assert res.new_logical_replica_count is not None
    expected_log2phy, expected_logcnt = compute_logical_maps(target_map[0], 4)
    assert torch.equal(res.new_logical_to_physical_map, expected_log2phy)
    assert torch.equal(res.new_logical_replica_count, expected_logcnt)

    # Assert main thread commit never invokes compute_logical_maps!
    with patch.object(
        eplb_state_module,
        "compute_logical_maps",
        side_effect=AssertionError("main thread must not recompute logical maps"),
    ):
        model_state._move_to_workspace(ep_rank=0)

    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert not errors, errors
    assert torch.equal(model_state.physical_to_logical_map[0], target_map[0])
    assert torch.equal(model_state.logical_replica_count[0], expected_logcnt)
    assert torch.equal(
        model_state.logical_to_physical_map[0, :, : expected_log2phy.shape[-1]],
        expected_log2phy,
    )


def test_layer_staging_buffers_reused_across_commits():
    """`_commit_eplb_maps_for_layer` reuses the 3 preallocated staging buffers
    without fresh allocations and properly resets `-1` padding between layers."""
    num_layers, num_logical, num_physical, max_replicas = 3, 4, 6, 3
    phy2log = torch.zeros(num_layers, num_physical, dtype=torch.long)
    log2phy = torch.full((num_layers, num_logical, max_replicas), -1, dtype=torch.long)
    logcnt = torch.zeros(num_layers, num_logical, dtype=torch.long)
    loads = torch.zeros_like(phy2log)

    model_state = EplbModelState(
        physical_to_logical_map=phy2log,
        physical_to_logical_map_buffer=phy2log,
        logical_to_physical_map=log2phy,
        logical_replica_count=logcnt,
        expert_load_pass=loads,
        expert_load_pass_buffer=loads,
        expert_load_window=loads.unsqueeze(0),
        last_expert_load=logcnt,
        model_name="staging-test",
        model=torch.nn.Module(),  # type: ignore[arg-type]
        expert_buffer=[],
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=MagicMock(),
    )
    model_state._init_layer_staging_buffers()
    assert model_state._layer_phy2log_staging is not None
    assert model_state._layer_log2phy_staging is not None
    assert model_state._layer_logcnt_staging is not None
    ptrs_before = (
        model_state._layer_phy2log_staging.data_ptr(),
        model_state._layer_log2phy_staging.data_ptr(),
        model_state._layer_logcnt_staging.data_ptr(),
    )

    # Layer 0 has max_replicas=3 for expert 0; Layer 1 has max_replicas=2.
    maps = [
        torch.tensor([0, 0, 0, 1, 2, 3], dtype=torch.long),
        torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.long),
        torch.tensor([3, 2, 1, 0, 2, 3], dtype=torch.long),
    ]
    for layer_idx, layer_map in enumerate(maps):
        pre_l2p, pre_cnt = compute_logical_maps(layer_map, num_logical)
        model_state._commit_eplb_maps_for_layer(
            layer_map,
            layer=layer_idx,
            new_logical_to_physical_map=pre_l2p,
            new_logical_replica_count=pre_cnt,
        )
        assert (
            model_state._layer_phy2log_staging.data_ptr(),
            model_state._layer_log2phy_staging.data_ptr(),
            model_state._layer_logcnt_staging.data_ptr(),
        ) == ptrs_before

    # Verify layer 1's unused 3rd replica slot was cleanly reset to -1
    # (not leaked from layer 0's 3rd replica in the reused staging buffer).
    assert torch.all(model_state.logical_to_physical_map[1, :, 2] == -1)
    assert model_state.logical_to_physical_map[0, 0].tolist() == [0, 1, 2]
    assert model_state.logical_to_physical_map[1, 0].tolist() == [0, 4, -1]
    assert model_state.logical_replica_count[2].tolist() == [1, 1, 2, 2]


# ---------------------------------------------------------------------------
# Env var & compile-factor registration
# ---------------------------------------------------------------------------


def test_new_async_eplb_envs_registered_and_not_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
):
    new_vars = {
        "VLLM_EPLB_ASYNC_MIN_LAYER_GAIN": ("0.15", 0.15),
        "VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE": ("4", 4),
        "VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL": ("16", 16),
        "VLLM_EPLB_MIN_MIGRATION_MATCH": ("1", True),
    }
    for name in new_vars:
        assert name in envs.environment_variables
        assert name in NOT_COMPILE_FACTORS
        assert name not in COMPILE_FACTORS
        monkeypatch.delenv(name, raising=False)

    assert envs.VLLM_EPLB_ASYNC_MIN_LAYER_GAIN == 0.0
    assert envs.VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE == 0
    assert envs.VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL == 1
    assert envs.VLLM_EPLB_MIN_MIGRATION_MATCH is False

    factors_before = envs.compile_factors()
    for name, (raw, expected) in new_vars.items():
        monkeypatch.setenv(name, raw)
        assert getattr(envs, name) == expected
    factors_after = envs.compile_factors()
    for name in new_vars:
        assert name not in factors_after
    assert factors_after == factors_before
