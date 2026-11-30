# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.config.parallel as parallel_config_module
import vllm.distributed.eplb.eplb_state as eplb_state_module
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb.eplb_state import (
    EplbModelState,
    EplbState,
)
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy import AbstractEplbPolicy, EplbStats
from vllm.distributed.eplb.rebalance_execute import (
    AsyncEplbLayerResult,
    TransferMetadata,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.gpu.eplb_utils import draft_model_supports_eplb


@pytest.mark.parametrize(
    (
        "method",
        "model_type",
        "is_rocm",
        "has_moe",
        "draft_enable_eplb",
        "expected",
    ),
    [
        ("dspark", "deepseek_v4", False, True, True, True),
        ("dspark", "deepseek_v41", False, True, True, True),
        ("dspark", "deepseek_v41", True, True, True, False),
        ("dspark", "deepseek_v41", False, False, True, False),
        ("dspark", "deepseek_v41", False, True, False, False),
        ("eagle3", "deepseek_v41", False, True, False, False),
        ("eagle3", "deepseek_v41", False, True, True, True),
        # A standalone draft model is built without EPLB.
        ("draft_model", "deepseek_v41", False, True, True, False),
    ],
)
def test_draft_model_supports_eplb(
    monkeypatch, method, model_type, is_rocm, has_moe, draft_enable_eplb, expected
):
    speculative_config = fake_speculative_config(
        method=method,
        draft_enable_eplb=draft_enable_eplb,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type), is_moe=has_moe
        ),
    )
    monkeypatch.setattr(current_platform, "is_rocm", lambda: is_rocm)

    assert (
        draft_model_supports_eplb(
            speculative_config,
            object() if has_moe else None,
        )
        is expected
    )


def _make_model_state(
    phy2log: torch.Tensor,
    log2phy: torch.Tensor,
    logcnt: torch.Tensor,
    phy2log_storage: torch.Tensor | None = None,
) -> EplbModelState:
    """Build a real EplbModelState for map-only tests."""
    loads = torch.zeros_like(phy2log)
    return EplbModelState(
        physical_to_logical_map=phy2log,
        physical_to_logical_map_buffer=phy2log
        if phy2log_storage is None
        else phy2log_storage,
        logical_to_physical_map=log2phy,
        logical_replica_count=logcnt,
        expert_load_pass=loads,
        expert_load_pass_buffer=loads,
        expert_load_window=loads.unsqueeze(0),
        last_expert_load=logcnt,
        model_name="map-test",
        model=torch.nn.Module(),
        expert_buffer=[],
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=MagicMock(),
    )


def test_commit_eplb_maps_shape_change():
    """When the number of physical experts changes, resize the active map within its
    preallocated storage.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    # Build current state tensors
    storage = torch.full((num_layers, num_physical + 2), -1, dtype=torch.long)
    model_state = _make_model_state(
        phy2log=storage[:, :num_physical],
        phy2log_storage=storage,
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    # The new map has two more physical experts. These new physical experts will
    # automatically map to the first two logical experts
    new_phy2log_larger = (
        (torch.arange(num_physical + 2, dtype=torch.long) % num_logical)
        .unsqueeze(0)
        .expand(num_layers, -1)
    )
    model_state._commit_eplb_maps(new_phy2log_larger)

    # Check that the number of physical experts has been updated and that the values
    # match
    assert model_state.physical_to_logical_map.shape[1] == num_physical + 2
    assert model_state.physical_to_logical_map.data_ptr() == storage.data_ptr()
    assert torch.equal(model_state.physical_to_logical_map, new_phy2log_larger)


def test_commit_eplb_maps_for_layer_logical_padding():
    """Test that logical_to_physical_map is padded with -1 to fill the
    pre-allocated slots when the new map has fewer replicas than the max.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = (
        (torch.arange(num_physical, dtype=torch.long) % num_logical)
        .unsqueeze(0)
        .expand(num_layers, -1)
        .contiguous()
    )
    layer = 0
    model_state._commit_eplb_maps_for_layer(new_phy2log[layer], layer)

    assert torch.all(model_state.logical_to_physical_map[layer, :, 2] == -1)


def test_commit_eplb_maps_for_layer_shape_assert():
    """Test that a mismatched number of physical experts triggers an assertion error."""
    num_layers, num_logical, num_physical = 2, 4, 6

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full((num_layers, num_logical, 2), -1, dtype=torch.long),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )
    bad_phy2log = torch.zeros(num_layers, num_physical + 1, dtype=torch.long)
    with pytest.raises(AssertionError):
        model_state._commit_eplb_maps_for_layer(bad_phy2log, layer=0)


def test_commit_eplb_maps():
    """Test that all values are copied correctly into model_state."""
    num_layers, num_logical, num_physical, max_replicas = 2, 3, 4, 2

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.long)
    new_log2phy = torch.tensor(
        [[[0, 3], [1, -1], [2, -1]], [[2, -1], [0, 3], [1, -1]]], dtype=torch.long
    )
    new_logcnt = torch.tensor([[2, 1, 1], [1, 2, 1]], dtype=torch.long)

    model_state._commit_eplb_maps(new_phy2log)

    assert torch.equal(model_state.physical_to_logical_map, new_phy2log)
    assert torch.equal(model_state.logical_to_physical_map, new_log2phy)
    assert torch.equal(model_state.logical_replica_count, new_logcnt)


def test_commit_eplb_maps_for_layer():
    """Test that only the target layer is updated"""
    num_layers, num_logical, max_replicas = 2, 3, 2

    original_phy2log = torch.tensor([[9, 9, 9, 9], [8, 8, 8, 8]], dtype=torch.long)
    model_state = _make_model_state(
        phy2log=original_phy2log.clone(),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.long)
    new_log2phy = torch.tensor(
        [[[0, 3], [1, -1], [2, -1]], [[2, -1], [0, 3], [1, -1]]], dtype=torch.long
    )
    new_logcnt = torch.tensor([[2, 1, 1], [1, 2, 1]], dtype=torch.long)

    model_state._commit_eplb_maps_for_layer(new_phy2log[0], layer=0)

    # Layer 0 updated
    assert torch.equal(model_state.physical_to_logical_map[0], new_phy2log[0])
    assert torch.equal(model_state.logical_to_physical_map[0], new_log2phy[0])
    assert torch.equal(model_state.logical_replica_count[0], new_logcnt[0])

    # Layer 1 untouched
    assert torch.equal(model_state.physical_to_logical_map[1], original_phy2log[1])


def _make_eplb_state() -> EplbState:
    parallel_config = MagicMock()
    parallel_config.enable_eplb = True
    parallel_config.eplb_config = MagicMock(
        use_async=False,
        window_size=4,
        step_interval=8,
        num_redundant_experts=0,
        policy="default",
        communicator="torch_gloo",
    )
    parallel_config.enable_elastic_ep = False
    parallel_config.num_ubatches = 1
    return EplbState(parallel_config, torch.device("cpu"))


class _EplbTestModel:
    def __init__(self, num_experts: int, num_redundant: int):
        self.num_routed_experts = num_experts
        self.num_logical_experts = num_experts
        self.num_redundant_experts = num_redundant
        self.num_physical_experts = num_experts + num_redundant
        self.num_local_physical_experts = self.num_physical_experts // 2
        self.num_expert_groups = num_experts
        self.num_moe_layers = 1
        self.num_shared_experts = 0
        self.moe_layers = ()
        self.expert_weights = [[torch.zeros(self.num_local_physical_experts, 1)]]

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        pass


class _EplbTestModelConfig:
    def __init__(self, name: str):
        self.model = name

    def compile_factors(self) -> dict[str, object]:
        return {"model": self.model}


_EPLB_TEST_MODEL_CONFIGS = (
    _EplbTestModelConfig("target"),
    _EplbTestModelConfig("draft"),
)


class _TopologyEncodingPolicy(AbstractEplbPolicy):
    calls: list[tuple[int, int]] = []

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.calls.append((stats.num_replicas, stats.num_groups))
        assert old_global_expert_indices is not None
        return old_global_expert_indices


class _EplbTestGroup:
    def __init__(self):
        self.device_group = self

    def rank(self) -> int:
        return 1

    def size(self) -> int:
        return 2


class _EplbTestEvent:
    def record(self, stream: torch.Stream | None = None) -> None:
        pass


@pytest.mark.parametrize("use_async", [False, True])
def test_rearrange_handles_heterogeneous_model_topologies(monkeypatch, use_async):
    """Rearrangement keeps each model's physical expert and group counts."""
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=4,
            step_interval=8,
            use_async=use_async,
            communicator="torch_gloo",
            min_rearrange_gain=0.0,
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    state = EplbState(parallel_config, torch.device("cpu"))
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_module, "all_reduce", lambda tensor, group: None)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    monkeypatch.setattr(
        eplb_state_module,
        "rearrange_expert_weights_inplace",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)
    model_configs = _EPLB_TEST_MODEL_CONFIGS
    models = (
        _EplbTestModel(num_experts=4, num_redundant=2),
        _EplbTestModel(num_experts=6, num_redundant=2),
    )
    for model, model_config in zip(models, model_configs):
        state.add_model(model, model_config)
    _TopologyEncodingPolicy.calls.clear()
    state.policy = _TopologyEncodingPolicy()

    state.rearrange()

    target_state = state.model_states[hash_config_cached(model_configs[0])]
    draft_state = state.model_states[hash_config_cached(model_configs[1])]
    if use_async:
        assert target_state.eplb_stats is not None
        assert (
            target_state.eplb_stats.num_replicas,
            target_state.eplb_stats.num_groups,
        ) == (6, 4)
        assert draft_state.eplb_stats is not None
        assert (
            draft_state.eplb_stats.num_replicas,
            draft_state.eplb_stats.num_groups,
        ) == (8, 6)
        assert target_state.rebalanced and draft_state.rebalanced
    else:
        assert _TopologyEncodingPolicy.calls == [(6, 4), (8, 6)]


def test_rank_load_imbalance():
    """Max-to-mean rank load, with a replicated expert's load split evenly."""
    imbalance = eplb_state_module.rank_load_imbalance
    balanced = torch.tensor([[0, 1, 2, 3]])
    assert imbalance(balanced, torch.tensor([[1, 1, 1, 1]]), ep_size=2) == 1.0
    assert imbalance(balanced, torch.tensor([[4, 0, 1, 1]]), ep_size=2) == (
        pytest.approx(4 / 3)
    )
    replicated = torch.tensor([[0, 1, 0, 2]])
    assert imbalance(replicated, torch.tensor([[4, 1, 1]]), ep_size=2) == 1.0
    assert imbalance(balanced, torch.zeros(1, 4), ep_size=2) == 1.0


class _RecordingEvent:
    records = 0

    def record(self, stream: torch.Stream | None = None) -> None:
        type(self).records += 1


@pytest.mark.parametrize(
    ("physical_loads", "expect_rebalance"),
    [
        # Idle engine: no load in the window.
        ([0, 0, 0, 0, 0, 0], False),
        # Balanced ranks: a perfect placement gains nothing.
        ([3, 3, 3, 3, 3, 3], False),
        # Rank 0's experts carry most of the load.
        ([9, 9, 9, 3, 3, 3], True),
    ],
)
def test_async_rearrange_skips_low_gain_windows(
    monkeypatch, physical_loads, expect_rebalance
):
    """Async EPLB hands a model to the worker only when even a perfectly balanced
    placement would clear `min_rearrange_gain`; otherwise no transfer starts."""
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=4, step_interval=8, use_async=True, communicator="torch_gloo"
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _RecordingEvent)
    _RecordingEvent.records = 0
    state = EplbState(parallel_config, torch.device("cpu"))
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_module, "all_reduce", lambda tensor, group: None)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)
    model_config = _EPLB_TEST_MODEL_CONFIGS[0]
    state.add_model(_EplbTestModel(num_experts=4, num_redundant=2), model_config)
    model_state = state.model_states[hash_config_cached(model_config)]
    model_state.expert_load_window.zero_()
    model_state.expert_load_window[0, 0] = torch.tensor(physical_loads)
    records_before = _RecordingEvent.records

    state.rearrange()

    assert model_state.rebalanced is expect_rebalance
    assert (model_state.eplb_stats is not None) is expect_rebalance
    assert (_RecordingEvent.records > records_before) is expect_rebalance


def test_allreduce_list_reduces_single_tensor_in_place(monkeypatch):
    state = _make_eplb_state()
    ep_group = SimpleNamespace(device_group=object())
    all_reduce = MagicMock()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(eplb_state_module, "all_reduce", all_reduce)
    tensor = torch.ones(2, 4, dtype=torch.int32)

    result = state._allreduce_list([tensor])

    assert result[0] is tensor
    all_reduce.assert_called_once_with(tensor, group=ep_group.device_group)


def _allreduce_heterogeneous_loads_worker(rank: int, init_method: str) -> None:
    world_size = 2
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        state = EplbState.__new__(EplbState)
        ep_group = SimpleNamespace(device_group=dist.group.WORLD)
        draft_local_load = torch.tensor(
            [[1, 1, 1, 1] if rank == 0 else [0, 0, 0, 99]], dtype=torch.int32
        )
        target_local_load = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1] if rank == 0 else [0, 0, 0, 0, 0, 99],
                [99, 1, 1, 1, 1, 1] if rank == 0 else [1, 0, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        with patch.object(eplb_state_module, "get_ep_group", return_value=ep_group):
            draft_load, target_load = state._allreduce_list(
                [draft_local_load, target_local_load]
            )

        expected_draft_load = torch.tensor([[1, 1, 1, 100]], dtype=torch.int32)
        expected_target_load = torch.tensor(
            [[1, 1, 1, 1, 1, 100], [100, 1, 1, 1, 1, 1]],
            dtype=torch.int32,
        )
        assert torch.equal(draft_load, expected_draft_load)
        assert torch.equal(target_load, expected_target_load)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_allreduce_heterogeneous_loads_across_two_ranks(tmp_path):
    """Reduce draft/target load tensors with different expert topologies."""
    init_method = f"file://{tmp_path / 'eplb_gloo_init'}"
    mp.spawn(
        _allreduce_heterogeneous_loads_worker,
        args=(init_method,),
        nprocs=2,
        join=True,
    )


def test_async_rearrangement_interval_starts_after_last_layer_commit(dist_init):
    """An async cycle longer than step_interval must not start the next
    rearrangement in the step its last layer commits.
    """
    num_layers, num_experts, interval, steps_per_layer = 3, 4, 4, 2
    device = torch.device(current_platform.device_type)
    phy2log = torch.arange(num_experts).repeat(num_layers, 1)
    model_state = _make_model_state(
        phy2log=phy2log.to(device),
        log2phy=phy2log.unsqueeze(-1).to(device),
        logcnt=torch.ones(num_layers, num_experts, dtype=torch.long, device=device),
    )
    model_state.model.num_moe_layers = num_layers
    model_state.model.num_logical_experts = num_experts
    model_state.model.num_physical_experts = num_experts
    model_state.model.num_expert_groups = 1
    model_state.model.expert_weights = [[] for _ in range(num_layers)]
    model_state.rebalanced = False
    model_state.pending_result = None
    model_state.expert_load_pass = torch.zeros(
        num_layers, num_experts, dtype=torch.int32, device=device
    )
    model_state.expert_load_window = torch.zeros(
        interval, num_layers, num_experts, dtype=torch.int32, device=device
    )

    state = EplbState(
        ParallelConfig(eplb_config=EPLBConfig(min_rearrange_gain=0.0)), device
    )
    state.is_async = True
    state.expert_load_window_size = interval
    state.expert_rearrangement_step_interval = interval
    state.expert_rearrangement_step = interval - 1
    state.model_states = {"m": model_state}

    unchanged = TransferMetadata(
        is_unchanged=np.ones(num_experts, dtype=bool),
        is_received_locally=np.zeros(num_experts, dtype=bool),
        recv_primary_mask=np.zeros(num_experts, dtype=bool),
        recv_count=0,
        recv_expert_ids=np.full(num_experts, -1),
        recv_dst_rows=np.full(num_experts, -1),
    )
    rearrange_steps = []
    next_layer = 0
    last_commit_step = num_layers * steps_per_layer
    for step in range(last_commit_step + interval + 1):
        # Play the async worker: publish one layer every steps_per_layer steps.
        if model_state.rebalanced and step % steps_per_layer == 0:
            if next_layer == 0:
                state.rearrange_event.wait()
            model_state.pending_result = AsyncEplbLayerResult(
                layer_idx=next_layer,
                new_physical_to_logical_map=phy2log[next_layer],
                transfer_metadata=unchanged,
                consumed_event=CpuGpuEvent(),
            )
            next_layer = (next_layer + 1) % num_layers
        state.step()
        if step == last_commit_step:
            assert model_state.num_committed_layers == num_layers
        if model_state.rebalanced and state.expert_rearrangement_step == 0:
            rearrange_steps.append(step)

    assert rearrange_steps == [0, last_commit_step + interval]


def _overrun_warning_worker(rank: int, world_size: int, port: int):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    ep_group = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="eplb_overrun_warning_test",
    )
    # A rank that skips the collective fails the test instead of hanging it.
    ep_group.cpu_timeout = timedelta(seconds=30)

    interval = 4
    model_state = MagicMock()
    model_state.model_name = "m"
    model_state.model.num_moe_layers = 3
    model_state.rebalanced = True
    model_state.pending_result = None
    model_state.num_committed_layers = 1
    # Rank 0 has published layer 1; rank 1 is still transferring it.
    model_state.worker_progress = 3 - rank
    state = EplbState(ParallelConfig(), torch.device("cpu"))
    state.is_async = True
    state.expert_rearrangement_step_interval = interval
    state.expert_rearrangement_step = interval - 1
    state.model_states = {"m": model_state}

    with (
        patch.object(eplb_state_module, "get_ep_group", return_value=ep_group),
        patch.object(eplb_state_module.logger, "warning") as warning,
    ):
        state.step()

    if rank == 0:
        warning.assert_called_once()
        message = warning.call_args.args[0] % warning.call_args.args[1:]
        assert message.endswith("slowest EP ranks [1]: transferring layer 1")
    else:
        warning.assert_not_called()
    dist.destroy_process_group()


def test_async_rearrangement_overrun_warning_names_slowest_rank():
    """When an async cycle overruns step_interval, every EP rank must enter
    the progress all-reduce, and only rank 0 logs the rank that is behind.
    """
    mp.spawn(_overrun_warning_worker, args=(2, get_open_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_commit_eplb_maps_for_layer_does_not_sync_host():
    """Async EPLB commits a layer from the main thread every step, so the commit
    must not synchronize the host with the GPU."""
    num_layers, num_logical, max_replicas = 2, 3, 2
    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, 4, dtype=torch.long, device="cuda"),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas),
            -1,
            dtype=torch.long,
            device="cuda",
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long, device="cuda"),
    )
    new_phy2log = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        model_state._commit_eplb_maps_for_layer(new_phy2log, layer=0)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)


def test_rank_load_imbalance_is_per_layer():
    """Hot spots on different ranks in different layers must not cancel out."""
    # 2 layers, 4 experts, 2 ranks; rank 0 holds experts 0-1, rank 1 holds 2-3.
    identity = torch.arange(4).repeat(2, 1)
    loads = torch.tensor([[3, 3, 1, 1], [1, 1, 3, 3]])
    # Layer-summed rank loads are 8 and 8; each layer alone is 6 vs 2.
    assert eplb_state_module._rank_load_imbalance(loads, identity, 2) == 1.5
    balanced = torch.tensor([[0, 2, 1, 3], [0, 2, 1, 3]])
    assert eplb_state_module._rank_load_imbalance(loads, balanced, 2) == 1.0


def test_rank_load_imbalance_weights_layers_by_load_and_splits_replicas():
    # Layer 0 carries 10x the load of layer 1, so it dominates the metric:
    # sum of per-layer max (30 + 2) / sum of per-layer mean (20 + 2).
    identity = torch.arange(4).repeat(2, 1)
    loads = torch.tensor([[15, 15, 5, 5], [1, 1, 1, 1]])
    assert eplb_state_module._rank_load_imbalance(loads, identity, 2) == pytest.approx(
        32 / 22
    )
    # Expert 0 replicated on both ranks: its load is split over the replicas.
    replicated = torch.tensor([[0, 1, 0, 2, 3, 0]])
    loads = torch.tensor([[12, 1, 1, 1]])
    assert eplb_state_module._rank_load_imbalance(
        loads, replicated, 2
    ) == pytest.approx(9 / 7.5)
    # No load at all counts as balanced.
    assert eplb_state_module._rank_load_imbalance(torch.zeros(2, 4), identity, 2) == 1.0


def test_rank_load_imbalance_matches_logged_balancedness():
    """The gate metric is the inverse of the balancedness EPLB logs."""
    gen = torch.Generator().manual_seed(0)
    num_layers, num_experts, ep_size = 3, 16, 4
    loads = torch.randint(0, 100, (num_layers, num_experts), generator=gen)
    mapping = torch.stack(
        [torch.randperm(num_experts, generator=gen) for _ in range(num_layers)]
    )
    per_rank = torch.gather(loads, 1, mapping).reshape(num_layers, ep_size, -1)
    avg_tokens, max_tokens = eplb_state_module._compute_eplb_load_stats(
        per_rank.sum(-1).float()
    )
    assert eplb_state_module._rank_load_imbalance(
        loads, mapping, ep_size
    ) == pytest.approx((max_tokens / avg_tokens).item())


class _SwapMiddleExpertsPolicy(AbstractEplbPolicy):
    """Moves experts 1 and 2 across the two ranks in every layer."""

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert old_global_expert_indices is not None
        return old_global_expert_indices[:, [0, 2, 1, 3]]


@pytest.mark.parametrize(
    ("layer_loads", "expect_rearrange"),
    [
        # Each layer is 3:1 between the ranks, but the hot rank alternates, so
        # the layer-summed rank loads are equal. The swap balances every layer.
        ([[3, 3, 1, 1], [1, 1, 3, 3]], True),
        # Already balanced in every layer: the swap gains nothing.
        ([[3, 1, 3, 1], [1, 3, 1, 3]], False),
    ],
)
def test_rocm_rearrange_gate_uses_per_layer_imbalance(
    monkeypatch, layer_loads, expect_rearrange
):
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=4, step_interval=8, use_async=False, communicator="torch_gloo"
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    state = EplbState(parallel_config, torch.device("cpu"))
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_module, "all_reduce", lambda tensor, group: None)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    rearrange_weights = MagicMock()
    monkeypatch.setattr(
        eplb_state_module, "rearrange_expert_weights_inplace", rearrange_weights
    )
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)

    model = _EplbTestModel(num_experts=4, num_redundant=0)
    model.num_moe_layers = 2
    model.expert_weights = [
        [torch.zeros(model.num_local_physical_experts, 1)] for _ in range(2)
    ]
    model_config = _EplbTestModelConfig("target")
    state.add_model(model, model_config)
    state.policy = _SwapMiddleExpertsPolicy()
    model_state = state.model_states[hash_config_cached(model_config)]
    model_state.expert_load_window[0] = torch.tensor(layer_loads)

    state.rearrange()

    assert rearrange_weights.called == expect_rearrange


class _TimingEvent:
    def __init__(self, enable_timing: bool = False):
        self.enable_timing = enable_timing

    def record(self, stream: torch.Stream | None = None) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, other: "_TimingEvent") -> float:
        return 0.0


class _Rank0TestGroup:
    def __init__(self, ep_size: int = 2):
        self.device_group = self
        self.world_size = ep_size
        self.rank_in_group = 0

    def rank(self) -> int:
        return 0

    def size(self) -> int:
        return self.world_size

    def cpu_all_reduce_(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor


def test_rank_load_imbalance_stats_and_edge_cases():
    """Per-layer stats report load-weighted mean and worst-layer max/mean."""
    stats = eplb_state_module.rank_load_imbalance_stats
    identity = torch.arange(4).repeat(2, 1)

    # Complementary hotspots across layers: global-sum rank loads are equal
    # ([8, 8], ratio 1.0), whereas each layer is 6 vs 2 (ratio 1.5).
    complementary = torch.tensor([[3, 3, 1, 1], [1, 1, 3, 3]])
    global_sum_per_rank = complementary.sum(dim=0).reshape(2, 2).sum(dim=-1).float()
    assert (global_sum_per_rank.max() / global_sum_per_rank.mean()).item() == 1.0
    mean_imb, worst_imb = stats(identity, complementary, ep_size=2)
    assert mean_imb == pytest.approx(1.5)
    assert worst_imb == pytest.approx(1.5)

    # One skewed layer (14 vs 2 -> 1.75) and one balanced layer (8 vs 8 -> 1.0).
    asymmetric = torch.tensor([[7, 7, 1, 1], [4, 4, 4, 4]])
    mean_imb, worst_imb = stats(identity, asymmetric, ep_size=2)
    assert mean_imb == pytest.approx(22 / 16)
    assert worst_imb == pytest.approx(1.75)

    # Zero-load, single-active-layer, and empty-layer edge cases never divide by 0.
    assert stats(identity, torch.zeros(2, 4), ep_size=2) == (1.0, 1.0)
    assert stats(torch.empty(0, 4, dtype=torch.long), torch.empty(0, 4), ep_size=2) == (
        1.0,
        1.0,
    )
    one_active = torch.tensor([[3, 3, 1, 1], [0, 0, 0, 0]])
    mean_imb, worst_imb = stats(identity, one_active, ep_size=2)
    assert mean_imb == pytest.approx(1.5)
    assert worst_imb == pytest.approx(1.5)


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("layer_loads", "expect_rearrange", "expected_mean", "expected_worst"),
    [
        # Complementary hotspots: global-sum imbalance == 1.0, per-layer == 1.5.
        ([[3, 3, 1, 1], [1, 1, 3, 3]], True, "1.5000", "1.5000"),
        # One skewed layer (1.75) and one balanced layer (1.0): mean == 1.375.
        ([[7, 7, 1, 1], [4, 4, 4, 4]], True, "1.3750", "1.7500"),
        # Balanced in every layer: skip rearrangement.
        ([[3, 1, 3, 1], [1, 3, 1, 3]], False, "1.0000", "1.0000"),
        # Empty / zero-load window: skip cleanly without division by zero.
        ([[0, 0, 0, 0], [0, 0, 0, 0]], False, "1.0000", "1.0000"),
    ],
)
def test_rearrange_per_layer_gating_sync_and_async_logs_stats(
    monkeypatch,
    use_async,
    layer_loads,
    expect_rearrange,
    expected_mean,
    expected_worst,
):
    """Both sync and async gating use per-layer imbalance and log mean & worst layer."""
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=4,
            step_interval=8,
            use_async=use_async,
            communicator="torch_gloo",
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _RecordingEvent)
    monkeypatch.setattr(torch, "Event", _TimingEvent)
    _RecordingEvent.records = 0
    state = EplbState(parallel_config, torch.device("cpu"))
    group = _Rank0TestGroup(ep_size=2)
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_module, "all_reduce", lambda tensor, group: None)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    rearrange_weights = MagicMock()
    monkeypatch.setattr(
        eplb_state_module, "rearrange_expert_weights_inplace", rearrange_weights
    )
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)

    model = _EplbTestModel(num_experts=4, num_redundant=0)
    model.num_moe_layers = 2
    model.expert_weights = [
        [torch.zeros(model.num_local_physical_experts, 1)] for _ in range(2)
    ]
    model_config = _EplbTestModelConfig("target")
    state.add_model(model, model_config)
    state.policy = _SwapMiddleExpertsPolicy()
    model_state = state.model_states[hash_config_cached(model_config)]
    model_state.expert_load_window.zero_()
    model_state.expert_load_window[0] = torch.tensor(layer_loads)

    records_before = _RecordingEvent.records
    with patch.object(eplb_state_module.logger, "info") as info_log:
        state.rearrange()

    if use_async:
        assert model_state.rebalanced is expect_rearrange
        assert (_RecordingEvent.records > records_before) is expect_rearrange
    else:
        assert rearrange_weights.called is expect_rearrange

    messages = [
        call.args[0] % call.args[1:] if len(call.args) > 1 else call.args[0]
        for call in info_log.call_args_list
    ]
    gate_prefix = "[EPLB] Rearrange " if expect_rearrange else "[EPLB] Skip rearrange "
    gate_logs = [m for m in messages if m.startswith(gate_prefix)]
    assert len(gate_logs) == 1, messages
    assert expected_mean in gate_logs[0]
    assert f"worst layer {expected_worst}" in gate_logs[0]


@pytest.mark.parametrize("bad_interval", [0, -1])
def test_initial_step_interval_must_be_positive(bad_interval):
    with pytest.raises(ValueError, match="initial_step_interval"):
        EPLBConfig(initial_step_interval=bad_interval)


def _make_step_test_state(
    monkeypatch,
    *,
    window_size: int,
    step_interval: int,
    initial_step_interval: int | None = None,
) -> tuple[EplbState, list[int]]:
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=window_size,
            step_interval=step_interval,
            initial_step_interval=initial_step_interval,
            use_async=False,
            communicator="torch_gloo",
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    state = EplbState(parallel_config, torch.device("cpu"))
    group = _Rank0TestGroup(ep_size=1)
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    model = _EplbTestModel(num_experts=4, num_redundant=0)
    state.add_model(model, _EplbTestModelConfig("target"))
    rearrange_calls: list[int] = []
    step_counter = [0]

    def fake_rearrange(*args, **kwargs):
        rearrange_calls.append(step_counter[0])
        if not kwargs.get("is_profile", False):
            state.clear_initial_rearrangement()

    monkeypatch.setattr(state, "rearrange", fake_rearrange)
    state._test_step_counter = step_counter  # type: ignore[attr-defined]
    return state, rearrange_calls


def test_warmup_rearrangement_waits_for_active_steps_then_uses_steady_interval(
    monkeypatch,
):
    """Cold-start server stays armed through idle dummy steps and short probes,
    rearranges once `window_size` active steps complete, then uses `step_interval`."""
    state, rearrange_calls = _make_step_test_state(
        monkeypatch, window_size=4, step_interval=12
    )
    step_counter = state._test_step_counter  # type: ignore[attr-defined]

    def run_step(is_dummy: bool) -> None:
        step_counter[0] += 1
        state.step(is_dummy=is_dummy)

    # Idle for 10 dummy steps (> 2 warmup intervals): no rearrange, stays armed.
    for _ in range(10):
        run_step(is_dummy=True)
    assert rearrange_calls == []
    assert state._initial_rearrangement_step_interval == 4
    assert state._should_record_current_step() is True

    # Single readiness-probe step followed by 5 idle dummy steps: still no rearrange.
    run_step(is_dummy=False)
    for _ in range(5):
        run_step(is_dummy=True)
    assert rearrange_calls == []
    assert state._warmup_recorded_steps == 1

    # 3 more active steps complete the 4-step warmup window -> triggers at step 19.
    for _ in range(3):
        run_step(is_dummy=False)
    assert rearrange_calls == [19]
    assert state._initial_rearrangement_step_interval is None
    assert state._should_record_current_step() is False

    # Steady state waits the full step_interval=12 (next trigger at step 31).
    for _ in range(11):
        run_step(is_dummy=False)
    assert rearrange_calls == [19]
    run_step(is_dummy=False)
    assert rearrange_calls == [19, 31]


@pytest.mark.parametrize(
    ("initial_step_interval", "expected_first_step", "expected_initial_record"),
    [
        (2, 2, True),
        (6, 6, False),
    ],
)
def test_explicit_initial_step_interval(
    monkeypatch,
    initial_step_interval,
    expected_first_step,
    expected_initial_record,
):
    """Explicit `initial_step_interval` works both below and above `window_size`."""
    state, rearrange_calls = _make_step_test_state(
        monkeypatch,
        window_size=4,
        step_interval=12,
        initial_step_interval=initial_step_interval,
    )
    step_counter = state._test_step_counter  # type: ignore[attr-defined]
    assert state._should_record_current_step() is expected_initial_record

    for _ in range(expected_first_step + 12):
        step_counter[0] += 1
        state.step(is_dummy=False)

    assert rearrange_calls == [expected_first_step, expected_first_step + 12]


def _warmup_lockstep_worker(rank: int, world_size: int, port: int):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    ep_group = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="eplb_warmup_lockstep_test",
    )
    ep_group.cpu_timeout = timedelta(seconds=30)
    parallel_config = ParallelConfig(
        eplb_config=EPLBConfig(
            window_size=4, step_interval=12, use_async=False, communicator="torch_gloo"
        )
    )
    state = EplbState(parallel_config, torch.device("cpu"))
    state.expert_load_window_size = 4
    state.expert_rearrangement_step_interval = 12
    state._initial_rearrangement_step_interval = 4
    state.expert_rearrangement_step = 0
    rearrange_steps: list[int] = []

    def fake_rearrange(*args, **kwargs):
        rearrange_steps.append(current_step)
        state.clear_initial_rearrangement()

    state.rearrange = fake_rearrange  # type: ignore[method-assign]
    try:
        with patch.object(eplb_state_module, "get_ep_group", return_value=ep_group):
            # First 6 steps are idle on both ranks; then rank 0 receives traffic
            # while rank 1 stays dummy. Both ranks must trigger in lockstep.
            for current_step in range(1, 25):
                is_dummy = current_step <= 6 or rank == 1
                state.step(is_dummy=is_dummy)
        assert rearrange_steps == [10, 22], (rank, rearrange_steps)
    finally:
        dist.destroy_process_group()


def test_warmup_active_steps_synchronized_across_ranks():
    """Active-step warmup stays in lockstep when ranks see different dummy patterns."""
    mp.spawn(_warmup_lockstep_worker, args=(2, get_open_port()), nprocs=2, join=True)
