# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for opt-in D28 EPLB + Grouped GEMM + CG padding diagnostics."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import vllm.distributed.eplb.async_worker as async_worker_module
import vllm.distributed.eplb.eplb_state as eplb_state_module
import vllm.v1.worker.gpu.dp_utils as dp_utils_module
from vllm import envs
from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb.async_worker import _transfer_cycle
from vllm.distributed.eplb.diag import (
    compute_cg_padding_metrics,
    compute_layer_gemm_metrics,
    compute_migration_metrics,
    consume_step_extras,
    maybe_emit_standalone_step_diag,
    record_step_actual_chunks,
    record_step_context,
    reset_diag_thread_state,
    resolve_diag_path,
)
from vllm.distributed.eplb.eplb_state import (
    EplbModelState,
    EplbState,
    compute_logical_maps,
)
from vllm.distributed.eplb.policy import AbstractEplbPolicy, EplbStats
from vllm.distributed.eplb.rebalance_execute import TransferMetadata
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (
    plan_adaptive_rdma_chunks,
)
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


class _FakeEpGroup:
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


class _FakeMoEModel:
    def __init__(
        self, num_layers: int, num_logical: int, num_physical: int, ep_size: int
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
        self.expert_weights = [
            [torch.zeros(self.num_local_physical_experts, 1, dtype=torch.float32)]
            for _ in range(num_layers)
        ]


def _make_state(
    monkeypatch: pytest.MonkeyPatch,
    *,
    phy2log: torch.Tensor,
    target_map: torch.Tensor | None = None,
    loads_window: torch.Tensor | None = None,
    ep_size: int = 2,
    rank: int = 0,
    step_interval: int = 100,
    window_size: int = 4,
    use_async: bool = True,
) -> tuple[EplbState, EplbModelState]:
    num_layers, num_physical = phy2log.shape
    num_logical = int(phy2log.max().item()) + 1
    max_replicas = max(1, num_physical - num_logical + 1)
    model = _FakeMoEModel(num_layers, num_logical, num_physical, ep_size)
    log2phy_cpu, logcnt_cpu = compute_logical_maps(phy2log, num_logical)
    log2phy = torch.nn.functional.pad(
        log2phy_cpu, (0, max_replicas - log2phy_cpu.shape[-1]), value=-1
    )
    empty_pass = torch.zeros(num_layers, num_physical, dtype=torch.int32)
    logical_loads = (
        loads_window.clone()
        if loads_window is not None
        else torch.ones(num_layers, num_logical, dtype=torch.float32)
    )
    model_state = EplbModelState(
        physical_to_logical_map=phy2log.clone(),
        physical_to_logical_map_buffer=phy2log.clone(),
        logical_to_physical_map=log2phy.clone(),
        logical_replica_count=logcnt_cpu.clone(),
        expert_load_pass=empty_pass.clone(),
        expert_load_pass_buffer=empty_pass.clone(),
        expert_load_window=torch.zeros(
            window_size, num_layers, num_physical, dtype=torch.int32
        ),
        last_expert_load=logical_loads.clone(),
        model_name="dsv41-test",
        model=model,  # type: ignore[arg-type]
        expert_buffer=[torch.empty_like(model.expert_weights[0][0])],
        rebalanced=target_map is not None,
        eplb_stats=EplbStats(
            global_expert_load_window=logical_loads.clone(),
            num_replicas=num_physical,
            num_groups=1,
            num_nodes=1,
            num_gpus=ep_size,
        ),
        device_index=None,
        communicator=MagicMock(),
    )
    model_state._init_layer_staging_buffers()

    parallel_config = ParallelConfig(
        eplb_config=EPLBConfig(
            min_rearrange_gain=0.05,
            step_interval=step_interval,
            window_size=window_size,
            use_async=use_async,
        )
    )
    state = EplbState(parallel_config, torch.device("cpu"))
    state.is_async = use_async
    state.policy = _StaticPolicy(target_map if target_map is not None else phy2log)
    state.expert_load_window_size = window_size
    state.expert_rearrangement_step_interval = step_interval
    state.expert_rearrangement_step = 0
    state.should_record_tensor = torch.tensor(False, dtype=torch.bool)
    state._should_record_value = False
    state.model_states = {"m": model_state}

    group = _FakeEpGroup(ep_size=ep_size, rank=rank)
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(async_worker_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)
    return state, model_state


def test_diag_env_vars_registered_and_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Default interval=0 is registered as non-compile-factor with zero side effects."""
    for name in ("VLLM_D28_EPLB_GEMM_DIAG_INTERVAL", "VLLM_D28_EPLB_GEMM_DIAG_PATH"):
        assert name in envs.environment_variables
        assert name in NOT_COMPILE_FACTORS
        assert name not in COMPILE_FACTORS
        monkeypatch.delenv(name, raising=False)

    assert envs.VLLM_D28_EPLB_GEMM_DIAG_INTERVAL == 0
    assert envs.VLLM_D28_EPLB_GEMM_DIAG_PATH == ""
    assert resolve_diag_path(3) == "/tmp/vllm_eplb_gemm_diag_rank3.jsonl"

    factors_before = envs.compile_factors()
    out_file = tmp_path / "should_not_exist.jsonl"
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_PATH", str(out_file))
    assert resolve_diag_path(0) == str(out_file)
    assert resolve_diag_path(1) is None
    assert envs.compile_factors() == factors_before

    # With interval=0, EplbState.step() performs zero syncs and writes nothing.
    phy2log = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    state, model_state = _make_state(
        monkeypatch, phy2log=phy2log, step_interval=100, window_size=4
    )
    sync_spy = MagicMock(side_effect=AssertionError("must not sync when interval=0"))
    monkeypatch.setattr(state, "_sync_load_pass", sync_spy)
    model_state.expert_load_pass.copy_(
        torch.tensor([[10, 20, 30, 40]], dtype=torch.int32)
    )

    for _ in range(5):
        state.step(is_dummy=False, is_profile=False, log_stats=False)

    sync_spy.assert_not_called()
    assert not out_file.exists()
    assert bool(state.should_record_tensor.item()) is False


def test_layer_gemm_metrics_hand_verified_ground_truth():
    """Verify exact token_skew, tile_skew_64/128, and padding_pct_64/128."""
    # 2 EP ranks, 4 local experts per rank:
    # Rank 0: [130, 0, 0, 0]   -> tokens=130; tiles@64=3+0+0+0=3; tiles@128=2+0+0+0=2
    # Rank 1: [33, 33, 32, 32] -> tokens=130; tiles@64=1+1+1+1=4; tiles@128=1+1+1+1=4
    # Equal token sums (token_skew = 1.0), but strong tile skew!
    loads = torch.tensor([130, 0, 0, 0, 33, 33, 32, 32], dtype=torch.int32)
    m = compute_layer_gemm_metrics(loads, ep_size=2)

    assert m["token_skew"] == pytest.approx(1.0)
    assert m["tile_skew_64"] == pytest.approx(4.0 / 3.5)
    assert m["tile_skew_128"] == pytest.approx(4.0 / 3.0)
    # total_tokens = 260
    # tile_64 slots = (3 + 4) * 64 = 448 -> pad = (448 - 260) / 448 = 188 / 448
    # tile_128 slots = (2 + 4) * 128 = 768 -> pad = (768 - 260) / 768 = 508 / 768
    assert m["padding_pct_64"] == pytest.approx(188.0 / 448.0)
    assert m["padding_pct_128"] == pytest.approx(508.0 / 768.0)

    # Asymmetric token skew + zero padding case (all multiples of 128):
    # Rank 0: [256, 128] -> 384 tok, 6 tiles@64, 3 tiles@128
    # Rank 1: [128, 0]   -> 128 tok, 2 tiles@64, 1 tile@128
    # mean_tok=256, max_tok=384 -> token_skew=1.5
    loads_exact = torch.tensor([256, 128, 128, 0], dtype=torch.int32)
    m2 = compute_layer_gemm_metrics(loads_exact, ep_size=2)
    assert m2["token_skew"] == pytest.approx(1.5)
    assert m2["tile_skew_64"] == pytest.approx(1.5)
    assert m2["tile_skew_128"] == pytest.approx(1.5)
    assert m2["padding_pct_64"] == pytest.approx(0.0)
    assert m2["padding_pct_128"] == pytest.approx(0.0)

    # All-zero load edge case.
    m0 = compute_layer_gemm_metrics(torch.zeros(4, dtype=torch.int32), ep_size=2)
    assert m0 == {
        "token_skew": 1.0,
        "tile_skew_64": 1.0,
        "tile_skew_128": 1.0,
        "padding_pct_64": 0.0,
        "padding_pct_128": 0.0,
    }


def test_migration_metrics_and_async_bypass_recording(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Verify exact migration cycle, layers_migrated, experts_moved, before/after_imb,
    and bypassed_max_layers through real async _transfer_cycle."""
    diag_path = tmp_path / "diag_rank{rank}.jsonl"
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_INTERVAL", "2")
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_PATH", str(diag_path))
    monkeypatch.setenv("VLLM_EPLB_ASYNC_MAX_LAYERS_PER_CYCLE", "2")
    monkeypatch.setenv("VLLM_EPLB_ASYNC_MIN_LAYER_GAIN", "0.08")
    monkeypatch.setenv("VLLM_EPLB_ASYNC_COMMIT_POLL_INTERVAL", "1")
    reset_diag_thread_state()

    # 3 layers, 4 experts, 2 EP ranks:
    # Old map [0, 1 | 2, 3], loads [9, 9, 1, 1] -> rank loads [18, 2], imb=1.80
    # New map [0, 2 | 1, 3] -> rank loads [10, 10], after_imb = 1.00
    # cur_imb=1.80 >= 1.50 -> bypasses max_layers=2 -> all 3 layers migrate!
    # Per layer: rank 0 recvs {2}, rank 1 recvs {1} -> 2 * 3 = 6 moved.
    old_map = torch.tensor([[0, 1, 2, 3]] * 3, dtype=torch.long)
    new_map = torch.tensor([[0, 2, 1, 3]] * 3, dtype=torch.long)
    loads = torch.tensor([[9, 9, 1, 1]] * 3, dtype=torch.float32)

    direct = compute_migration_metrics(
        old_physical_to_logical_map=old_map,
        new_physical_to_logical_map=new_map,
        logical_loads=loads,
        ep_size=2,
        selected_layers=[0, 1, 2],
        cycle=1,
        bypassed_max_layers=True,
    )
    assert direct == {
        "cycle": 1,
        "layers_migrated": 3,
        "experts_moved": 6,
        "before_imb": pytest.approx(1.8),
        "after_imb": pytest.approx(1.0),
        "bypassed_max_layers": True,
    }

    state, model_state = _make_state(
        monkeypatch,
        phy2log=old_map,
        target_map=new_map,
        loads_window=loads,
        ep_size=2,
        step_interval=100,
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, group=None: tensor.mul_(2),
    )
    monkeypatch.setattr(
        state,
        "_sync_load_pass",
        lambda: [model_state.expert_load_pass.clone()],
    )
    monkeypatch.setattr(
        async_worker_module,
        "transfer_layer",
        lambda **kw: TransferMetadata(
            is_unchanged=np.ones(2, dtype=np.bool_),
            is_received_locally=np.zeros(2, dtype=np.bool_),
            recv_primary_mask=np.zeros(2, dtype=np.bool_),
            recv_count=0,
            recv_expert_ids=np.full(2, -1, dtype=np.int64),
            recv_dst_rows=np.full(2, -1, dtype=np.int32),
        ),
    )

    errors: list[Exception] = []

    def _run_worker() -> None:
        try:
            _transfer_cycle(state, None, False)  # type: ignore[arg-type]
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=_run_worker, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while model_state.rebalanced:
        assert time.monotonic() < deadline
        state.step()
        time.sleep(0.002)
    t.join(timeout=5.0)
    assert not errors, errors

    lines = [
        json.loads(line)
        for line in (tmp_path / "diag_rank0.jsonl").read_text().splitlines()
    ]
    mig_events = [r for r in lines if r.get("event") == "migration"]
    assert len(mig_events) == 1
    expected_mig = {
        "cycle": 1,
        "layers_migrated": 3,
        "experts_moved": 6,
        "before_imb": pytest.approx(1.8),
        "after_imb": pytest.approx(1.0),
        "bypassed_max_layers": True,
    }
    assert mig_events[0]["migrations"] == expected_mig

    # Trigger one more diag step and verify per-layer records attach `migrations`.
    model_state.expert_load_pass.copy_(
        torch.tensor([[100, 100, 100, 100]] * 3, dtype=torch.int32)
    )
    while (state._diag_step + 1) % 2 != 0:
        state.step()
    state.step()
    all_lines = [
        json.loads(line)
        for line in (tmp_path / "diag_rank0.jsonl").read_text().splitlines()
    ]
    layer_recs = [r for r in all_lines if "layer_idx" in r]
    assert layer_recs and layer_recs[-1]["migrations"] == expected_mig

    # Verify non-bypassed cycle (mild skew cur_imb=1.30 < 1.5 -> capped at 2 layers).
    mild_loads = torch.tensor(
        [[6, 7, 4, 3], [6, 6, 4, 4], [7, 7, 3, 3]], dtype=torch.float32
    )
    mild = compute_migration_metrics(
        old_physical_to_logical_map=old_map,
        new_physical_to_logical_map=new_map,
        logical_loads=mild_loads,
        ep_size=2,
        selected_layers=[2, 0],
        cycle=2,
        bypassed_max_layers=False,
    )
    assert mild["cycle"] == 2
    assert mild["layers_migrated"] == 2
    assert mild["experts_moved"] == 4
    assert mild["bypassed_max_layers"] is False
    assert mild["before_imb"] == pytest.approx(1.3)
    assert mild["after_imb"] == pytest.approx((10 + 12 + 10) / 30.0)


def test_cg_padding_sync_captures_pre_overwrite_dp_tokens(
    monkeypatch: pytest.MonkeyPatch,
):
    """sync_cudagraph_and_dp_padding captures exact raw DP counts BEFORE overwriting
    num_tokens_across_dp with the CG-padded token count (#25)."""
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_INTERVAL", "1")
    reset_diag_thread_state()

    # 4 DP ranks with raw tokens [160, 200, 240, 300] (dp_raw_sum=900, dp_max=300).
    # CUDA Graph manager pads max=300 up to cg_padded_tokens=320.
    raw_by_rank = [160, 200, 240, 300]

    class _FakeDpGroup:
        dead_dp_ranks: set[int] = set()

        def cpu_all_reduce_(self, tensor: torch.Tensor) -> torch.Tensor:
            for r, tok in enumerate(raw_by_rank):
                tensor[0, r] = tok
                tensor[1, r] = CUDAGraphMode.FULL.value
                tensor[2, r] = 6
                tensor[3, r] = 6
                tensor[4, r] = 0
                tensor[5, r] = 50
                tensor[6, r] = 0
                tensor[7, r] = 5
            return tensor

    class _FakeCgManager:
        def dispatch(
            self,
            num_reqs: int,
            num_tokens: int,
            uniform_token_count: int | None,
            num_active_loras: int = 0,
            max_query_len: int | None = None,
            num_ubatches: int = 1,
        ) -> BatchExecutionDescriptor:
            # Snap 300 -> 320
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.FULL,
                num_tokens=320,
                num_reqs=num_reqs,
                uniform_token_count=uniform_token_count,
                max_query_len=max_query_len,
            )

    monkeypatch.setattr(dp_utils_module, "get_dp_group", lambda: _FakeDpGroup())
    monkeypatch.setattr(dp_utils_module, "should_skip_dp_coordination", lambda: False)

    desired = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=160, num_reqs=30
    )
    synced_desc, sync_state = dp_utils_module.sync_cudagraph_and_dp_padding(
        cudagraph_manager=_FakeCgManager(),  # type: ignore[arg-type]
        desired_batch_desc=desired,
        num_tokens=160,
        num_reqs=30,
        uniform_token_count=6,
        dp_size=4,
        dp_rank=0,
        max_query_len=6,
    )
    assert synced_desc.num_tokens == 320
    assert sync_state is not None
    # Confirm sync_state was overwritten with 320, yet diag kept raw 160/300/900!
    assert sync_state.num_tokens_across_dp.tolist() == [320, 320, 320, 320]

    _, _, _, cg_pad = consume_step_extras()
    assert cg_pad == {
        "raw_num_tokens": 160,
        "cg_padded_tokens": 320,
        "dp_max_tokens": 300,
        "dp_raw_sum": 900,
        "dp_pad_ratio": pytest.approx((320 * 4) / 900.0),
    }

    # Direct helper check for zero-token edge case.
    assert compute_cg_padding_metrics(
        raw_num_tokens=0,
        cg_padded_tokens=0,
        dp_max_tokens=0,
        dp_raw_sum=0,
        dp_size=24,
    )["dp_pad_ratio"] == pytest.approx(1.0)


def test_eplb_step_emits_per_layer_jsonl_with_chunks_and_no_window_pollution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """End-to-end EplbState.step() emits per-layer JSONL every `interval` steps,
    flips `should_record_tensor` cleanly without polluting `expert_load_window`,
    and attaches exact `actual_chunks` and `cg_padding`."""
    diag_path = tmp_path / "trace_rank{rank}.jsonl"
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_INTERVAL", "3")
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_PATH", str(diag_path))
    reset_diag_thread_state()

    # 2 layers, 4 physical experts (2/rank), 3 logical experts (0 replicated).
    phy2log = torch.tensor([[0, 1, 0, 2], [2, 0, 1, 0]], dtype=torch.long)
    state, model_state = _make_state(
        monkeypatch,
        phy2log=phy2log,
        target_map=None,
        ep_size=2,
        rank=0,
        step_interval=100,
        window_size=4,
    )
    monkeypatch.setattr(
        state, "_sync_load_pass", lambda: [model_state.expert_load_pass.clone()]
    )

    # Step 1 (not due): record stale chunk to verify non-sampled steps clear extras.
    record_step_context(phase="prefill", dp_rank=0)
    record_step_actual_chunks([1024, 1024])
    state.step()
    assert not (tmp_path / "trace_rank0.jsonl").exists()
    assert bool(state.should_record_tensor.item()) is False

    # Step 2 (not due): at end of step 2, should_record_tensor flips True for step 3!
    state.step()
    assert bool(state.should_record_tensor.item()) is True
    assert state.expert_load_window_step == 0  # window NOT polluted

    # Step 3 (due!): simulate forward pass populating exact per-physical-expert counts
    # and Prefill adaptive chunk pipeline [2816, 2816, 2816, 2703].
    num_chunks, eff_cap = plan_adaptive_rdma_chunks(
        11151,
        2816,
        adaptive=True,
        target_chunks=3,
        min_split_tokens=1536,
        min_chunk_tokens=512,
    )
    actual_chunks = [
        min((c + 1) * eff_cap, 11151) - min(c * eff_cap, 11151)
        for c in range(num_chunks)
    ]
    assert actual_chunks == [2816, 2816, 2816, 2703]
    record_step_context(phase="prefill", dp_rank=0)
    record_step_actual_chunks(actual_chunks)

    # Layer 0: r0=[128, 64] (192 tok, 3@64, 2@128), r1=[64, 0] (64 tok, 1@64, 1@128)
    #   token_skew=1.5, tile_skew_64=1.5, tile_skew_128=2/1.5=4/3
    #   padding_pct_64 = (4*64 - 256)/(4*64) = 0.0
    #   padding_pct_128 = (3*128 - 256)/(3*128) = 128/384 = 1/3
    #   logical_tokens (phy2log=[0,1,0,2]) -> [128+64, 64, 0] = [192, 64, 0]
    # Layer 1: r0=[65, 65] (130 tok, 4@64, 2@128), r1=[128, 2] (130 tok, 3@64, 2@128)
    #   token_skew = 1.0, tile_skew_64 = 4/3.5, tile_skew_128 = 1.0
    #   padding_pct_64 = (7*64 - 260)/(7*64) = 188/448
    #   padding_pct_128 = (4*128 - 260)/(4*128) = 252/512
    #   logical_tokens (phy2log=[2,0,1,0]) -> [65+2, 128, 65] = [67, 128, 65]
    model_state.expert_load_pass.copy_(
        torch.tensor([[128, 64, 64, 0], [65, 65, 128, 2]], dtype=torch.int32)
    )
    state.step()

    # After step 3: should_record_tensor flips back False, expert_load_pass cleared,
    # and EPLB's own sliding window was NOT polluted.
    assert bool(state.should_record_tensor.item()) is False
    assert int(model_state.expert_load_pass.sum().item()) == 0
    assert state.expert_load_window_step == 0
    assert int(model_state.expert_load_window.sum().item()) == 0

    records = [
        json.loads(line)
        for line in (tmp_path / "trace_rank0.jsonl").read_text().splitlines()
    ]
    assert len(records) == 2

    r0, r1 = records
    assert r0["step"] == 3
    assert r0["phase"] == "prefill"
    assert r0["dp_rank"] == 0
    assert r0["ep_size"] == 2
    assert r0["layer_idx"] == 0
    assert r0["token_skew"] == pytest.approx(1.5)
    assert r0["tile_skew_64"] == pytest.approx(1.5)
    assert r0["tile_skew_128"] == pytest.approx(4.0 / 3.0)
    assert r0["padding_pct_64"] == pytest.approx(0.0)
    assert r0["padding_pct_128"] == pytest.approx(1.0 / 3.0)
    assert r0["actual_chunks"] == [2816, 2816, 2816, 2703]
    assert r0["logical_tokens"] == [192, 64, 0]

    assert r1["layer_idx"] == 1
    assert r1["token_skew"] == pytest.approx(1.0)
    assert r1["tile_skew_64"] == pytest.approx(4.0 / 3.5)
    assert r1["tile_skew_128"] == pytest.approx(1.0)
    assert r1["padding_pct_64"] == pytest.approx(188.0 / 448.0)
    assert r1["padding_pct_128"] == pytest.approx(252.0 / 512.0)
    assert r1["logical_tokens"] == [67, 128, 65]


def test_standalone_diag_emits_cg_padding_when_eplb_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Non-EPLB runners still emit #25 cg_padding every `interval` steps."""
    diag_path = tmp_path / "standalone_rank{rank}.jsonl"
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_INTERVAL", "2")
    monkeypatch.setenv("VLLM_D28_EPLB_GEMM_DIAG_PATH", str(diag_path))
    reset_diag_thread_state()

    record_step_context(phase="decode", dp_rank=2)
    maybe_emit_standalone_step_diag(step=1, dp_rank=2, ep_size=24)
    assert not (tmp_path / "standalone_rank2.jsonl").exists()

    record_step_context(phase="decode", dp_rank=2)
    from vllm.distributed.eplb.diag import record_step_cg_padding

    record_step_cg_padding(
        raw_num_tokens=200,
        cg_padded_tokens=320,
        dp_max_tokens=300,
        dp_raw_sum=6000,
        dp_size=24,
    )
    maybe_emit_standalone_step_diag(step=2, dp_rank=2, ep_size=24)

    records = [
        json.loads(line)
        for line in (tmp_path / "standalone_rank2.jsonl").read_text().splitlines()
    ]
    assert len(records) == 1
    assert records[0]["step"] == 2
    assert records[0]["phase"] == "decode"
    assert records[0]["dp_rank"] == 2
    assert records[0]["ep_size"] == 24
    assert records[0]["cg_padding"] == {
        "raw_num_tokens": 200,
        "cg_padded_tokens": 320,
        "dp_max_tokens": 300,
        "dp_raw_sum": 6000,
        "dp_pad_ratio": pytest.approx((320 * 24) / 6000.0),
    }
