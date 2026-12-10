# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DBO under pure tensor parallelism (one DP rank, no EP), without GPUs."""

import threading
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed.parallel_state as parallel_state
import vllm.v1.worker.ubatching as ubatching
import vllm.v1.worker.workspace as workspace
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ubatch_utils import merge_ubatch_outputs


def test_merge_tensors_concatenates_along_tokens():
    a, b = torch.arange(6.0).view(3, 2), torch.arange(6.0, 10.0).view(2, 2)
    assert torch.equal(merge_ubatch_outputs([a, b]), torch.cat([a, b]))


def test_merge_recurses_into_tuples_and_lists():
    # EAGLE3 returns (hidden, aux); DSpark returns (hidden, [aux, ...]).
    h = [torch.full((2, 4), float(i)) for i in range(2)]
    aux = [
        [torch.full((2, 3), 10.0 + i), torch.full((2, 5), 20.0 + i)] for i in range(2)
    ]
    merged = merge_ubatch_outputs([(h[0], aux[0]), (h[1], aux[1])])
    assert isinstance(merged, tuple) and isinstance(merged[1], list)
    assert torch.equal(merged[0], torch.cat(h))
    assert torch.equal(merged[1][0], torch.cat([aux[0][0], aux[1][0]]))
    assert torch.equal(merged[1][1], torch.cat([aux[0][1], aux[1][1]]))


def test_merge_keeps_none_and_intermediate_tensors():
    assert merge_ubatch_outputs([None, None]) is None
    parts = [
        IntermediateTensors({"hidden_states": torch.ones(2, 4) * i}) for i in range(2)
    ]
    merged = merge_ubatch_outputs(parts)
    assert merged["hidden_states"].shape == (4, 4)


def _parallel_config(tp=4, dp=1, ep=False, dbo=True, schedule=None):
    # An explicit backend skips the GPU count check: CI may run this on one GPU.
    return ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        enable_expert_parallel=ep,
        enable_dbo=dbo,
        dbo_schedule=schedule,
        distributed_executor_backend="mp",
    )


@pytest.mark.parametrize(
    ("tp", "dp", "ep", "schedule"),
    [
        (4, 1, False, "all-reduce-overlap"),
        (4, 2, False, "dispatch-combine-overlap"),
        (4, 1, True, "all-reduce-overlap"),
        (1, 1, False, "dispatch-combine-overlap"),
    ],
)
def test_default_dbo_schedule(tp, dp, ep, schedule):
    assert _parallel_config(tp, dp, ep).dbo_schedule == schedule


@pytest.mark.parametrize("kwargs", [dict(dp=2), dict(tp=1)])
def test_all_reduce_overlap_rejected_outside_pure_tp(kwargs):
    with pytest.raises(ValueError, match="all-reduce-overlap"):
        _parallel_config(schedule="all-reduce-overlap", **kwargs)


def test_explicit_dbo_schedule_is_kept():
    config = _parallel_config(schedule="dispatch-combine-overlap")
    assert config.dbo_schedule == "dispatch-combine-overlap"


def _config(tp=4, dp=1, ep=False, spec=False, mm=False, enc_dec=False):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=mm, is_encoder_decoder=enc_dec, is_hybrid=False
        ),
        parallel_config=_parallel_config(tp, dp, ep),
        lora_config=None,
        speculative_config=object() if spec else None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        is_mm_encoder_only=False,
    )


@pytest.mark.parametrize(
    ("kwargs", "rejected"),
    [
        # pure TP: the vision encoder runs outside the split
        (dict(mm=True), None),
        (dict(spec=True, mm=True), None),
        (dict(mm=True, ep=True), None),
        # decoder-only multimodal models also allow dispatch-combine-overlap
        # (multimodal prefill steps are guarded at runtime in the runner)
        (dict(mm=True, dp=2), None),
        (dict(mm=True, tp=1), None),
        # encoder-decoder models stay out under every schedule
        (dict(enc_dec=True), "encoder-decoder"),
    ],
)
def test_dbo_unsupported_features(kwargs, rejected):
    unsupported = VllmConfig._get_dbo_unsupported_features(_config(**kwargs))
    if rejected is None:
        assert unsupported == []
    else:
        assert any(rejected in u for u in unsupported), unsupported


def _parallel(threshold_prefill=8192, threshold_decode=32768):
    return SimpleNamespace(
        use_ubatching=True,
        dbo_schedule="all-reduce-overlap",
        num_ubatches=2,
        dbo_prefill_token_threshold=threshold_prefill,
        dbo_decode_token_threshold=threshold_decode,
    )


@pytest.mark.parametrize(
    ("num_tokens", "uniform_decode", "allow", "expected_ubatches"),
    [
        (16384, False, True, 2),  # prefill above its threshold: split
        (4096, False, True, 1),  # below: whole
        (16384, True, True, 1),  # a decode step uses the decode threshold
        (16384, False, False, 1),  # the caller did not allow a split
    ],
)
def test_single_dp_rank_splits_on_its_own(
    num_tokens, uniform_decode, allow, expected_ubatches
):
    desc, sync = dispatch_cg_and_sync_dp(
        None,
        num_reqs=2,
        num_tokens=num_tokens,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        parallel_config=_parallel(),
        allow_ubatching=allow,
        uniform_decode=uniform_decode,
    )
    assert sync is None
    assert desc.num_ubatches == expected_ubatches
    if expected_ubatches > 1:
        # a split step runs eager
        assert desc.cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(("num_ubatches", "expected"), [(1, 0), (2, 1)])
def test_workspace_id_shared_across_microbatches(monkeypatch, num_ubatches, expected):
    # TP-only DBO on the V2 runner keeps one workspace set.
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 1)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=num_ubatches, num_lanes=1
    )
    assert manager._get_workspace_id() == expected


def _ubatch_contexts(schedule):
    return ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=object(),
        comm_stream=object(),
        forward_contexts=[object(), object()],  # type: ignore[list-item]  # stand-ins
        ready_barrier=threading.Barrier(3),
        schedule=schedule,
    )


def test_dbo_enabled_for_a_schedule(monkeypatch):
    # Checks that belong to one schedule (the MoE all-to-all hand-off) must
    # not fire under another.
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    ctx = _ubatch_contexts("all-reduce-overlap")[0]
    assert not ubatching.dbo_enabled("all-reduce-overlap")
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {threading.get_ident(): 0})
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [ctx])
    assert ubatching.dbo_enabled()
    assert ubatching.dbo_enabled("all-reduce-overlap")
    assert not ubatching.dbo_enabled("dispatch-combine-overlap")


def test_all_reduce_hand_off_is_a_no_op_under_another_schedule(monkeypatch):
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    ctx = _ubatch_contexts("dispatch-combine-overlap")[0]
    # The streams are stand-ins: a hand-off that ran would raise.
    ctx.switch_to_comm_sync("all-reduce-overlap")
    ctx.yield_and_switch_from_comm_to_compute("all-reduce-overlap")
    assert ctx.current_stream is ctx.compute_stream


@pytest.mark.parametrize("is_tp_group", [True, False])
def test_all_reduce_uses_device_communicator_outside_a_microbatch(
    monkeypatch, is_tp_group
):
    # A step that is not split takes the normal all-reduce.
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {})
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.device_communicator = SimpleNamespace(all_reduce=lambda x: x + 1)
    monkeypatch.setattr(parallel_state, "_TP", group if is_tp_group else None)
    x = torch.ones(2)
    assert torch.equal(group._all_reduce_out_place(x), x + 1)


def test_tp_all_reduces_take_one_hand_off_per_slot(monkeypatch):
    """Inside a hand-off slot only the first TP all-reduce yields to the peer, so
    a microbatch running a slot's code eagerly takes the hand-offs of one running
    it in a CUDA graph."""
    yields = []
    ctx = SimpleNamespace(
        schedule="all-reduce-overlap",
        handoff_taken=None,
        switch_to_comm_sync=lambda schedule=None: None,
        switch_to_compute_sync=lambda: None,
        yield_and_switch_from_comm_to_compute=lambda schedule=None: yields.append(1),
    )
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {threading.get_ident(): 0})
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [ctx])
    monkeypatch.setattr(ubatching, "_SCHEDULE", "all-reduce-overlap")
    # The streams are stand-ins: only the hand-offs are counted.
    monkeypatch.setattr(ubatching, "dbo_switch_to_comm_sync", lambda schedule: None)
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.device_communicator = SimpleNamespace(all_reduce=lambda x: x + 1)
    monkeypatch.setattr(parallel_state, "_TP", group)
    x = torch.ones(2)
    group._all_reduce_out_place(x)
    assert len(yields) == 1
    with ubatching.dbo_handoff_slot():
        for _ in range(3):
            assert torch.equal(group._all_reduce_out_place(x), x + 1)
    assert len(yields) == 2


def test_multimodal_ubatch_blocker_allows_text_decode_and_blocks_mm_prefill():
    import numpy as np

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = object.__new__(GPUModelRunner)
    runner.supports_mm_inputs = True
    runner.parallel_config = SimpleNamespace(dbo_schedule="dispatch-combine-overlap")
    runner.model_config = SimpleNamespace(is_mm_prefix_lm=False)
    runner.encoder_cache = SimpleNamespace(
        mm_features={"req-img": [object()], "req-txt": []}
    )
    runner.model_state = SimpleNamespace(mm_prefix_ranges={})

    empty_sched = SimpleNamespace(scheduled_encoder_inputs={})
    decode_batch = SimpleNamespace(
        req_ids=["req-img"],
        is_prefilling_np=np.array([False]),
        has_prefill=False,
    )
    assert not runner._has_multimodal_ubatch_blocker(
        empty_sched, decode_batch, dummy_run=False
    )

    text_prefill_batch = SimpleNamespace(
        req_ids=["req-txt"],
        is_prefilling_np=np.array([True]),
        has_prefill=True,
    )
    assert not runner._has_multimodal_ubatch_blocker(
        empty_sched, text_prefill_batch, dummy_run=False
    )

    mm_prefill_batch = SimpleNamespace(
        req_ids=["req-img"],
        is_prefilling_np=np.array([True]),
        has_prefill=True,
    )
    assert runner._has_multimodal_ubatch_blocker(
        empty_sched, mm_prefill_batch, dummy_run=False
    )
    assert runner._has_multimodal_ubatch_blocker(
        SimpleNamespace(scheduled_encoder_inputs={"req-img": [0]}),
        decode_batch,
        dummy_run=False,
    )
    assert not runner._has_multimodal_ubatch_blocker(
        SimpleNamespace(scheduled_encoder_inputs={"req-img": [0]}),
        mm_prefill_batch,
        dummy_run=True,
    )


def test_flashinfer_rdma_all2all_manager_reserves_zero_sms():
    from vllm.distributed.device_communicators.all2all import (
        FlashInferRdmaAll2AllManager,
    )

    manager = object.__new__(FlashInferRdmaAll2AllManager)
    assert manager.max_sms_used() == 0


def test_dbo_wait_comm_stream_skips_when_comm_stream_unused(monkeypatch):
    from unittest.mock import Mock

    compute_stream = Mock()
    comm_stream = Mock()
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute_stream,
        comm_stream=comm_stream,
        forward_contexts=[object(), object()],  # type: ignore[list-item]
        ready_barrier=threading.Barrier(3),
        schedule="dispatch-combine-overlap",
    )
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {threading.get_ident(): 0})
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", ctxs)

    # NIC-driven RDMA never touches comm_stream -> no wait_stream emitted.
    ubatching.dbo_wait_comm_stream()
    compute_stream.wait_stream.assert_not_called()

    # Once the peer microbatch uses comm_stream, compute_stream drains it.
    ctxs[1].comm_stream_used = True
    ubatching.dbo_wait_comm_stream()
    compute_stream.wait_stream.assert_called_once_with(comm_stream)


def test_engram_batch_and_non_batch_isolate_ubatches(monkeypatch):
    from vllm.models.deepseek_v41.common import engram as engram_mod

    ubatch_id = 0
    token_offset = 0
    monkeypatch.setattr(engram_mod, "dbo_current_ubatch_id", lambda: ubatch_id)
    monkeypatch.setattr(
        engram_mod, "dbo_current_ubatch_token_offset", lambda: token_offset
    )

    # EngramBatch allocates per-ubatch fp8_values / fp8_scales so ubatch 1 does
    # not clobber ubatch 0's staged activations across an MoE RDMA yield.
    fake_table = SimpleNamespace(
        dp_size=2,
        part_n_hash_cols=2,
        n_hash_cols=4,
        dim=128,
        cpu_offload=False,
    )
    fake_layers = [
        SimpleNamespace(
            layer_hash_index=i,
            embed_tokens=fake_table,
            staged_rows=torch.empty(0, 2, 128, dtype=torch.bfloat16),
        )
        for i in range(2)
    ]
    monkeypatch.setattr(
        engram_mod,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(use_ubatching=True, num_ubatches=2)
        ),
    )
    batch = engram_mod.EngramBatch(fake_layers, max_tokens=16)  # type: ignore[arg-type]
    assert batch.fp8_values.shape == (2, 2, 16, 512)
    assert batch.fp8_scales.shape[0] == 2

    batch.fp8_values[0].fill_(0x3C)
    batch.fp8_values[1].fill_(0x40)
    ubatch_id = 0
    in0 = batch.wkv_input(fake_layers[0], 4)  # type: ignore[arg-type]
    ubatch_id = 1
    in1 = batch.wkv_input(fake_layers[0], 4)  # type: ignore[arg-type]
    assert torch.all(in0.data.view(torch.uint8) == 0x3C)
    assert torch.all(in1.data.view(torch.uint8) == 0x40)

    # Non-batch DP-sharded Engram scales ubatch token offset by dp_size so
    # ubatch 0 [0:T0*dp] and ubatch 1 [T0*dp:(T0+T1)*dp] stay disjoint.
    engram_layer = object.__new__(engram_mod.Engram)
    engram_layer._prefetch_stream = None
    engram_layer._prefetch_done = None
    engram_layer.staged_rows = torch.zeros(16 * 4, 2, 128, dtype=torch.bfloat16)
    recorded_slices: list[tuple[int, int]] = []

    def fake_lookup(hash_ids: torch.Tensor, rows: torch.Tensor) -> None:
        base = engram_layer.staged_rows.data_ptr()
        row_bytes = (
            engram_layer.staged_rows.stride(0) * engram_layer.staged_rows.element_size()
        )
        start_row = (rows.data_ptr() - base) // row_bytes
        recorded_slices.append((start_row, start_row + rows.shape[0]))

    engram_layer.embed_tokens = SimpleNamespace(dp_size=4, lookup=fake_lookup)
    token_offset = 0
    engram_layer.prepare_embeddings(torch.zeros(6 * 4, 2, dtype=torch.int64))
    token_offset = 6
    engram_layer.prepare_embeddings(torch.zeros(6 * 4, 2, dtype=torch.int64))
    assert recorded_slices == [(0, 24), (24, 48)]


def test_fused_sm120_decode_indexer_runs_under_dbo(monkeypatch):
    from vllm.model_executor.layers.sparse_indexer import decode as decode_mod

    events: list[str] = []
    monkeypatch.setattr(decode_mod, "_fused_sm120_indexer", lambda: True)
    monkeypatch.setattr(decode_mod, "dbo_enabled", lambda *_a: True)
    monkeypatch.setattr(
        decode_mod, "dbo_wait_comm_stream", lambda: events.append("wait_comm")
    )
    monkeypatch.setattr(decode_mod, "kv_cache_as_quant_view", lambda kv, _hd, _fp4: kv)
    monkeypatch.setattr(
        decode_mod,
        "mqa_logits_mx_inputs",
        lambda q, s, w, _d: (s, w),
    )
    monkeypatch.setattr(
        decode_mod,
        "_decode_output_rows",
        lambda *_a: (torch.empty(2, 4, dtype=torch.int32), None, None),
    )
    monkeypatch.setattr(
        decode_mod,
        "_fused_sm120_decode_topk",
        lambda *_a: events.append("fused_sm120_topk"),
    )
    monkeypatch.setattr(decode_mod, "_unpack_decode_rows", lambda *_a: None)

    decode_metadata = SimpleNamespace(
        seq_lens=torch.tensor([[16], [16]], dtype=torch.int32),
        global_seq_lens=None,
        decode_lens=torch.tensor([1, 1], dtype=torch.int32),
        requires_padding=False,
        indices=None,
        block_table=torch.zeros(2, 4, dtype=torch.int32),
        flattened=False,
        query_start_loc=None,
        write_max_decode_len=1,
    )
    attn_metadata_narrowed = SimpleNamespace(
        decode=decode_metadata,
        num_decode_tokens=2,
        block_table=decode_metadata.block_table,
    )
    res = decode_mod.run_decode_indexer_local(
        attn_metadata_narrowed=attn_metadata_narrowed,  # type: ignore[arg-type]
        kv_cache=torch.zeros(4, 16, 16, dtype=torch.uint8),
        q_quant=torch.zeros(2, 1, 16, dtype=torch.uint8),
        q_scale=torch.zeros(2, 1, dtype=torch.float32),
        weights=torch.zeros(2, 1, dtype=torch.float32),
        topk_tokens=4,
        head_dim=16,
        max_model_len=128,
        topk_indices_buffer=torch.zeros(2, 4, dtype=torch.int32),
        dcp_world_size=1,
    )
    assert res is None
    assert events == ["wait_comm", "fused_sm120_topk"]
