# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 token-parallel steps in PIECEWISE CUDA graphs: which steps
shard, who sets the layers' mode, what runs in the graph breaks, and which
continuation chunks the graphs take."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia import model as dsv41
from vllm.models.deepseek_v41.nvidia.model_state import (
    DeepseekV41ModelState,
    graph_trim_threshold,
)

ENV = "VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS"


@pytest.mark.parametrize(
    ("mode", "max_size", "env", "expected"),
    [
        (CUDAGraphMode.NONE, 512, None, 0),
        (CUDAGraphMode.NONE, 512, "1025", 0),  # every eager step shards
        (CUDAGraphMode.FULL_AND_PIECEWISE, 512, None, 513),
        (CUDAGraphMode.PIECEWISE, 64, None, 65),
        (CUDAGraphMode.FULL_AND_PIECEWISE, 4096, "1025", 1025),
    ],
)
def test_min_tokens_follow_the_graphs_unless_set(
    monkeypatch, mode, max_size, env, expected
):
    if env is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode, max_cudagraph_capture_size=max_size
        )
    )
    assert dsv41.token_parallel_min_tokens(config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "mode", "expected"),
    [
        (2048, CUDAGraphMode.PIECEWISE, True),
        (2048, CUDAGraphMode.NONE, True),
        (2048, CUDAGraphMode.FULL, False),
        (1024, CUDAGraphMode.PIECEWISE, False),
    ],
)
def test_full_graphs_keep_every_row(num_tokens, mode, expected):
    """A FULL graph would hold the shard's attention metadata in the graph."""
    assert dsv41.shards_token_parallel_rows(num_tokens, 1025, mode) is expected


def test_model_state_sets_the_layers_mode_once_per_step():
    """A graph replay runs no forward, so the model state sets the mode; a
    step's later microbatches keep its first one's."""
    state = object.__new__(DeepseekV41ModelState)
    state.token_parallel_min_tokens = 1025
    state._token_parallel_step = False
    state.model = MagicMock()
    assert state._shards_rows(2048, CUDAGraphMode.PIECEWISE, 0)
    assert state._shards_rows(512, CUDAGraphMode.NONE, 1)
    state.model.set_token_parallel_step.assert_called_once_with(True)
    assert not state._shards_rows(2048, CUDAGraphMode.FULL, 0)
    state.model.set_token_parallel_step.assert_called_with(False)


@pytest.mark.parametrize(
    ("token_parallel", "use_pcp", "in_break"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_sharded_attention_prepares_in_the_graph_break(
    token_parallel, use_pcp, in_break
):
    """The shard's metadata changes with every batch, so a sharding layer
    prepares its attention in the break; projections stay in the graph."""
    layer = SimpleNamespace(
        token_parallel=token_parallel,
        use_pcp=use_pcp,
        _alloc_attn_out=lambda n, h: torch.zeros(n, 1),
        _run_parallel_input_projections=lambda h: ("qr_kv", "score", "weights"),
        _split_qkv_and_norm=lambda qr_kv: ("qr", None, "kv"),
        _prepare_and_attn=MagicMock(),
        _prepare_and_attn_in_graph_break=MagicMock(),
        _o_proj=lambda out, positions: out,
    )
    DeepseekV4Attention.forward(layer, torch.arange(4), torch.zeros(4, 8))
    called, idle = (
        (layer._prepare_and_attn_in_graph_break, layer._prepare_and_attn)
        if in_break
        else (layer._prepare_and_attn, layer._prepare_and_attn_in_graph_break)
    )
    called.assert_called_once()
    idle.assert_not_called()


def _states(num_tokens: int) -> tuple[torch.Tensor | None, ...]:
    """(hidden_states, positions, input_ids, pre_mix, post_mix, res_mix,
    residual) of `num_tokens` rows."""
    rows = torch.arange(num_tokens, dtype=torch.float32)
    return (
        rows[:, None].repeat(1, 3),
        torch.arange(num_tokens),
        None,
        rows[:, None].repeat(1, 2),
        rows[:, None, None].repeat(1, 2, 1),
        rows[:, None, None].repeat(1, 2, 2),
        rows[:, None, None].repeat(1, 2, 3),
    )


def test_graph_break_outputs_land_in_the_largest_graphs_buffers():
    layers = DecoderReplayLayers(4, MagicMock(), MagicMock(), set(), "swa")
    largest = layers.run_in_graph_break(lambda *s: (s[0] * 2,), *_states(8))
    smaller = layers.run_in_graph_break(lambda *s: (s[0] * 3,), *_states(4))
    assert smaller[0].data_ptr() == largest[0].data_ptr()
    assert torch.equal(smaller[0], torch.arange(4.0)[:, None].repeat(1, 3) * 3)


def test_token_parallel_hand_off_gathers_what_the_replay_batch_needs(monkeypatch):
    """Without a shard-write replay batch every row gathers before the layers;
    with one, the first replay layer writes KV from the shards instead."""
    monkeypatch.setattr(dsv41, "sp_all_gather", lambda t: t)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    write_batch_kv = MagicMock()
    layers = DecoderReplayLayers(
        4, MagicMock(return_value=("rows",)), write_batch_kv, set(), "swa"
    )
    model = SimpleNamespace(
        decoder_replay_layers=layers,
        _replay_from_shards=MagicMock(return_value=("shards",)),
    )
    states = _states(8)
    assert dsv41.DeepseekV4Model._replay_token_parallel(model, *states) == ("rows",)
    write_batch_kv.assert_not_called()
    model._replay_from_shards.assert_not_called()

    layers.replay_batch = ReplayBatch(
        torch.tensor([7]),
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}),
        shard_write=True,
    )
    assert dsv41.DeepseekV4Model._replay_token_parallel(model, *states) == ("shards",)
    model._replay_from_shards.assert_called_once_with(*states)


@pytest.mark.parametrize(
    "computed,num_tokens,piecewise,expected",
    [
        (0, 1000, True, False),  # a prompt's first chunk replays every row it computes
        (1000, 1000, True, True),  # a continuation before the tail reads skipped rows
        (3800, 1000, True, True),  # inside the tail's first window
        (3900, 1000, True, False),  # past it: every row in its window replayed
        # A PIECEWISE graph that breaks out to the replay batch hides them too.
        (1000, 2000, True, False),
        (1000, 2000, False, True),  # FULL prefill graphs keep every row
    ],
)
def test_continuations_reading_skipped_rows_run_eager(
    computed, num_tokens, piecewise, expected
):
    state = object.__new__(DeepseekV41ModelState)
    state._skip_tail_min_remaining = 1000  # tail starts at token 3000
    state._piecewise_prefill = piecewise
    layers = DecoderReplayLayers(900, MagicMock(), MagicMock(), set(), "swa_first")
    layers.trim_threshold = 2000
    state.decoder_replay_layers = layers
    assert (
        state.requires_eager(
            np.array([4000, 50]),
            np.array([computed, 0]),
            np.array([True, True]),
            num_tokens,
        )
        is expected
    )


@pytest.mark.parametrize(
    "token_parallel_min,expected", [(None, 768), (513, 513), (1025, 768)]
)
def test_token_parallel_graphs_break_out_to_the_replay_batch(
    token_parallel_min, expected
):
    assert graph_trim_threshold(768, 128, token_parallel_min) == expected
    with pytest.raises(ValueError, match="must exceed the replay window"):
        graph_trim_threshold(128, 128, token_parallel_min)


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_prepare_attn_skips_token_parallel_groups_in_outer_pass():
    """When token-parallel mode is active, `prepare_attn` omits groups whose
    layers are all in `token_parallel_prefixes` from the outer build while
    preserving non-TP and mixed groups, and keeps all groups when inactive."""
    state = object.__new__(DeepseekV41ModelState)
    state.device = torch.device("cpu")
    state.pcp_size = 1
    state._replay = (0, torch.empty(0, dtype=torch.int32))
    state._boundary_cache = None
    state._boundary_group_id = None
    state._encoder_prefix_metadata_prefixes = set()
    state._decoder_boundary_metadata_prefixes = set()
    state.decoder_replay_layers = None
    state.token_parallel_prefixes = {"l0.swa", "l0.comp", "l2.global"}
    state._token_parallel_step = False
    state.vllm_config = SimpleNamespace(is_dsv41_encoder_only_prefill=True)
    state.model = SimpleNamespace(set_token_parallel_step=MagicMock())

    outer_groups_seen: list[list[list[str]]] = []

    def fake_outer_build(
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        **kwargs,
    ):
        outer_groups_seen.append(
            [[name for g in groups for name in g.layer_names] for groups in attn_groups]
        )
        return {
            name: f"outer:{name}"
            for groups in attn_groups
            for g in groups
            for name in g.layer_names
        }

    state._build_attn_metadata = fake_outer_build  # type: ignore[method-assign]
    state._token_parallel_attn_metadata = lambda *a, **k: {  # type: ignore[method-assign]
        prefix: f"tp:{prefix}" for prefix in state.token_parallel_prefixes
    }

    attn_groups = [
        [SimpleNamespace(layer_names=["l0.swa"])],  # pure TP -> skipped in outer
        [SimpleNamespace(layer_names=["l0.comp"])],  # pure TP -> skipped in outer
        [SimpleNamespace(layer_names=["l2.global", "l20.global"])],  # mixed -> kept
        [SimpleNamespace(layer_names=["l20.boundary"])],  # non-TP -> kept
    ]
    dummy_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=2048,
        num_tokens_after_padding=2048,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=[])
    bt = (torch.zeros((1, 1), dtype=torch.int32),)
    sm = torch.zeros((4, 2048), dtype=torch.int64)

    # Token-parallel active: pure TP groups skipped in outer build.
    state._shards_rows = lambda *a, **k: True  # type: ignore[method-assign]
    meta_tp = state.prepare_attn(
        dummy_batch, CUDAGraphMode.PIECEWISE, bt, sm, attn_groups, kv_cfg
    )
    assert outer_groups_seen[-1] == [
        [],
        [],
        ["l2.global", "l20.global"],
        ["l20.boundary"],
    ]
    assert meta_tp == {
        "l0.swa": "tp:l0.swa",
        "l0.comp": "tp:l0.comp",
        "l2.global": "tp:l2.global",
        "l20.global": "outer:l20.global",
        "l20.boundary": "outer:l20.boundary",
    }

    # Token-parallel inactive: all groups built in outer pass.
    state._shards_rows = lambda *a, **k: False  # type: ignore[method-assign]
    meta_non_tp = state.prepare_attn(
        dummy_batch, CUDAGraphMode.FULL, bt, sm, attn_groups, kv_cfg
    )
    assert outer_groups_seen[-1] == [
        ["l0.swa"],
        ["l0.comp"],
        ["l2.global", "l20.global"],
        ["l20.boundary"],
    ]
    assert meta_non_tp["l0.swa"] == "outer:l0.swa"
    assert meta_non_tp["l0.comp"] == "outer:l0.comp"
    assert meta_non_tp["l20.boundary"] == "outer:l20.boundary"


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_token_parallel_staging_avoids_pageable_htod_and_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
):
    """`token_parallel_compressor_links`, `_attach_window_rows`, and
    `_attach_boundary_tail_rows` stage uploads through `_TokenParallelStaging`
    and match unstaged reference values across dynamic growth."""
    from vllm.models.deepseek_v41.boundary_cache import DeepseekV4BoundaryCacheMetadata
    from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
    from vllm.models.deepseek_v41.nvidia import model_state as ms_mod
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata
    from vllm.v1.worker.gpu import buffer_utils

    device = torch.device("cpu")
    monkeypatch.setattr(ms_mod.current_platform, "device_type", "cpu")
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(buffer_utils, "is_pin_memory_available", lambda: False)
    staging = ms_mod._TokenParallelStaging.allocate(max_reqs=2)

    uva_calls = 0
    gpu_calls = 0
    orig_uva = buffer_utils.UvaBufferPool.copy_to_uva
    orig_gpu = buffer_utils.UvaBufferPool.copy_to_gpu

    def spy_uva(self, x):
        nonlocal uva_calls
        uva_calls += 1
        return orig_uva(self, x)

    def spy_gpu(self, x, out=None):
        nonlocal gpu_calls
        gpu_calls += 1
        return orig_gpu(self, x, out=out)

    monkeypatch.setattr(buffer_utils.UvaBufferPool, "copy_to_uva", spy_uva)
    monkeypatch.setattr(buffer_utils.UvaBufferPool, "copy_to_gpu", spy_gpu)

    # 1. token_parallel_compressor_links (two distinct tail sizes + dynamic growth)
    builder_t1 = object.__new__(CompressorMetadataBuilder)
    builder_t1.pcp_size = 2
    builder_t1.tail_size = 1
    builder_t4 = object.__new__(CompressorMetadataBuilder)
    builder_t4.pcp_size = 2
    builder_t4.tail_size = 4
    attn_groups = [
        [
            SimpleNamespace(
                metadata_builders=[builder_t1],
                get_metadata_builder=lambda i: builder_t1,
            )
        ],
        [
            SimpleNamespace(
                metadata_builders=[builder_t4],
                get_metadata_builder=lambda i: builder_t4,
            )
        ],
    ]
    qsl = np.array([0, 6, 12], dtype=np.int32)
    block_tables = (
        torch.tensor([[1], [2]], dtype=torch.int32),
        torch.tensor([[3], [4]], dtype=torch.int32),
    )
    cache_positions = torch.arange(16, dtype=torch.int32)
    ref_links = ms_mod.token_parallel_compressor_links(
        attn_groups, 0, qsl, 12, 16, 2, block_tables, cache_positions, staging=None
    )
    staged_links = ms_mod.token_parallel_compressor_links(
        attn_groups, 0, qsl, 12, 16, 2, block_tables, cache_positions, staging=staging
    )
    assert set(staging.compressor_links) == {1, 4}
    for builder in (builder_t1, builder_t4):
        ref_keys, ref_rows = ref_links[id(builder)]
        got_keys, got_rows = staged_links[id(builder)]
        assert got_rows == ref_rows
        assert torch.equal(got_keys, ref_keys)

    # 2. _attach_window_rows
    state = object.__new__(DeepseekV41ModelState)
    state.device = device
    state.decoder_replay_layers = SimpleNamespace(window=4)
    state.mm_prefix_ranges = None
    state.token_parallel_prefixes = {"l0.swa"}
    state.vllm_config = SimpleNamespace(is_dsv41_encoder_only_prefill=True)
    state._token_parallel_staging = [staging]
    tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=32,
        num_tokens_after_padding=32,
        query_start_loc_np=np.array([0, 32], dtype=np.int32),
        req_ids=["r0"],
    )
    swa_ref = DeepseekSparseSWAMetadata(
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.arange(32, dtype=torch.int64),
        block_size=16,
        cache_slot_mapping=torch.arange(32, dtype=torch.int64),
        cache_positions=torch.arange(32, dtype=torch.int64),
    )
    swa_staged = DeepseekSparseSWAMetadata(
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.arange(32, dtype=torch.int64),
        block_size=16,
        cache_slot_mapping=torch.arange(32, dtype=torch.int64),
        cache_positions=torch.arange(32, dtype=torch.int64),
    )
    state._attach_window_rows(
        input_batch, {"l0.swa": swa_ref}, 16, tp_group, staging=None
    )
    state._attach_window_rows(
        input_batch, {"l0.swa": swa_staged}, 16, tp_group, staging=staging
    )
    assert swa_ref.token_parallel_rows is not None
    assert swa_staged.token_parallel_rows is not None
    for got, exp in zip(swa_staged.token_parallel_rows, swa_ref.token_parallel_rows):
        assert torch.equal(got, exp)

    # 3. _attach_boundary_tail_rows
    state._boundary_cache = SimpleNamespace(prefix="l20.bc", window_size=4)
    state._boundary_group_id = 0
    slots = torch.arange(100, 132, dtype=torch.int64).unsqueeze(0)
    bc_ref = DeepseekV4BoundaryCacheMetadata(slot_mapping=slots[0])
    bc_staged = DeepseekV4BoundaryCacheMetadata(slot_mapping=slots[0])
    state._token_parallel_staging = []
    state._attach_boundary_tail_rows(input_batch, slots, {"l20.bc": bc_ref}, tp_group)
    state._token_parallel_staging = [staging]
    state._attach_boundary_tail_rows(
        input_batch, slots, {"l20.bc": bc_staged}, tp_group, ubatch_idx=0
    )
    assert bc_ref.token_parallel_export is not None
    assert bc_staged.token_parallel_export is not None
    for got, exp in zip(bc_staged.token_parallel_export, bc_ref.token_parallel_export):
        assert torch.equal(got, exp)
    # 2 compressor tail sizes * 3 uva + window (1 gpu + 2 uva)
    # + boundary (1 gpu + 2 uva); each copy_to_gpu also calls copy_to_uva.
    assert gpu_calls == 2
    assert uva_calls == 12
