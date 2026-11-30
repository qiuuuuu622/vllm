# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 token-parallel steps in PIECEWISE CUDA graphs: which steps
shard, who sets the layers' mode, and what runs in the graph breaks."""

from types import SimpleNamespace
from unittest.mock import MagicMock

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
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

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
    layers = DecoderReplayLayers(
        4, MagicMock(return_value=("rows",)), MagicMock(), set(), "swa"
    )
    model = SimpleNamespace(
        decoder_replay_layers=layers,
        _replay_from_shards=MagicMock(return_value=("shards",)),
    )
    states = _states(8)
    assert dsv41.DeepseekV4Model._replay_token_parallel(model, *states) == ("rows",)
    layers.write_batch_kv.assert_not_called()
    model._replay_from_shards.assert_not_called()

    layers.replay_batch = ReplayBatch(
        torch.tensor([7]),
        ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}),
        shard_write=True,
    )
    assert dsv41.DeepseekV4Model._replay_token_parallel(model, *states) == ("shards",)
    model._replay_from_shards.assert_called_once_with(*states)
