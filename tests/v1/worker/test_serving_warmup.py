# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The serving-shaped warmup builds the batches serving schedules: decode rows
ahead of prefill rows at an odd offset, an eager chunk, a full-budget step
whose dual batch overlap split puts a replaying prefix hit in the second half,
and uniform decode rows of each kind beside a cold prompt.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.worker.gpu.serving_warmup import plan_serving_warmup, run_serving_warmup

BLOCK_SIZE = 16
WINDOW = 32


@pytest.mark.parametrize(
    ("max_num_tokens", "decode_query_len", "max_graph_tokens", "split", "window"),
    [(16384, 4, 1024, 8192, 128), (1024, 6, 384, 0, 0), (8192, 1, 512, 0, 64)],
)
def test_plan_shapes(max_num_tokens, decode_query_len, max_graph_tokens, split, window):
    plan = plan_serving_warmup(
        max_num_tokens=max_num_tokens,
        max_num_reqs=16,
        max_model_len=1 << 20,
        decode_query_len=decode_query_len,
        draft_slots=decode_query_len - 1,
        max_graph_tokens=max_graph_tokens,
        min_split_tokens=split,
        replay_window=window,
        block_size=BLOCK_SIZE,
    )
    assert plan is not None
    rows = sum(plan.decode_lens)
    assert rows % 2 == 1
    assert rows + plan.first_chunk == max_graph_tokens + 1
    # The prefix hit starts at the odd midpoint of a `2 mod 4` token step.
    total = rows + plan.second_chunk + plan.hit_query
    assert total % 4 == 2 and rows + plan.second_chunk == total // 2
    num_reqs = len(plan.decode_lens) + 2
    assert total + num_reqs * (decode_query_len - 1) <= max_num_tokens
    assert plan.second_chunk < plan.hit_query
    assert plan.context % BLOCK_SIZE == 0 and plan.context > window
    assert plan.hit_query > window
    # Uniform-decode steps split into microbatches, above the CUDA graph sizes.
    assert plan.uniform_total % 4 == 2
    assert plan.uniform_total >= max(split, max_graph_tokens + 1)


def test_plan_needs_room():
    kwargs = dict(
        max_num_tokens=16384,
        max_model_len=1 << 20,
        decode_query_len=4,
        draft_slots=3,
        max_graph_tokens=1024,
        min_split_tokens=8192,
        replay_window=128,
        block_size=BLOCK_SIZE,
    )
    assert plan_serving_warmup(max_num_reqs=3, **kwargs) is None
    assert (
        plan_serving_warmup(max_num_reqs=4, **kwargs | {"max_model_len": 128}) is None
    )


def _runner(steps: list) -> SimpleNamespace:
    spec = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    groups = [
        new_kv_cache_group(["full"], spec),
        new_kv_cache_group(
            ["swa"],
            SlidingWindowManager.layer_config(
                spec, sliding_window=WINDOW, bounded_replay=True
            ),
        ),
    ]
    connector_states: list[bool] = []
    return SimpleNamespace(
        steps=steps,
        connector_states=connector_states,
        is_pooling_model=False,
        is_encoder_decoder=False,
        speculative_config=SimpleNamespace(max_num_new_slots_for_drafting=3),
        decode_query_len=4,
        max_num_tokens=2048,
        max_num_reqs=8,
        max_model_len=8192,
        model_config=SimpleNamespace(get_vocab_size=lambda: 64, max_model_len=8192),
        model_state=SimpleNamespace(max_encoder_len=0),
        kv_cache_config=KVCacheConfig(
            num_blocks=4096, kv_cache_tensors=[], kv_cache_groups=groups
        ),
        vllm_config=SimpleNamespace(
            is_mm_encoder_only=False,
            num_scheduled_spec_tokens=3,
            num_lookahead_tokens=3,
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=256),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
                use_ubatching=True,
                dbo_prefill_token_threshold=512,
            ),
            model_config=SimpleNamespace(max_model_len=8192),
        ),
        kv_connector=SimpleNamespace(set_disabled=connector_states.append),
        speculator=None,
        kv_block_zeroer=None,
        extensible_kv_cache=None,
    )


def test_run_builds_serving_batches(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    steps: list = []
    runner = _runner(steps)
    assert run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    assert runner.connector_states == [True, False]
    *batches, cleanup = steps
    assert len(batches) == 6 and cleanup.total_num_scheduled_tokens == 0
    full = batches[3]
    (hit,) = full.scheduled_new_reqs
    # The hit recomputes its window and keeps the cached KV below it.
    assert hit.replay_start == hit.num_computed_tokens > 0
    assert full.num_scheduled_tokens[hit.req_id] > WINDOW
    assert (
        len(hit.prompt_token_ids)
        == hit.num_computed_tokens + (full.num_scheduled_tokens[hit.req_id])
    )
    decode_rows = [
        n for req_id, n in full.num_scheduled_tokens.items() if "decode" in req_id
    ]
    assert sum(decode_rows) % 2 == 1
    assert set(full.scheduled_spec_decode_tokens) == {"_serving_warmup_decode_0_"}
    # One kind of decode row per step: with drafts, then without.
    spec_step, plain_step = batches[4:]
    assert set(spec_step.scheduled_spec_decode_tokens) == {"_serving_warmup_decode_0_"}
    assert not plain_step.scheduled_spec_decode_tokens
    for batch in (spec_step, plain_step):
        lens = {n for r, n in batch.num_scheduled_tokens.items() if "decode" in r}
        assert len(lens) == 1 and batch.total_num_scheduled_tokens % 4 == 2
    assert cleanup.finished_req_ids == set(plain_step.num_scheduled_tokens) | {
        "_serving_warmup_decode_0_"
    }
