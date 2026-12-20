# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The serving-shaped warmup builds the batches serving schedules: decode rows
ahead of prefill rows at an odd offset, an eager chunk, a full-budget step
whose dual batch overlap split puts a replaying prefix hit in the second half,
and uniform decode rows of each kind beside a cold prompt.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import vllm.envs as envs
from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.worker.gpu import serving_warmup, warmup
from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids
from vllm.v1.worker.gpu.serving_warmup import plan_serving_warmup, run_serving_warmup
from vllm.v1.worker.gpu.ubatch_utils import recurrent_split_point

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


@pytest.mark.parametrize(
    (
        "max_num_tokens",
        "max_model_len",
        "max_graph_tokens",
        "tp_min",
        "split",
        "window",
        "block_size",
    ),
    [
        # Production 20L DSv4.1 encoder-only prefill (PRO 6000 TP8 + DBO).
        (16384, 131072, 256, 257, 10240, 128, 64),
        # Larger CUDA graph cap than token-parallel threshold.
        (16384, 131072, 512, 257, 10240, 128, 64),
        # Even token-parallel threshold higher than graph cap -> bumped odd.
        (16384, 131072, 256, 512, 10240, 128, 64),
        # Budget equals DBO threshold: keeps full budget with odd split.
        (10240, 131072, 256, 257, 10240, 128, 64),
        # No DBO and no SWA replay window.
        (8192, 32768, 256, 257, 0, 0, 64),
        # Tight max_model_len == max_num_tokens (no uniform_total penalty).
        (16384, 16384, 256, 257, 10240, 128, 64),
    ],
)
def test_plan_prefill_only_shapes(
    max_num_tokens,
    max_model_len,
    max_graph_tokens,
    tp_min,
    split,
    window,
    block_size,
):
    plan = plan_serving_warmup(
        max_num_tokens=max_num_tokens,
        max_num_reqs=2,
        max_model_len=max_model_len,
        decode_query_len=1,
        draft_slots=0,
        max_graph_tokens=max_graph_tokens,
        min_split_tokens=split,
        replay_window=window,
        block_size=block_size,
        token_parallel_min_tokens=tp_min,
        prefill_only=True,
    )
    assert plan is not None
    assert plan.decode_lens == ()
    assert plan.uniform_total == 0
    assert plan.small_prompt == 3
    assert plan.small_prompt < tp_min
    assert plan.first_chunk >= max(max_graph_tokens + 1, tp_min)
    assert plan.first_chunk % 2 == 1
    assert plan.second_chunk >= 2 and plan.hit_query >= 2
    assert plan.second_chunk % 2 == 1
    total = plan.second_chunk + plan.hit_query
    assert total <= max_num_tokens
    if split and max_num_tokens >= split:
        assert total >= split
    assert plan.first_chunk + plan.second_chunk < max_model_len
    assert plan.context % block_size == 0 and plan.context > window
    assert plan.context - window + plan.hit_query < max_model_len
    assert plan.hit_query > window


def test_plan_prefill_only_cudagraph_none_covers_mid_m_regime():
    """With cudagraph_mode=NONE (`max_graph_tokens=0, tp_min=0`), `first_chunk`
    must land inside `[64, 1023]` instead of duplicating `small_prompt=3`,
    warming mid-M Triton variants such as qrope vec2d `HEADS_PER_CTA=16`."""
    plan = plan_serving_warmup(
        max_num_tokens=11151,
        max_num_reqs=24,
        max_model_len=1048576,
        decode_query_len=1,
        draft_slots=0,
        max_graph_tokens=0,
        min_split_tokens=0,
        replay_window=128,
        block_size=64,
        token_parallel_min_tokens=0,
        prefill_only=True,
    )
    assert plan is not None
    assert plan.small_prompt == 3
    assert 64 <= plan.first_chunk < 1024
    assert plan.first_chunk % 2 == 1
    assert plan.second_chunk + plan.hit_query == 11150


def test_plan_prefill_only_needs_room():
    kwargs = dict(
        max_num_tokens=16384,
        max_model_len=131072,
        decode_query_len=1,
        draft_slots=0,
        max_graph_tokens=256,
        min_split_tokens=10240,
        replay_window=128,
        block_size=64,
        token_parallel_min_tokens=257,
        prefill_only=True,
    )
    assert plan_serving_warmup(max_num_reqs=1, **kwargs) is None
    assert plan_serving_warmup(max_num_reqs=2, **kwargs) is not None
    assert (
        plan_serving_warmup(max_num_reqs=2, **kwargs | {"max_model_len": 128}) is None
    )
    assert (
        plan_serving_warmup(
            max_num_reqs=2, **kwargs | {"max_num_tokens": 4, "replay_window": 0}
        )
        is None
    )
    assert (
        plan_serving_warmup(max_num_reqs=2, **kwargs | {"max_num_tokens": 256}) is None
    )


def _encoder_only_runner(
    steps: list,
    *,
    num_blocks: int = 8192,
    max_num_tokens: int = 16384,
    max_model_len: int = 131072,
    max_graph_tokens: int = 256,
    token_parallel_min_tokens: int | None = 257,
    use_ubatching: bool = True,
    dbo_prefill_token_threshold: int = 10240,
    block_size: int = 64,
    window: int = 128,
) -> SimpleNamespace:
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    groups = [new_kv_cache_group(["full"], spec)]
    if window > 0:
        groups.append(
            new_kv_cache_group(
                ["swa"],
                SlidingWindowManager.layer_config(
                    spec, sliding_window=window, bounded_replay=True
                ),
            )
        )
    connector_states: list[bool] = []
    zeroed_blocks: list[list[int]] = []
    model_state = (
        SimpleNamespace(
            max_encoder_len=0, token_parallel_min_tokens=token_parallel_min_tokens
        )
        if token_parallel_min_tokens is not None
        else SimpleNamespace(max_encoder_len=0)
    )
    return SimpleNamespace(
        steps=steps,
        connector_states=connector_states,
        zeroed_blocks=zeroed_blocks,
        is_pooling_model=False,
        is_encoder_decoder=False,
        is_dsv41_encoder_only_prefill=True,
        speculative_config=None,
        decode_query_len=1,
        max_num_tokens=max_num_tokens,
        max_num_reqs=64,
        max_model_len=max_model_len,
        model_config=SimpleNamespace(
            get_vocab_size=lambda: 64, max_model_len=max_model_len
        ),
        model_state=model_state,
        kv_cache_config=KVCacheConfig(
            num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
        ),
        vllm_config=SimpleNamespace(
            is_mm_encoder_only=False,
            is_dsv41_encoder_only_prefill=True,
            num_scheduled_spec_tokens=0,
            num_lookahead_tokens=0,
            compilation_config=SimpleNamespace(
                max_cudagraph_capture_size=max_graph_tokens
            ),
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=1,
                pipeline_parallel_size=1,
                use_ubatching=use_ubatching,
                dbo_prefill_token_threshold=dbo_prefill_token_threshold,
            ),
            model_config=SimpleNamespace(max_model_len=max_model_len),
        ),
        kv_connector=SimpleNamespace(set_disabled=connector_states.append),
        speculator=None,
        kv_block_zeroer=SimpleNamespace(zero_block_ids=zeroed_blocks.append),
        extensible_kv_cache=None,
    )


def test_run_encoder_only_prefill_builds_prefill_only_batches(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    steps: list = []
    sample_calls: list = []
    runner = _encoder_only_runner(steps)
    cache_only_sentinel = object()

    def fake_sample(grammar_output):
        sample_calls.append(grammar_output)
        return cache_only_sentinel

    assert run_serving_warmup(runner, steps.append, fake_sample)
    assert runner.connector_states == [True, False]
    assert runner.zeroed_blocks == [[0]]
    assert sample_calls == [None, None, None]

    *batches, cleanup = steps
    assert len(batches) == 3
    assert cleanup.total_num_scheduled_tokens == 0
    assert cleanup.finished_req_ids == {
        "_serving_warmup_chunked_",
        "_serving_warmup_hit_",
    }

    # No decode rows, no output tokens, no speculative drafts on any step.
    for batch in batches:
        assert all("decode" not in rid for rid in batch.num_scheduled_tokens)
        assert not batch.scheduled_spec_decode_tokens
        assert batch.num_spec_tokens_to_schedule == 0
        assert all(n == 0 for n in batch.scheduled_cached_reqs.num_output_tokens)

    # Step 0: small prefill below the token-parallel threshold.
    small_step, chunk1_step, full_step = batches
    assert small_step.total_num_scheduled_tokens == 3 < 257
    assert not small_step.scheduled_cached_reqs.req_ids
    (small_req,) = small_step.scheduled_new_reqs
    assert small_req.sampling_params is not None
    assert small_req.sampling_params.max_tokens == 1

    # Step 1: odd first chunk above token-parallel threshold, retiring small.
    assert chunk1_step.finished_req_ids == {"_serving_warmup_small_"}
    assert chunk1_step.total_num_scheduled_tokens == 257
    (chunk_req,) = chunk1_step.scheduled_new_reqs
    assert chunk_req.num_computed_tokens == 0
    assert len(chunk_req.prompt_token_ids) == 257 + 8191

    # Step 2: full-budget DBO-split continuation + replaying prefix hit.
    assert full_step.total_num_scheduled_tokens == 16382 >= 10240
    assert full_step.scheduled_cached_reqs.req_ids == ["_serving_warmup_chunked_"]
    assert full_step.scheduled_cached_reqs.num_computed_tokens == [257]
    (hit_req,) = full_step.scheduled_new_reqs
    assert hit_req.replay_start == hit_req.num_computed_tokens > 0
    assert full_step.num_scheduled_tokens[hit_req.req_id] == 8191
    assert (
        len(hit_req.prompt_token_ids)
        == hit_req.num_computed_tokens + full_step.num_scheduled_tokens[hit_req.req_id]
    )

    # Stable runner sorting keeps continuation in microbatch 0 and hit in
    # microbatch 1, splitting at the odd midpoint 8191.
    ordered = sort_batch_req_ids(
        full_step.num_scheduled_tokens,
        full_step.scheduled_spec_decode_tokens,
        runner.decode_query_len,
    )
    assert ordered == ["_serving_warmup_chunked_", "_serving_warmup_hit_"]
    scheduled_arr = np.array(
        [full_step.num_scheduled_tokens[r] for r in ordered], dtype=np.int32
    )
    computed_arr = np.array([257, hit_req.num_computed_tokens], dtype=np.int32)
    split = recurrent_split_point(
        scheduled_arr,
        computed_arr,
        np.array([True, True]),
        alignment=1,
    )
    assert split == 8191 and split % 2 == 1


def test_run_encoder_only_prefill_restores_connector_on_failure(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    steps: list = []
    runner = _encoder_only_runner(steps)

    def fail_on_second(output):
        steps.append(output)
        if len(steps) == 2:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_serving_warmup(runner, fail_on_second, lambda grammar_output: None)
    assert runner.connector_states == [True, False]


def test_run_encoder_only_prefill_skips_when_kv_blocks_insufficient(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    steps: list = []
    runner = _encoder_only_runner(steps, num_blocks=16)

    assert not run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    assert not steps
    assert not runner.connector_states


def test_run_encoder_only_prefill_uses_env_token_parallel_min_tokens(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(envs, "VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS", 512)
    steps: list = []
    runner = _encoder_only_runner(steps, token_parallel_min_tokens=None)

    assert run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    # Even threshold 512 is bumped to odd 513 for ratio-2 continuation state.
    assert steps[1].total_num_scheduled_tokens == 513


def test_run_encoder_only_prefill_without_dbo_or_replay(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    steps: list = []
    runner = _encoder_only_runner(
        steps,
        max_num_tokens=4096,
        max_model_len=16384,
        use_ubatching=False,
        dbo_prefill_token_threshold=10240,
        window=0,
    )

    assert run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    *batches, cleanup = steps
    assert len(batches) == 3
    (hit_req,) = batches[2].scheduled_new_reqs
    assert hit_req.replay_start == 0
    assert hit_req.num_computed_tokens > 0
    assert cleanup.finished_req_ids == {
        "_serving_warmup_chunked_",
        "_serving_warmup_hit_",
    }


def test_run_ignores_truthy_mock_encoder_only_flag(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    steps: list = []
    runner = _runner(steps)
    runner.vllm_config.is_dsv41_encoder_only_prefill = MagicMock()

    assert run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    # Must take the standard 6-step mixed decode+prefill path, not prefill-only.
    *batches, _cleanup = steps
    assert len(batches) == 6


def test_warmup_kernels_records_encoder_only_serving_warmup_before_compile(
    monkeypatch,
):
    """Serving warmup must run inside TritonLaunchRecorder before compile()."""
    events: list[str] = []

    class FakeRecorder:
        def __init__(self, enabled: bool = True) -> None:
            self.enabled = enabled

        def __enter__(self):
            events.append("recorder_enter")
            return self

        def __exit__(self, *exc_info):
            events.append("recorder_exit")

        def compile(self, all_gather=None) -> int:
            events.append("recorder_compile")
            return 0

    def _record_serving_warmup(*args, **kwargs) -> bool:
        events.append("serving_warmup")
        return True

    monkeypatch.setattr(warmup, "HAS_TRITON", True)
    monkeypatch.setattr(warmup, "TritonLaunchRecorder", FakeRecorder)
    monkeypatch.setattr(warmup, "_tp_all_gather", lambda: None)
    monkeypatch.setattr(
        warmup,
        "_warmup_kernels",
        lambda *args, **kwargs: events.append("warmup_kernels"),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.serving_warmup.run_serving_warmup",
        _record_serving_warmup,
    )

    runner = SimpleNamespace(
        adaptive_verification=None,
        rejection_sampler=None,
        speculator=None,
        speculative_config=None,
        is_dsv41_encoder_only_prefill=True,
        vllm_config=SimpleNamespace(
            is_dsv41_encoder_only_prefill=True,
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
    )

    warmup.warmup_kernels(runner, MagicMock(), MagicMock())
    assert events == [
        "recorder_enter",
        "warmup_kernels",
        "serving_warmup",
        "recorder_exit",
        "recorder_compile",
    ]


def test_warmup_kernels_skips_triton_specialization_when_env_set(monkeypatch):
    """VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP=1 disables TritonLaunchRecorder
    recording and skips cross-rank specialization all_gather/compile."""
    recorded_enabled: list[bool] = []
    compile_args: list[object] = []
    logged_info: list[str] = []

    class FakeRecorder:
        def __init__(self, enabled: bool = True) -> None:
            self.enabled = enabled
            recorded_enabled.append(enabled)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def compile(self, all_gather=None) -> int:
            compile_args.append(all_gather)
            return 0

    monkeypatch.setenv("VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP", "1")
    monkeypatch.setattr(warmup, "HAS_TRITON", True)
    monkeypatch.setattr(warmup, "TritonLaunchRecorder", FakeRecorder)
    monkeypatch.setattr(
        warmup.logger,
        "info",
        lambda msg, *args, **kwargs: logged_info.append(
            msg % args if args else str(msg)
        ),
    )
    monkeypatch.setattr(
        warmup,
        "_tp_all_gather",
        lambda: (_ for _ in ()).throw(
            AssertionError("_tp_all_gather must not run when recorder is disabled")
        ),
    )
    monkeypatch.setattr(warmup, "_warmup_kernels", lambda *a, **kw: None)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.serving_warmup.run_serving_warmup",
        lambda *a, **kw: True,
    )

    runner = SimpleNamespace(
        adaptive_verification=None,
        rejection_sampler=None,
        speculator=None,
        speculative_config=None,
        is_dsv41_encoder_only_prefill=True,
        vllm_config=SimpleNamespace(
            is_dsv41_encoder_only_prefill=True,
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
    )

    warmup.warmup_kernels(runner, MagicMock(), MagicMock())
    assert recorded_enabled == [False]
    assert compile_args == [None]
    assert any(
        "VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP=1" in line for line in logged_info
    )


def _attach_mm_warmup(
    runner: SimpleNamespace,
    *,
    encoder_calls: list[list[tuple[str, object]]],
    skip_mm_profiling: bool = False,
    mm_encoder_tp_mode: str = "weights",
    tp_size: int = 8,
    supports_encoder_tp_data: bool = False,
    use_data_parallel: bool = False,
    supports_mm_inputs: object = True,
) -> None:
    runner.supports_mm_inputs = supports_mm_inputs
    runner.is_first_pp_rank = True
    runner.mm_registry = object()
    runner.model_config.multimodal_config = SimpleNamespace(
        skip_mm_profiling=skip_mm_profiling,
        mm_encoder_tp_mode=mm_encoder_tp_mode,
    )
    runner.vllm_config.parallel_config.tensor_parallel_size = tp_size
    runner.model = SimpleNamespace(
        supports_encoder_tp_data=supports_encoder_tp_data,
        use_data_parallel=use_data_parallel,
    )

    def _execute_mm_encoder(items: list[tuple[str, object]]) -> list[torch.Tensor]:
        encoder_calls.append(list(items))
        return []

    runner.model_state.supports_mm_inputs = bool(supports_mm_inputs is True)
    runner.model_state.encoder_runner = SimpleNamespace(
        execute_mm_encoder=_execute_mm_encoder
    )


def _fake_mm_budget_cls(
    *,
    max_toks_per_item: dict[str, int],
    max_items_per_batch: dict[str, int],
    encoder_budget: int = 16384,
):
    class FakeMultiModalBudget:
        def __init__(self, vllm_config, mm_registry, *, enable_cache: bool = True):
            assert enable_cache is False
            self.mm_max_toks_per_item = max_toks_per_item
            self.mm_max_items_per_batch = max_items_per_batch

        def get_encoder_budget(self) -> int:
            return encoder_budget

        def get_dummy_encoder_profile_inputs(
            self, modality: str | None = None, max_items_per_batch: int | None = None
        ):
            assert modality is not None
            count = (
                self.mm_max_items_per_batch[modality]
                if max_items_per_batch is None
                else max_items_per_batch
            )
            return [(modality, f"dummy_{modality}")] * count

    return FakeMultiModalBudget


def test_run_encoder_only_prefill_warms_mm_encoder_single_and_packed(monkeypatch):
    """VL Prefill runs single-item and packed multi-item encoder passes."""
    sync_calls: list[int] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: sync_calls.append(1))
    monkeypatch.setattr(
        serving_warmup,
        "MultiModalBudget",
        _fake_mm_budget_cls(
            max_toks_per_item={"image": 1024},
            max_items_per_batch={"image": 16},
        ),
    )
    steps: list = []
    encoder_calls: list[list[tuple[str, object]]] = []
    runner = _encoder_only_runner(steps)
    _attach_mm_warmup(runner, encoder_calls=encoder_calls)

    assert run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    assert [len(batch) for batch in encoder_calls] == [1, 2]
    assert encoder_calls[0] == [("image", "dummy_image")]
    assert encoder_calls[1] == [("image", "dummy_image"), ("image", "dummy_image")]
    # 3 prefill steps + 1 cleanup + 1 mm encoder sync.
    assert len(sync_calls) == 5


@pytest.mark.parametrize(
    ("mm_encoder_tp_mode", "supports_dp", "max_items", "expected_counts"),
    [
        # Data-parallel ViT across TP8 needs 2 * 8 items so every rank packs >=2.
        ("data", True, 16, [1, 16]),
        # Budget of 1 item per batch must not exceed encoder_budget.
        ("weights", False, 1, [1]),
    ],
)
def test_run_mm_encoder_warmup_respects_dp_and_budget_caps(
    monkeypatch, mm_encoder_tp_mode, supports_dp, max_items, expected_counts
):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(
        serving_warmup,
        "MultiModalBudget",
        _fake_mm_budget_cls(
            max_toks_per_item={"image": 1024},
            max_items_per_batch={"image": max_items},
        ),
    )
    steps: list = []
    encoder_calls: list[list[tuple[str, object]]] = []
    runner = _encoder_only_runner(steps)
    _attach_mm_warmup(
        runner,
        encoder_calls=encoder_calls,
        mm_encoder_tp_mode=mm_encoder_tp_mode,
        tp_size=8,
        supports_encoder_tp_data=supports_dp,
    )

    assert run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    assert [len(batch) for batch in encoder_calls] == expected_counts


@pytest.mark.parametrize(
    ("skip_mm_profiling", "supports_mm_inputs", "max_toks", "encoder_budget"),
    [
        # Decode nodes pass --skip-mm-profiling and must skip encoder warmup.
        (True, True, {"image": 1024}, 16384),
        # Tower stubbed out (--limit-mm-per-prompt '{"image": 0}').
        (False, True, {}, 16384),
        # Zero encoder budget.
        (False, True, {"image": 1024}, 0),
        # Text-only model.
        (False, False, {"image": 1024}, 16384),
        # Truthy MagicMock guard.
        (False, MagicMock(), {"image": 1024}, 16384),
    ],
)
def test_run_mm_encoder_warmup_skips_on_decode_or_disabled_mm(
    monkeypatch, skip_mm_profiling, supports_mm_inputs, max_toks, encoder_budget
):
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(
        serving_warmup,
        "MultiModalBudget",
        _fake_mm_budget_cls(
            max_toks_per_item=max_toks,
            max_items_per_batch=dict.fromkeys(max_toks, 16),
            encoder_budget=encoder_budget,
        ),
    )
    steps: list = []
    encoder_calls: list[list[tuple[str, object]]] = []
    runner = _runner(steps)
    _attach_mm_warmup(
        runner,
        encoder_calls=encoder_calls,
        skip_mm_profiling=skip_mm_profiling,
        supports_mm_inputs=supports_mm_inputs,
    )

    assert run_serving_warmup(runner, steps.append, lambda grammar_output: None)
    assert not encoder_calls


def test_dsv4_encode_images_packed_invokes_vision_spatial_merge(monkeypatch):
    """Single-image encode skips forward_packed; 2-image batch reaches spatial merge."""
    from vllm.models.deepseek_v4.common import vision as dsv4_vision
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    spatial_merge_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    real_spatial_merge = dsv4_vision.vision_spatial_merge

    def record_spatial_merge(x, indices, mask):
        spatial_merge_calls.append((tuple(x.shape), tuple(indices.shape)))
        return real_spatial_merge(x, indices, mask)

    monkeypatch.setattr(dsv4_vision, "vision_spatial_merge", record_spatial_merge)

    dim, r = 8, 2

    class StubViT:
        def __init__(self) -> None:
            self.blocks = [
                SimpleNamespace(
                    attn=SimpleNamespace(
                        attn=SimpleNamespace(
                            attn_backend=AttentionBackendEnum.FLASH_ATTN
                        )
                    )
                )
            ]

        def __call__(self, patches, h, w):
            return torch.zeros((h * w, dim), dtype=torch.float32)

        def build_packed_vit_metadata(self, grids, *, device):
            total = sum(h * w for h, w in grids)
            return {
                "vit_cos": torch.zeros((total, 1, 2)),
                "vit_sin": torch.zeros((total, 1, 2)),
                "cu_seqlens": torch.tensor([0, total], dtype=torch.int32),
                "max_seqlen": torch.tensor(total, dtype=torch.int32),
            }

        def forward_packed(self, patches, cos, sin, cu_seqlens, max_seqlen):
            return torch.zeros((patches.shape[0], dim), dtype=torch.float32)

    class IdentityLinear:
        def __init__(self, out_dim: int, in_dim: int) -> None:
            self.weight = torch.zeros((out_dim, in_dim), dtype=torch.float32)

        def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return x[:, : self.weight.shape[0]], None

    class StubAligner:
        downsample_ratio = r

        def __init__(self) -> None:
            self.w1 = IdentityLinear(dim, dim * r * r)
            self.w2 = IdentityLinear(dim, dim)

        def __call__(self, x, h, w):
            rows = -(-h // r) * -(-w // r)
            return torch.zeros((rows, dim), dtype=torch.float32)

        def forward_packed(self, x, merge_idx, merge_mask):
            return dsv4_vision.DeepseekV4Aligner.forward_packed(
                self, x, merge_idx, merge_mask
            )

    vit, aligner = StubViT(), StubAligner()
    patches_1 = torch.zeros((4, 3, 2, 2))
    out_1 = dsv4_vision.encode_images(vit, aligner, patches_1, [[2, 2]])
    assert len(out_1) == 1 and not spatial_merge_calls

    patches_2 = torch.zeros((8, 3, 2, 2))
    out_2 = dsv4_vision.encode_images(vit, aligner, patches_2, [[2, 2], [2, 2]])
    assert len(out_2) == 2
    assert spatial_merge_calls == [((8, dim), (2, r * r))]


def test_warmup_kernels_fast_tune_skips_serving_greedy_and_sweeps(monkeypatch):
    """VLLM_FAST_TUNE_WARMUP=1 runs minimal prefill/decode warmup while
    skipping greedy rejection warmup, serving warmup, TritonLaunchRecorder,
    and GEMV/LMHead/SM120-Gate/sampler specialization sweeps."""
    import sys

    events: list[str] = []
    recorder_enabled: list[bool] = []
    warmup_calls: list[dict[str, object]] = []

    class FakeRecorder:
        def __init__(self, enabled: bool = True) -> None:
            self.enabled = enabled
            recorder_enabled.append(enabled)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def compile(self, all_gather=None) -> int:
            assert all_gather is None
            return 0

    def fake_warmup_kernels(runner, exec_fn, sample_fn, **kwargs):
        warmup_calls.append(kwargs)
        events.append("warmup_kernels")

    def forbidden(name: str):
        def _fail(*args, **kwargs):
            raise AssertionError(f"{name} must not run under VLLM_FAST_TUNE_WARMUP=1")

        return _fail

    monkeypatch.setenv("VLLM_FAST_TUNE_WARMUP", "1")
    monkeypatch.setattr(warmup, "HAS_TRITON", True)
    monkeypatch.setattr(warmup, "TritonLaunchRecorder", FakeRecorder)
    monkeypatch.setattr(warmup, "_warmup_kernels", fake_warmup_kernels)
    monkeypatch.setattr(warmup, "_tp_all_gather", forbidden("_tp_all_gather"))
    monkeypatch.setattr(
        warmup,
        "_warmup_bf16_sampler_and_rejection_kernels",
        forbidden("_warmup_bf16_sampler_and_rejection_kernels"),
    )
    monkeypatch.setattr(
        warmup,
        "_warmup_boundary_cache_loaders",
        forbidden("_warmup_boundary_cache_loaders"),
    )
    monkeypatch.setattr(
        warmup,
        "_warmup_batch_shard_sampler_kernels",
        forbidden("_warmup_batch_shard_sampler_kernels"),
    )
    monkeypatch.setattr(
        warmup,
        "_warmup_bf16_lm_head_kernels",
        forbidden("_warmup_bf16_lm_head_kernels"),
    )
    monkeypatch.setattr(
        warmup,
        "_warmup_sm120_gate_kernels",
        forbidden("_warmup_sm120_gate_kernels"),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.serving_warmup.run_serving_warmup",
        forbidden("run_serving_warmup"),
    )
    fake_gemv = SimpleNamespace(
        warm_decode_gemv_rows=forbidden("warm_decode_gemv_rows")
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.decode_gemv", fake_gemv
    )

    adaptive_warmed: list[bool] = []
    estimator_warmed: list[bool] = []
    runner = SimpleNamespace(
        adaptive_verification=SimpleNamespace(
            warmup_budget_kernel=lambda: adaptive_warmed.append(True)
        ),
        rejection_sampler=SimpleNamespace(enable_adaptive_verification=False),
        speculator=SimpleNamespace(
            acceptance_estimator=SimpleNamespace(
                warmup=lambda: estimator_warmed.append(True)
            )
        ),
        speculative_config=SimpleNamespace(prefill_context_kv_only=False),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
    )

    warmup.warmup_kernels(runner, MagicMock(), MagicMock())
    assert recorder_enabled == [False]
    assert events == ["warmup_kernels"]
    assert warmup_calls == [{"minimal": True}]
    # Adaptive verification + acceptance estimator stay warmed for capture.
    assert adaptive_warmed == [True]
    assert estimator_warmed == [True]


def test_minimal_warmup_preserves_essential_shapes_for_cudagraph_capture(monkeypatch):
    """`_warmup_kernels(..., minimal=True)` keeps prefill + multi-req uniform
    decode + N=1 decode + q=1 plain decode (for spec decode) while capping
    batch size and skipping heavy grammar/penalty/mixed-spec steps."""
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    steps: list = []
    sample_grammars: list = []
    spec_resets: list[bool] = []
    zeroed_blocks: list[list[int]] = []

    runner = _runner(steps)
    runner.is_last_pp_rank = True
    runner.scheduler_config = SimpleNamespace(max_num_seqs=64)
    runner.vllm_config.parallel_config.tensor_parallel_size = 2
    runner.block_tables = SimpleNamespace(redirect_writes_to_null_block=False)
    runner.speculator = SimpleNamespace(reset_state=lambda: spec_resets.append(True))
    runner.kv_block_zeroer = SimpleNamespace(
        warmup=lambda n: None,
        zero_block_ids=zeroed_blocks.append,
    )

    warmup._warmup_kernels(
        runner,
        steps.append,
        lambda g: sample_grammars.append(g),
        minimal=True,
    )

    # Prefill + 3 minimal decode steps (all_reqs spec, [0] spec, [0] plain) + cleanup.
    assert len(steps) == 5
    prefill, dec_multi, dec_one_spec, dec_one_plain, cleanup = steps

    # Batch size capped to max(2, tp_size)=2 instead of max_num_seqs=64.
    assert len(prefill.scheduled_new_reqs) == 2
    assert prefill.total_num_scheduled_tokens == 2 * (runner.decode_query_len + 1)
    # Lightweight sampling params (no penalties/logit_bias/watermark/grammar).
    for req in prefill.scheduled_new_reqs:
        assert req.sampling_params.frequency_penalty == 0.0
        assert req.sampling_params.watermarking is False
        assert req.sampling_params.structured_outputs is None
    assert sample_grammars == [None, None, None, None]

    # Essential decode shapes for torch.compile SymInt guards + FULL_DECODE_ONLY CG:
    assert len(dec_multi.num_scheduled_tokens) == 2
    assert set(dec_multi.num_scheduled_tokens.values()) == {runner.decode_query_len}
    assert set(dec_multi.scheduled_spec_decode_tokens) == {"_warmup_0_", "_warmup_1_"}

    assert dec_one_spec.num_scheduled_tokens == {"_warmup_0_": runner.decode_query_len}
    assert set(dec_one_spec.scheduled_spec_decode_tokens) == {"_warmup_0_"}

    assert dec_one_plain.num_scheduled_tokens == {"_warmup_0_": 1}
    assert not dec_one_plain.scheduled_spec_decode_tokens

    assert cleanup.finished_req_ids == {"_warmup_0_", "_warmup_1_"}
    assert spec_resets == [True]
    assert runner.connector_states == [True, False]
    assert zeroed_blocks == [[0]]
