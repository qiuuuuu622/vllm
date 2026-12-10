# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup steps shaped like the batches serving schedules.

The other warmup steps hold short prompts and decodes. Serving also schedules
decode rows ahead of prefill rows, chunks above the CUDA graph sizes (eager,
token-parallel), full-budget steps that dual batch overlap splits, chunked
prefill continuations, prefix hits that replay their sliding window, and
decodes over long contexts. These reach kernels, and views of the batch
buffers at offsets, that the short steps do not.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

import vllm.envs as envs
from vllm import SamplingParams
from vllm.config import set_current_vllm_config
from vllm.logger import init_logger
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo
from vllm.v1.worker.gpu.warmup import (
    _run_step,
    _warmup_block_counter,
    _warmup_token_ids,
    _WarmupBlockIds,
)

logger = init_logger(__name__)

# Context of the long-context decode row and of the prefix hit.
_MAX_CONTEXT = 65536
# Decode steps the decode rows run after their prefill.
_DECODE_STEPS = 4


@dataclass(frozen=True)
class ServingWarmupPlan:
    """Token counts of the serving-shaped steps (`plan_serving_warmup`)."""

    decode_lens: tuple[int, ...]
    context: int
    replay_window: int
    small_prompt: int
    first_chunk: int
    second_chunk: int
    hit_query: int
    # Tokens of the uniform-decode steps.
    uniform_total: int


def _two_mod_four(tokens: int) -> int:
    """The largest token count up to `tokens` that is `2 mod 4`: a split at its
    midpoint is odd."""
    return tokens - (tokens - 2) % 4


def plan_serving_warmup(
    *,
    max_num_tokens: int,
    max_num_reqs: int,
    max_model_len: int,
    decode_query_len: int,
    draft_slots: int,
    max_graph_tokens: int,
    min_split_tokens: int,
    replay_window: int,
    block_size: int,
    token_parallel_min_tokens: int = 0,
    prefill_only: bool = False,
) -> ServingWarmupPlan | None:
    """Size the steps, or None if the runner cannot hold them.

    The decode rows lead the mixed steps and hold an odd number of tokens, so
    the rows behind them start misaligned. The first chunk runs just above the
    CUDA graph sizes (and token-parallel threshold, when higher). The
    full-budget step holds `2 mod 4` tokens: the chunk's continuation ends at
    its odd midpoint, where dual batch overlap splits it, and the prefix hit
    fills the second half. The uniform-decode steps hold the fewest tokens a
    microbatch split takes (`min_split_tokens`), and at least a step above the
    CUDA graph sizes.

    With `prefill_only` (cache-only prefill without decode or sampling steps),
    no decode or uniform-decode rows are scheduled: the plan keeps a small
    prompt below the token-parallel threshold, an odd first chunk above the
    CUDA graph and token-parallel thresholds, and the full-budget continuation
    plus prefix-hit step with an odd split boundary.
    """
    if prefill_only:
        decode_lens: list[int] = []
    else:
        decode_lens = [decode_query_len, 1]
        if sum(decode_lens) % 2 == 0:
            decode_lens.append(1)
    rows = sum(decode_lens)
    num_reqs = len(decode_lens) + 2
    budget = max_num_tokens - num_reqs * draft_slots
    total = _two_mod_four(budget)
    hit_query = total // 2
    second_chunk = hit_query - rows
    if prefill_only and total < min_split_tokens <= budget:
        # Budget sits within 1 token of `min_split_tokens` (e.g. both 10240):
        # keep the full budget so DBO still splits at an odd request boundary.
        total = budget
        second_chunk = total // 2 - (1 - (total // 2) % 2)
        hit_query = total - second_chunk
    small_prompt = decode_query_len + 2
    eager_min = max(max_graph_tokens + 1, token_parallel_min_tokens)
    first_chunk = min(max(eager_min - rows, small_prompt), budget - rows)
    if (
        prefill_only
        and first_chunk % 2 == 0
        and first_chunk < min(budget, max_model_len - 1 - second_chunk)
    ):
        first_chunk += 1
    uniform_total = (
        0
        if prefill_only
        else min(total, _two_mod_four(max(min_split_tokens, max_graph_tokens + 1) + 3))
    )
    context = min(
        max_model_len - 1 - hit_query + replay_window,
        max_model_len // 2,
        _MAX_CONTEXT,
    )
    context -= context % block_size
    min_chunk = 2 if prefill_only else 1
    if (
        max_num_reqs < num_reqs
        or min(first_chunk, second_chunk, hit_query) < min_chunk
        or small_prompt > budget
        or max(first_chunk + second_chunk, 2 * uniform_total) >= max_model_len
        or min(hit_query, context) <= replay_window
        or (not prefill_only and uniform_total <= rows)
    ):
        return None
    return ServingWarmupPlan(
        decode_lens=tuple(decode_lens),
        context=context,
        replay_window=replay_window,
        small_prompt=small_prompt,
        first_chunk=first_chunk,
        second_chunk=second_chunk,
        hit_query=hit_query,
        uniform_total=uniform_total,
    )


def _token_parallel_min_tokens(model_runner: GPUModelRunner, prefill_only: bool) -> int:
    raw = getattr(model_runner.model_state, "token_parallel_min_tokens", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if prefill_only and envs.VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS is not None:
        return envs.VLLM_DSV41_TOKEN_PARALLEL_MIN_TOKENS
    return 0


def _needs_vocab_sharded_probabilistic_warmup(
    model_runner: GPUModelRunner, prefill_only: bool
) -> bool:
    """Whether to warm probabilistic vocab-sharded sampling and rejection.

    `_warmup_kernels` runs `SamplingParams.for_sampler_warmup()` (which falls
    back to unsharded logits due to logprobs/penalties) and greedy
    `temperature=0.0` (which keeps logits in model dtype), leaving FP32
    vocab-sharded sampling/rejection kernels uncompiled.
    """
    if prefill_only:
        return False
    parallel_config = model_runner.vllm_config.parallel_config
    if getattr(parallel_config, "enable_vocab_sharded_sampling", False) is not True:
        return False
    if hasattr(model_runner, "vocab_shard_info"):
        return isinstance(model_runner.vocab_shard_info, VocabShardInfo)
    return True


def _warmup_mm_encoder(model_runner: GPUModelRunner) -> bool:
    """Warm multimodal encoder kernels on single- and multi-item batches.

    Pinned KV caches skip `_maybe_profile_mm_encoder`, and single-item runs
    miss packed multi-item encoder paths (e.g. `vision_spatial_merge`).
    """
    if (
        getattr(model_runner, "supports_mm_inputs", False) is not True
        or getattr(model_runner, "is_first_pp_rank", True) is not True
    ):
        return False
    mm_config = getattr(model_runner.model_config, "multimodal_config", None)
    if mm_config is None or getattr(mm_config, "skip_mm_profiling", False) is True:
        return False
    model_state = getattr(model_runner, "model_state", None)
    if getattr(model_state, "supports_mm_inputs", False) is not True:
        return False
    encoder_runner = getattr(model_state, "encoder_runner", None)
    mm_registry = getattr(model_runner, "mm_registry", None)
    if encoder_runner is None or mm_registry is None:
        return False

    vllm_config = model_runner.vllm_config
    warmed = False
    with set_current_vllm_config(vllm_config):
        mm_budget = MultiModalBudget(vllm_config, mm_registry, enable_cache=False)
        if mm_budget.get_encoder_budget() <= 0 or not mm_budget.mm_max_toks_per_item:
            return False

        tp_size = getattr(vllm_config.parallel_config, "tensor_parallel_size", 1)
        model = getattr(model_runner, "model", None)
        use_dp_encoder = (
            getattr(mm_config, "mm_encoder_tp_mode", "weights") == "data"
            and getattr(model, "supports_encoder_tp_data", False) is True
        ) or getattr(model, "use_data_parallel", False) is True
        valid_tp = (
            isinstance(tp_size, int) and not isinstance(tp_size, bool) and tp_size > 1
        )
        target_packed = 2 * tp_size if use_dp_encoder and valid_tp else 2

        for modality in mm_budget.mm_max_toks_per_item:
            max_items = mm_budget.mm_max_items_per_batch.get(modality, 0)
            if max_items <= 0:
                continue
            single_inputs = mm_budget.get_dummy_encoder_profile_inputs(
                modality, max_items_per_batch=1
            )
            if not single_inputs:
                continue
            encoder_runner.execute_mm_encoder(single_inputs)
            warmed = True
            packed_count = min(target_packed, max_items)
            if packed_count >= 2:
                encoder_runner.execute_mm_encoder(single_inputs * packed_count)
    if warmed:
        torch.accelerator.synchronize()
    return warmed


@dataclass
class _Req:
    req_id: str
    prompt_len: int
    computed: int = 0
    replay_start: int = 0
    drafts: bool = False
    blocks: list[int] = field(default_factory=list)
    sampling_params: SamplingParams | None = None


def run_serving_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> bool:
    """Prefill the decode rows (one over a long context), then run a small
    mixed step, a first chunk above the CUDA graph sizes, and a full-budget
    step with the chunk's continuation and a prefix hit, all behind the decode
    rows.

    On DeepSeek-V4.1 encoder-only prefill (cache-only, without decode or
    sampling steps), run the prefill-only sequence: a small prompt below the
    token-parallel threshold, an odd first chunk above the CUDA graph and
    token-parallel thresholds, and the full-budget continuation plus prefix-hit
    step (split by DBO when enabled).
    """
    vllm_config = model_runner.vllm_config
    groups = model_runner.kv_cache_config.kv_cache_groups
    if (
        model_runner.is_pooling_model
        or model_runner.is_encoder_decoder
        or vllm_config.is_mm_encoder_only
        # Pipeline stages size their own groups; their steps must match.
        or vllm_config.parallel_config.pipeline_parallel_size > 1
        or not groups
    ):
        return False
    prefill_only = (
        getattr(vllm_config, "is_dsv41_cache_only_prefill", False) is True
        or getattr(vllm_config, "is_dsv41_encoder_only_prefill", False) is True
        or getattr(model_runner, "is_dsv41_cache_only_prefill", False) is True
        or getattr(model_runner, "is_dsv41_encoder_only_prefill", False) is True
    )
    spec_config = model_runner.speculative_config
    parallel_config = vllm_config.parallel_config
    num_spec_tokens = 0 if prefill_only else vllm_config.num_scheduled_spec_tokens
    plan = plan_serving_warmup(
        max_num_tokens=model_runner.max_num_tokens,
        max_num_reqs=model_runner.max_num_reqs,
        max_model_len=model_runner.max_model_len,
        decode_query_len=model_runner.decode_query_len,
        draft_slots=spec_config.max_num_new_slots_for_drafting if spec_config else 0,
        max_graph_tokens=vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        min_split_tokens=parallel_config.dbo_prefill_token_threshold
        if parallel_config.use_ubatching
        else 0,
        replay_window=max(group.prefix_replay_tokens for group in groups),
        block_size=max(group.block_size for group in groups),
        token_parallel_min_tokens=_token_parallel_min_tokens(
            model_runner, prefill_only
        ),
        prefill_only=prefill_only,
    )
    if plan is None:
        logger.info("Skipping serving-shaped warmup: the runner cannot hold it.")
        return False

    small = _Req("_serving_warmup_small_", prompt_len=plan.small_prompt)
    chunked = _Req(
        "_serving_warmup_chunked_", prompt_len=plan.first_chunk + plan.second_chunk
    )
    hit_start = plan.context - plan.replay_window
    hit = _Req(
        "_serving_warmup_hit_",
        prompt_len=hit_start + plan.hit_query,
        computed=hit_start,
        replay_start=hit_start if plan.replay_window else 0,
    )
    if prefill_only:
        step_sequence: list[
            tuple[list[tuple[_Req, int]], list[tuple[_Req, int]], tuple[_Req, ...]]
        ] = [
            ([(small, small.prompt_len)], [], ()),
            ([(chunked, plan.first_chunk)], [], (small,)),
            ([(hit, plan.hit_query)], [(chunked, plan.second_chunk)], ()),
        ]
        cleanup_reqs: tuple[_Req, ...] = (chunked, hit)
        final_tokens = [req.prompt_len for req in (small, chunked, hit)]
    else:
        decodes = [
            _Req(f"_serving_warmup_decode_{i}_", prompt_len=2, drafts=i == 0 and n > 1)
            for i, n in enumerate(plan.decode_lens)
        ]
        decodes[0].prompt_len = plan.context + 2
        decodes[0].computed = plan.context
        decode_rows = list(zip(decodes, plan.decode_lens))
        spec_rows, plain_rows = decode_rows[:1], decode_rows[1:]
        cold_chunks = [
            plan.uniform_total - sum(n for _, n in rows)
            for rows in (spec_rows, plain_rows)
        ]
        cold = _Req("_serving_warmup_cold_", prompt_len=sum(cold_chunks))
        step_sequence = [
            ([(req, req.prompt_len - req.computed) for req in decodes], [], ()),
            ([(small, small.prompt_len)], decode_rows, ()),
            ([(chunked, plan.first_chunk)], decode_rows, (small,)),
            ([(hit, plan.hit_query)], [*decode_rows, (chunked, plan.second_chunk)], ()),
            # Uniform decode rows, with drafts and without, beside a cold prompt.
            ([(cold, cold_chunks[0])], spec_rows, (chunked, hit)),
            ([], [*plain_rows, (cold, cold_chunks[1])], ()),
        ]
        cleanup_reqs = (*decodes, cold)
        final_tokens = [
            req.prompt_len + _DECODE_STEPS * n
            for req, n in zip(decodes, plan.decode_lens)
        ] + [req.prompt_len for req in (small, chunked, hit, cold)]
        if _needs_vocab_sharded_probabilistic_warmup(model_runner, prefill_only):
            # Cover FP32 vocab-sharded sampling/rejection both without logits
            # masking (`SKIP_MASKED_BLOCKS=False`) and with top-p/min-p masking
            # (`SKIP_MASKED_BLOCKS=True`).
            decode_len = plan.decode_lens[0]
            use_spec_decode = num_spec_tokens > 0 and decode_len > 1
            prob_req = _Req(
                "_serving_warmup_sharded_prob_",
                prompt_len=2,
                drafts=use_spec_decode,
                sampling_params=SamplingParams(
                    max_tokens=decode_len + 1,
                    temperature=0.7,
                ),
            )
            filtered_req = _Req(
                "_serving_warmup_sharded_filtered_",
                prompt_len=2,
                drafts=use_spec_decode,
                sampling_params=SamplingParams(
                    max_tokens=decode_len + 1,
                    temperature=0.7,
                    top_p=0.9,
                    min_p=0.05,
                ),
            )
            step_sequence.append(([(prob_req, prob_req.prompt_len)], [], cleanup_reqs))
            if use_spec_decode:
                step_sequence.append(([], [(prob_req, decode_len)], ()))
            step_sequence.append(
                ([(filtered_req, filtered_req.prompt_len)], [], (prob_req,))
            )
            if use_spec_decode:
                step_sequence.append(([], [(filtered_req, decode_len)], ()))
            cleanup_reqs = (filtered_req,)
            extra_tokens = prob_req.prompt_len + (decode_len if use_spec_decode else 0)
            final_tokens.extend([extra_tokens, extra_tokens])

    block_count = _warmup_block_counter(model_runner)
    required = [
        sum(block_count(num_tokens, group) for num_tokens in final_tokens)
        for group in groups
    ]
    blocks = _WarmupBlockIds(model_runner)
    if blocks.num_reqs_fitting(required) < 1:
        logger.info("Skipping serving-shaped warmup: too few KV blocks.")
        return False
    blocks.ensure(1, required)
    sampling_params = SamplingParams(
        max_tokens=1 if prefill_only else _DECODE_STEPS + 1, temperature=0.0
    )

    def grow(req: _Req, num_tokens: int) -> tuple[list[int], ...]:
        counts = [block_count(num_tokens, group) for group in groups]
        held = req.blocks or [0] * len(groups)
        req.blocks = counts
        return blocks.alloc([count - num for count, num in zip(counts, held)])

    def step(
        new: list[tuple[_Req, int]],
        cached: list[tuple[_Req, int]],
        finished: tuple[_Req, ...] = (),
    ) -> None:
        output = SchedulerOutput.make_empty()
        output.num_spec_tokens_to_schedule = num_spec_tokens
        output.finished_req_ids = {req.req_id for req in finished}
        cached_reqs = CachedRequestData.make_empty()
        for req, query in cached:
            cached_reqs.req_ids.append(req.req_id)
            cached_reqs.num_computed_tokens.append(req.computed)
            cached_reqs.num_output_tokens.append(int(req.computed >= req.prompt_len))
            block_ids = grow(req, req.computed + query)
            cached_reqs.new_block_ids.append(block_ids if any(block_ids) else None)
        output.scheduled_cached_reqs = cached_reqs
        for req, query in new:
            token_ids = _warmup_token_ids(model_runner, req.prompt_len)
            output.scheduled_new_reqs.append(
                NewRequestData(
                    req_id=req.req_id,
                    prompt_token_ids=token_ids,
                    mm_features=[],
                    sampling_params=req.sampling_params or sampling_params,
                    pooling_params=None,
                    block_ids=grow(req, req.computed + query),
                    num_computed_tokens=req.computed,
                    lora_request=None,
                    prefill_token_ids=token_ids,
                    replay_start=req.replay_start,
                )
            )
        # Cached rows precede new rows so equal-sized prefill-only continuations
        # and prefix hits keep the continuation first and the hit in the second
        # microbatch after stable sorting.
        scheduled = [*cached, *new]
        output.num_scheduled_tokens = {req.req_id: query for req, query in scheduled}
        output.total_num_scheduled_tokens = sum(query for _, query in scheduled)
        output.scheduled_spec_decode_tokens = {
            req.req_id: [0] * num_spec_tokens for req, _ in cached if req.drafts
        }
        _run_step(worker_execute_model, worker_sample_tokens, output)
        for req, query in scheduled:
            req.computed += query

    model_runner.kv_connector.set_disabled(True)
    try:
        for new, cached, finished in step_sequence:
            step(new, cached, finished)
        cleanup = SchedulerOutput.make_empty()
        cleanup.finished_req_ids = {req.req_id for req in cleanup_reqs}
        _run_step(worker_execute_model, None, cleanup)
    finally:
        model_runner.kv_connector.set_disabled(False)
    if model_runner.speculator is not None:
        model_runner.speculator.reset_state()
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids([0])
    _warmup_mm_encoder(model_runner)
    return True
