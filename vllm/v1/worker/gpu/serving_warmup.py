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

from vllm import SamplingParams
from vllm.logger import init_logger
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.worker.extensible_kv_cache import (
    ensure_kv_cache_blocks,
    ensure_ssm_kv_cache_blocks,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.warmup import (
    _pool_capacities,
    _run_step,
    _sum_blocks_by_pool,
    _warmup_block_counter,
    _warmup_token_ids,
    _WarmupBlockAllocator,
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
) -> ServingWarmupPlan | None:
    """Size the steps, or None if the runner cannot hold them.

    The decode rows lead the mixed steps and hold an odd number of tokens, so
    the rows behind them start misaligned. The first chunk runs just above the
    CUDA graph sizes. The full-budget step holds `2 mod 4` tokens: the chunk's
    continuation ends at its odd midpoint, where dual batch overlap splits it,
    and the prefix hit fills the second half. The uniform-decode steps hold
    the fewest tokens a microbatch split takes (`min_split_tokens`), and at
    least a step above the CUDA graph sizes.
    """
    decode_lens = [decode_query_len, 1]
    if sum(decode_lens) % 2 == 0:
        decode_lens.append(1)
    rows = sum(decode_lens)
    num_reqs = len(decode_lens) + 2
    budget = max_num_tokens - num_reqs * draft_slots
    total = _two_mod_four(budget)
    hit_query = total // 2
    second_chunk = hit_query - rows
    small_prompt = decode_query_len + 2
    first_chunk = min(max(max_graph_tokens + 1 - rows, small_prompt), budget - rows)
    uniform_total = min(
        total, _two_mod_four(max(min_split_tokens, max_graph_tokens + 1) + 3)
    )
    context = min(
        max_model_len - 1 - hit_query + replay_window,
        max_model_len // 2,
        _MAX_CONTEXT,
    )
    context -= context % block_size
    if (
        max_num_reqs < num_reqs
        or min(first_chunk, second_chunk) < 1
        or max(first_chunk + second_chunk, 2 * uniform_total) >= max_model_len
        or min(hit_query, context) <= replay_window
        or uniform_total <= rows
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


@dataclass
class _Req:
    req_id: str
    prompt_len: int
    computed: int = 0
    replay_start: int = 0
    drafts: bool = False
    blocks: list[int] = field(default_factory=list)


def run_serving_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> bool:
    """Prefill the decode rows (one over a long context), then run a small
    mixed step, a first chunk above the CUDA graph sizes, and a full-budget
    step with the chunk's continuation and a prefix hit, all behind the decode
    rows."""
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
    spec_config = model_runner.speculative_config
    parallel_config = vllm_config.parallel_config
    num_spec_tokens = vllm_config.num_scheduled_spec_tokens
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
    )
    if plan is None:
        logger.info("Skipping serving-shaped warmup: the runner cannot hold it.")
        return False

    decodes = [
        _Req(f"_serving_warmup_decode_{i}_", prompt_len=2, drafts=i == 0 and n > 1)
        for i, n in enumerate(plan.decode_lens)
    ]
    decodes[0].prompt_len = plan.context + 2
    decodes[0].computed = plan.context
    decode_rows = list(zip(decodes, plan.decode_lens))
    spec_rows, plain_rows = decode_rows[:1], decode_rows[1:]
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
    cold_chunks = [
        plan.uniform_total - sum(n for _, n in rows) for rows in (spec_rows, plain_rows)
    ]
    cold = _Req("_serving_warmup_cold_", prompt_len=sum(cold_chunks))

    block_count = _warmup_block_counter(model_runner)
    final_tokens = [
        req.prompt_len + _DECODE_STEPS * n for req, n in zip(decodes, plan.decode_lens)
    ] + [req.prompt_len for req in (small, chunked, hit, cold)]
    required = {"primary": 0, "ssm": 0, "host": 0}
    for num_tokens in final_tokens:
        counts = [block_count(num_tokens, group) for group in groups]
        for pool, count in _sum_blocks_by_pool(groups, counts).items():
            required[pool] += count
    if any(
        cap is not None and required[pool] > 0 and cap <= required[pool]
        for pool, cap in _pool_capacities(model_runner).items()
    ):
        logger.info("Skipping serving-shaped warmup: too few KV blocks.")
        return False
    ensure_kv_cache_blocks(model_runner, 1 + required["primary"])
    if required["ssm"] > 0:
        ensure_ssm_kv_cache_blocks(model_runner, 1 + required["ssm"])

    allocator = _WarmupBlockAllocator()
    sampling_params = SamplingParams(max_tokens=_DECODE_STEPS + 1, temperature=0.0)

    def grow(req: _Req, num_tokens: int) -> tuple[list[int], ...]:
        counts = [block_count(num_tokens, group) for group in groups]
        held = req.blocks or [0] * len(groups)
        req.blocks = counts
        return allocator.alloc_groups(
            groups, [count - num for count, num in zip(counts, held)]
        )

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
                    sampling_params=sampling_params,
                    pooling_params=None,
                    block_ids=grow(req, req.computed + query),
                    num_computed_tokens=req.computed,
                    lora_request=None,
                    prefill_token_ids=token_ids,
                    replay_start=req.replay_start,
                )
            )
        scheduled = [*new, *cached]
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
        step([(req, req.prompt_len - req.computed) for req in decodes], [])
        step([(small, small.prompt_len)], decode_rows)
        step([(chunked, plan.first_chunk)], decode_rows, finished=(small,))
        step([(hit, plan.hit_query)], [*decode_rows, (chunked, plan.second_chunk)])
        # Uniform decode rows, with drafts and without, beside a cold prompt.
        step([(cold, cold_chunks[0])], spec_rows, finished=(chunked, hit))
        step([], [*plain_rows, (cold, cold_chunks[1])])
        cleanup = SchedulerOutput.make_empty()
        cleanup.finished_req_ids = {req.req_id for req in (*decodes, cold)}
        _run_step(worker_execute_model, None, cleanup)
    finally:
        model_runner.kv_connector.set_disabled(False)
    if model_runner.speculator is not None:
        model_runner.speculator.reset_state()
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids([0])
    return True
