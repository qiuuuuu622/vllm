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
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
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
# Odd mid-size token count inside [64, 1023] so `prefill_only` warmups with
# cudagraph_mode=NONE (`max_graph_tokens=0, token_parallel_min_tokens=0`) do
# not duplicate `small_prompt=3` and compile mid-M Triton kernels (e.g.
# `_fused_qrope64_inplace_kv_vec2d_kernel` HEADS_PER_CTA=16, num_warps=4).
_PREFILL_MID_CHUNK_MIN = 65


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
    max_context: int = _MAX_CONTEXT,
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
        and first_chunk < _PREFILL_MID_CHUNK_MIN
        and budget >= _PREFILL_MID_CHUNK_MIN
        and _PREFILL_MID_CHUNK_MIN + second_chunk < max_model_len
    ):
        first_chunk = _PREFILL_MID_CHUNK_MIN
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
        max_context,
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
    held_block_ids: list[list[int]] = field(default_factory=list)
    sampling_params: SamplingParams | None = None


def run_serving_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    *,
    shrink_context_to_fit: bool = False,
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
    model_runner._serving_warmup_skipped_for_kv_blocks = False  # type: ignore[attr-defined]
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
    replay_window = max(group.prefix_replay_tokens for group in groups)
    max_block_size = max(group.block_size for group in groups)
    plan_kwargs: dict[str, Any] = dict(
        max_num_tokens=model_runner.max_num_tokens,
        max_num_reqs=model_runner.max_num_reqs,
        max_model_len=model_runner.max_model_len,
        decode_query_len=model_runner.decode_query_len,
        draft_slots=spec_config.max_num_new_slots_for_drafting if spec_config else 0,
        max_graph_tokens=vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        min_split_tokens=parallel_config.dbo_prefill_token_threshold
        if parallel_config.use_ubatching
        else 0,
        replay_window=replay_window,
        block_size=max_block_size,
        token_parallel_min_tokens=_token_parallel_min_tokens(
            model_runner, prefill_only
        ),
        prefill_only=prefill_only,
    )
    plan = plan_serving_warmup(**plan_kwargs)
    if plan is None:
        logger.info("Skipping serving-shaped warmup: the runner cannot hold it.")
        return False

    stochastic_params = (
        None
        if prefill_only
        else SamplingParams(
            max_tokens=_DECODE_STEPS + 1,
            temperature=0.6,
            top_p=0.9,
            watermarking=False,
        )
    )
    block_count = _warmup_block_counter(model_runner)

    def _build_steps(
        cur_plan: ServingWarmupPlan,
    ) -> tuple[
        list[tuple[list[tuple[_Req, int]], list[tuple[_Req, int]], tuple[_Req, ...]]],
        tuple[_Req, ...],
        _Req,
    ]:
        small = _Req("_serving_warmup_small_", prompt_len=cur_plan.small_prompt)
        chunked = _Req(
            "_serving_warmup_chunked_",
            prompt_len=cur_plan.first_chunk + cur_plan.second_chunk,
        )
        hit_start = cur_plan.context - cur_plan.replay_window
        hit = _Req(
            "_serving_warmup_hit_",
            prompt_len=hit_start + cur_plan.hit_query,
            computed=hit_start,
            replay_start=hit_start if cur_plan.replay_window else 0,
        )
        if prefill_only:
            seq: list[
                tuple[list[tuple[_Req, int]], list[tuple[_Req, int]], tuple[_Req, ...]]
            ] = [
                ([(small, small.prompt_len)], [], ()),
                ([(chunked, cur_plan.first_chunk)], [], (small,)),
                ([(hit, cur_plan.hit_query)], [(chunked, cur_plan.second_chunk)], ()),
            ]
            return seq, (chunked, hit), chunked

        decodes = [
            _Req(f"_serving_warmup_decode_{i}_", prompt_len=2, drafts=i == 0 and n > 1)
            for i, n in enumerate(cur_plan.decode_lens)
        ]
        decodes[0].prompt_len = cur_plan.context + 2
        decodes[0].computed = cur_plan.context
        if stochastic_params is not None and len(decodes) >= 2:
            decodes[-1].sampling_params = stochastic_params
        decode_rows = list(zip(decodes, cur_plan.decode_lens))
        spec_rows, plain_rows = decode_rows[:1], decode_rows[1:]
        cold_chunks = [
            cur_plan.uniform_total - sum(n for _, n in rows)
            for rows in (spec_rows, plain_rows)
        ]
        cold = _Req("_serving_warmup_cold_", prompt_len=sum(cold_chunks))
        seq = [
            ([(req, req.prompt_len - req.computed) for req in decodes], [], ()),
            ([(small, small.prompt_len)], decode_rows, ()),
            ([(chunked, cur_plan.first_chunk)], decode_rows, (small,)),
            (
                [(hit, cur_plan.hit_query)],
                [*decode_rows, (chunked, cur_plan.second_chunk)],
                (),
            ),
            # Uniform decode rows, with drafts and without, beside a cold prompt.
            ([(cold, cold_chunks[0])], spec_rows, (chunked, hit)),
            ([], [*plain_rows, (cold, cold_chunks[1])], ()),
        ]
        return seq, (*decodes, cold), chunked

    def _peak_required_blocks(
        seq: list[
            tuple[list[tuple[_Req, int]], list[tuple[_Req, int]], tuple[_Req, ...]]
        ],
    ) -> list[int]:
        live: dict[str, list[int]] = {}
        sim_computed: dict[str, int] = {}
        peak = [0] * len(groups)
        for new, cached, finished in seq:
            for fin_req in finished:
                live.pop(fin_req.req_id, None)
            for req, query in (*cached, *new):
                after = sim_computed.get(req.req_id, req.computed) + query
                sim_computed[req.req_id] = after
                live[req.req_id] = [block_count(after, group) for group in groups]
            for g_idx in range(len(groups)):
                peak[g_idx] = max(
                    peak[g_idx],
                    sum(counts[g_idx] for counts in live.values()),
                )
        return peak

    step_sequence, cleanup_reqs, chunked = _build_steps(plan)
    required = _peak_required_blocks(step_sequence)
    blocks = _WarmupBlockIds(model_runner)
    if blocks.num_reqs_fitting(required) < 1 and shrink_context_to_fit:
        min_ctx = replay_window + max_block_size
        min_ctx += (-min_ctx) % max_block_size
        lo_units = min_ctx // max_block_size
        hi_units = plan.context // max_block_size
        best_plan: ServingWarmupPlan | None = None
        best_seq = step_sequence
        best_cleanup = cleanup_reqs
        best_chunked = chunked
        best_req = required
        while lo_units <= hi_units:
            mid_units = (lo_units + hi_units) // 2
            cand_plan = plan_serving_warmup(
                **plan_kwargs, max_context=mid_units * max_block_size
            )
            if cand_plan is None:
                lo_units = mid_units + 1
                continue
            cand_seq, cand_cleanup, cand_chunked = _build_steps(cand_plan)
            cand_req = _peak_required_blocks(cand_seq)
            if blocks.num_reqs_fitting(cand_req) >= 1:
                best_plan = cand_plan
                best_seq = cand_seq
                best_cleanup = cand_cleanup
                best_chunked = cand_chunked
                best_req = cand_req
                lo_units = mid_units + 1
            else:
                hi_units = mid_units - 1
        if best_plan is not None:
            logger.info(
                "Shrank serving-shaped warmup context from %d to %d tokens "
                "to fit extended KV/SSM block pools.",
                plan.context,
                best_plan.context,
            )
            plan = best_plan
            step_sequence = best_seq
            cleanup_reqs = best_cleanup
            chunked = best_chunked
            required = best_req

    if blocks.num_reqs_fitting(required) < 1:
        model_runner._serving_warmup_skipped_for_kv_blocks = True  # type: ignore[attr-defined]
        logger.info("Skipping serving-shaped warmup: too few KV blocks.")
        return False
    blocks.ensure(1, required)
    sampling_params = SamplingParams(
        max_tokens=1 if prefill_only else _DECODE_STEPS + 1, temperature=0.0
    )
    enable_pc = bool(
        getattr(
            getattr(vllm_config, "cache_config", None), "enable_prefix_caching", False
        )
    )
    mamba_ckpt_groups: list[tuple[int, int]] = []
    if enable_pc and not blocks.writes_to_null_block:
        for g_idx, group in enumerate(groups):
            params = getattr(group.manager_config, "params", None)
            if isinstance(params, MambaManager.Params) and params.enable_prefix_caching:
                mamba_ckpt_groups.append((g_idx, int(group.block_size)))

    def grow(req: _Req, num_tokens: int) -> tuple[list[int], ...]:
        counts = [block_count(num_tokens, group) for group in groups]
        held = req.blocks or [0] * len(groups)
        req.blocks = counts
        newly_alloc = blocks.alloc([count - num for count, num in zip(counts, held)])
        if not req.held_block_ids:
            req.held_block_ids = [list(ids) for ids in newly_alloc]
        else:
            for g_idx, ids in enumerate(newly_alloc):
                req.held_block_ids[g_idx].extend(ids)
        return newly_alloc

    def step(
        new: list[tuple[_Req, int]],
        cached: list[tuple[_Req, int]],
        finished: tuple[_Req, ...] = (),
    ) -> None:
        for fin_req in finished:
            if fin_req.held_block_ids:
                blocks.free(fin_req.held_block_ids)
                fin_req.held_block_ids = []
                fin_req.blocks = []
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
            if (
                mamba_ckpt_groups
                and req.req_id == chunked.req_id
                and req.computed == 0
                and query >= max(bs for _, bs in mamba_ckpt_groups)
            ):
                ckpts: dict[int, dict[str, tuple[int, int]]] = {}
                for g_idx, g_bs in mamba_ckpt_groups:
                    full_blocks = query // g_bs
                    if (
                        full_blocks >= 1
                        and len(req.held_block_ids[g_idx]) >= full_blocks
                    ):
                        ckpts[g_idx] = {
                            req.req_id: (
                                full_blocks * g_bs,
                                req.held_block_ids[g_idx][full_blocks - 1],
                            )
                        }
                if ckpts:
                    output.mamba_prefill_checkpoints = ckpts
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
        zero_ids = (
            [0, *blocks.touched_block_ids(0)]
            if shrink_context_to_fit and not blocks.writes_to_null_block
            else [0]
        )
        model_runner.kv_block_zeroer.zero_block_ids(zero_ids)
    _warmup_mm_encoder(model_runner)
    return True
