# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import numpy as np
import torch

import vllm.envs as envs
from vllm import PoolingParams, SamplingParams
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.warmup.triton_specialization_warmup import (
    TritonLaunchRecorder,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    CrossAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import SSM_BLOCK_POOL, KVCacheGroup
from vllm.v1.request import Request
from vllm.v1.worker.extensible_kv_cache import (
    ensure_kv_cache_blocks,
    ensure_ssm_kv_cache_blocks,
    num_committable_kv_blocks,
    num_committable_ssm_kv_blocks,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _reserved_block_count(
    num_tokens: int,
    group: KVCacheGroup,
    *,
    vllm_config: VllmConfig,
    num_lookahead_tokens: int,
    max_model_len: int,
    max_encoder_len: int,
    dcp_world_size: int = 1,
) -> int:
    """Number of blocks the scheduler would hold for a request of `num_tokens`.

    Warmup hand-builds its `SchedulerOutput`s, so it must reserve what
    `KVCacheManager.allocate_slots` reserves: the token range plus
    `num_lookahead_tokens`, where the speculator writes the KV of its drafts.
    A DCP-sharded block holds `dcp_world_size` times its tokens.
    """
    block_size = group.block_size
    config = group.manager_config
    if issubclass(config.manager_cls, CircularBufferManager):
        # Circular caches keep one physical ring block for the request lifetime.
        return 1
    if issubclass(config.manager_cls, CrossAttentionManager):
        # Cross-attention blocks cover the encoder sequence only.
        return cdiv(max_encoder_len, block_size)
    num_speculative_blocks = 0
    if isinstance(config.params, MambaManager.Params):
        # MambaManager appends speculative running-state blocks either way;
        # with prefix caching it sizes from the uncapped, lookahead-free token
        # range.
        num_speculative_blocks = config.params.num_speculative_blocks
        if config.params.enable_prefix_caching:
            return cdiv(num_tokens, block_size) + num_speculative_blocks
    if group.dcp_sharded:
        block_size *= dcp_world_size
    num_tokens = min(num_tokens + num_lookahead_tokens, max_model_len)
    num_blocks = cdiv(num_tokens, block_size) + num_speculative_blocks
    if isinstance(config.params, MambaManager.Params):
        # MambaManager may hold more blocks than its block-table row length.
        return num_blocks
    return min(num_blocks, group.max_num_blocks_per_req(vllm_config, max_model_len))


def _warmup_token_ids(model_runner: GPUModelRunner, num_tokens: int) -> list[int]:
    """Distinct-looking prompt token ids that stay within the vocabulary, which
    can be smaller than a full-budget or full-length prompt."""
    vocab_size = model_runner.model_config.get_vocab_size()
    return [i % vocab_size for i in range(num_tokens)]


def _warmup_block_counter(
    model_runner: GPUModelRunner,
) -> Callable[[int, KVCacheGroup], int]:
    """Bind `_reserved_block_count` to `model_runner`'s reservation policy."""
    vllm_config = model_runner.vllm_config
    num_lookahead_tokens = vllm_config.num_lookahead_tokens
    max_model_len = model_runner.max_model_len
    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)
    dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size

    def block_count(num_tokens: int, group: KVCacheGroup) -> int:
        return _reserved_block_count(
            num_tokens,
            group,
            vllm_config=vllm_config,
            num_lookahead_tokens=num_lookahead_tokens,
            max_model_len=max_model_len,
            max_encoder_len=max_encoder_len,
            dcp_world_size=dcp_world_size,
        )

    return block_count


def _num_draft_slots(model_runner: GPUModelRunner) -> int:
    """Token budget the scheduler reserves per request for drafting."""
    spec_config = model_runner.speculative_config
    return spec_config.max_num_new_slots_for_drafting if spec_config is not None else 0


def _cap_num_warmup_reqs(
    model_runner: GPUModelRunner, num_reqs: int, num_tokens_per_req: int
) -> int:
    """Limit synthetic requests to the scheduler's token budget."""
    return min(
        num_reqs,
        model_runner.max_num_tokens
        // (num_tokens_per_req + _num_draft_slots(model_runner)),
    )


def _run_step(
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any] | None,
    scheduler_output: SchedulerOutput,
) -> None:
    """Run one synthetic step and wait for the GPU to finish it.

    UvaBufferPool reuses a staging slot two writes later, which is safe in
    serving because the engine waits on each step's output. Warmup discards
    the outputs, so without this a slow GPU reads slots already overwritten.
    """
    worker_execute_model(scheduler_output)
    if worker_sample_tokens is not None:
        worker_sample_tokens(None)
    torch.accelerator.synchronize()


class _WarmupBlockIds:
    """Hands out distinct block IDs within each KV block pool, from 1: block 0
    is the null block. Every ID is 0 while writes go to the null block."""

    def __init__(self, model_runner: GPUModelRunner) -> None:
        kv_cache_config = model_runner.kv_cache_config
        self._pool_ids = kv_cache_config.block_pool_ids
        num_pools = max(self._pool_ids, default=0) + 1
        self._model_runner = model_runner
        block_tables = getattr(model_runner, "block_tables", None)
        self.writes_to_null_block = bool(
            block_tables is not None and block_tables.redirect_writes_to_null_block
        )
        # Indexed by pool id; absent pools hold no blocks.
        self._capacities = [
            num_committable_kv_blocks(model_runner),
            kv_cache_config.hisparse_host_num_blocks or 0,
            num_committable_ssm_kv_blocks(model_runner) or 0,
        ][:num_pools]
        self._num_allocated = [0] * num_pools
        self._high_water = [0] * num_pools
        self._free_ids: list[list[int]] = [[] for _ in range(num_pools)]

    def _blocks_per_pool(self, block_counts: Sequence[int]) -> list[int]:
        per_pool = [0] * len(self._capacities)
        for pool_id, num_blocks in zip(self._pool_ids, block_counts):
            per_pool[pool_id] += num_blocks
        return per_pool

    def num_reqs_fitting(self, block_counts: Sequence[int]) -> int:
        """Requests holding `block_counts` blocks that every pool can hold."""
        return min(
            (
                (capacity - 1) // num_blocks
                for capacity, num_blocks in zip(
                    self._capacities, self._blocks_per_pool(block_counts)
                )
                if num_blocks
            ),
            default=sys.maxsize,
        )

    def ensure(self, num_reqs: int, block_counts: Sequence[int]) -> None:
        """Commit the extensible KV cache blocks `num_reqs` requests address:
        none while their writes go to the null block."""
        if self.writes_to_null_block:
            return
        per_pool = self._blocks_per_pool(block_counts)
        num_blocks = 1 + num_reqs * per_pool[0]
        ensure_kv_cache_blocks(self._model_runner, min(num_blocks, self._capacities[0]))
        if len(per_pool) > SSM_BLOCK_POOL and per_pool[SSM_BLOCK_POOL]:
            num_blocks = 1 + num_reqs * per_pool[SSM_BLOCK_POOL]
            ensure_ssm_kv_cache_blocks(
                self._model_runner, min(num_blocks, self._capacities[SSM_BLOCK_POOL])
            )

    def alloc(self, block_counts: Sequence[int]) -> tuple[list[int], ...]:
        if self.writes_to_null_block:
            return tuple([0] * num_blocks for num_blocks in block_counts)
        block_ids = []
        for pool_id, num_blocks in zip(self._pool_ids, block_counts):
            free_pool = self._free_ids[pool_id]
            reused = min(num_blocks, len(free_pool))
            ids: list[int] = []
            if reused:
                ids.extend(free_pool[-reused:])
                del free_pool[-reused:]
            fresh = num_blocks - reused
            if fresh:
                start = self._num_allocated[pool_id]
                self._num_allocated[pool_id] += fresh
                assert self._num_allocated[pool_id] < self._capacities[pool_id]
                self._high_water[pool_id] = max(
                    self._high_water[pool_id], self._num_allocated[pool_id]
                )
                ids.extend(range(1 + start, 1 + start + fresh))
            block_ids.append(ids)
        return tuple(block_ids)

    def free(self, block_ids_per_group: Sequence[Sequence[int]]) -> None:
        """Recycle block IDs released by finished synthetic requests."""
        if self.writes_to_null_block:
            return
        for pool_id, ids in zip(self._pool_ids, block_ids_per_group):
            for bid in ids:
                if bid > 0:
                    self._free_ids[pool_id].append(bid)

    def touched_block_ids(self, pool_id: int = 0) -> list[int]:
        """Non-null block IDs allocated from `pool_id` across this warmup."""
        if self.writes_to_null_block or pool_id >= len(self._high_water):
            return []
        return list(range(1, 1 + self._high_water[pool_id]))


@contextmanager
def _fixed_draft_counts(model_runner: GPUModelRunner) -> Iterator[None]:
    """Verify fixed draft counts: adaptive costs are calibrated during
    capture, after the warmups."""
    adaptive_verification = model_runner.adaptive_verification
    model_runner.adaptive_verification = None
    rejection_sampler = model_runner.rejection_sampler
    adaptive_sampling = (
        rejection_sampler is not None and rejection_sampler.enable_adaptive_verification
    )
    if adaptive_sampling:
        assert rejection_sampler is not None
        rejection_sampler.enable_adaptive_verification = False
    try:
        yield
    finally:
        model_runner.adaptive_verification = adaptive_verification
        if adaptive_sampling:
            assert rejection_sampler is not None
            rejection_sampler.enable_adaptive_verification = True


def _pack_prefill_lens(num_tokens: int, num_prompts: int, max_len: int) -> list[int]:
    """Lengths of `num_prompts` prompts of at least one token each, the rest of
    `num_tokens` filling the first ones up to `max_len` each."""
    num_extra = num_tokens - num_prompts
    return [
        1 + min(max_len - 1, max(num_extra - i * (max_len - 1), 0))
        for i in range(num_prompts)
    ]


def run_mixed_prefill_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    mixed_step_context: AbstractContextManager[object] | None = None,
    req_id_prefix: str = "_v2_mixed_warmup",
    prompt_logprobs: int | None = None,
    prefill_only_fallback: bool = False,
    spread_prefills: bool = False,
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs,
    requesting prompt_logprobs on the prefill requests.

    Prefill tokens beyond what one request can hold (max_model_len - 1) are
    split across further prefill requests, up to max_num_reqs. If
    spread_prefills, as many prefill requests as the scheduler would admit
    hold a token each and the rest of the tokens fill the first ones; the step
    is skipped unless that is more requests than num_tokens splits into. If
    prefill_only_fallback, the prefills run alone when request slots rather
    than tokens limit them, including on a runner limited to one request.
    """
    with_decode = model_runner.max_num_reqs >= 2
    if model_runner.is_pooling_model or not (with_decode or prefill_only_fallback):
        return False

    max_prefill_len = model_runner.max_model_len - 1
    # The decode request verifies a full set of drafts, as in serving: some
    # backends allocate their largest decode workspace only to verify.
    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len if num_spec_steps else 1
    num_draft_slots = _num_draft_slots(model_runner)
    if spread_prefills:
        num_requested = _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, 1)
        if num_requested <= cdiv(num_tokens, max_prefill_len):
            return False
    else:
        num_requested = cdiv(num_tokens - decode_query_len, max_prefill_len)
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        with_decode = num_requested < model_runner.max_num_reqs
    num_decode_reqs = int(with_decode)
    decode_scheduled_tokens = num_decode_reqs * decode_query_len
    max_prefill_reqs = model_runner.max_num_reqs - num_decode_reqs
    if spread_prefills:
        # As the scheduler admits them: a token and its draft slots each.
        num_prefill_reqs = min(
            (
                model_runner.max_num_tokens
                - num_decode_reqs * (decode_query_len + num_draft_slots)
            )
            // (1 + num_draft_slots),
            max_prefill_reqs,
        )
    else:
        num_prefill_reqs = min(
            cdiv(num_tokens - decode_scheduled_tokens, max_prefill_len),
            max_prefill_reqs,
        )
    num_warmup_reqs = num_decode_reqs + num_prefill_reqs
    num_tokens = min(
        num_tokens, decode_scheduled_tokens + num_prefill_reqs * max_prefill_len
    )
    # This synthetic batch bypasses the scheduler's correction-slot reservation.
    if model_runner.speculative_config is not None:
        # Keep room for the draft slots of every request.
        num_tokens = min(
            num_tokens,
            model_runner.max_num_tokens - num_warmup_reqs * num_draft_slots,
        )
    if num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    decode_req_ids = [decode_req_id] if with_decode else []
    decode_prompt_len = 2
    total_prefill_len = num_tokens - decode_scheduled_tokens
    if not spread_prefills:
        # The draft slots may have trimmed the tokens to fewer prompts.
        num_prefill_reqs = cdiv(total_prefill_len, max_prefill_len)
    # Full-length prompts first, then the remainder.
    prefill_lens = _pack_prefill_lens(
        total_prefill_len, num_prefill_reqs, max_prefill_len
    )
    decode_token_ids = _warmup_token_ids(model_runner, decode_prompt_len)

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    decode_prefill_block_counts = [
        block_count(decode_prompt_len, s) * num_decode_reqs for s in kv_cache_groups
    ]
    decode_block_counts = [
        block_count(decode_prompt_len + decode_scheduled_tokens, s) * num_decode_reqs
        for s in kv_cache_groups
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [
        [block_count(prefill_len, s) for s in kv_cache_groups]
        for prefill_len in prefill_lens
    ]
    blocks = _WarmupBlockIds(model_runner)

    def _required_block_counts() -> list[int]:
        return [
            sum(counts) for counts in zip(decode_block_counts, *prefill_block_counts)
        ]

    # Drop extra prefill requests the KV cache cannot hold.
    while (
        blocks.num_reqs_fitting(_required_block_counts()) < 1 and len(prefill_lens) > 1
    ):
        prefill_lens.pop()
        prefill_block_counts.pop()
    num_tokens = decode_scheduled_tokens + sum(prefill_lens)
    prefill_req_ids = [
        f"{req_id_prefix}_prefill_{i}_" for i in range(len(prefill_lens))
    ]
    required_block_counts = _required_block_counts()
    if blocks.num_reqs_fitting(required_block_counts) < 1:
        logger.warning(
            "Skipping V2 mixed prefill+decode warmup because the KV cache "
            "cannot hold its %d required warmup blocks.",
            sum(required_block_counts),
        )
        return False
    blocks.ensure(1, required_block_counts)

    sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
    )

    decode_prefill_output = SchedulerOutput.make_empty()
    decode_prefill_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    decode_prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=decode_req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=blocks.alloc(decode_prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=decode_token_ids,
        ),
    ]
    decode_prefill_output.num_scheduled_tokens = {
        decode_req_id: decode_prompt_len,
    }
    decode_prefill_output.total_num_scheduled_tokens = decode_prompt_len

    decode_new_blocks = blocks.alloc(decode_block_deltas)
    cached_decode_req = CachedRequestData.make_empty()
    cached_decode_req.req_ids = [decode_req_id]
    cached_decode_req.num_computed_tokens = [decode_prompt_len]
    cached_decode_req.num_output_tokens = [1]
    cached_decode_req.new_block_ids = [
        decode_new_blocks if any(decode_block_deltas) else None
    ]

    mixed_output = SchedulerOutput.make_empty()
    mixed_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    if with_decode:
        mixed_output.scheduled_cached_reqs = cached_decode_req
    prefill_sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
        prompt_logprobs=prompt_logprobs,
    )
    mixed_output.scheduled_new_reqs = []
    mixed_output.num_scheduled_tokens = dict.fromkeys(
        decode_req_ids, decode_scheduled_tokens
    )
    if num_spec_steps:
        mixed_output.scheduled_spec_decode_tokens = {
            req_id: [0] * num_spec_steps for req_id in decode_req_ids
        }
    for req_id, prefill_len, block_counts in zip(
        prefill_req_ids, prefill_lens, prefill_block_counts
    ):
        prefill_token_ids = _warmup_token_ids(model_runner, prefill_len)
        mixed_output.scheduled_new_reqs.append(
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prefill_token_ids,
                mm_features=[],
                sampling_params=prefill_sampling_params,
                pooling_params=None,
                block_ids=blocks.alloc(block_counts),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prefill_token_ids,
            )
        )
        mixed_output.num_scheduled_tokens[req_id] = prefill_len
    mixed_output.total_num_scheduled_tokens = num_tokens

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {*decode_req_ids, *prefill_req_ids}

    context = mixed_step_context or nullcontext()
    fixed_drafts = (
        _fixed_draft_counts(model_runner) if num_spec_steps else nullcontext()
    )
    model_runner.kv_connector.set_disabled(True)
    try:
        with fixed_drafts:
            if with_decode:
                _run_step(
                    worker_execute_model, worker_sample_tokens, decode_prefill_output
                )
            with context:
                _run_step(worker_execute_model, worker_sample_tokens, mixed_output)
            _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


def run_context_prefill_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_context_tokens: int,
) -> bool:
    """Run a prefill step over about `num_context_tokens` of cached context.

    MLA up-projects a prefix cache hit's context chunk by chunk, a transient
    that no step starting from an empty prefix reaches. The queries are kept
    short: the full-budget step already measured theirs.
    """
    query_len = model_runner.decode_query_len + 1
    # Leave room for a sampled token after the prompt; and no request needs
    # more context than the step does.
    context_len = min(model_runner.max_model_len - query_len - 1, num_context_tokens)
    if model_runner.is_pooling_model or context_len <= 0:
        return False

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    if not kv_cache_groups:
        return False
    block_count = _warmup_block_counter(model_runner)
    block_counts = [block_count(context_len + query_len, g) for g in kv_cache_groups]
    blocks = _WarmupBlockIds(model_runner)
    num_reqs = min(
        cdiv(num_context_tokens, context_len),
        _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, query_len),
        blocks.num_reqs_fitting(block_counts),
    )
    if num_reqs < 1:
        return False
    blocks.ensure(num_reqs, block_counts)

    req_ids = [f"_context_warmup_{i}_" for i in range(num_reqs)]
    token_ids = _warmup_token_ids(model_runner, context_len + query_len)
    sampling_params = SamplingParams(max_tokens=1, temperature=0.0)
    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=blocks.alloc(block_counts),
            num_computed_tokens=context_len,
            lora_request=None,
            prefill_token_ids=token_ids,
        )
        for req_id in req_ids
    ]
    prefill_output.num_scheduled_tokens = dict.fromkeys(req_ids, query_len)
    prefill_output.total_num_scheduled_tokens = num_reqs * query_len

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)

    model_runner.kv_connector.set_disabled(True)
    try:
        _run_step(worker_execute_model, worker_sample_tokens, prefill_output)
        _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


@contextmanager
def _measure_sizing_step(model_runner: GPUModelRunner) -> Iterator[None]:
    """Record how far a sizing step grows torch's reservation from an emptied
    cache, as serving starts once the cache is sized. Unlike the allocated
    peak, this includes fragmentation, e.g. a large per-layer workspace that
    no longer fits the segments freed around it. Allocations the step keeps
    are not counted."""
    kv_cache = model_runner.extensible_kv_cache or getattr(
        model_runner, "ssm_extensible_kv_cache", None
    )
    if kv_cache is None:
        yield
        return
    device = model_runner.device
    kv_cache.record_transient_peak()
    gc.collect()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats(device)
    stats = torch.accelerator.memory_stats(device)
    reserved_before = stats.get("reserved_bytes.all.current", 0)
    allocated_before = stats.get("allocated_bytes.all.current", 0)
    yield
    stats = kv_cache.record_transient_peak()
    left_allocated = max(
        stats.get("allocated_bytes.all.current", 0) - allocated_before, 0
    )
    kv_cache.torch_reserve_growth_bytes = max(
        kv_cache.torch_reserve_growth_bytes,
        stats.get("reserved_bytes.all.peak", 0) - reserved_before - left_allocated,
    )


@torch.inference_mode()
def run_kv_cache_sizing_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run the steps an extensible KV cache measures its transient reserve on.
    These size rather than compile, so they run without JIT warmup.
    """
    if model_runner.is_encoder_decoder:
        return
    if envs.VLLM_FAST_TUNE_WARMUP:
        logger.info("Skipping KV cache sizing warmup (VLLM_FAST_TUNE_WARMUP=1)")
        return
    mixed_start = time.perf_counter()
    # Profiling skipped attention; measure it on the largest possible step,
    # split across requests when max_model_len < max_num_batched_tokens.
    max_logprobs = model_runner.model_config.max_logprobs
    prompt_logprobs = max_logprobs if max_logprobs != 0 else None
    max_num_tokens = model_runner.scheduler_config.max_num_batched_tokens
    max_prompt_len = min(max_num_tokens, model_runner.max_model_len)
    # Prompt logprobs are computed for every token of a step that requests
    # them, so request them on a single-prompt step: on the full budget,
    # max_logprobs=-1 would reserve full-vocab logprobs for every token.
    # Without room for a second prefill request the steps would be the same.
    if (
        prompt_logprobs is not None
        and max_prompt_len < max_num_tokens
        and model_runner.max_num_reqs > 1
    ):
        run_mixed_prefill_decode_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            max_prompt_len,
            prompt_logprobs=prompt_logprobs,
            prefill_only_fallback=True,
            mixed_step_context=_measure_sizing_step(model_runner),
        )
        prompt_logprobs = None
    run_mixed_prefill_decode_warmup(
        model_runner,
        worker_execute_model,
        worker_sample_tokens,
        max_num_tokens,
        prompt_logprobs=prompt_logprobs,
        prefill_only_fallback=True,
        mixed_step_context=_measure_sizing_step(model_runner),
    )
    # The step above holds the fewest prompts. Per-sequence or per-chunk
    # state (linear attention, SSMs) peaks with a prompt in every slot.
    run_mixed_prefill_decode_warmup(
        model_runner,
        worker_execute_model,
        worker_sample_tokens,
        max_num_tokens,
        prefill_only_fallback=True,
        spread_prefills=True,
        mixed_step_context=_measure_sizing_step(model_runner),
    )
    mixed_s = time.perf_counter() - mixed_start
    context_start = time.perf_counter()
    if model_runner.model_config.use_mla:
        from vllm.model_executor.layers.attention.mla_attention import (
            MLACommonMetadataBuilder,
        )

        # Fill one chunked-context workspace, so the measured peak covers
        # up-projecting a prefix cache hit's context.
        workspace_size = (
            MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                model_runner.vllm_config
            )
        )
        with _measure_sizing_step(model_runner):
            run_context_prefill_warmup(
                model_runner, worker_execute_model, worker_sample_tokens, workspace_size
            )
    logger.info(
        "KV cache sizing warmup: mixed %.2f s, context %.2f s",
        mixed_s,
        time.perf_counter() - context_start,
    )


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> bool:
    """Run scheduler-realistic prefill and decode steps to JIT compile kernels.

    We must call the provided worker's execute_model for pipeline parallel
    coordination. With JIT warmup, serving-shaped steps follow, and the
    Triton specializations and GEMV row counts their batches can move to are
    compiled after them.

    Returns True when `run_serving_warmup` was skipped solely because the
    pre-extension KV/SSM block budget was too small (so extensible KV cache
    workers can run it immediately after `extend_kv_cache` before arming
    `jit_monitor`).
    """
    from vllm.v1.worker.gpu.residual_jit_warmup import (
        warm_residual_serving_triton_kernels,
    )
    from vllm.v1.worker.gpu.serving_warmup import run_serving_warmup

    jit_warmup = model_runner.vllm_config.kernel_config.enable_jit_warmup
    fast_tune_warmup = envs.VLLM_FAST_TUNE_WARMUP
    skip_triton_spec = fast_tune_warmup or envs.VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP
    if fast_tune_warmup:
        logger.info(
            "Fast tuning warmup enabled (VLLM_FAST_TUNE_WARMUP=1): "
            "skipping greedy rejection warmup, serving warmup, and extra "
            "specialization sweeps while keeping minimal prefill/decode warmup"
        )
    elif skip_triton_spec and jit_warmup and HAS_TRITON:
        logger.info(
            "Skipping Triton specialization warmup "
            "(VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP=1)"
        )
    recorder = TritonLaunchRecorder(
        enabled=jit_warmup and HAS_TRITON and not skip_triton_spec
    )
    serving_s = 0.0
    serving_deferred = False
    with _fixed_draft_counts(model_runner), recorder:
        sampling_start = time.perf_counter()
        if fast_tune_warmup:
            _warmup_kernels(
                model_runner,
                worker_execute_model,
                worker_sample_tokens,
                minimal=True,
            )
        else:
            _warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens)
        sampling_s = time.perf_counter() - sampling_start
        greedy_s = 0.0
        # All PP ranks must run the same forwards to match sends and receives.
        # Prefill-context-KV-only workers never schedule or verify draft tokens,
        # so skip the decode-only greedy-rejection warmup pass.
        if (
            not fast_tune_warmup
            and model_runner.speculative_config is not None
            and not getattr(
                model_runner.speculative_config, "prefill_context_kv_only", False
            )
        ):
            # Greedy batches skip logits processing, so rejection kernels
            # also see model-dtype logits instead of FP32.
            greedy_start = time.perf_counter()
            _warmup_kernels(
                model_runner, worker_execute_model, worker_sample_tokens, greedy=True
            )
            greedy_s = time.perf_counter() - greedy_start
        if jit_warmup and not fast_tune_warmup:
            serving_start = time.perf_counter()
            model_runner._serving_warmup_skipped_for_kv_blocks = False  # type: ignore[attr-defined]
            serving_ok = run_serving_warmup(
                model_runner, worker_execute_model, worker_sample_tokens
            )
            serving_deferred = (not serving_ok) and (
                getattr(model_runner, "_serving_warmup_skipped_for_kv_blocks", False)
                is True
            )
            serving_s = time.perf_counter() - serving_start
        if not fast_tune_warmup:
            _warmup_bf16_sampler_and_rejection_kernels(model_runner)
            _warmup_boundary_cache_loaders(model_runner)
            warm_residual_serving_triton_kernels(model_runner)
    variants_start = time.perf_counter()
    num_triton = recorder.compile(_tp_all_gather() if recorder.enabled else None)
    if not fast_tune_warmup:
        num_triton += _warmup_batch_shard_sampler_kernels(model_runner)
    num_gemv = 0
    decode_gemv = sys.modules.get("vllm.model_executor.kernels.linear.decode_gemv")
    if jit_warmup and not fast_tune_warmup and decode_gemv is not None:
        num_gemv = decode_gemv.warm_decode_gemv_rows()
    num_lmhead = (
        _warmup_bf16_lm_head_kernels() if jit_warmup and not fast_tune_warmup else 0
    )
    num_gate = (
        _warmup_sm120_gate_kernels(model_runner)
        if jit_warmup and not fast_tune_warmup
        else 0
    )
    logger.info(
        "Scheduled warmup: sampling %.2f s, greedy %.2f s, serving %.2f s, "
        "specializations %.2f s (%d Triton, %d GEMV, %d SM120-LMHead, "
        "%d SM120-Gate compiled)",
        sampling_s,
        greedy_s,
        serving_s,
        time.perf_counter() - variants_start,
        num_triton,
        num_gemv,
        num_lmhead,
        num_gate,
    )
    adaptive_verification = model_runner.adaptive_verification
    if adaptive_verification is not None:
        adaptive_verification.warmup_budget_kernel()
    acceptance_estimator = getattr(
        model_runner.speculator, "acceptance_estimator", None
    )
    if acceptance_estimator is not None:
        acceptance_estimator.warmup()
    return serving_deferred


@torch.inference_mode()
def run_deferred_serving_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> bool:
    """Run serving-shaped warmup once `extend_kv_cache` commits final blocks.

    Executes BEFORE `activate_jit_monitor()` arms so attention, DCP all2all,
    Mamba checkpoint, and Top-P/rejection Triton specializations that could not
    fit in the bootstrap extensible KV cache compile during startup instead of
    on the first live inference request.
    """
    from vllm.v1.worker.gpu.residual_jit_warmup import (
        warm_residual_serving_triton_kernels,
    )
    from vllm.v1.worker.gpu.serving_warmup import run_serving_warmup

    jit_warmup = model_runner.vllm_config.kernel_config.enable_jit_warmup
    fast_tune_warmup = envs.VLLM_FAST_TUNE_WARMUP
    if not jit_warmup or fast_tune_warmup:
        return False
    skip_triton_spec = envs.VLLM_SKIP_TRITON_SPECIALIZATION_WARMUP
    recorder = TritonLaunchRecorder(enabled=HAS_TRITON and not skip_triton_spec)
    start = time.perf_counter()
    with _fixed_draft_counts(model_runner), recorder:
        ran = run_serving_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            shrink_context_to_fit=True,
        )
        warm_residual_serving_triton_kernels(model_runner)
    serving_s = time.perf_counter() - start
    spec_start = time.perf_counter()
    num_triton = recorder.compile(_tp_all_gather() if recorder.enabled else None)
    logger.info(
        "Post-extend deferred serving warmup (%s): serving %.2f s, "
        "specializations %.2f s (%d Triton compiled)",
        "ok" if ran else "skipped",
        serving_s,
        time.perf_counter() - spec_start,
        num_triton,
    )
    return ran


def _warmup_bf16_lm_head_kernels() -> int:
    """Pre-compile reachable `Sm120Bf16LmHeadKernel` CuTe-DSL tiles."""
    lmhead = sys.modules.get(
        "vllm.model_executor.kernels.linear.cute_dsl.sm120_bf16_lmhead"
    )
    if lmhead is None:
        return 0
    warm_fn = getattr(lmhead, "warm_bf16_lm_head", None)
    if not callable(warm_fn):
        return 0
    return int(warm_fn())


def _warmup_sm120_gate_kernels(model_runner: GPUModelRunner) -> int:
    """Pre-compile reachable `Sm120Bf16GateKernel` CuTe-DSL tiles."""
    sm120_gate = sys.modules.get(
        "vllm.model_executor.kernels.linear.cute_dsl.sm120_gate_gemm"
    )
    if sm120_gate is None:
        return 0
    warm_fn = getattr(sm120_gate, "warm_sm120_gate_gemm", None)
    if not callable(warm_fn):
        return 0
    max_tokens = int(getattr(model_runner, "max_num_tokens", 16384) or 16384)
    return int(warm_fn(max_tokens=max_tokens))


def _warmup_boundary_cache_loaders(model_runner: GPUModelRunner) -> int:
    """Compile `_load_boundary_cache_split_kernel` / `_load_boundary_cache_kernel`
    on bound boundary caches so first P->D Boundary Replay has zero Triton JIT."""
    caches: list[Any] = []
    seen_ids: set[int] = set()

    def _collect(obj: Any) -> None:
        if obj is not None and id(obj) not in seen_ids and hasattr(obj, "warmup_load"):
            seen_ids.add(id(obj))
            caches.append(obj)

    model_state = getattr(model_runner, "model_state", None)
    if model_state is not None:
        _collect(getattr(model_state, "_boundary_cache", None))
    model = getattr(model_runner, "model", None)
    if model is not None and hasattr(model, "modules"):
        for mod in model.modules():
            _collect(mod)

    compiled = 0
    for cache in caches:
        compiled += int(cache.warmup_load())
    return compiled


def _warmup_bf16_sampler_and_rejection_kernels(model_runner: GPUModelRunner) -> int:
    """Warm BF16 top-k/top-p (`_levels_kernel`, `_filter_kernel`, `_CAPACITY`)
    and BF16 speculative rejection/resampling (`_resample_kernel`, etc.) paths.

    Standard warmup runs `SamplingParams.for_sampler_warmup()` (which carries
    penalties/logit_bias -> FP32 logits) and `greedy=True` (`APPLY_TARGET_TEMP=
    False`, `SKIP_MASKED_BLOCKS=False`), leaving live `VLLM_BF16_SAMPLER=1`
    clean-sampling paths uncompiled until scoring.
    """
    if (
        not HAS_TRITON
        or not getattr(model_runner, "is_last_pp_rank", False)
        or getattr(model_runner, "is_pooling_model", False)
        or getattr(model_runner, "sampler", None) is None
        or getattr(model_runner, "device", None) is None
        or model_runner.device.type != "cuda"
    ):
        return 0

    model_dtype = model_runner.model_config.dtype
    if model_dtype not in (torch.bfloat16, torch.float16):
        return 0

    vocab_size = int(model_runner.model_config.get_vocab_size())
    device = model_runner.device
    compiled = 0

    # 1. Warm Triton top-k/top-p kernels + cooperative capacity for model_dtype.
    from vllm.v1.sample.ops import topk_topp_triton

    if topk_topp_triton._supported_device():
        topk_topp_triton.warmup_capacity(
            device, vocab_size, (torch.float32, model_dtype)
        )
        warm_rows = 2
        dummy_logits = torch.zeros(
            (warm_rows, vocab_size), dtype=model_dtype, device=device
        )
        k_t = torch.full(
            (warm_rows,), min(50, vocab_size), dtype=torch.int32, device=device
        )
        p_t = torch.full((warm_rows,), 0.95, dtype=torch.float32, device=device)
        temp_t = torch.full((warm_rows,), 0.6, dtype=torch.float32, device=device)
        topk_topp_triton.apply_top_k_top_p_triton(
            dummy_logits.clone(), k_t, p_t, temperature=temp_t
        )
        topk_topp_triton.apply_top_k_top_p_triton(
            dummy_logits.clone(), k_t, p_t, temperature=None
        )
        compiled += 2

    # Warm BF16 gumbel_sample (`_gumbel_sample_kernel`, `_gumbel_combine_kernel`)
    # for clean non-spec / 0-draft decode steps under `VLLM_BF16_SAMPLER=1`.
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    gumbel_rows = 2
    gumbel_logits = torch.zeros(
        (gumbel_rows, vocab_size), dtype=model_dtype, device=device
    )
    gumbel_idx_map = torch.arange(gumbel_rows, dtype=torch.int64, device=device)
    gumbel_pos = torch.arange(gumbel_rows, dtype=torch.int64, device=device)
    gumbel_temp = torch.full((gumbel_rows,), 0.6, dtype=torch.float32, device=device)
    gumbel_seeds = torch.zeros((gumbel_rows,), dtype=torch.int64, device=device)
    use_fp64 = bool(getattr(model_runner.sampler, "use_fp64_gumbel", False))
    for apply_temp in (True, False):
        gumbel_sample(
            gumbel_logits,
            gumbel_idx_map,
            gumbel_temp,
            gumbel_seeds,
            gumbel_pos,
            apply_temperature=apply_temp,
            is_drafting=False,
            use_fp64=use_fp64,
        )
        compiled += 1

    # 2. Warm BF16 rejection_sample (`_compute_local_logits_stats_kernel`,
    #    `_rejection_kernel`, `_resample_kernel`, `_insert_resampled_kernel`)
    #    across APPLY_TARGET_TEMP x SKIP_MASKED_BLOCKS variants.
    spec_cfg = getattr(model_runner, "speculative_config", None)
    rs = getattr(model_runner, "rejection_sampler", None)
    if (
        spec_cfg is not None
        and not getattr(spec_cfg, "prefill_context_kv_only", False)
        and rs is not None
        and getattr(rs, "watermark_key", None) is None
    ):
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            rejection_sample,
        )

        num_spec = int(rs.num_speculative_steps)
        if num_spec > 0:
            q_len = num_spec + 1
            draft_logits = getattr(
                getattr(model_runner, "speculator", None), "draft_logits", None
            )
            if draft_logits is not None and getattr(
                draft_logits, "is_vocab_sharded", False
            ):
                draft_logits = None
            max_reqs = int(model_runner.scheduler_config.max_num_seqs)
            if (
                draft_logits is not None
                and getattr(draft_logits, "values", None) is not None
            ):
                max_reqs = min(max_reqs, int(draft_logits.values.shape[0]))
            num_reqs = min(2, max(1, max_reqs))
            num_logits = num_reqs * q_len
            target_logits = torch.zeros(
                (num_logits, vocab_size), dtype=model_dtype, device=device
            )
            draft_sampled = torch.zeros(num_logits, dtype=torch.int32, device=device)
            cu_num_logits = torch.arange(
                0, num_logits + 1, q_len, dtype=torch.int32, device=device
            )
            pos = torch.arange(num_logits, dtype=torch.int64, device=device)
            idx_mapping = torch.arange(num_reqs, dtype=torch.int64, device=device)
            expanded_idx_mapping = idx_mapping.repeat_interleave(q_len)
            expanded_local_pos = torch.arange(
                q_len, dtype=torch.int32, device=device
            ).repeat(num_reqs)
            temp_buf = torch.full((num_reqs,), 0.6, dtype=torch.float32, device=device)
            draft_temp_buf = torch.full(
                (num_reqs,), 1.0, dtype=torch.float32, device=device
            )
            seeds_buf = torch.zeros((num_reqs,), dtype=torch.int64, device=device)
            synth_rates = getattr(rs, "synthetic_conditional_rates", None)
            synth_allowed = (
                torch.ones(num_logits, dtype=torch.bool, device=device)
                if synth_rates is not None
                else None
            )
            for apply_target_temp, skip_masked_blocks in (
                (True, True),
                (False, True),
                (True, False),
            ):
                rejection_sample(
                    target_logits,
                    draft_logits,
                    draft_sampled,
                    cu_num_logits,
                    pos,
                    idx_mapping,
                    expanded_idx_mapping,
                    expanded_local_pos,
                    temp_buf,
                    seeds_buf,
                    num_spec,
                    synth_rates,
                    synthetic_draft_allowed=synth_allowed,
                    draft_temperature=draft_temp_buf,
                    use_fp64=bool(rs.sampler.use_fp64_gumbel),
                    use_block_verification=bool(rs.use_block_verification),
                    fly_window_size=int(rs.fly_window_size),
                    fly_entropy_threshold=float(rs.fly_entropy_threshold),
                    fly_entropy_top_k=int(rs.fly_entropy_top_k),
                    skip_masked_vocab_blocks=skip_masked_blocks,
                    apply_target_temp=apply_target_temp,
                    typical_kappa=float(getattr(rs, "typical_kappa", 0.0)),
                )
                compiled += 1

    return compiled


def _warmup_batch_shard_sampler_kernels(model_runner: GPUModelRunner) -> int:
    """Compile batch-sharded sampler pack/unpack Triton kernels for every
    power-of-two `BLOCK_SIZE` up to `decode_query_len` and stride class.

    Warmup steps only launch `K = num_spec_steps` and `K = 0` (and small steps
    with `num_reqs < tp_size` skip `_pack_sampler_output_kernel` on higher TP
    ranks where `local_output` is None), leaving intermediate dynamic
    speculative decoding tiers (`BLOCK_SIZE` in `2, 4, ...`) or unvisited ranks
    to cold-JIT during live serving.
    """
    if (
        not HAS_TRITON
        or getattr(model_runner, "batch_sharder", None) is None
        or getattr(model_runner, "sampler", None) is None
    ):
        return 0
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.sample.batch_shard import (
        _pack_sampler_output_kernel,
        _unpack_gathered_output_kernel,
    )

    max_block = triton.next_power_of_2(max(1, int(model_runner.decode_query_len)))
    block_sizes: list[int] = []
    bs = 1
    while bs <= max_block:
        block_sizes.append(bs)
        bs <<= 1

    gather_num_nans = bool(getattr(model_runner.sampler, "compute_nans", False))
    i64 = TritonWarmupTensor(torch.int64, aligned=True)
    i32 = TritonWarmupTensor(torch.int32, aligned=True)
    nan_arg = i32 if gather_num_nans else None
    cu_arg = i32 if gather_num_nans else None

    compiled = 0
    for block_size in block_sizes:
        packed_stride = block_size + 2 + int(gather_num_nans)
        for stride_rep in (1, 2, 16):
            _pack_sampler_output_kernel.warmup(
                i64,
                packed_stride,
                i64,
                stride_rep,
                i32,
                i32,
                nan_arg,
                cu_arg,
                block_size,
                block_size,
                BLOCK_SIZE=block_size,
                grid=(1,),
            )
            compiled += 1
        _unpack_gathered_output_kernel.warmup(
            i64,
            packed_stride,
            i64,
            i64,
            i32,
            i32,
            nan_arg,
            block_size,
            BLOCK_SIZE=block_size,
            grid=(1,),
        )
        compiled += 1
    return compiled


def _tp_all_gather() -> Callable[[Any], list[Any]] | None:
    """Gathers an object from the tensor parallel ranks, which run the same
    warmup steps on their own token shards."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size == 1:
        return None

    def all_gather(obj: Any) -> list[Any]:
        gathered: list[Any] = [None] * group.world_size
        torch.distributed.all_gather_object(gathered, obj, group=group.cpu_group)
        return gathered

    return all_gather


def _warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    greedy: bool = False,
    minimal: bool = False,
) -> None:
    if model_runner.vllm_config.is_mm_encoder_only:
        return

    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len
    # Use decode_query_len + 1 tokens so the prefill batch's per-request query
    # length exceeds decode_query_len, preventing it from being misclassified as
    # a uniform decode batch.
    prompt_len = decode_query_len + 1
    prompt_token_ids = list(range(prompt_len))
    is_cache_only_prefill = (
        getattr(model_runner, "is_dsv41_cache_only_prefill", False) is True
        or getattr(model_runner, "is_dsv41_encoder_only_prefill", False) is True
    )
    # Upper bound on the decode steps built in `decode_steps` below.
    num_decode_steps = 1
    if is_cache_only_prefill:
        num_decode_steps = 0
    elif not model_runner.is_pooling_model:
        if minimal:
            num_decode_steps = 3 if num_spec_steps > 0 else 2
        else:
            num_decode_steps = 5 if num_spec_steps > 0 else 3
    # Size the block allocation for the worst case: every request advancing
    # decode_query_len tokens on every decode step.
    decode_len = prompt_len + num_decode_steps * decode_query_len

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups

    # Encoder-decoder models: give each warmup request a dummy encoder input so
    # cross-attention warms up over a realistic, non-empty key sequence.
    # The dummy mm_feature is registered in the encoder cache and only its encoder
    # length is read (not the inputs themselves); the encoder itself is not scheduled.
    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)
    warmup_mm_features: list[MultiModalFeatureSpec] = []
    if model_runner.is_encoder_decoder and max_encoder_len:
        warmup_mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="",
                identifier="_warmup_encoder",
                mm_position=PlaceholderRange(offset=0, length=max_encoder_len),
            )
        ]

    # Compute per-request block counts for each KV cache group.
    block_count = _warmup_block_counter(model_runner)
    prefill_block_counts = [block_count(prompt_len, s) for s in kv_cache_groups]
    decode_block_counts = [block_count(decode_len, s) for s in kv_cache_groups]
    blocks = _WarmupBlockIds(model_runner)

    num_reqs = _cap_num_warmup_reqs(
        model_runner,
        model_runner.scheduler_config.max_num_seqs,
        max(prompt_len, decode_query_len),
    )
    if minimal:
        # Keep >=2 requests (and >=tp_size for batch-sharded sampling) so
        # multi-request SymInt dynamic shapes still warm cleanly without
        # executing a full max_num_seqs warmup batch.
        parallel_config = getattr(model_runner.vllm_config, "parallel_config", None)
        tp_size = max(1, int(getattr(parallel_config, "tensor_parallel_size", 1) or 1))
        num_reqs = min(num_reqs, max(2, tp_size))
    # The KV-block zeroing kernel is driven by the scheduler's
    # new_block_ids_to_zero, so none of the steps below reach it.
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.warmup(model_runner.kv_cache_config.num_blocks)

    if any(decode_block_counts) and not blocks.writes_to_null_block:
        # Encoder-only models allocate no KV blocks, so this cap doesn't apply.
        num_reqs = min(num_reqs, blocks.num_reqs_fitting(decode_block_counts))
        if num_reqs < 1:
            # The committable blocks agree across ranks, so all ranks skip.
            logger.warning_once(
                "Skipping kernel warmup: the KV cache blocks warmup may commit "
                "cannot hold one request (%s blocks per KV cache group).",
                tuple(decode_block_counts),
            )
            return
        blocks.ensure(num_reqs, decode_block_counts)

    req_ids = [f"_warmup_{i}_" for i in range(num_reqs)]

    # SamplingParams exercising all sampling features.
    if model_runner.is_pooling_model:
        sampling_params = None
        pooling_task = model_runner.model_config.get_pooling_task(
            model_runner.get_supported_tasks()
        )
        pooling_params = PoolingParams(task=pooling_task)
        pooling_params.verify(model_runner.model_config)
    else:
        if minimal:
            # Lightweight stochastic sampling warms forward + rejection paths
            # without compiling heavy penalty/logprob/watermark/grammar kernels.
            sampling_params = SamplingParams(
                max_tokens=16,
                temperature=0.6,
                top_p=0.95,
                top_k=50,
                watermarking=False,
            )
        else:
            sampling_params = (
                SamplingParams(temperature=0)
                if greedy
                else SamplingParams.for_sampler_warmup()
            )
        pooling_params = None
    # The last request runs under a grammar: the steps that leave it out and
    # those that hold it compile both logit-bias variants.
    last_params = (
        SamplingParams.for_sampler_warmup(grammar=True)
        if sampling_params is not None and not greedy and not minimal and num_reqs > 1
        else sampling_params
    )

    # Step 1: Prefill all requests with 1 + decode_query_len prompt tokens each.
    new_reqs = [
        NewRequestData.from_request(
            Request(
                req_ids[i],
                prompt_token_ids,
                last_params if i == num_reqs - 1 else sampling_params,
                pooling_params,
                mm_features=warmup_mm_features,
            ),
            block_ids=blocks.alloc(prefill_block_counts),
            prefill_token_ids=prompt_token_ids,
        )
        for i in range(num_reqs)
    ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = num_spec_steps
    prefill_output.scheduled_new_reqs = new_reqs
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs

    # Disable KV connector for warmup run.
    model_runner.kv_connector.set_disabled(True)
    worker_execute_model(prefill_output)

    if is_cache_only_prefill:
        # Cache-only prefill never runs sampling or decode steps; drain the
        # prefill step's execute_model_state without launching decode kernels.
        worker_sample_tokens(None)
    elif not model_runner.is_pooling_model:
        # Warm up sampler and perform a decode step for non-pooling models.

        grammar_output = None
        if model_runner.is_last_pp_rank and not minimal:
            # Build a GrammarOutput to exercise the structured output bitmask
            # kernel during the prefill step.
            vocab_size = model_runner.model_config.get_vocab_size()
            bitmask_width = (vocab_size + 31) // 32
            grammar_bitmask = np.full(
                (len(req_ids) * model_runner.decode_query_len, bitmask_width),
                fill_value=-1,
                dtype=np.int32,
            )
            grammar_output = GrammarOutput(
                structured_output_request_ids=req_ids, grammar_bitmask=grammar_bitmask
            )

        worker_sample_tokens(grammar_output)

        # Per-request state carried across the decode steps.
        req_computed = [prompt_len] * num_reqs
        req_blocks = [list(prefill_block_counts) for _ in range(num_reqs)]

        def _run_decode_step(indices: list[int], spec_flags: list[bool]) -> None:
            """Decode `indices`, spec-decoding the ones flagged in `spec_flags`."""
            cached_req_data = CachedRequestData.make_empty()
            cached_req_data.req_ids = [req_ids[i] for i in indices]
            cached_req_data.num_computed_tokens = [req_computed[i] for i in indices]
            cached_req_data.num_output_tokens = [1] * len(indices)
            cached_req_data.new_block_ids = []

            step_num_scheduled_tokens: dict[str, int] = {}
            step_spec_tokens: dict[str, list[int]] = {}
            for i, use_spec in zip(indices, spec_flags):
                num_tokens = decode_query_len if use_spec else 1
                after = req_computed[i] + num_tokens
                deltas = [
                    block_count(after, spec) - held
                    for spec, held in zip(kv_cache_groups, req_blocks[i])
                ]
                cached_req_data.new_block_ids.append(
                    blocks.alloc(deltas) if any(deltas) else None
                )
                req_blocks[i] = [
                    held + delta for held, delta in zip(req_blocks[i], deltas)
                ]
                step_num_scheduled_tokens[req_ids[i]] = num_tokens
                if use_spec:
                    step_spec_tokens[req_ids[i]] = [0] * num_spec_steps

            decode_output = SchedulerOutput.make_empty()
            decode_output.num_spec_tokens_to_schedule = num_spec_steps
            decode_output.scheduled_cached_reqs = cached_req_data
            decode_output.num_scheduled_tokens = step_num_scheduled_tokens
            decode_output.scheduled_spec_decode_tokens = step_spec_tokens
            decode_output.total_num_scheduled_tokens = sum(
                step_num_scheduled_tokens.values()
            )

            worker_execute_model(decode_output)
            worker_sample_tokens(None)

            for i, use_spec in zip(indices, spec_flags):
                req_computed[i] += decode_query_len if use_spec else 1

        all_indices = list(range(num_reqs))
        use_spec_decode = num_spec_steps > 0

        # Decode steps to warm, as (request indices, per-request spec flag).
        # Under spec decoding the scheduler drops requests the drafter proposed
        # nothing for, so warm each batch shape with and without draft tokens.
        # In minimal mode (VLLM_FAST_TUNE_WARMUP=1), keep multi-req uniform
        # decode plus N=1 (and q=1 when spec decoding) so torch.compile SymInt
        # guards and FULL_DECODE_ONLY CUDA graph captures never JIT mid-capture.
        decode_steps: list[tuple[list[int], list[bool]]] = [
            (all_indices, [use_spec_decode] * num_reqs),
        ]
        if not minimal and num_reqs >= 2:
            # Mixed spec / non-spec: GDN and KDA reclassify the non-spec decode
            # as a prefill and split the batch into spec/non-spec token indices.
            decode_steps.append(([0, 1], [use_spec_decode, False]))
            if use_spec_decode:
                # Exercise the model paths that split a batch by whether each
                # request received draft tokens.
                decode_steps.append(([0, 1], [False, False]))
        if num_reqs > 1:
            decode_steps.append(([0], [use_spec_decode]))
            if use_spec_decode:
                decode_steps.append(([0], [False]))
        elif use_spec_decode:
            decode_steps.append(([0], [False]))

        for step_indices, step_spec_flags in decode_steps:
            _run_decode_step(step_indices, step_spec_flags)

    # Clean up - process finish_req_ids.
    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)
    worker_execute_model(cleanup_output)
    if model_runner.speculator is not None:
        # Reset state for drafters that learn across requests.
        model_runner.speculator.reset_state()
    model_runner.kv_connector.set_disabled(False)
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids([0])
    torch.accelerator.synchronize()
