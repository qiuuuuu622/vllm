# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-sharded speculative rejection sampling across tensor-parallel ranks.

Preserves exact mathematical equivalence to `rejection_sample` (both Leviathan
standard and Sun et al. block verification, with probabilistic vocab-sharded
draft logits or greedy one-hot drafts) while exchanging only O(batch) scalars
across TP ranks.
"""

import torch

from vllm.triton_utils import triton
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo, all_gather_rank_major
from vllm.v1.worker.gpu.sample.vocab_shard_ops import reduce_tp_packed_argmax
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection_kernels import (
    _sharded_block_residual_mass_kernel,
    _sharded_reduce_stats_and_cum_logp_kernel,
)
from vllm.v1.worker.gpu.spec_decode.vocab_shard_resample_kernels import (
    _insert_final_resampled_kernel,
    _pack_local_resampled_kernel,
    _sharded_rejection_kernel,
    _sharded_resample_kernel,
)
from vllm.v1.worker.gpu.spec_decode.vocab_shard_stats_kernels import (
    _pack_shard_stats_kernel,
    _sharded_block_stats_kernel,
)


def sharded_rejection_sample(
    target_logits: torch.Tensor,
    draft_logits_cache: DraftLogitsCache | None,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    shard_info: VocabShardInfo,
    *,
    use_fp64: bool = False,
    use_block_verification: bool = False,
    skip_masked_vocab_blocks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vocab-sharded rejection sampling across TP ranks."""
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    draft_logits = draft_logits_cache.values if draft_logits_cache is not None else None
    has_draft_logits = draft_logits is not None
    if draft_logits is not None:
        assert draft_logits_cache is not None and draft_logits_cache.vocab_sharded
        assert draft_logits.ndim == 3 and draft_logits.stride(-1) == 1
    draft_s0 = draft_logits.stride(0) if draft_logits is not None else 0
    draft_s1 = draft_logits.stride(1) if draft_logits is not None else 0

    num_reqs = cu_num_logits.shape[0] - 1
    num_logits = target_logits.shape[0]
    device = target_logits.device
    if num_reqs == 0 or num_logits == 0:
        return (
            torch.empty(
                (num_reqs, num_speculative_steps + 1), dtype=torch.int64, device=device
            ),
            torch.empty(num_reqs, dtype=torch.int32, device=device),
        )
    valid_width = shard_info.valid_width
    vocab_start = shard_info.vocab_start
    tp_size = shard_info.tp_size
    padded_tp = triton.next_power_of_2(tp_size)

    stats_block = 4096
    stats_num_blocks = max(1, triton.cdiv(valid_width, stats_block))
    blk_shape = (num_logits, stats_num_blocks)
    t_blk_max = torch.empty(blk_shape, dtype=torch.float32, device=device)
    t_blk_sum = torch.empty(blk_shape, dtype=torch.float32, device=device)
    t_blk_argmax = torch.empty(blk_shape, dtype=torch.int32, device=device)
    d_blk_max = torch.empty(blk_shape, dtype=torch.float32, device=device)
    d_blk_sum = torch.empty(blk_shape, dtype=torch.float32, device=device)
    if valid_width > 0:
        _sharded_block_stats_kernel[(num_logits, stats_num_blocks)](
            t_blk_max,
            t_blk_sum,
            t_blk_argmax,
            d_blk_max,
            d_blk_sum,
            stats_num_blocks,
            target_logits,
            target_logits.stride(0),
            draft_logits,
            draft_s0,
            draft_s1,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            valid_width,
            vocab_start,
            num_logits,
            BLOCK=stats_block,
            HAS_DRAFT_LOGITS=has_draft_logits,
            num_warps=4,
        )

    local_stats = torch.empty((num_logits, 6), dtype=torch.float32, device=device)
    _pack_shard_stats_kernel[(num_logits,)](
        local_stats,
        t_blk_max,
        t_blk_sum,
        t_blk_argmax,
        d_blk_max,
        d_blk_sum,
        stats_num_blocks,
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_s0,
        draft_s1,
        draft_sampled,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        valid_width,
        vocab_start,
        num_logits,
        stats_num_blocks,
        PADDED_BLOCKS=triton.next_power_of_2(stats_num_blocks),
        HAS_DRAFT_LOGITS=has_draft_logits,
        num_warps=1,
    )
    gathered_stats = all_gather_rank_major(local_stats)

    target_argmax = torch.empty(num_logits, dtype=torch.int64, device=device)
    target_lse = torch.empty(num_logits, dtype=torch.float32, device=device)
    draft_lse = torch.empty(num_logits, dtype=torch.float32, device=device)
    target_logprob = torch.empty(num_logits, dtype=torch.float32, device=device)
    draft_logprob = torch.empty(num_logits, dtype=torch.float32, device=device)
    cum_log_p = (
        torch.empty(num_logits, dtype=torch.float32, device=device)
        if use_block_verification
        else None
    )
    _sharded_reduce_stats_and_cum_logp_kernel[(num_reqs,)](
        gathered_stats,
        gathered_stats.stride(0),
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        temperature,
        target_argmax,
        target_lse,
        draft_lse,
        target_logprob,
        draft_logprob,
        cum_log_p,
        shard_info.shard_width,
        tp_size,
        PADDED_TP=padded_tp,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_BLOCK_VERIFICATION=use_block_verification,
        num_warps=1,
    )

    global_rm = None
    if use_block_verification and has_draft_logits:
        if valid_width > 0:
            blk_rm = torch.empty(
                (num_logits, stats_num_blocks), dtype=torch.float32, device=device
            )
            _sharded_block_residual_mass_kernel[(num_logits, stats_num_blocks)](
                blk_rm,
                stats_num_blocks,
                cum_log_p,
                target_logits,
                target_logits.stride(0),
                target_lse,
                draft_logits,
                draft_s0,
                draft_s1,
                draft_lse,
                draft_sampled,
                expanded_idx_mapping,
                expanded_local_pos,
                temperature,
                valid_width,
                num_logits,
                BLOCK=stats_block,
                num_warps=4,
            )
            local_rm = blk_rm.sum(dim=-1)
        else:
            local_rm = torch.zeros(num_logits, dtype=torch.float32, device=device)
        global_rm = all_gather_rank_major(local_rm).sum(dim=0)

    sampled = torch.empty(
        (num_reqs, num_speculative_steps + 1), dtype=torch.int64, device=device
    )
    num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=device)
    target_rej_lse = torch.empty(num_reqs, dtype=torch.float32, device=device)
    draft_rej_lse = torch.empty(num_reqs, dtype=torch.float32, device=device)
    _sharded_rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_rej_lse,
        draft_rej_lse,
        target_argmax,
        target_lse,
        draft_lse,
        target_logprob,
        draft_logprob,
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        cum_log_p,
        global_rm,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_BLOCK_VERIFICATION=use_block_verification,
        num_warps=1,
    )

    resample_block = 1024
    num_blocks = max(1, triton.cdiv(valid_width, resample_block))
    val_dtype = torch.float64 if use_fp64 else torch.float32
    pack_dtype = torch.int64 if use_fp64 else torch.int32
    local_r_argmax = torch.full(
        (num_reqs, num_blocks), vocab_start, dtype=torch.int64, device=device
    )
    local_r_max = torch.full(
        (num_reqs, num_blocks), float("-inf"), dtype=val_dtype, device=device
    )
    if valid_width > 0:
        _sharded_resample_kernel[(num_reqs, num_blocks)](
            local_r_argmax,
            local_r_argmax.stride(0),
            local_r_max,
            local_r_max.stride(0),
            target_logits,
            target_logits.stride(0),
            target_rej_lse,
            draft_logits,
            draft_s0,
            draft_s1,
            draft_rej_lse,
            num_sampled,
            cu_num_logits,
            expanded_idx_mapping,
            draft_sampled,
            temperature,
            seed,
            pos,
            cum_log_p,
            valid_width,
            vocab_start,
            BLOCK_SIZE=resample_block,
            HAS_DRAFT_LOGITS=has_draft_logits,
            USE_FP64=use_fp64,
            USE_BLOCK_VERIFICATION=use_block_verification,
            SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
        )

    packed_resampled = torch.empty((num_reqs, 2), dtype=pack_dtype, device=device)
    _pack_local_resampled_kernel[(num_reqs,)](
        local_r_argmax,
        local_r_argmax.stride(0),
        local_r_max,
        local_r_max.stride(0),
        packed_resampled,
        num_blocks,
        PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        USE_FP64=use_fp64,
        num_warps=1,
    )
    global_resampled = reduce_tp_packed_argmax(
        packed_resampled, tp_size, use_fp64=use_fp64, nan_wins=False
    )
    _insert_final_resampled_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        global_resampled,
        cu_num_logits,
        expanded_idx_mapping,
        temperature,
        num_warps=1,
    )
    return sampled, num_sampled
