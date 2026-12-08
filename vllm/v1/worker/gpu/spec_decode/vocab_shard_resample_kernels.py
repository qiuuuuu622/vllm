# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Acceptance and resampling Triton kernels for vocab-sharded rejection."""

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_block_argmax,
    spec_step_seed,
    tl_rand32,
)


@triton.jit
def _sharded_rejection_kernel(
    sampled_ptr,
    sampled_stride,
    rejected_steps_ptr,
    target_rejected_lse_ptr,
    draft_rejected_lse_ptr,
    target_argmax_ptr,
    target_lse_ptr,
    draft_lse_ptr,
    target_logprob_ptr,
    draft_logprob_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    synthetic_conditional_rates_ptr,
    draft_allowed_ptr,
    cum_log_p_ptr,
    global_rm_ptr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    HAS_DRAFT_ALLOWED: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0

    accepted_length = tl.zeros((), tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft_tok >= 0
        draft_tok = tl.maximum(0, draft_tok)
        if SYNTHETIC_MODE or not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            pos = tl.load(pos_ptr + logit_idx)
            step_seed = spec_step_seed(seed, i) if USE_BLOCK_VERIFICATION else seed
            u = tl_rand32(step_seed, pos, includes_zero=False)
            if SYNTHETIC_MODE:
                rate = tl.load(synthetic_conditional_rates_ptr + i)
                accepted = u < rate
                if HAS_DRAFT_ALLOWED:
                    # A draft masked to -inf (grammar, banned token) is
                    # rejected and resampled from the masked target.
                    accepted &= tl.load(draft_allowed_ptr + logit_idx) != 0
                verifying = accepted
                accepted_length += accepted
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_tok)
            elif is_greedy:
                target_argmax = tl.load(target_argmax_ptr + logit_idx)
                accepted = (target_argmax == draft_tok) & is_valid_draft
                verifying = accepted
                accepted_length += accepted
                tl.store(
                    sampled_ptr + req_idx * sampled_stride + i,
                    target_argmax if not accepted else draft_tok,
                )
            elif USE_BLOCK_VERIFICATION:
                prefix_ratio = tl.exp(tl.load(cum_log_p_ptr + logit_idx).to(tl.float32))
                next_draft = tl.load(
                    draft_sampled_ptr + logit_idx + 2,
                    mask=i < num_draft_tokens - 1,
                    other=-1,
                ).to(tl.int64)
                if next_draft >= 0:
                    if HAS_DRAFT_LOGITS:
                        rm = tl.load(global_rm_ptr + logit_idx + 1)
                    else:
                        m_b = tl.exp(tl.load(target_logprob_ptr + logit_idx + 1))
                        rm = prefix_ratio * (1.0 - m_b)
                    denom = rm + 1.0 - prefix_ratio
                    h = tl.where(denom > 0.0, rm / denom, 1.0)
                else:
                    h = prefix_ratio
                accepted_length = tl.where(u <= h, i + 1, accepted_length)
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_tok)
            else:
                target_lse = tl.load(target_lse_ptr + logit_idx)
                draft_lse = (
                    tl.load(draft_lse_ptr + logit_idx) if HAS_DRAFT_LOGITS else 0.0
                )
                t_lp = tl.load(target_logprob_ptr + logit_idx)
                d_lp = (
                    tl.load(draft_logprob_ptr + logit_idx) if HAS_DRAFT_LOGITS else 0.0
                )
                accepted = t_lp > tl.log(u) + d_lp
                verifying = accepted
                accepted_length += accepted
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_tok)

    tl.store(rejected_steps_ptr + req_idx, accepted_length)
    if not SYNTHETIC_MODE:
        if (
            USE_BLOCK_VERIFICATION
            and not is_greedy
            and accepted_length < num_draft_tokens
        ):
            rejected_idx = start_idx + accepted_length
            target_lse = tl.load(target_lse_ptr + rejected_idx)
            if HAS_DRAFT_LOGITS:
                draft_lse = tl.load(draft_lse_ptr + rejected_idx)
        tl.store(target_rejected_lse_ptr + req_idx, target_lse)
        tl.store(draft_rejected_lse_ptr + req_idx, draft_lse)


@triton.jit
def _sharded_resample_kernel(
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    resampled_local_max_ptr,
    resampled_local_max_stride,
    target_logits_ptr,
    target_logits_stride,
    target_rejected_lse_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_rejected_lse_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    cum_log_p_ptr,
    valid_width,
    vocab_start,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr = False,
):
    req_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_bonus = resample_token_idx == end_idx - 1
    if not SYNTHETIC_MODE and temp == 0.0 and not is_bonus:
        return

    rejected_draft = tl.load(
        draft_sampled_ptr + resample_token_idx + 1, mask=not is_bonus, other=0
    )
    is_valid_rejected = rejected_draft >= 0
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < valid_width
    target_logits = tl.load(
        target_logits_ptr + resample_token_idx * target_logits_stride + block,
        mask=mask,
        other=float("-inf"),
    ).to(tl.float32)

    if SKIP_MASKED_BLOCKS and tl.max(target_logits, axis=0) == float("-inf"):
        tl.store(
            resampled_local_argmax_ptr
            + req_idx * resampled_local_argmax_stride
            + block_idx,
            vocab_start + block_idx * BLOCK_SIZE,
        )
        tl.store(
            resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
            float("-inf"),
        )
        return

    use_target_logits = is_bonus or not is_valid_rejected
    if SYNTHETIC_MODE:
        use_target_logits = use_target_logits or (temp == 0.0)
    if use_target_logits:
        residual_logits = target_logits
        if SYNTHETIC_MODE and temp == 0.0:
            residual_logits = tl.where(
                residual_logits != residual_logits, float("-inf"), residual_logits
            )
    elif HAS_DRAFT_LOGITS:
        draft_logits = (
            tl.load(
                draft_logits_ptr
                + req_state_idx * draft_logits_stride_0
                + resample_idx * draft_logits_stride_1
                + block,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            / temp
        )
        t_lse = tl.load(target_rejected_lse_ptr + req_idx)
        d_lse = tl.load(draft_rejected_lse_ptr + req_idx)
        t_lp = target_logits - t_lse
        if USE_BLOCK_VERIFICATION and resample_idx > 0:
            t_lp += tl.load(cum_log_p_ptr + resample_token_idx - 1).to(tl.float32)
        d_lp = draft_logits - d_lse
        ratio = tl.exp(d_lp - t_lp)
        residual_logits = tl.where(
            ratio < 1.0, t_lp + tldevice.log1p(-ratio), float("-inf")
        ).to(tl.float32)
    else:
        residual_logits = tl.where(
            (vocab_start + block) != rejected_draft, target_logits, float("-inf")
        ).to(tl.float32)

    value, idx = gumbel_block_argmax(
        residual_logits,
        block,
        mask,
        resample_token_idx,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seed_ptr,
        pos_ptr,
        None,
        0,
        0,
        None,
        None,
        0,
        None,
        valid_width,
        IS_DRAFTING=False,
        APPLY_TEMPERATURE=False,
        USE_FP64=USE_FP64,
        vocab_start=vocab_start,
    )
    tl.store(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + block_idx,
        vocab_start + block_idx * BLOCK_SIZE + idx,
    )
    tl.store(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
        value,
    )


@triton.jit
def _pack_local_resampled_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    out_packed_ptr,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = block < num_blocks
    vals = tl.load(
        local_max_ptr + row * local_max_stride + block, mask=mask, other=float("-inf")
    )
    vals = tl.where(vals != vals, float("-inf"), vals)
    winner = tl.argmax(vals, axis=0)
    win_val = tl.load(local_max_ptr + row * local_max_stride + winner)
    win_val = tl.where(win_val != win_val, float("-inf"), win_val)
    win_id = tl.load(local_argmax_ptr + row * local_argmax_stride + winner)
    out_dtype = tl.int64 if USE_FP64 else tl.int32
    tl.store(out_packed_ptr + row * 2, win_val.to(out_dtype, bitcast=True))
    tl.store(out_packed_ptr + row * 2 + 1, win_id.to(out_dtype))


@triton.jit
def _insert_final_resampled_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    resampled_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    temp_ptr,
    SYNTHETIC_MODE: tl.constexpr = False,
):
    req_idx = tl.program_id(0)
    num_sampled = tl.load(num_sampled_ptr + req_idx)
    tl.store(num_sampled_ptr + req_idx, num_sampled + 1)
    if not SYNTHETIC_MODE:
        start_idx = tl.load(cu_num_logits_ptr + req_idx)
        end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
        resample_token_idx = start_idx + num_sampled
        req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx)
        temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
        is_bonus = resample_token_idx == end_idx - 1
        if temp == 0.0 and not is_bonus:
            return
    tl.store(
        sampled_ptr + req_idx * sampled_stride + num_sampled,
        tl.load(resampled_ptr + req_idx),
    )
