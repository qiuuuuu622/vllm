# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-rank stats reduction and block residual-mass kernels."""

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _is_bonus_logit


@triton.jit
def _sharded_reduce_stats_and_cum_logp_kernel(
    gathered_stats_ptr,
    stats_rank_stride,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    out_target_argmax_ptr,
    out_target_lse_ptr,
    out_draft_lse_ptr,
    out_target_logprob_ptr,
    out_draft_logprob_ptr,
    out_cum_log_p_ptr,
    shard_width,
    tp_size,
    PADDED_TP: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    ranks = tl.arange(0, PADDED_TP)
    rmask = ranks < tp_size

    log_p = tl.zeros((), tl.float32)
    for step in range(num_draft_tokens):
        logit_idx = start_idx + step
        base = gathered_stats_ptr + ranks * stats_rank_stride + logit_idx * 6
        if temp == 0.0:
            m_s = tl.load(base + 0, mask=rmask, other=-float("inf"))
            m_s = tl.where(m_s != m_s, -float("inf"), m_s)
            raw_ids = tl.load(base + 1, mask=rmask, other=0.0).to(
                tl.int32, bitcast=True
            )
            gm = tl.max(m_s, axis=0)
            winner = tl.min(tl.where(rmask & (m_s == gm), ranks, PADDED_TP), axis=0)
            win_id = tl.sum(tl.where(ranks == winner, raw_ids, 0), axis=0)
            tl.store(out_target_argmax_ptr + logit_idx, win_id.to(tl.int64))
        else:
            t_m = tl.load(base + 0, mask=rmask, other=-float("inf"))
            t_s = tl.load(base + 1, mask=rmask, other=0.0)
            t_gm = tl.max(t_m, axis=0)
            t_w = tl.where(rmask & (t_m > -float("inf")), tl.exp(t_m - t_gm), 0.0)
            t_lse = tl.where(
                t_gm > -float("inf"),
                t_gm + tl.log(tl.sum(t_s * t_w, axis=0)),
                -float("inf"),
            )
            tl.store(out_target_lse_ptr + logit_idx, t_lse)

            d_lse = 0.0
            if HAS_DRAFT_LOGITS:
                d_m = tl.load(base + 2, mask=rmask, other=-float("inf"))
                d_s = tl.load(base + 3, mask=rmask, other=0.0)
                d_gm = tl.max(d_m, axis=0)
                d_w = tl.where(rmask & (d_m > -float("inf")), tl.exp(d_m - d_gm), 0.0)
                d_lse = tl.where(
                    d_gm > -float("inf"),
                    d_gm + tl.log(tl.sum(d_s * d_w, axis=0)),
                    -float("inf"),
                )
                tl.store(out_draft_lse_ptr + logit_idx, d_lse)

            draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
            t_lp, d_lp = -float("inf"), 0.0
            if draft_tok >= 0:
                owner = tl.minimum(draft_tok // shard_width, tp_size - 1)
                owner_base = (
                    gathered_stats_ptr + owner * stats_rank_stride + logit_idx * 6
                )
                t_lp = tl.load(owner_base + 4) - t_lse
                if HAS_DRAFT_LOGITS:
                    d_lp = tl.load(owner_base + 5) - d_lse
                if USE_BLOCK_VERIFICATION:
                    log_p = tl.minimum(log_p + (t_lp - d_lp), 0.0)
            tl.store(out_target_logprob_ptr + logit_idx, t_lp)
            tl.store(out_draft_logprob_ptr + logit_idx, d_lp)
            if USE_BLOCK_VERIFICATION:
                tl.store(out_cum_log_p_ptr + logit_idx, log_p)


@triton.jit(do_not_specialize=["num_logits"])
def _sharded_block_residual_mass_kernel(
    out_blk_rm_ptr,
    blk_stride,
    cum_log_p_ptr,
    target_logits_ptr,
    target_logits_stride,
    target_lse_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_lse_ptr,
    draft_sampled_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    valid_width,
    num_logits,
    BLOCK: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    out_off = logit_idx * blk_stride + block_idx
    draft_step = tl.load(expanded_local_pos_ptr + logit_idx)
    if draft_step == 0 or _is_bonus_logit(
        expanded_local_pos_ptr, logit_idx, num_logits
    ):
        tl.store(out_blk_rm_ptr + out_off, 0.0)
        return
    # Keep the lookahead load in a separate branch after the bonus-logit return:
    # Triton's BoolOp does not short-circuit dynamic scalars, so combining this
    # load into the `or` above would read draft_sampled[num_logits] OOB.
    if (
        tl.load(
            draft_sampled_ptr + logit_idx + 1,
            mask=logit_idx + 1 < num_logits,
            other=-1,
        )
        < 0
    ):
        tl.store(out_blk_rm_ptr + out_off, 0.0)
        return
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    if temp == 0.0:
        tl.store(out_blk_rm_ptr + out_off, 0.0)
        return

    cols = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = cols < valid_width
    tx = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + cols,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    dx = (
        tl.load(
            draft_logits_ptr
            + req_state_idx * draft_logits_stride_0
            + draft_step * draft_logits_stride_1
            + cols,
            mask=mask,
            other=-float("inf"),
        ).to(tl.float32)
        / temp
    )
    p = tl.exp(tl.load(cum_log_p_ptr + logit_idx - 1).to(tl.float32))
    t_lse = tl.load(target_lse_ptr + logit_idx)
    d_lse = tl.load(draft_lse_ptr + logit_idx)
    m_b = tl.where(mask & (tx > -float("inf")), tl.exp(tx - t_lse), 0.0)
    m_s = tl.where(mask & (dx > -float("inf")), tl.exp(dx - d_lse), 0.0)
    tl.store(out_blk_rm_ptr + out_off, tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0))
