# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""2D-tiled local stats kernels for vocab-sharded speculative rejection."""

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_max_and_sumexp,
    _is_bonus_logit,
)


@triton.jit(do_not_specialize=["num_logits"])
def _sharded_block_stats_kernel(
    t_blk_max_ptr,
    t_blk_sum_ptr,
    t_blk_argmax_ptr,
    d_blk_max_ptr,
    d_blk_sum_ptr,
    blk_stride,
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    valid_width,
    vocab_start,
    num_logits,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    if _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
        return
    draft_step = tl.load(expanded_local_pos_ptr + logit_idx)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    block_idx = tl.program_id(1)
    cols = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = cols < valid_width
    tx = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + cols,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    off = logit_idx * blk_stride + block_idx
    if temp == 0.0:
        tx = tl.where(tx != tx, -float("inf"), tx)
        val, idx = tl.max(tx, axis=0, return_indices=True)
        tl.store(t_blk_max_ptr + off, val)
        tl.store(
            t_blk_argmax_ptr + off, (vocab_start + block_idx * BLOCK + idx).to(tl.int32)
        )
    else:
        tm, ts = _compute_max_and_sumexp(tx)
        tl.store(t_blk_max_ptr + off, tm)
        tl.store(t_blk_sum_ptr + off, ts)
        if HAS_DRAFT_LOGITS:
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
            dm, ds = _compute_max_and_sumexp(dx)
            tl.store(d_blk_max_ptr + off, dm)
            tl.store(d_blk_sum_ptr + off, ds)


@triton.jit(do_not_specialize=["num_logits"])
def _pack_shard_stats_kernel(
    out_stats_ptr,
    t_blk_max_ptr,
    t_blk_sum_ptr,
    t_blk_argmax_ptr,
    d_blk_max_ptr,
    d_blk_sum_ptr,
    blk_stride,
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_sampled_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    valid_width,
    vocab_start,
    num_logits,
    num_blocks,
    PADDED_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    out_base = out_stats_ptr + logit_idx * 6
    if (
        _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits)
        or valid_width <= 0
    ):
        tl.store(out_base + 0, -float("inf"))
        tl.store(out_base + 1, 0.0)
        tl.store(out_base + 2, -float("inf"))
        tl.store(out_base + 3, 0.0)
        tl.store(out_base + 4, -float("inf"))
        tl.store(out_base + 5, -float("inf"))
        return

    draft_step = tl.load(expanded_local_pos_ptr + logit_idx)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    b = tl.arange(0, PADDED_BLOCKS)
    bmask = b < num_blocks
    off = logit_idx * blk_stride + b

    tm = tl.load(t_blk_max_ptr + off, mask=bmask, other=-float("inf"))
    if temp == 0.0:
        tm = tl.where(tm != tm, -float("inf"), tm)
        gm = tl.max(tm, axis=0)
        winner = tl.min(tl.where(bmask & (tm == gm), b, PADDED_BLOCKS), axis=0)
        win_id = tl.load(t_blk_argmax_ptr + logit_idx * blk_stride + winner)
        tl.store(out_base + 0, gm)
        tl.store(out_base + 1, win_id.to(tl.float32, bitcast=True))
        tl.store(out_base + 2, -float("inf"))
        tl.store(out_base + 3, 0.0)
        tl.store(out_base + 4, -float("inf"))
        tl.store(out_base + 5, -float("inf"))
        return

    ts = tl.load(t_blk_sum_ptr + off, mask=bmask, other=0.0)
    t_gm = tl.max(tm, axis=0)
    t_w = tl.where(bmask & (tm > -float("inf")), tl.exp(tm - t_gm), 0.0)
    t_sum = tl.sum(ts * t_w, axis=0)

    d_gm, d_sum = -float("inf"), 0.0
    if HAS_DRAFT_LOGITS:
        dm = tl.load(d_blk_max_ptr + off, mask=bmask, other=-float("inf"))
        ds = tl.load(d_blk_sum_ptr + off, mask=bmask, other=0.0)
        d_gm = tl.max(dm, axis=0)
        d_w = tl.where(bmask & (dm > -float("inf")), tl.exp(dm - d_gm), 0.0)
        d_sum = tl.sum(ds * d_w, axis=0)

    draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
    owned = (draft_tok >= vocab_start) & (draft_tok < vocab_start + valid_width)
    local_dt = tl.where(owned, draft_tok - vocab_start, 0)
    t_dt = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + local_dt,
        mask=owned,
        other=-float("inf"),
    ).to(tl.float32)
    d_dt = 0.0
    if HAS_DRAFT_LOGITS:
        d_dt = (
            tl.load(
                draft_logits_ptr
                + req_state_idx * draft_logits_stride_0
                + draft_step * draft_logits_stride_1
                + local_dt,
                mask=owned,
                other=-float("inf"),
            ).to(tl.float32)
            / temp
        )
    tl.store(out_base + 0, t_gm)
    tl.store(out_base + 1, t_sum)
    tl.store(out_base + 2, d_gm)
    tl.store(out_base + 3, d_sum)
    tl.store(out_base + 4, t_dt)
    tl.store(out_base + 5, d_dt)
