# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for Pure-TP vocab-sharded verify and 2-launch split-row top-p."""

import functools

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, murmur3_uniform32
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _is_bonus_logit

_SPLIT_BLOCK = 2048
_HIST_BINS = 64


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def split_for_rows(rows: int, valid_width: int, device: torch.device) -> int:
    """Choose a power-of-two row split count that fills SMs on small batches."""
    if valid_width <= _SPLIT_BLOCK or rows <= 0:
        return 1
    max_splits = min(16, triton.cdiv(valid_width, _SPLIT_BLOCK))
    index = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    sms = _sm_count(index)
    split = 1
    while split * 2 <= max_splits and rows * split < 4 * sms:
        split *= 2
    return split


@triton.jit(do_not_specialize=["num_logits", "valid_width", "vocab_start"])
def _split_row_stats_part_kernel(
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    draft_temp_ptr,
    part_t_max_ptr,
    part_t_argmax_ptr,
    part_t_sumexp_ptr,
    part_d_max_ptr,
    part_d_sumexp_ptr,
    vocab_start,
    valid_width,
    num_logits,
    chunk,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    COMPUTE_BONUS_STATS: tl.constexpr,
):
    """Launch 1 of 2-launch split-row target/draft local shard statistics."""
    logit_idx = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    is_bonus = _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits)
    out_off = logit_idx * SPLIT + part
    if is_bonus and not COMPUTE_BONUS_STATS:
        tl.store(part_t_max_ptr + out_off, -float("inf"))
        tl.store(part_t_argmax_ptr + out_off, 0)
        tl.store(part_t_sumexp_ptr + out_off, 0.0)
        if HAS_DRAFT_LOGITS:
            tl.store(part_d_max_ptr + out_off, -float("inf"))
            tl.store(part_d_sumexp_ptr + out_off, 0.0)
        return

    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    draft_step = tl.load(expanded_local_pos_ptr + logit_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)

    start = part * chunk
    t_row = target_logits_ptr + logit_idx * target_logits_stride
    t_max = tl.full((), -float("inf"), tl.float32)
    t_arg = tl.zeros((), tl.int32)
    t_sum = tl.zeros((), tl.float32)
    d_max = tl.full((), -float("inf"), tl.float32)
    d_sum = tl.zeros((), tl.float32)

    for off in range(0, chunk, BLOCK):
        lane = off + tl.arange(0, BLOCK)
        cols = start + lane
        mask = (lane < chunk) & (cols < valid_width)
        tx = tl.load(t_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
        tx = tl.where(tx != tx, -float("inf"), tx)
        if temp != 0.0 and temp != 1.0:
            tx = tx / temp
        b_max, b_idx = tl.max(
            tx, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        new_max = tl.maximum(t_max, b_max)
        if b_max > t_max:
            t_arg = (start + off + b_idx).to(tl.int32)
        if temp != 0.0:
            scale_old = tl.where(
                t_max > -float("inf"),
                tl.exp(tl.where(t_max > -float("inf"), t_max - new_max, -float("inf"))),
                0.0,
            )
            b_sum = tl.where(
                new_max > -float("inf"),
                tl.sum(
                    tl.where(
                        mask & (tx > -float("inf")),
                        tl.exp(
                            tl.where(
                                mask & (tx > -float("inf")),
                                tx - new_max,
                                -float("inf"),
                            )
                        ),
                        0.0,
                    )
                ),
                0.0,
            )
            t_sum = t_sum * scale_old + b_sum
        t_max = new_max

        if HAS_DRAFT_LOGITS and not is_bonus and temp != 0.0:
            d_row = (
                draft_logits_ptr
                + req_state_idx * draft_logits_stride_0
                + draft_step * draft_logits_stride_1
            )
            safe_dt = tl.where(draft_temp != 0.0, draft_temp, 1.0)
            dx = tl.load(d_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
            dx = tl.where(dx != dx, -float("inf"), dx) / safe_dt
            bd_max = tl.max(dx, axis=0)
            new_dmax = tl.maximum(d_max, bd_max)
            d_old = tl.where(
                d_max > -float("inf"),
                tl.exp(
                    tl.where(d_max > -float("inf"), d_max - new_dmax, -float("inf"))
                ),
                0.0,
            )
            bd_sum = tl.where(
                new_dmax > -float("inf"),
                tl.sum(
                    tl.where(
                        mask & (dx > -float("inf")),
                        tl.exp(
                            tl.where(
                                mask & (dx > -float("inf")),
                                dx - new_dmax,
                                -float("inf"),
                            )
                        ),
                        0.0,
                    )
                ),
                0.0,
            )
            d_sum = d_sum * d_old + bd_sum
            d_max = new_dmax

    tl.store(part_t_max_ptr + out_off, t_max)
    tl.store(part_t_argmax_ptr + out_off, vocab_start + t_arg)
    tl.store(part_t_sumexp_ptr + out_off, t_sum)
    if HAS_DRAFT_LOGITS:
        tl.store(part_d_max_ptr + out_off, d_max)
        tl.store(part_d_sumexp_ptr + out_off, d_sum)


@triton.jit(do_not_specialize=["num_logits", "valid_width", "vocab_start"])
def _split_row_stats_finish_kernel(
    part_t_max_ptr,
    part_t_argmax_ptr,
    part_t_sumexp_ptr,
    part_d_max_ptr,
    part_d_sumexp_ptr,
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_sampled_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    draft_temp_ptr,
    out_stats_ptr,
    vocab_start,
    valid_width,
    num_logits,
    SPLIT: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    """Launch 2 of 2-launch split-row stats: emit 7 fp32 scalars per row."""
    logit_idx = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, SPLIT)
    off = logit_idx * SPLIT + p
    tm = tl.load(part_t_max_ptr + off)
    ta = tl.load(part_t_argmax_ptr + off)
    ts = tl.load(part_t_sumexp_ptr + off)
    t_gm = tl.max(tm, axis=0)
    winner = tl.min(tl.where(tm == t_gm, p, SPLIT), axis=0)
    win_id = tl.sum(tl.where(p == winner, ta, 0), axis=0).to(tl.int32)
    t_gs = tl.sum(
        tl.where(
            tm > -float("inf"),
            ts * tl.exp(tl.where(tm > -float("inf"), tm - t_gm, -float("inf"))),
            0.0,
        ),
        axis=0,
    )

    d_gm = tl.full((), -float("inf"), tl.float32)
    d_gs = tl.zeros((), tl.float32)
    if HAS_DRAFT_LOGITS:
        dm = tl.load(part_d_max_ptr + off)
        ds = tl.load(part_d_sumexp_ptr + off)
        d_gm = tl.max(dm, axis=0)
        d_gs = tl.sum(
            tl.where(
                dm > -float("inf"),
                ds * tl.exp(tl.where(dm > -float("inf"), dm - d_gm, -float("inf"))),
                0.0,
            ),
            axis=0,
        )

    is_bonus = _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits)
    t_dl = tl.full((), -float("inf"), tl.float32)
    d_dl = tl.full((), -float("inf"), tl.float32)
    if not is_bonus:
        draft_tok = tl.load(
            draft_sampled_ptr + logit_idx + 1,
            mask=logit_idx + 1 < num_logits,
            other=-1,
        ).to(tl.int64)
        local_col = draft_tok - vocab_start
        if (draft_tok >= 0) & (local_col >= 0) & (local_col < valid_width):
            req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
            temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
            raw_t = tl.load(
                target_logits_ptr + logit_idx * target_logits_stride + local_col
            ).to(tl.float32)
            raw_t = tl.where(raw_t != raw_t, -float("inf"), raw_t)
            t_dl = raw_t / temp if (temp != 0.0 and temp != 1.0) else raw_t
            if HAS_DRAFT_LOGITS and temp != 0.0:
                draft_step = tl.load(expanded_local_pos_ptr + logit_idx)
                draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
                safe_dt = tl.where(draft_temp != 0.0, draft_temp, 1.0)
                raw_d = tl.load(
                    draft_logits_ptr
                    + req_state_idx * draft_logits_stride_0
                    + draft_step * draft_logits_stride_1
                    + local_col
                ).to(tl.float32)
                raw_d = tl.where(raw_d != raw_d, -float("inf"), raw_d)
                d_dl = raw_d / safe_dt

    base = out_stats_ptr + logit_idx * 7
    tl.store(base + 0, t_gm)
    tl.store(base + 1, win_id.to(tl.float32, bitcast=True))
    tl.store(base + 2, t_gs)
    tl.store(base + 3, d_gm)
    tl.store(base + 4, d_gs)
    tl.store(base + 5, t_dl)
    tl.store(base + 6, d_dl)


@triton.jit(do_not_specialize=["valid_width", "vocab_start"])
def _split_row_masked_mass_part_kernel(
    logits_ptr,
    logits_stride,
    row_indices_ptr,
    row_temp_ptr,
    global_max_ptr,
    tau_val_ptr,
    tau_id_ptr,
    part_mass_ptr,
    vocab_start,
    valid_width,
    chunk,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Launch 1 of 2-launch split-row post-top-p kept-mass summation."""
    u = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    row = tl.load(row_indices_ptr + u).to(tl.int64)
    temp = tl.load(row_temp_ptr + u).to(tl.float32)
    gmax = tl.load(global_max_ptr + u).to(tl.float32)
    tval = tl.load(tau_val_ptr + u).to(tl.float32)
    tid = tl.load(tau_id_ptr + u).to(tl.int64)
    start = part * chunk
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, chunk, BLOCK):
        lane = off + tl.arange(0, BLOCK)
        cols = start + lane
        mask = (lane < chunk) & (cols < valid_width)
        tx = tl.load(
            logits_ptr + row * logits_stride + cols, mask=mask, other=-float("inf")
        ).to(tl.float32)
        if temp != 0.0 and temp != 1.0:
            tx = tx / temp
        gids = vocab_start + cols.to(tl.int64)
        keep = (
            mask & (tx > -float("inf")) & ((tx > tval) | ((tx == tval) & (gids <= tid)))
        )
        acc += tl.where(keep, tl.exp(tx - gmax), 0.0)
    tl.store(part_mass_ptr + u * SPLIT + part, tl.sum(acc, axis=0))


@triton.jit
def _split_row_masked_mass_finish_kernel(
    part_mass_ptr,
    out_mass_ptr,
    SPLIT: tl.constexpr,
):
    """Launch 2 of 2-launch split-row post-top-p kept-mass summation."""
    u = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, SPLIT)
    total = tl.sum(tl.load(part_mass_ptr + u * SPLIT + p), axis=0)
    tl.store(out_mass_ptr + u, total)


def compute_split_row_masked_mass_triton(
    logits: torch.Tensor,
    row_indices: torch.Tensor,
    row_temp: torch.Tensor,
    global_max: torch.Tensor,
    tau_val: torch.Tensor,
    tau_id: torch.Tensor,
    vocab_start: int,
    valid_width: int,
) -> torch.Tensor:
    """2-launch split-row Triton post-top-p kept mass over the local shard."""
    num_u = int(row_indices.shape[0])
    out = torch.empty(num_u, dtype=torch.float32, device=logits.device)
    if num_u == 0:
        return out
    split = split_for_rows(num_u, valid_width, logits.device)
    chunk = triton.cdiv(triton.cdiv(valid_width, split), _SPLIT_BLOCK) * _SPLIT_BLOCK
    part = torch.empty((num_u, split), dtype=torch.float32, device=logits.device)
    _split_row_masked_mass_part_kernel[(num_u, split)](
        logits,
        logits.stride(0),
        row_indices,
        row_temp,
        global_max,
        tau_val,
        tau_id,
        part,
        vocab_start,
        valid_width,
        chunk,
        SPLIT=split,
        BLOCK=_SPLIT_BLOCK,
        num_warps=4,
    )
    _split_row_masked_mass_finish_kernel[(num_u,)](part, out, SPLIT=split, num_warps=1)
    return out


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
        base = gathered_stats_ptr + ranks * stats_rank_stride + logit_idx * 7
        t_m = tl.load(base + 0, mask=rmask, other=-float("inf"))
        t_m = tl.where(t_m != t_m, -float("inf"), t_m)
        raw_ids = tl.load(base + 1, mask=rmask, other=0.0).to(tl.int32, bitcast=True)
        t_gm = tl.max(t_m, axis=0)
        winner = tl.min(tl.where(rmask & (t_m == t_gm), ranks, PADDED_TP), axis=0)
        win_id = tl.sum(tl.where(ranks == winner, raw_ids, 0), axis=0)
        tl.store(out_target_argmax_ptr + logit_idx, win_id.to(tl.int64))

        if temp != 0.0:
            t_s = tl.load(base + 2, mask=rmask, other=0.0)
            t_w = tl.where(rmask & (t_m > -float("inf")), tl.exp(t_m - t_gm), 0.0)
            t_lse = tl.where(
                t_gm > -float("inf"),
                t_gm + tl.log(tl.sum(t_s * t_w, axis=0)),
                -float("inf"),
            )
            tl.store(out_target_lse_ptr + logit_idx, t_lse)

            d_lse = 0.0
            if HAS_DRAFT_LOGITS:
                d_m = tl.load(base + 3, mask=rmask, other=-float("inf"))
                d_s = tl.load(base + 4, mask=rmask, other=0.0)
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
                    gathered_stats_ptr + owner * stats_rank_stride + logit_idx * 7
                )
                t_lp = tl.load(owner_base + 5) - t_lse
                if HAS_DRAFT_LOGITS:
                    d_lp = tl.load(owner_base + 6) - d_lse
                if USE_BLOCK_VERIFICATION:
                    log_p = tl.minimum(log_p + (t_lp - d_lp), 0.0)
            tl.store(out_target_logprob_ptr + logit_idx, t_lp)
            tl.store(out_draft_logprob_ptr + logit_idx, d_lp)
            if USE_BLOCK_VERIFICATION:
                tl.store(out_cum_log_p_ptr + logit_idx, log_p)


@triton.jit(do_not_specialize=["num_logits", "valid_width", "vocab_start"])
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
    draft_temp_ptr,
    tau_val_ptr,
    tau_id_ptr,
    vocab_start,
    valid_width,
    num_logits,
    BLOCK: tl.constexpr,
    HAS_TOP_P: tl.constexpr = False,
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
    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)

    cols = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = cols < valid_width
    tx = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + cols,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    tx = tl.where(tx != tx, -float("inf"), tx)
    if temp != 1.0:
        tx = tx / temp
    if HAS_TOP_P:
        tv = tl.load(tau_val_ptr + logit_idx)
        tid = tl.load(tau_id_ptr + logit_idx).to(tl.int64)
        gids = vocab_start + cols.to(tl.int64)
        keep = (tx > tv) | ((tx == tv) & (gids <= tid))
        tx = tl.where(keep, tx, -float("inf"))
    safe_dt = tl.where(draft_temp != 0.0, draft_temp, 1.0)
    dx = tl.load(
        draft_logits_ptr
        + req_state_idx * draft_logits_stride_0
        + draft_step * draft_logits_stride_1
        + cols,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    dx = tl.where(dx != dx, -float("inf"), dx) / safe_dt
    p = tl.exp(tl.load(cum_log_p_ptr + logit_idx - 1).to(tl.float32))
    t_lse = tl.load(target_lse_ptr + logit_idx)
    d_lse = tl.load(draft_lse_ptr + logit_idx)
    m_b = tl.where(mask & (tx > -float("inf")), tl.exp(tx - t_lse), 0.0)
    m_s = tl.where(mask & (dx > -float("inf")), tl.exp(dx - d_lse), 0.0)
    tl.store(out_blk_rm_ptr + out_off, tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0))


@triton.jit(do_not_specialize=["valid_width", "vocab_start"])
def _sharded_gumbel_argmax_kernel(
    logits_ptr,
    logits_stride,
    row_indices_ptr,
    req_state_ptr,
    pos_ptr,
    temp_ptr,
    seed_ptr,
    tau_val_ptr,
    tau_id_ptr,
    out_blk_max_ptr,
    out_blk_argmax_ptr,
    blk_stride,
    vocab_start,
    valid_width,
    BLOCK: tl.constexpr,
    HAS_TOP_P: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    USE_FP64: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
):
    """Per-block Gumbel-max over a local vocab shard using global token IDs."""
    r = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    row = tl.load(row_indices_ptr + r).to(tl.int64)
    req_state_idx = tl.load(req_state_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    seed = tl.load(seed_ptr + req_state_idx)
    pos = tl.load(pos_ptr + r)

    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < valid_width
    gids = vocab_start + cols
    tx = tl.load(
        logits_ptr + row * logits_stride + cols, mask=mask, other=-float("inf")
    ).to(tl.float32)
    if APPLY_TEMPERATURE and temp != 0.0 and temp != 1.0:
        tx = tx / temp
    if HAS_TOP_P:
        tv = tl.load(tau_val_ptr + row)
        tid = tl.load(tau_id_ptr + row).to(tl.int64)
        keep = (tx > tv) | ((tx == tv) & (gids.to(tl.int64) <= tid))
        tx = tl.where(keep, tx, -float("inf"))
    val, local_idx = gumbel_noised_argmax(
        tx,
        gids,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=IS_DRAFTING,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    tl.store(out_blk_max_ptr + r * blk_stride + blk, val)
    tl.store(
        out_blk_argmax_ptr + r * blk_stride + blk,
        (vocab_start + blk * BLOCK + local_idx).to(tl.int64),
    )


@triton.jit(do_not_specialize=["step", "valid_width", "vocab_start"])
def _sharded_markov_step_kernel(
    base_ptr,
    base_stride,
    bias_ptr,
    bias_stride,
    idx_map_ptr,
    idx_map_stride,
    sample_pos_ptr,
    sample_pos_stride,
    temp_ptr,
    seeds_ptr,
    cache_ptr,
    cache_stride_row,
    cache_stride_step,
    out_blk_max_ptr,
    out_blk_argmax_ptr,
    blk_stride,
    step,
    vocab_start,
    valid_width,
    shard_width,
    BLOCK: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Fused vocab-sharded DSpark Markov step: bias add + cache write + Gumbel max."""
    req = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    step_i64 = tl.cast(step, tl.int64)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    v_mask = cols < valid_width
    s_mask = cols < shard_width
    gids = vocab_start + cols

    base = tl.load(
        base_ptr + req * base_stride + cols, mask=v_mask, other=-float("inf")
    )
    bias = tl.load(bias_ptr + req * bias_stride + cols, mask=v_mask, other=0.0)
    combined_f32 = base.to(tl.float32) + bias.to(tl.float32)
    combined_f32 = tl.where(combined_f32 != combined_f32, -float("inf"), combined_f32)
    combined = combined_f32.to(
        cache_ptr.dtype.element_ty if HAS_CACHE else base_ptr.dtype.element_ty
    )

    req_state_idx = tl.load(idx_map_ptr + req * idx_map_stride).to(tl.int64)
    valid_req = req_state_idx >= 0
    if HAS_CACHE:
        safe_row = tl.maximum(req_state_idx, 0)
        cache_val = tl.where(
            v_mask, combined, tl.full([BLOCK], -float("inf"), combined.dtype)
        )
        tl.store(
            cache_ptr
            + safe_row * cache_stride_row
            + step_i64 * cache_stride_step
            + cols,
            cache_val,
            mask=s_mask & valid_req,
        )

    safe_idx = tl.maximum(req_state_idx, 0)
    temp = tl.load(temp_ptr + safe_idx, mask=valid_req, other=0.0).to(tl.float32)
    seed = tl.load(seeds_ptr + safe_idx, mask=valid_req, other=0)
    pos = tl.load(sample_pos_ptr + req * sample_pos_stride).to(tl.int64) - 1
    if HAS_CACHE:
        seed = seed ^ (step_i64 << 32)
        val, local_idx = gumbel_noised_argmax(
            combined.to(tl.float32),
            gids,
            v_mask,
            seed,
            pos,
            temp,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
            APPLY_TEMPERATURE=True,
        )
    else:
        logits_f32 = tl.where(v_mask, combined.to(tl.float32), -float("inf"))
        if USE_FP64:
            logits_f32 = logits_f32.to(tl.float64)
        val, local_idx = tl.max(
            logits_f32,
            axis=0,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
    tl.store(out_blk_max_ptr + req * blk_stride + blk, val)
    tl.store(
        out_blk_argmax_ptr + req * blk_stride + blk,
        (vocab_start + blk * BLOCK + local_idx).to(tl.int64),
    )


@triton.jit
def _sharded_block_argmax_reduce_kernel(
    blk_max_ptr,
    blk_argmax_ptr,
    blk_stride,
    out_max_ptr,
    out_argmax_ptr,
    num_blocks,
    vocab_size,
    PADDED_BLOCKS: tl.constexpr,
):
    """Reduce per-block `(max_score, global_id)` to one pair per row."""
    row = tl.program_id(0).to(tl.int64)
    b = tl.arange(0, PADDED_BLOCKS)
    mask = b < num_blocks
    vals = tl.load(blk_max_ptr + row * blk_stride + b, mask=mask, other=-float("inf"))
    vals = tl.where(vals != vals, -float("inf"), vals)
    gmax = tl.max(vals, axis=0)
    winner = tl.min(tl.where(mask & (vals == gmax), b, PADDED_BLOCKS), axis=0)
    win_id = tl.load(blk_argmax_ptr + row * blk_stride + winner)
    win_id = tl.where(gmax > -float("inf"), win_id, vocab_size)
    tl.store(out_max_ptr + row, gmax)
    tl.store(out_argmax_ptr + row, win_id)


def launch_sharded_markov_step_triton(
    base_logits_shard: torch.Tensor,
    bias_shard: torch.Tensor,
    idx_map: torch.Tensor,
    sample_pos: torch.Tensor,
    step: int,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    cache_values: torch.Tensor | None,
    vocab_start: int,
    valid_width: int,
    vocab_size: int,
    use_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe fused vocab-sharded DSpark Markov step -> local (score, id)."""
    num_reqs, shard_width = base_logits_shard.shape
    device = base_logits_shard.device
    score_dtype = torch.float64 if use_fp64 else torch.float32
    if num_reqs == 0 or valid_width == 0:
        return (
            torch.full((num_reqs,), -float("inf"), dtype=score_dtype, device=device),
            torch.full((num_reqs,), vocab_size, dtype=torch.int64, device=device),
        )
    block = 1024
    num_blocks = triton.cdiv(shard_width, block)
    blk_max = torch.empty((num_reqs, num_blocks), dtype=score_dtype, device=device)
    blk_arg = torch.empty((num_reqs, num_blocks), dtype=torch.int64, device=device)
    has_cache = cache_values is not None
    _sharded_markov_step_kernel[(num_reqs, num_blocks)](
        base_logits_shard,
        base_logits_shard.stride(0),
        bias_shard,
        bias_shard.stride(0),
        idx_map,
        idx_map.stride(0),
        sample_pos,
        sample_pos.stride(0),
        temperature,
        seeds,
        cache_values if cache_values is not None else base_logits_shard,
        cache_values.stride(0) if cache_values is not None else 0,
        cache_values.stride(1) if cache_values is not None else 0,
        blk_max,
        blk_arg,
        blk_max.stride(0),
        step,
        vocab_start,
        valid_width,
        shard_width,
        BLOCK=block,
        HAS_CACHE=has_cache,
        USE_FP64=use_fp64,
        num_warps=4,
    )
    out_max = torch.empty((num_reqs,), dtype=score_dtype, device=device)
    out_arg = torch.empty((num_reqs,), dtype=torch.int64, device=device)
    _sharded_block_argmax_reduce_kernel[(num_reqs,)](
        blk_max,
        blk_arg,
        blk_max.stride(0),
        out_max,
        out_arg,
        num_blocks,
        vocab_size,
        PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        num_warps=1,
    )
    return out_max, out_arg


def launch_split_row_stats_triton(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor | None,
    draft_sampled: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    draft_temperature: torch.Tensor,
    vocab_start: int,
    valid_width: int,
    vocab_size: int,
) -> torch.Tensor:
    """Zero-sync 2-launch split-row Triton Pass-1 stats `[N, 7]` FP32."""
    num_logits = int(target_logits.shape[0])
    device = target_logits.device
    if num_logits == 0 or valid_width == 0:
        out = torch.zeros((num_logits, 7), dtype=torch.float32, device=device)
        out[:, 0] = -float("inf")
        out[:, 1] = torch.full(
            (num_logits,), vocab_size, dtype=torch.int32, device=device
        ).view(torch.float32)
        out[:, 3] = -float("inf")
        out[:, 5] = -float("inf")
        out[:, 6] = -float("inf")
        return out

    has_draft = draft_logits is not None
    split = split_for_rows(num_logits, valid_width, device)
    chunk = triton.cdiv(triton.cdiv(valid_width, split), _SPLIT_BLOCK) * _SPLIT_BLOCK
    part_t_max = torch.empty((num_logits, split), dtype=torch.float32, device=device)
    part_t_arg = torch.empty((num_logits, split), dtype=torch.int32, device=device)
    part_t_sum = torch.empty((num_logits, split), dtype=torch.float32, device=device)
    if has_draft:
        assert draft_logits is not None
        part_d_max = torch.empty(
            (num_logits, split), dtype=torch.float32, device=device
        )
        part_d_sum = torch.empty(
            (num_logits, split), dtype=torch.float32, device=device
        )
        d_ptr = draft_logits
        d_s0, d_s1 = draft_logits.stride(0), draft_logits.stride(1)
    else:
        part_d_max = part_t_max
        part_d_sum = part_t_sum
        d_ptr = target_logits
        d_s0, d_s1 = 0, 0

    _split_row_stats_part_kernel[(num_logits, split)](
        target_logits,
        target_logits.stride(0),
        d_ptr,
        d_s0,
        d_s1,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        draft_temperature,
        part_t_max,
        part_t_arg,
        part_t_sum,
        part_d_max,
        part_d_sum,
        vocab_start,
        valid_width,
        num_logits,
        chunk,
        SPLIT=split,
        BLOCK=_SPLIT_BLOCK,
        HAS_DRAFT_LOGITS=has_draft,
        COMPUTE_BONUS_STATS=True,
        num_warps=4,
    )
    out_stats = torch.empty((num_logits, 7), dtype=torch.float32, device=device)
    _split_row_stats_finish_kernel[(num_logits,)](
        part_t_max,
        part_t_arg,
        part_t_sum,
        part_d_max,
        part_d_sum,
        target_logits,
        target_logits.stride(0),
        d_ptr,
        d_s0,
        d_s1,
        draft_sampled,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        draft_temperature,
        out_stats,
        vocab_start,
        valid_width,
        num_logits,
        SPLIT=split,
        HAS_DRAFT_LOGITS=has_draft,
        num_warps=1,
    )
    return out_stats


@triton.jit
def _sharded_cum_log_p_kernel(
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    next_draft_ptr,
    target_logprob_ptr,
    draft_logprob_ptr,
    out_cum_log_p_ptr,
):
    """Per-request cumulative log-probability ratio for block verification."""
    r = tl.program_id(0).to(tl.int64)
    s_i = tl.load(cu_num_logits_ptr + r).to(tl.int64)
    e_i = tl.load(cu_num_logits_ptr + r + 1).to(tl.int64)
    n_draft = tl.maximum(e_i - s_i - 1, 0)
    req_state = tl.load(idx_mapping_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    if temp == 0.0:
        return
    log_p = tl.zeros((), tl.float32)
    for step in range(n_draft):
        li = s_i + step
        d_tok = tl.load(next_draft_ptr + li).to(tl.int64)
        t_lp = tl.load(target_logprob_ptr + li).to(tl.float32)
        d_lp = tl.load(draft_logprob_ptr + li).to(tl.float32)
        log_p = tl.where(
            d_tok >= 0,
            tl.minimum(log_p + (t_lp - d_lp), 0.0),
            log_p,
        )
        tl.store(out_cum_log_p_ptr + li, log_p)


def launch_sharded_cum_log_p_triton(
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    next_draft: torch.Tensor,
    target_logprob: torch.Tensor,
    draft_logprob: torch.Tensor,
    num_logits: int,
) -> torch.Tensor:
    """Zero-sync GPU computation of block-verification `cum_log_p [num_logits]`."""
    num_reqs = int(cu_num_logits.shape[0]) - 1
    out = torch.zeros(num_logits, dtype=torch.float32, device=cu_num_logits.device)
    if num_reqs > 0 and num_logits > 0:
        _sharded_cum_log_p_kernel[(num_reqs,)](
            cu_num_logits,
            idx_mapping,
            temperature,
            next_draft,
            target_logprob,
            draft_logprob,
            out,
            num_warps=1,
        )
    return out


def launch_sharded_block_residual_mass_triton(
    cum_log_p: torch.Tensor,
    target_logits: torch.Tensor,
    target_lse: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_lse: torch.Tensor,
    draft_sampled: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    draft_temperature: torch.Tensor,
    tau_val: torch.Tensor,
    tau_id: torch.Tensor,
    vocab_start: int,
    valid_width: int,
    has_top_p: bool,
) -> torch.Tensor:
    """Zero-sync local shard residual mass `[num_logits]` FP32 for block verify."""
    num_logits = int(target_logits.shape[0])
    device = target_logits.device
    if num_logits == 0 or valid_width == 0:
        return torch.zeros(num_logits, dtype=torch.float32, device=device)
    block = 1024
    num_blocks = triton.cdiv(valid_width, block)
    blk_rm = torch.empty((num_logits, num_blocks), dtype=torch.float32, device=device)
    _sharded_block_residual_mass_kernel[(num_logits, num_blocks)](
        blk_rm,
        blk_rm.stride(0),
        cum_log_p,
        target_logits,
        target_logits.stride(0),
        target_lse,
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        draft_lse,
        draft_sampled,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        draft_temperature,
        tau_val,
        tau_id,
        vocab_start,
        valid_width,
        num_logits,
        BLOCK=block,
        HAS_TOP_P=has_top_p,
        num_warps=4,
    )
    return blk_rm.sum(dim=-1)


@triton.jit
def _sharded_rejection_accept_kernel(
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    next_draft_ptr,
    target_argmax_ptr,
    target_logprob_ptr,
    draft_logprob_ptr,
    cum_log_p_ptr,
    residual_mass_ptr,
    uniform_coins_ptr,
    out_sampled_ptr,
    out_sampled_stride,
    out_accepted_lens_ptr,
    out_resample_rows_ptr,
    out_is_bonus_ptr,
    out_needs_resample_ptr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    HAS_UNIFORM_COINS: tl.constexpr,
):
    """Zero-sync 1-CTA-per-request mixed-batch rejection decision kernel."""
    r = tl.program_id(0).to(tl.int64)
    s_i = tl.load(cu_num_logits_ptr + r).to(tl.int64)
    e_i = tl.load(cu_num_logits_ptr + r + 1).to(tl.int64)
    n_draft = tl.maximum(e_i - s_i - 1, 0)
    req_state = tl.load(idx_mapping_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    seed = tl.load(seeds_ptr + req_state).to(tl.int64)
    is_greedy = temp == 0.0

    acc_len = tl.zeros((), tl.int64)
    verifying = tl.full((), 1, tl.int32)
    zero_u32 = tl.zeros((), tl.uint32)

    if is_greedy:
        for step in range(n_draft):
            li = s_i + step
            d_tok = tl.load(next_draft_ptr + li).to(tl.int64)
            t_arg = tl.load(target_argmax_ptr + li).to(tl.int64)
            accepted = ((d_tok >= 0) & (t_arg == d_tok)).to(tl.int32)
            tok_out = tl.where(accepted != 0, d_tok, t_arg)
            tl.store(
                out_sampled_ptr + r * out_sampled_stride + step,
                tok_out,
                mask=verifying != 0,
            )
            acc_len = acc_len + (verifying & accepted).to(tl.int64)
            verifying = verifying & accepted
    else:
        for step in range(n_draft):
            li = s_i + step
            d_tok = tl.load(next_draft_ptr + li).to(tl.int64)
            is_valid = (d_tok >= 0).to(tl.int32)
            verifying = verifying & is_valid
            if HAS_UNIFORM_COINS:
                u = tl.load(uniform_coins_ptr + li).to(tl.float32)
            else:
                pos_li = tl.load(pos_ptr + li).to(tl.int64)
                step_i64 = tl.cast(step, tl.int64)
                step_seed = seed ^ (step_i64 << 32) if USE_BLOCK_VERIFICATION else seed
                u = tl.maximum(
                    murmur3_uniform32(step_seed, pos_li, zero_u32),
                    4.6566127342e-10,
                )
            tl.store(
                out_sampled_ptr + r * out_sampled_stride + step,
                d_tok,
                mask=verifying != 0,
            )
            if USE_BLOCK_VERIFICATION:
                cum_li = tl.load(cum_log_p_ptr + li).to(tl.float32)
                p_joint = tl.exp(cum_li)
                has_next = step < (n_draft - 1)
                next_d = tl.load(next_draft_ptr + li + 1, mask=has_next, other=-1).to(
                    tl.int64
                )
                rm_next = tl.load(
                    residual_mass_ptr + li + 1, mask=has_next, other=0.0
                ).to(tl.float32)
                denom = rm_next + 1.0 - p_joint
                safe_denom = tl.where(denom > 0.0, denom, 1.0)
                h_next = tl.where(denom > 0.0, rm_next / safe_denom, 1.0)
                h = tl.where(next_d >= 0, h_next, p_joint)
                acc_len = tl.where(
                    (verifying != 0) & (u <= h),
                    tl.cast(step, tl.int64) + 1,
                    acc_len,
                )
            else:
                t_lp = tl.load(target_logprob_ptr + li).to(tl.float32)
                d_lp = tl.load(draft_logprob_ptr + li).to(tl.float32)
                accepted = (is_valid != 0) & (t_lp > tl.log(u) + d_lp)
                accepted_i32 = accepted.to(tl.int32)
                acc_len = acc_len + (verifying & accepted_i32).to(tl.int64)
                verifying = verifying & accepted_i32

    r_row = s_i + acc_len
    is_b = r_row == (e_i - 1)
    needs_res = (temp != 0.0) | is_b
    tl.store(out_accepted_lens_ptr + r, acc_len)
    tl.store(out_resample_rows_ptr + r, r_row)
    tl.store(out_is_bonus_ptr + r, is_b)
    tl.store(out_needs_resample_ptr + r, needs_res)


def launch_sharded_rejection_accept_triton(
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    next_draft: torch.Tensor,
    target_argmax: torch.Tensor,
    target_logprob: torch.Tensor,
    draft_logprob: torch.Tensor,
    cum_log_p: torch.Tensor | None,
    residual_mass: torch.Tensor | None,
    uniform_coins: torch.Tensor | None,
    sampled: torch.Tensor,
    use_block_verification: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run mixed-batch acceptance decision on GPU; returns
    `(accepted_lens, resample_rows, is_bonus, needs_resample)`."""
    num_reqs = int(cu_num_logits.shape[0]) - 1
    device = cu_num_logits.device
    accepted_lens = torch.zeros(num_reqs, dtype=torch.int64, device=device)
    resample_rows = torch.zeros(num_reqs, dtype=torch.int64, device=device)
    is_bonus = torch.zeros(num_reqs, dtype=torch.bool, device=device)
    needs_resample = torch.zeros(num_reqs, dtype=torch.bool, device=device)
    if num_reqs == 0:
        return accepted_lens, resample_rows, is_bonus, needs_resample

    dummy_f32 = target_logprob
    _sharded_rejection_accept_kernel[(num_reqs,)](
        cu_num_logits,
        idx_mapping,
        temperature,
        seeds,
        pos,
        next_draft,
        target_argmax,
        target_logprob,
        draft_logprob,
        cum_log_p if cum_log_p is not None else dummy_f32,
        residual_mass if residual_mass is not None else dummy_f32,
        uniform_coins if uniform_coins is not None else dummy_f32,
        sampled,
        sampled.stride(0),
        accepted_lens,
        resample_rows,
        is_bonus,
        needs_resample,
        USE_BLOCK_VERIFICATION=use_block_verification,
        HAS_UNIFORM_COINS=uniform_coins is not None,
        num_warps=1,
    )
    return accepted_lens, resample_rows, is_bonus, needs_resample


@triton.jit(do_not_specialize=["valid_width", "vocab_start"])
def _sharded_resample_gumbel_kernel(
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    resample_rows_ptr,
    idx_mapping_ptr,
    accepted_lens_ptr,
    is_bonus_ptr,
    needs_resample_ptr,
    next_draft_ptr,
    pos_ptr,
    temp_ptr,
    draft_temp_ptr,
    seeds_ptr,
    target_lse_ptr,
    draft_lse_ptr,
    cum_log_p_ptr,
    tau_val_ptr,
    tau_id_ptr,
    out_blk_max_ptr,
    out_blk_argmax_ptr,
    blk_stride,
    vocab_start,
    valid_width,
    BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    HAS_TOP_P: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Fused residual/bonus logit transform + Gumbel-max over local vocab shard."""
    r = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    need_r = tl.load(needs_resample_ptr + r).to(tl.int32)
    if need_r == 0:
        neg_inf = tl.full((), -float("inf"), tl.float32)
        if USE_FP64:
            neg_inf = neg_inf.to(tl.float64)
        tl.store(out_blk_max_ptr + r * blk_stride + blk, neg_inf)
        tl.store(
            out_blk_argmax_ptr + r * blk_stride + blk,
            tl.cast(vocab_start, tl.int64),
        )
        return

    r_row = tl.load(resample_rows_ptr + r).to(tl.int64)
    req_state = tl.load(idx_mapping_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    seed = tl.load(seeds_ptr + req_state).to(tl.int64)
    pos_r = tl.load(pos_ptr + r_row).to(tl.int64)

    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < valid_width
    gids = vocab_start + cols
    tx = tl.load(
        target_logits_ptr + r_row * target_logits_stride + cols,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    tx = tl.where(tx != tx, -float("inf"), tx)
    if temp != 0.0 and temp != 1.0:
        tx = tx / temp
    if HAS_TOP_P:
        tv = tl.load(tau_val_ptr + r_row).to(tl.float32)
        tid = tl.load(tau_id_ptr + r_row).to(tl.int64)
        keep = (tx > tv) | ((tx == tv) & (gids.to(tl.int64) <= tid))
        tx = tl.where(keep, tx, -float("inf"))

    is_b = tl.load(is_bonus_ptr + r).to(tl.int32)
    rej_tok = tl.load(next_draft_ptr + r_row).to(tl.int64)
    if (is_b == 0) & (rej_tok >= 0):
        if HAS_DRAFT_LOGITS:
            step_i = tl.load(accepted_lens_ptr + r).to(tl.int64)
            dt_r = tl.load(draft_temp_ptr + req_state).to(tl.float32)
            safe_dt = tl.where(dt_r != 0.0, dt_r, 1.0)
            dx = tl.load(
                draft_logits_ptr
                + req_state * draft_logits_stride_0
                + step_i * draft_logits_stride_1
                + cols,
                mask=mask,
                other=-float("inf"),
            ).to(tl.float32)
            dx = tl.where(dx != dx, -float("inf"), dx) / safe_dt
            tlp = tx - tl.load(target_lse_ptr + r_row).to(tl.float32)
            if USE_BLOCK_VERIFICATION:
                prev_cum = tl.load(
                    cum_log_p_ptr + tl.maximum(r_row - 1, 0),
                    mask=step_i > 0,
                    other=0.0,
                ).to(tl.float32)
                tlp = tlp + prev_cum
            dlp = dx - tl.load(draft_lse_ptr + r_row).to(tl.float32)
            t_fin = mask & (tx > -float("inf"))
            ratio = tl.where(
                t_fin,
                tl.exp(tl.where(t_fin, dlp - tlp, -float("inf"))),
                1.0,
            )
            clamped = tl.minimum(ratio, 1.0 - 1e-7)
            tx = tl.where(
                t_fin & (ratio < 1.0),
                tlp + tldevice.log1p(-clamped),
                -float("inf"),
            )
        else:
            tx = tl.where(gids.to(tl.int64) != rej_tok, tx, -float("inf"))

    valid_val = mask & (tx > -float("inf"))
    tx = tl.where(valid_val, tx, -float("inf"))
    val, local_idx = gumbel_noised_argmax(
        tx,
        gids,
        valid_val,
        seed,
        pos_r,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    tl.store(out_blk_max_ptr + r * blk_stride + blk, val)
    tl.store(
        out_blk_argmax_ptr + r * blk_stride + blk,
        (vocab_start + blk * BLOCK + local_idx).to(tl.int64),
    )


def launch_sharded_resample_gumbel_triton(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor | None,
    resample_rows: torch.Tensor,
    idx_mapping: torch.Tensor,
    accepted_lens: torch.Tensor,
    is_bonus: torch.Tensor,
    needs_resample: torch.Tensor,
    next_draft: torch.Tensor,
    pos: torch.Tensor,
    temperature: torch.Tensor,
    draft_temperature: torch.Tensor,
    seeds: torch.Tensor,
    target_lse: torch.Tensor,
    draft_lse: torch.Tensor,
    cum_log_p: torch.Tensor | None,
    tau_val: torch.Tensor,
    tau_id: torch.Tensor,
    vocab_start: int,
    valid_width: int,
    vocab_size: int,
    *,
    has_top_p: bool,
    use_block_verification: bool,
    use_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync 2-launch fused residual/bonus Gumbel-max -> `(score[B], id[B])`."""
    num_reqs = int(resample_rows.shape[0])
    device = target_logits.device
    score_dtype = torch.float64 if use_fp64 else torch.float32
    if num_reqs == 0 or valid_width == 0:
        return (
            torch.full((num_reqs,), -float("inf"), dtype=score_dtype, device=device),
            torch.full((num_reqs,), vocab_size, dtype=torch.int64, device=device),
        )
    block = 1024
    num_blocks = triton.cdiv(valid_width, block)
    blk_max = torch.empty((num_reqs, num_blocks), dtype=score_dtype, device=device)
    blk_arg = torch.empty((num_reqs, num_blocks), dtype=torch.int64, device=device)
    has_draft = draft_logits is not None
    d_ptr = draft_logits if has_draft else target_logits
    d_s0 = draft_logits.stride(0) if has_draft else 0
    d_s1 = draft_logits.stride(1) if has_draft else 0

    _sharded_resample_gumbel_kernel[(num_reqs, num_blocks)](
        target_logits,
        target_logits.stride(0),
        d_ptr,
        d_s0,
        d_s1,
        resample_rows,
        idx_mapping,
        accepted_lens,
        is_bonus,
        needs_resample,
        next_draft,
        pos,
        temperature,
        draft_temperature,
        seeds,
        target_lse,
        draft_lse,
        cum_log_p if cum_log_p is not None else target_lse,
        tau_val,
        tau_id,
        blk_max,
        blk_arg,
        blk_max.stride(0),
        vocab_start,
        valid_width,
        BLOCK=block,
        HAS_DRAFT_LOGITS=has_draft,
        HAS_TOP_P=has_top_p,
        USE_BLOCK_VERIFICATION=use_block_verification,
        USE_FP64=use_fp64,
        num_warps=4,
    )
    out_max = torch.empty((num_reqs,), dtype=score_dtype, device=device)
    out_arg = torch.empty((num_reqs,), dtype=torch.int64, device=device)
    _sharded_block_argmax_reduce_kernel[(num_reqs,)](
        blk_max,
        blk_arg,
        blk_max.stride(0),
        out_max,
        out_arg,
        num_blocks,
        vocab_size,
        PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        num_warps=1,
    )
    return out_max, out_arg
