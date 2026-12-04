# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""2D-split ladder step kernels for distributed vocab-sharded top-p."""

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.vocab_shard_topp_kernels import (
    _combine_round,
    _geo_ladder,
    _reduce_row_stats,
)


@triton.jit(do_not_specialize=["round_idx"])
def _dist_topp_split_step_kernel(
    logits_ptr,
    logits_stride,
    gathered_stats_ptr,
    stats_rank_stride,
    all_parts_ptr,
    parts_round_stride,
    parts_rank_stride,
    parts_row_stride,
    out_split_parts_ptr,
    p_ptr,
    fast_done_ptr,
    fast_hi_ptr,
    round_idx,
    valid_width,
    tp_size,
    PADDED_TP: tl.constexpr,
    S_LOCAL: tl.constexpr,
    F: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    if tl.load(fast_done_ptr + row) != 0:
        return
    p = tl.load(p_ptr + row)
    if p >= 1.0:
        return
    max_val, z, mn, num_finite = _reduce_row_stats(
        gathered_stats_ptr, stats_rank_stride, row, tp_size, PADDED_TP
    )
    if (z <= 0.0) or (num_finite <= 1.0):
        return
    max_prob = 1.0 / z
    min_prob = tl.maximum(tl.exp(mn - max_val) / z, 1e-30)
    if max_prob <= min_prob * (1.0 + 1e-6):
        return

    lo = min_prob
    hi = tl.minimum(tl.load(fast_hi_ptr + row), max_prob)
    if not (hi > lo * (1.0 + 1e-6)):
        hi = max_prob
    best, best_mass, best_minl, best_nmin, done = -1.0, 0.0, 1.0, 0.0, 0.0
    for j in range(round_idx):
        if done == 0.0:
            (
                done,
                _,
                _,
                _,
                _,
                _,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                _,
                _,
            ) = _combine_round(
                all_parts_ptr + j * parts_round_stride,
                parts_rank_stride,
                parts_row_stride,
                row,
                z,
                p,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                tp_size,
                PADDED_TP,
                F,
                IS_LAST=False,
            )
    if done != 0.0:
        return

    pivs = _geo_ladder(lo, hi, F)
    slice_len = (valid_width + S_LOCAL - 1) // S_LOCAL
    s_start = split_id * slice_len
    s_end = tl.minimum(s_start + slice_len, valid_width)
    row_ptr = logits_ptr + row * logits_stride
    offs = tl.arange(0, BLOCK)
    fidx = tl.arange(0, F)
    mass = tl.zeros([F], dtype=tl.float32)
    minl = tl.full([F], float("inf"), dtype=tl.float32)
    nmin = tl.zeros([F], dtype=tl.float32)
    for start in range(s_start, s_end, BLOCK):
        mask = start + offs < s_end
        x = tl.load(row_ptr + start + offs, mask=mask, other=-float("inf"))
        pr = tl.where(mask & (x > -float("inf")), tl.exp(x - max_val) / z, 0.0)
        pr2 = tl.broadcast_to(pr[None, :], (F, BLOCK))
        above = pr2 > pivs[:, None]
        mass += tl.sum(tl.where(above, pr2, 0.0), axis=1)
        cand = tl.where(above, pr2, float("inf"))
        tmin = tl.min(cand, axis=1)
        teq = above & (tl.abs(pr2 - tmin[:, None]) < 1e-9)
        tcnt = tl.sum(teq.to(tl.float32), axis=1)
        is_new = tmin < minl
        is_same = tl.abs(tmin - minl) < 1e-9
        nmin = tl.where(is_new, tcnt, nmin + tl.where(is_same, tcnt, 0.0))
        minl = tl.minimum(minl, tmin)
    out_base = out_split_parts_ptr + (row * S_LOCAL + split_id) * (F * 3)
    tl.store(out_base + fidx * 3 + 0, mass)
    tl.store(out_base + fidx * 3 + 1, minl)
    tl.store(out_base + fidx * 3 + 2, nmin)


@triton.jit
def _dist_topp_mask_kernel(
    logits_ptr,
    logits_stride,
    gathered_stats_ptr,
    stats_rank_stride,
    all_parts_ptr,
    parts_round_stride,
    parts_rank_stride,
    parts_row_stride,
    p_ptr,
    fast_done_ptr,
    fast_cutoff_val_ptr,
    fast_cutoff_gid_ptr,
    fast_hi_ptr,
    valid_width,
    vocab_start,
    tp_rank,
    tp_size,
    PADDED_TP: tl.constexpr,
    F: tl.constexpr,
    NUM_ROUNDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if valid_width <= 0:
        return
    row_ptr = logits_ptr + row * logits_stride
    offs = tl.arange(0, BLOCK)
    if tl.load(fast_done_ptr + row) != 0:
        cutoff_val = tl.load(fast_cutoff_val_ptr + row)
        if cutoff_val == -float("inf"):
            return
        cutoff_gid = tl.load(fast_cutoff_gid_ptr + row)
        for start in range(0, valid_width, BLOCK):
            cols = start + offs
            mask = cols < valid_width
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf"))
            keep = (x > cutoff_val) | (
                (x == cutoff_val) & (vocab_start + cols <= cutoff_gid)
            )
            tl.store(row_ptr + cols, tl.where(keep, x, -float("inf")), mask=mask)
        return

    p = tl.load(p_ptr + row)
    max_val, z, mn, num_finite = _reduce_row_stats(
        gathered_stats_ptr, stats_rank_stride, row, tp_size, PADDED_TP
    )
    if (z <= 0.0) or (num_finite <= 1.0):
        return
    max_prob = 1.0 / z
    min_prob = tl.maximum(tl.exp(mn - max_val) / z, 1e-30)
    if max_prob <= min_prob * (1.0 + 1e-6):
        keep_total = tl.maximum(tl.ceil(p * num_finite), 1.0)
        ranks = tl.arange(0, PADDED_TP)
        preceding = tl.sum(
            tl.load(
                gathered_stats_ptr + ranks * stats_rank_stride + row * 4 + 3,
                mask=ranks < tp_rank,
                other=0.0,
            )
        )
        for start in range(0, valid_width, BLOCK):
            mask = start + offs < valid_width
            x = tl.load(row_ptr + start + offs, mask=mask, other=-float("inf"))
            fin = (x > -float("inf")) & mask
            cum = tl.cumsum(fin.to(tl.int32)).to(tl.float32) + preceding
            tl.store(
                row_ptr + start + offs,
                tl.where(fin & (cum <= keep_total), x, -float("inf")),
                mask=mask,
            )
            preceding += tl.sum(fin.to(tl.float32))
        return

    lo = min_prob
    hi = tl.minimum(tl.load(fast_hi_ptr + row), max_prob)
    if not (hi > lo * (1.0 + 1e-6)):
        hi = max_prob
    best, best_mass, best_minl, best_nmin = -1.0, 0.0, 1.0, 0.0
    done, nomask, pivot, dup, numdup, numkeep = 0.0, 0.0, 0.0, 1.0, 1.0, 1.0
    fin_enc, best_fin_enc = -1.0, -1.0
    for j in range(NUM_ROUNDS):
        if done == 0.0:
            (
                done,
                nomask,
                pivot,
                dup,
                numdup,
                numkeep,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                sel_fidx,
                best_sel,
            ) = _combine_round(
                all_parts_ptr + j * parts_round_stride,
                parts_rank_stride,
                parts_row_stride,
                row,
                z,
                p,
                lo,
                hi,
                best,
                best_mass,
                best_minl,
                best_nmin,
                tp_size,
                PADDED_TP,
                F,
                IS_LAST=j == NUM_ROUNDS - 1,
            )
            if sel_fidx >= 0.0:
                fin_enc = j * F + sel_fidx
            if best_sel >= 0.0:
                best_fin_enc = j * F + best_sel
    if nomask != 0.0:
        return
    if fin_enc < 0.0:
        fin_enc = best_fin_enc
    ties = numkeep < numdup
    num_preceding = 0.0
    if ties:
        fin_round = tl.cast(fin_enc / F, tl.int32)
        fin_slot = tl.cast(fin_enc - fin_round.to(tl.float32) * F, tl.int32)
        ranks = tl.arange(0, PADDED_TP)
        pbase = (
            all_parts_ptr
            + fin_round * parts_round_stride
            + ranks * parts_rank_stride
            + row * parts_row_stride
            + fin_slot * 3
        )
        prev_mask = ranks < tp_rank
        minl_s = tl.load(pbase + 1, mask=prev_mask, other=float("inf"))
        nmin_s = tl.load(pbase + 2, mask=prev_mask, other=0.0)
        num_preceding = tl.sum(tl.where(tl.abs(minl_s - dup) < 1e-9, nmin_s, 0.0))

    for start in range(0, valid_width, BLOCK):
        mask = start + offs < valid_width
        x = tl.load(row_ptr + start + offs, mask=mask, other=-float("inf"))
        prob = tl.where(mask & (x > -float("inf")), tl.exp(x - max_val) / z, 0.0)
        keep = (prob > pivot) | (x == max_val)
        if ties:
            dmask = (tl.abs(prob - dup) < 1e-9) & mask & (x > -float("inf"))
            cum = tl.cumsum(dmask.to(tl.int32)).to(tl.float32) + num_preceding
            keep = keep & (~dmask | (dmask & (cum <= numkeep)))
            num_preceding += tl.sum(dmask.to(tl.float32))
        tl.store(row_ptr + start + offs, tl.where(keep, x, -float("inf")), mask=mask)
