# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for distributed vocab-sharded top-p masking."""

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.vocab_shard_radix import (
    f32_to_ordered_u32,
    ordered_u32_to_f32,
)


@triton.jit
def _dist_topp_stats_kernel(
    logits_ptr,
    logits_stride,
    p_ptr,
    out_stats_ptr,
    valid_width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    p = tl.load(p_ptr + row)
    base = out_stats_ptr + row * 4
    if p >= 1.0 or valid_width <= 0:
        tl.store(base + 0, -float("inf"))
        tl.store(base + 1, 0.0)
        tl.store(base + 2, float("inf"))
        tl.store(base + 3, 0.0)
        return
    row_ptr = logits_ptr + row * logits_stride
    offs = tl.arange(0, BLOCK)
    m = -float("inf")
    exp_sum = 0.0
    mn = float("inf")
    cnt = tl.zeros((), dtype=tl.float32)
    for start in range(0, valid_width, BLOCK):
        mask = start + offs < valid_width
        x = tl.load(row_ptr + start + offs, mask=mask, other=-float("inf"))
        finite = (x > -float("inf")) & mask
        nm = tl.maximum(m, tl.max(x))
        rescale = tl.where(m == -float("inf"), 0.0, tl.exp(m - nm))
        e = tl.where(finite, tl.exp(x - nm), 0.0)
        exp_sum = exp_sum * rescale + tl.sum(e)
        m = nm
        mn = tl.minimum(mn, tl.min(tl.where(finite, x, float("inf"))))
        cnt += tl.sum(finite.to(tl.float32))
    tl.store(base + 0, m)
    tl.store(base + 1, exp_sum)
    tl.store(base + 2, mn)
    tl.store(base + 3, cnt)


@triton.jit
def _reduce_row_stats(
    gathered_stats_ptr, rank_stride, row, tp_size, PADDED_TP: tl.constexpr
):
    ranks = tl.arange(0, PADDED_TP)
    rmask = ranks < tp_size
    base = gathered_stats_ptr + ranks * rank_stride + row * 4
    m_s = tl.load(base + 0, mask=rmask, other=-float("inf"))
    exp_s = tl.load(base + 1, mask=rmask, other=0.0)
    mn_s = tl.load(base + 2, mask=rmask, other=float("inf"))
    c_s = tl.load(base + 3, mask=rmask, other=0.0)
    max_val = tl.max(m_s)
    w = tl.where(m_s == -float("inf"), 0.0, tl.exp(m_s - max_val))
    return max_val, tl.sum(exp_s * w), tl.min(mn_s), tl.sum(c_s)


@triton.jit
def _geo_ladder(lo, hi, F: tl.constexpr):
    fidx = tl.arange(0, F).to(tl.float32)
    return lo * tl.exp(tl.log(hi / lo) * (fidx + 1.0) / (F + 1.0))


@triton.jit
def _solve_topp_fast_candidates_kernel(
    gathered_cands_ptr,
    cand_rank_stride,
    cand_row_stride,
    cand_item_stride,
    gathered_stats_ptr,
    stats_rank_stride,
    p_ptr,
    out_done_ptr,
    out_cutoff_val_ptr,
    out_cutoff_gid_ptr,
    out_hi_prob_ptr,
    tp_size,
    c,
    PADDED_N: tl.constexpr,
    PADDED_TP: tl.constexpr,
):
    """Attempt exact top-p cutoff from the global top-C candidates.

    Marks `out_done[row] = 1` whenever the top-C probability mass covers `p`,
    so the subsequent pivot-ladder rounds exit immediately for that row.
    """
    row = tl.program_id(0).to(tl.int64)
    p_req = tl.load(p_ptr + row)
    if p_req >= 1.0:
        tl.store(out_done_ptr + row, 1)
        tl.store(out_cutoff_val_ptr + row, -float("inf"))
        tl.store(out_cutoff_gid_ptr + row, 0x7FFFFFFF)
        tl.store(out_hi_prob_ptr + row, 1.0)
        return

    max_val, z, mn, num_finite = _reduce_row_stats(
        gathered_stats_ptr, stats_rank_stride, row, tp_size, PADDED_TP
    )
    if (z <= 0.0) or (num_finite <= 1.0):
        tl.store(out_done_ptr + row, 1)
        tl.store(out_cutoff_val_ptr + row, -float("inf"))
        tl.store(out_cutoff_gid_ptr + row, 0x7FFFFFFF)
        tl.store(out_hi_prob_ptr + row, 1.0)
        return

    n_cand = tp_size * c
    pos = tl.arange(0, PADDED_N)
    valid = pos < n_cand
    r = pos // c
    j = pos % c
    base = (
        gathered_cands_ptr
        + r * cand_rank_stride
        + row * cand_row_stride
        + j * cand_item_stride
    )
    raw_val = tl.load(base, mask=valid, other=0)
    gid = tl.load(base + 1, mask=valid, other=0)
    val = raw_val.to(tl.float32, bitcast=True)
    val = tl.where(valid & (val == val), val, -float("inf"))

    ordered = f32_to_ordered_u32(val)
    inv_gid = 0xFFFFFFFF - gid.to(tl.uint32)
    u64 = tl.where(
        valid,
        (ordered.to(tl.uint64) << 32) | inv_gid.to(tl.uint64),
        tl.full([], 0, tl.uint64),
    )
    key = (u64 ^ tl.full([], 0x8000000000000000, tl.uint64)).to(tl.int64, bitcast=True)
    sorted_key = tl.sort(key, descending=True)
    sorted_u64 = sorted_key.to(tl.uint64, bitcast=True) ^ tl.full(
        [], 0x8000000000000000, tl.uint64
    )
    sorted_val = ordered_u32_to_f32((sorted_u64 >> 32).to(tl.uint32))
    sorted_gid = (0xFFFFFFFF - (sorted_u64 & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)

    # Only the top-C global entries are guaranteed exact (since each shard sent C).
    in_c = (pos < c) & (sorted_val > -float("inf"))
    probs = tl.where(in_c, tl.exp(sorted_val - max_val) / z, 0.0)
    mass_c = tl.sum(probs)
    if mass_c >= p_req:
        cum = tl.cumsum(probs)
        prev_cum = cum - probs
        keep = in_c & ((pos == 0) | (prev_cum < p_req))
        last_idx = tl.maximum(tl.sum(keep.to(tl.int32)) - 1, 0)
        tl.store(out_done_ptr + row, 1)
        tl.store(
            out_cutoff_val_ptr + row, tl.sum(tl.where(pos == last_idx, sorted_val, 0.0))
        )
        tl.store(
            out_cutoff_gid_ptr + row, tl.sum(tl.where(pos == last_idx, sorted_gid, 0))
        )
        tl.store(out_hi_prob_ptr + row, 1.0 / z)
    else:
        # C-th probability upper-bounds the true cutoff for the ladder fallback.
        c_last = tl.maximum(c - 1, 0)
        c_prob = tl.sum(tl.where(pos == c_last, probs, 0.0))
        hi_prob = tl.where(c_prob > 0.0, c_prob, 1.0 / z)
        tl.store(out_done_ptr + row, 0)
        tl.store(out_cutoff_val_ptr + row, -float("inf"))
        tl.store(out_cutoff_gid_ptr + row, 0x7FFFFFFF)
        tl.store(out_hi_prob_ptr + row, hi_prob)


@triton.jit
def _combine_round(
    round_parts_ptr,
    rank_stride,
    row_stride,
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
    PADDED_TP: tl.constexpr,
    F: tl.constexpr,
    IS_LAST: tl.constexpr,
):
    fidx = tl.arange(0, F)
    ranks = tl.arange(0, PADDED_TP)
    rmask = (ranks < tp_size)[:, None]
    offs = ranks[:, None] * rank_stride + row * row_stride + fidx[None, :] * 3
    mass_s = tl.load(round_parts_ptr + offs + 0, mask=rmask, other=0.0)
    minl_s = tl.load(round_parts_ptr + offs + 1, mask=rmask, other=float("inf"))
    nmin_s = tl.load(round_parts_ptr + offs + 2, mask=rmask, other=0.0)

    mass = tl.sum(mass_s, axis=0)
    gmin = tl.min(minl_s, axis=0)
    nmin = tl.sum(tl.where(tl.abs(minl_s - gmin[None, :]) < 1e-9, nmin_s, 0.0), axis=0)
    pivs = _geo_ladder(lo, hi, F)

    ok = (mass >= p) & (mass - gmin * nmin < p)
    ok_idx = tl.max(tl.where(ok, fidx, -1).to(tl.float32))
    ge = mass >= p
    ge_idx = tl.max(tl.where(ge, fidx, -1).to(tl.float32))

    best_sel = -1.0
    if ge_idx >= 0:
        bmask = fidx == ge_idx.to(tl.int32)
        bp = tl.sum(tl.where(bmask, pivs, 0.0))
        if bp > best:
            best = bp
            best_mass = tl.sum(tl.where(bmask, mass, 0.0))
            best_minl = tl.sum(tl.where(bmask, gmin, 0.0))
            best_nmin = tl.sum(tl.where(bmask, nmin, 0.0))
            best_sel = ge_idx

    done, nomask, pivot, sel_mass = 0.0, 0.0, 0.0, 0.0
    dup, numdup, numkeep, sel_fidx = 1.0, 1.0, 1.0, -1.0
    if ok_idx >= 0:
        bmask = fidx == ok_idx.to(tl.int32)
        pivot = tl.sum(tl.where(bmask, pivs, 0.0))
        sel_mass = tl.sum(tl.where(bmask, mass, 0.0))
        dup = tl.sum(tl.where(bmask, gmin, 0.0))
        numdup = tl.sum(tl.where(bmask, nmin, 0.0))
        sel_fidx = ok_idx
        done = 1.0
    else:
        new_lo = tl.maximum(lo, tl.max(tl.where(ge, pivs, -float("inf"))))
        new_hi = tl.minimum(hi, tl.min(tl.where(~ge, pivs, float("inf"))))
        if IS_LAST or not (new_hi > new_lo * (1.0 + 1e-7)):
            if best > 0.0:
                pivot, sel_mass, dup, numdup = best, best_mass, best_minl, best_nmin
            else:
                nomask = 1.0
            done = 1.0
        lo, hi = new_lo, new_hi
    if (done != 0.0) and (nomask == 0.0):
        nomask = tl.where(pivot * z >= 1.0, 1.0, 0.0)
        numkeep = numdup - tl.cast(tl.maximum(sel_mass - p, 0.0) / dup, tl.uint32).to(
            tl.float32
        )
        numkeep = tl.minimum(tl.maximum(numkeep, 1.0), numdup)
    return (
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
    )
