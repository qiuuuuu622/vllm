# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact 4-pass 256-bin IEEE-754 radix top-k for large k across TP shards."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo, all_gather_rank_major


@triton.jit
def f32_to_ordered_u32(x):
    x_norm = tl.where(x == 0.0, 0.0, x)
    u = x_norm.to(tl.uint32, bitcast=True)
    return tl.where((u & 0x80000000) != 0, ~u, u ^ 0x80000000)


@triton.jit
def ordered_u32_to_f32(ordered):
    u = tl.where((ordered & 0x80000000) != 0, ordered ^ 0x80000000, ~ordered)
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _radix_hist_kernel(
    logits_ptr,
    logits_stride,
    prefix_ptr,
    active_ptr,
    out_hist_ptr,
    valid_width,
    SHIFT: tl.constexpr,
    PREFIX_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    bins_idx = tl.arange(0, 256)
    if tl.load(active_ptr + row) == 0:
        tl.store(out_hist_ptr + row * 256 + bins_idx, 0)
        return
    prefix = tl.load(prefix_ptr + row).to(tl.uint32, bitcast=True)
    hist = tl.zeros([256], dtype=tl.int32)
    row_ptr = logits_ptr + row * logits_stride
    offs = tl.arange(0, BLOCK)
    for start in range(0, valid_width, BLOCK):
        mask = start + offs < valid_width
        x = tl.load(row_ptr + start + offs, mask=mask, other=-float("inf"))
        fin = mask & (x > -float("inf")) & (x == x)
        ordered = f32_to_ordered_u32(x)
        match = fin if PREFIX_MASK == 0 else (fin & ((ordered & PREFIX_MASK) == prefix))
        b = ((ordered >> SHIFT) & 0xFF).to(tl.int32)
        hist += tl.histogram(b, 256, mask=match)
    tl.store(out_hist_ptr + row * 256 + bins_idx, hist)


@triton.jit
def _radix_advance_kernel(
    gathered_hist_ptr,
    rank_stride,
    k_ptr,
    prefix_ptr,
    rem_k_ptr,
    active_ptr,
    local_dup_keep_ptr,
    tp_rank,
    tp_size,
    SHIFT: tl.constexpr,
    IS_FIRST: tl.constexpr,
    IS_LAST: tl.constexpr,
    PADDED_TP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(active_ptr + row) == 0:
        return
    bins = tl.arange(0, 256)
    ranks = tl.arange(0, PADDED_TP)
    rmask = (ranks < tp_size)[:, None]
    h_s = tl.load(
        gathered_hist_ptr + ranks[:, None] * rank_stride + row * 256 + bins[None, :],
        mask=rmask,
        other=0,
    )
    g_hist = tl.sum(h_s, axis=0)
    total = tl.sum(g_hist)
    rem_k = tl.load(k_ptr + row) if IS_FIRST else tl.load(rem_k_ptr + row)
    if IS_FIRST and (rem_k >= total or total == 0):
        tl.store(active_ptr + row, 0)
        return

    cum_asc = tl.cumsum(g_hist)
    above = total - cum_asc
    ge = above + g_hist
    chosen = tl.max(tl.where(ge >= rem_k, bins, 0))
    above_chosen = tl.sum(tl.where(bins == chosen, above, 0))
    new_rem = rem_k - above_chosen
    old_prefix = (
        tl.full([], 0, tl.uint32)
        if IS_FIRST
        else tl.load(prefix_ptr + row).to(tl.uint32, bitcast=True)
    )
    new_prefix = old_prefix | (chosen.to(tl.uint32) << SHIFT)
    tl.store(prefix_ptr + row, new_prefix.to(tl.int32, bitcast=True))
    tl.store(rem_k_ptr + row, new_rem)
    if IS_LAST:
        prev_cnt = tl.sum(
            tl.load(
                gathered_hist_ptr + ranks * rank_stride + row * 256 + chosen,
                mask=ranks < tp_rank,
                other=0,
            )
        )
        tl.store(local_dup_keep_ptr + row, tl.maximum(new_rem - prev_cnt, 0))


@triton.jit
def _radix_mask_kernel(
    logits_ptr,
    logits_stride,
    prefix_ptr,
    active_ptr,
    local_dup_keep_ptr,
    valid_width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(active_ptr + row) == 0 or valid_width <= 0:
        return
    cutoff = tl.load(prefix_ptr + row).to(tl.uint32, bitcast=True)
    dup_budget = tl.load(local_dup_keep_ptr + row)
    row_ptr = logits_ptr + row * logits_stride
    offs = tl.arange(0, BLOCK)
    seen_dups = 0
    for start in range(0, valid_width, BLOCK):
        mask = start + offs < valid_width
        x = tl.load(row_ptr + start + offs, mask=mask, other=-float("inf"))
        fin = mask & (x > -float("inf")) & (x == x)
        ordered = f32_to_ordered_u32(x)
        gt = fin & (ordered > cutoff)
        eq = fin & (ordered == cutoff)
        cum_eq = tl.cumsum(eq.to(tl.int32)) + seen_dups
        keep = gt | (eq & (cum_eq <= dup_budget))
        seen_dups += tl.sum(eq.to(tl.int32))
        tl.store(row_ptr + start + offs, tl.where(keep, x, -float("inf")), mask=mask)


def apply_large_topk_radix(
    local_logits: torch.Tensor,
    top_k: torch.Tensor,
    shard_info: VocabShardInfo,
) -> None:
    """Apply exact vocab-sharded top-k for arbitrary k via 4-pass 256-bin radix."""
    num_rows = local_logits.shape[0]
    device = local_logits.device
    k_i32 = top_k.to(torch.int32).contiguous()
    active = (k_i32 < shard_info.org_vocab_size).to(torch.int32)
    prefix = torch.zeros(num_rows, dtype=torch.int32, device=device)
    rem_k = k_i32.clone()
    local_dup_keep = torch.zeros(num_rows, dtype=torch.int32, device=device)
    local_hist = torch.empty((num_rows, 256), dtype=torch.int32, device=device)
    padded_tp = triton.next_power_of_2(shard_info.tp_size)

    for b in range(4):
        shift = 24 - 8 * b
        prefix_mask = 0 if b == 0 else ((0xFFFFFFFF << (32 - 8 * b)) & 0xFFFFFFFF)
        _radix_hist_kernel[(num_rows,)](
            local_logits,
            local_logits.stride(0),
            prefix,
            active,
            local_hist,
            shard_info.valid_width,
            SHIFT=shift,
            PREFIX_MASK=prefix_mask,
            BLOCK=2048,
            num_warps=8,
        )
        gathered_hist = all_gather_rank_major(local_hist)
        _radix_advance_kernel[(num_rows,)](
            gathered_hist,
            gathered_hist.stride(0),
            k_i32,
            prefix,
            rem_k,
            active,
            local_dup_keep,
            shard_info.tp_rank,
            shard_info.tp_size,
            SHIFT=shift,
            IS_FIRST=(b == 0),
            IS_LAST=(b == 3),
            PADDED_TP=padded_tp,
            num_warps=4,
        )

    _radix_mask_kernel[(num_rows,)](
        local_logits,
        local_logits.stride(0),
        prefix,
        active,
        local_dup_keep,
        shard_info.valid_width,
        BLOCK=8192,
        num_warps=8,
    )
