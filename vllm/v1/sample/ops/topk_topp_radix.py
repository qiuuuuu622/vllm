# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified radix-histogram Top-K and Top-P Triton kernels.

Replaces heuristic Gaussian truncation and large per-SM outlier buffers with
an exact, CUDA-graph-safe histogram pipeline:
  1. `hist`: 4096-bin histogram over `[-31.984375, +31.984375]` (0.015625
     width + end overflow/underflow bins) and online softmax `(max, Z)` when
     needed, split across `S` CTAs per row for small batches (`M <= 64`) and
     `S = 1` for larger batches.
  2. `combine`: reduces partial histograms and derives exact sandwich bounds
     `[b_hi, b_lo]` and per-slice candidate prefix offsets.
  3. `mask`: single streaming pass masking dropped bins and gathering at most
     4096 candidate `(value, index)` pairs in ascending token index order.
  4. `finalize`: resolves exact uint32 cutoff and index-ordered tie budget in
     registers and scatters `MASK_VALUE` to dropped candidates.
  5. `wide`: exact 1-ULP sub-histogram refinement for rows with > 4096
     candidates (instant early exit for normal LLM distributions).
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import (
    WarmupChoices,
    WarmupIntRange,
    _when,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.platform_utils import num_compute_units

_NBINS = 4096
_CAND_CAP = 4096
_SMALL_VOCAB_MAX = 2048
_RADIX_SPLIT_MAX_BATCH = 64
_RADIX_MAX_SPLITS = 16
_RADIX_MIN_SLICE = 8192
_MAX_CHUNK_ROWS = 256

# Row execution modes stored in PLAN_I[row, 0].
_MODE_NOOP = 0
_MODE_ARGMAX = 1
_MODE_THRESH_BIN = 2
_MODE_TOPK_CAND = 3
_MODE_TOPK_TOPP_CAND = 4
_MODE_TOPP_CAND_NOZ = 5
_MODE_TOPP_CAND = 6
_MODE_WIDE_TOPK = 7
_MODE_WIDE_TOPP = 8
_MODE_WIDE_TOPK_TOPP = 9

_RADIX_WS_CACHE: dict[torch.device, dict[str, Any]] = {}


def is_radix_topk_topp_supported(logits: torch.Tensor) -> bool:
    """Whether the CUDA Triton radix-histogram pipeline can run on `logits`."""
    return (
        logits.device.type == "cuda"
        and logits.dtype == torch.float32
        and hasattr(tl, "histogram")
    )


def reset_radix_buffer_cache() -> None:
    _RADIX_WS_CACHE.clear()


def _radix_split_count(batch_size: int, vocab_size: int, num_sm: int) -> int:
    if vocab_size <= _SMALL_VOCAB_MAX or batch_size > _RADIX_SPLIT_MAX_BATCH:
        return 1
    splits = 1
    while (
        splits < _RADIX_MAX_SPLITS
        and splits * 2 * batch_size <= num_sm * 2
        and vocab_size >= splits * 2 * _RADIX_MIN_SLICE
    ):
        splits *= 2
    return splits


@triton.jit
def _f32_to_ordered_u32(x):
    bits = x.to(tl.int32, bitcast=True)
    bits = tl.where(bits == -2147483648, 0, bits)
    flip = (bits >> 31) | (-2147483648)
    return (bits ^ flip).to(tl.uint32, bitcast=True)


@triton.jit
def _ordered_u32_to_f32(u):
    u_i = u.to(tl.int32, bitcast=True)
    unflip = (~(u_i >> 31)) | (-2147483648)
    return (u_i ^ unflip).to(tl.float32, bitcast=True)


@triton.jit
def _x_to_bin(x):
    """Monotonically map finite float32 `x` to a descending bin in [0, 4095].

    Bins 1..4094 partition [-31.984375, +31.984375) with exact 0.015625 width;
    bin 0 collects x >= 31.984375 and bin 4095 collects x < -31.984375.
    """
    scaled = (31.984375 - x) * 64.0
    inner = tl.minimum(tl.maximum(1 + tl.floor(scaled).to(tl.int32), 1), 4094)
    return tl.where(x >= 31.984375, 0, tl.where(x < -31.984375, 4095, inner))


@triton.jit
def _solve_topk_in_regs(cand_u, valid_mask, need_k):
    """Exact index-ordered top-k keep mask over a register vector."""
    u32_zero = tl.full((), 0, tl.uint32)
    u32_max = tl.full((), -1, tl.int32).to(tl.uint32, bitcast=True)
    lo = tl.min(tl.where(valid_mask, cand_u, u32_max))
    hi = tl.max(tl.where(valid_mask, cand_u, u32_zero))
    for _ in range(32):
        if lo < hi:
            mid = lo + ((hi - lo) >> 1) + tl.full((), 1, tl.uint32)
            cnt_ge = tl.sum((valid_mask & (cand_u >= mid)).to(tl.int32))
            if cnt_ge >= need_k:
                lo = mid
            else:
                hi = mid - tl.full((), 1, tl.uint32)
    cut_u = lo
    gt_mask = valid_mask & (cand_u > cut_u)
    cnt_gt = tl.sum(gt_mask.to(tl.int32))
    dup_keep = need_k - cnt_gt
    eq_mask = valid_mask & (cand_u == cut_u)
    eq_rank = tl.cumsum(eq_mask.to(tl.int32), axis=0)
    return gt_mask | (eq_mask & (eq_rank <= dup_keep))


@triton.jit
def _solve_topp_in_regs(cand_u, cand_w, valid_mask, mass_need, has_above):
    """Exact index-ordered top-p keep mask over a register vector."""
    total_w = tl.sum(tl.where(valid_mask, cand_w, 0.0))
    if mass_need <= 0.0:
        if has_above:
            return valid_mask & (~valid_mask)
        u32_zero = tl.full((), 0, tl.uint32)
        max_u = tl.max(tl.where(valid_mask, cand_u, u32_zero))
        is_max = valid_mask & (cand_u == max_u)
        return is_max & (tl.cumsum(is_max.to(tl.int32), axis=0) == 1)
    if total_w <= mass_need:
        return valid_mask

    u32_zero = tl.full((), 0, tl.uint32)
    u32_max = tl.full((), -1, tl.int32).to(tl.uint32, bitcast=True)
    lo = tl.min(tl.where(valid_mask, cand_u, u32_max))
    hi = tl.max(tl.where(valid_mask, cand_u, u32_zero))
    for _ in range(32):
        if lo < hi:
            mid = lo + ((hi - lo) >> 1) + tl.full((), 1, tl.uint32)
            mass_ge = tl.sum(tl.where(valid_mask & (cand_u >= mid), cand_w, 0.0))
            if mass_ge >= mass_need:
                lo = mid
            else:
                hi = mid - tl.full((), 1, tl.uint32)
    cut_u = lo
    gt_mask = valid_mask & (cand_u > cut_u)
    mass_gt = tl.sum(tl.where(gt_mask, cand_w, 0.0))
    rem = mass_need - mass_gt
    eq_mask = valid_mask & (cand_u == cut_u)
    eq_w = tl.where(eq_mask, cand_w, 0.0)
    eq_prev = tl.cumsum(eq_w, axis=0) - eq_w
    keep_eq = eq_mask & (eq_prev < rem)
    keep = gt_mask | keep_eq
    if (not has_above) & (tl.sum(keep.to(tl.int32)) == 0):
        keep = eq_mask & (tl.cumsum(eq_mask.to(tl.int32), axis=0) == 1)
    return keep


@triton.jit
def _compute_plan_from_hist(
    hist,
    min_val,
    max_val,
    z_full,
    n_fin,
    k_val,
    p_val,
    TOPK_ENABLED: tl.constexpr,
    TOPP_ENABLED: tl.constexpr,
    HAS_Z_FULL: tl.constexpr,
):
    """Derive per-row execution mode and exact sandwich bin bounds."""
    b_arange = tl.arange(0, 4096)
    has_k = TOPK_ENABLED & (k_val > 0) & (k_val < n_fin)
    has_p = TOPP_ENABLED & (p_val < 1.0)

    mode = tl.full((), 0, tl.int32)
    b_hi = tl.full((), 0, tl.int32)
    b_lo = tl.full((), 4095, tl.int32)
    aux_i = tl.full((), 0, tl.int32)

    if (n_fin > 0) & (has_k | has_p):
        if has_k & (k_val == 1):
            mode = tl.full((), 1, tl.int32)
        elif has_k:
            if has_p & (p_val <= 0.0):
                mode = tl.full((), 1, tl.int32)
            else:
                cum_cnt = tl.cumsum(hist, axis=0)
                b_k = tl.min(tl.where(cum_cnt >= k_val, b_arange, 4095))
                cnt_bk = tl.sum(tl.where(b_arange == b_k, hist, 0))
                cum_bk = tl.sum(tl.where(b_arange == b_k, cum_cnt, 0))
                k_above = cum_bk - cnt_bk
                if not has_p:
                    b_hi = b_k
                    b_lo = b_k
                    aux_i = k_val - k_above
                    if cum_bk == k_val:
                        mode = tl.full((), 2, tl.int32)
                    elif cnt_bk <= 4096:
                        mode = tl.full((), 3, tl.int32)
                    else:
                        mode = tl.full((), 7, tl.int32)
                else:
                    if cum_bk <= 4096:
                        mode = tl.full((), 4, tl.int32)
                        b_hi = tl.full((), 0, tl.int32)
                        b_lo = b_k
                        aux_i = k_val
                    else:
                        mode = tl.full((), 9, tl.int32)
                        b_hi = b_k
                        b_lo = b_k
                        aux_i = k_val - k_above
        else:
            if p_val <= 0.0:
                mode = tl.full((), 1, tl.int32)
            elif HAS_Z_FULL:
                if p_val * z_full <= 1.0:
                    mode = tl.full((), 1, tl.int32)
                else:
                    bf = b_arange.to(tl.float32)
                    raw_lb = tl.where(
                        b_arange == 0,
                        31.984375,
                        tl.where(b_arange == 4095, min_val, 31.984375 - bf * 0.015625),
                    )
                    raw_ub = tl.where(
                        b_arange == 0,
                        max_val,
                        tl.where(
                            b_arange == 4095,
                            -31.984375,
                            31.984375 - (bf - 1.0) * 0.015625,
                        ),
                    )
                    lb = tl.maximum(tl.minimum(raw_lb - 1e-5, max_val), min_val)
                    ub = tl.minimum(tl.maximum(raw_ub + 1e-5, min_val), max_val)
                    hf = hist.to(tl.float32)
                    e_hi = tl.where(hist > 0, hf * tl.exp(ub - max_val), 0.0)
                    e_lo = tl.where(hist > 0, hf * tl.exp(lb - max_val), 0.0)
                    target = p_val * z_full
                    rem_target = (1.0 - p_val) * z_full
                    cum_hi = tl.cumsum(e_hi, axis=0)
                    cum_lo = tl.cumsum(e_lo, axis=0)
                    tail_hi_strict = tl.cumsum(e_hi, axis=0, reverse=True) - e_hi
                    b_hi = tl.min(tl.where(cum_hi >= target * 0.999999, b_arange, 4095))
                    b_lo = tl.min(
                        tl.where(
                            (cum_lo >= target * 1.000001)
                            | (tail_hi_strict <= rem_target * 0.999999),
                            b_arange,
                            4095,
                        )
                    )
                    b_lo = tl.maximum(b_lo, b_hi)
                    cand_n = tl.sum(
                        tl.where((b_arange >= b_hi) & (b_arange <= b_lo), hist, 0)
                    )
                    if cand_n == 1:
                        # Strictly below target before b_hi and >= target through
                        # b_lo, so the unique candidate in [b_hi, b_lo] must survive.
                        mode = tl.full((), 2, tl.int32)
                        aux_i = cand_n
                    elif cand_n <= 4096:
                        mode = tl.full((), 6, tl.int32)
                        aux_i = cand_n
                    else:
                        mode = tl.full((), 8, tl.int32)
                        aux_i = cand_n
            else:
                if n_fin <= 4096:
                    mode = tl.full((), 5, tl.int32)
                    b_hi = tl.full((), 0, tl.int32)
                    b_lo = tl.full((), 4095, tl.int32)
                    aux_i = n_fin
                else:
                    mode = tl.full((), 8, tl.int32)
                    b_hi = tl.full((), 0, tl.int32)
                    b_lo = tl.full((), 4095, tl.int32)
                    aux_i = n_fin

    return mode, b_hi, b_lo, aux_i


@triton.jit(do_not_specialize_on_alignment=["BATCH_SIZE"])
def _radix_small_vocab_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    K,
    P,
    BATCH_SIZE,
    VOCAB_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
    TOPK_ENABLED: tl.constexpr,
    TOPP_ENABLED: tl.constexpr,
):
    """Single-kernel register-resident exact top-k/top-p for vocab <= 2048."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    mask_v = offs < VOCAB_SIZE

    for row in range(pid, BATCH_SIZE, num_progs):
        row_i64 = row.to(tl.int64)  # type: ignore[attr-defined]
        row_ptr = LOGITS + row_i64 * LOGITS_STRIDE_0
        x = tl.load(row_ptr + offs, mask=mask_v, other=-float("inf"))
        fin = mask_v & (x > -float("inf")) & (x < float("inf"))
        n_fin = tl.sum(fin.to(tl.int32))
        k_val = tl.load(K + row).to(tl.int32) if TOPK_ENABLED else VOCAB_SIZE
        p_val = tl.load(P + row).to(tl.float32) if TOPP_ENABLED else 1.0
        has_k = TOPK_ENABLED & (k_val > 0) & (k_val < n_fin)
        has_p = TOPP_ENABLED & (p_val < 1.0)

        if (n_fin > 0) & (has_k | has_p):
            u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
            keep = fin
            if has_k:
                keep = _solve_topk_in_regs(u, keep, k_val)
            if has_p:
                max_v = tl.max(tl.where(keep, x, -float("inf")))
                w = tl.where(keep, tl.exp(tl.where(keep, x - max_v, -100.0)), 0.0)
                z = tl.sum(w)
                keep = _solve_topp_in_regs(u, w, keep, p_val * z, False)
            tl.store(row_ptr + offs, tl.where(keep, x, MASK_VALUE), mask=mask_v)


@triton.jit
def _radix_hist_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    PART_HIST,
    PART_STATS_F,
    PART_STATS_I,
    VOCAB_SIZE: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPUTE_Z: tl.constexpr,
):
    """Pass 1: lean 4096-bin histogram + online softmax over 1/S of a row."""
    row = tl.program_id(0)
    slice_id = tl.program_id(1)
    if S == 1:
        start = 0
        end = VOCAB_SIZE
    else:
        slice_len = (VOCAB_SIZE + S - 1) // S
        start = slice_id * slice_len
        end = tl.minimum(start + slice_len, VOCAB_SIZE)
    row_ptr = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
    offs0 = tl.arange(0, BLOCK)

    hist = tl.zeros((4096,), dtype=tl.int32)
    min_val = tl.full((), float("inf"), tl.float32)
    max_val = tl.full((), -float("inf"), tl.float32)
    z_part = tl.full((), 0.0, tl.float32)
    n_fin = tl.full((), 0, tl.int32)
    argmax_idx = tl.full((), VOCAB_SIZE, tl.int32)

    for i in range(start, end, BLOCK):
        offs = i + offs0
        mask_n = offs < end
        x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
        fin = mask_n & (x > -float("inf")) & (x < float("inf"))
        cnt = tl.sum(fin.to(tl.int32))
        if cnt > 0:
            n_fin += cnt
            inv_b = tl.where(fin, _x_to_bin(tl.where(fin, x, 0.0)), 0)
            hist += tl.histogram(inv_b, 4096, mask=fin)
            min_val = tl.minimum(min_val, tl.min(tl.where(fin, x, float("inf"))))
            tile_max = tl.max(tl.where(fin, x, -float("inf")))
            tile_arg = tl.min(tl.where(fin & (x == tile_max), offs, VOCAB_SIZE))
            if tile_max > max_val:
                if COMPUTE_Z:
                    z_part = z_part * tl.exp(max_val - tile_max)
                max_val = tile_max
                argmax_idx = tile_arg
            elif tile_max == max_val:
                argmax_idx = tl.minimum(argmax_idx, tile_arg)
            if COMPUTE_Z:
                z_part += tl.sum(
                    tl.where(fin, tl.exp(tl.where(fin, x - max_val, -100.0)), 0.0)
                )

    slot = row * S + slice_id
    b_offs = tl.arange(0, 4096)
    tl.store(PART_HIST + slot.to(tl.int64) * 4096 + b_offs, hist)
    pf = PART_STATS_F + slot * 3
    pi = PART_STATS_I + slot * 2
    tl.store(pf + 0, min_val)
    tl.store(pf + 1, max_val)
    tl.store(pf + 2, z_part)
    tl.store(pi + 0, n_fin)
    tl.store(pi + 1, argmax_idx)


@triton.jit
def _radix_combine_kernel(
    PART_HIST,
    PART_STATS_F,
    PART_STATS_I,
    K,
    P,
    PLAN_F,
    PLAN_I,
    CAND_OFFS,
    VOCAB_SIZE: tl.constexpr,
    S: tl.constexpr,
    TOPK_ENABLED: tl.constexpr,
    TOPP_ENABLED: tl.constexpr,
    COMPUTE_Z: tl.constexpr,
):
    """Reduce S partial histograms -> per-row plan and slice candidate offsets."""
    row = tl.program_id(0)
    b_offs = tl.arange(0, 4096)

    if S == 1:
        hist = tl.load(PART_HIST + row.to(tl.int64) * 4096 + b_offs)
        pf = PART_STATS_F + row * 3
        pi = PART_STATS_I + row * 2
        min_val = tl.load(pf + 0)
        max_val = tl.load(pf + 1)
        z_full = tl.load(pf + 2) if COMPUTE_Z else tl.full((), 0.0, tl.float32)
        n_fin = tl.load(pi + 0)
        argmax_idx = tl.load(pi + 1)
    else:
        hist = tl.zeros((4096,), dtype=tl.int32)
        min_val = tl.full((), float("inf"), tl.float32)
        max_val = tl.full((), -float("inf"), tl.float32)
        n_fin = tl.full((), 0, tl.int32)
        argmax_idx = tl.full((), VOCAB_SIZE, tl.int32)

        for s in tl.static_range(S):
            slot = row * S + s
            hist += tl.load(PART_HIST + slot.to(tl.int64) * 4096 + b_offs)
            pi = PART_STATS_I + slot * 2
            nf_s = tl.load(pi + 0)
            if nf_s > 0:
                n_fin += nf_s
                pf = PART_STATS_F + slot * 3
                min_s = tl.load(pf + 0)
                m_s = tl.load(pf + 1)
                arg_s = tl.load(pi + 1)
                min_val = tl.minimum(min_val, min_s)
                if m_s > max_val:
                    max_val = m_s
                    argmax_idx = arg_s
                elif m_s == max_val:
                    argmax_idx = tl.minimum(argmax_idx, arg_s)

        z_full = tl.full((), 0.0, tl.float32)
        if COMPUTE_Z & (n_fin > 0):
            for s in tl.static_range(S):
                slot = row * S + s
                nf_s = tl.load(PART_STATS_I + slot * 2 + 0)
                if nf_s > 0:
                    pf = PART_STATS_F + slot * 3
                    m_s = tl.load(pf + 1)
                    z_s = tl.load(pf + 2)
                    z_full += z_s * tl.exp(m_s - max_val)

    k_val = tl.load(K + row).to(tl.int32) if TOPK_ENABLED else VOCAB_SIZE
    p_val = tl.load(P + row).to(tl.float32) if TOPP_ENABLED else 1.0
    mode, b_hi, b_lo, aux_i = _compute_plan_from_hist(
        hist,
        min_val,
        max_val,
        z_full,
        n_fin,
        k_val,
        p_val,
        TOPK_ENABLED=TOPK_ENABLED,
        TOPP_ENABLED=TOPP_ENABLED,
        HAS_Z_FULL=COMPUTE_Z,
    )

    pf_out = PLAN_F + row * 4
    pi_out = PLAN_I + row * 8
    tl.store(pf_out + 0, max_val)
    tl.store(pf_out + 1, z_full)
    tl.store(pf_out + 2, p_val)
    tl.store(pf_out + 3, min_val)
    tl.store(pi_out + 0, mode)
    tl.store(pi_out + 1, b_hi)
    tl.store(pi_out + 2, b_lo)
    tl.store(pi_out + 3, aux_i)
    tl.store(pi_out + 4, argmax_idx)
    tl.store(pi_out + 5, 0)
    tl.store(pi_out + 6, 0)
    tl.store(pi_out + 7, 0)

    if (mode >= 3) & (mode <= 6):
        band_m = (b_offs >= b_hi) & (b_offs <= b_lo)
        if S == 1:
            tl.store(CAND_OFFS + row, 0)
            tl.store(pi_out + 7, tl.sum(tl.where(band_m, hist, 0)))
        else:
            running = tl.full((), 0, tl.int32)
            for s in tl.static_range(S):
                slot = row * S + s
                tl.store(CAND_OFFS + slot, running)
                h_s = tl.load(PART_HIST + slot.to(tl.int64) * 4096 + b_offs)
                running += tl.sum(tl.where(band_m, h_s, 0))
            tl.store(pi_out + 7, running)


@triton.jit
def _radix_mask_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    PLAN_F,
    PLAN_I,
    CAND_OFFS,
    CAND_VAL,
    CAND_IDX,
    PART_MASS,
    PART_HAS_ABOVE,
    VOCAB_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pass 2: streaming coarse mask + in-order candidate gather."""
    row = tl.program_id(0)
    slice_id = tl.program_id(1)
    pi = PLAN_I + row * 8
    mode = tl.load(pi + 0)
    if (mode == 0) | (mode >= 7):
        return

    if S == 1:
        start = 0
        end = VOCAB_SIZE
    else:
        slice_len = (VOCAB_SIZE + S - 1) // S
        start = slice_id * slice_len
        end = tl.minimum(start + slice_len, VOCAB_SIZE)
    row_ptr = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
    offs0 = tl.arange(0, BLOCK)

    if mode == 1:
        argmax_idx = tl.load(pi + 4)
        for i in range(start, end, BLOCK):
            offs = i + offs0
            mask_n = offs < end
            x = tl.load(row_ptr + offs, mask=mask_n, other=MASK_VALUE)
            tl.store(
                row_ptr + offs,
                tl.where(offs == argmax_idx, x, MASK_VALUE),
                mask=mask_n,
            )
    elif mode == 2:
        b_lo = tl.load(pi + 2)
        for i in range(start, end, BLOCK):
            offs = i + offs0
            mask_n = offs < end
            x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
            fin = mask_n & (x > -float("inf")) & (x < float("inf"))
            inv_b = _x_to_bin(tl.where(fin, x, 0.0))
            keep = fin & (inv_b <= b_lo)
            tl.store(row_ptr + offs, tl.where(keep, x, MASK_VALUE), mask=mask_n)
    else:
        max_val = tl.load(PLAN_F + row * 4 + 0)
        b_hi = tl.load(pi + 1)
        b_lo = tl.load(pi + 2)
        slot = row * S + slice_id
        cand_pos = tl.load(CAND_OFFS + slot)
        cand_v_base = CAND_VAL + row.to(tl.int64) * 4096
        cand_i_base = CAND_IDX + row.to(tl.int64) * 4096
        mass_above = tl.full((), 0.0, tl.float32)
        has_above = tl.full((), 0, tl.int32)

        for i in range(start, end, BLOCK):
            offs = i + offs0
            mask_n = offs < end
            x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
            fin = mask_n & (x > -float("inf")) & (x < float("inf"))
            inv_b = _x_to_bin(tl.where(fin, x, 0.0))
            keep_coarse = fin & (inv_b <= b_lo)
            tl.store(row_ptr + offs, tl.where(keep_coarse, x, MASK_VALUE), mask=mask_n)

            if mode == 6:
                above_m = fin & (inv_b < b_hi)
                if tl.sum(above_m.to(tl.int32)) > 0:
                    has_above = tl.full((), 1, tl.int32)
                    mass_above += tl.sum(
                        tl.where(
                            above_m,
                            tl.exp(tl.where(above_m, x - max_val, -100.0)),
                            0.0,
                        )
                    )

            is_cand = fin & (inv_b >= b_hi) & (inv_b <= b_lo)
            cnt_c = tl.sum(is_cand.to(tl.int32))
            if cnt_c > 0:
                rel_pos = tl.cumsum(is_cand.to(tl.int32), axis=0) - 1 + cand_pos
                w_mask = is_cand & (rel_pos < 4096)
                tl.store(cand_v_base + rel_pos, x, mask=w_mask)
                tl.store(cand_i_base + rel_pos, offs, mask=w_mask)
                cand_pos += cnt_c

        if mode == 6:
            tl.store(PART_MASS + slot, mass_above)
            tl.store(PART_HAS_ABOVE + slot, has_above)


@triton.jit
def _radix_finalize_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    PLAN_F,
    PLAN_I,
    CAND_VAL,
    CAND_IDX,
    PART_MASS,
    PART_HAS_ABOVE,
    MASK_VALUE: tl.constexpr,
    S: tl.constexpr,
):
    """Exact register cutoff + scattered mask of dropped candidates."""
    row = tl.program_id(0)
    pi = PLAN_I + row * 8
    mode = tl.load(pi + 0)
    if (mode < 3) | (mode > 6):
        return
    cand_n = tl.load(pi + 7)
    if cand_n <= 0:
        return

    pf = PLAN_F + row * 4
    max_val = tl.load(pf + 0)
    z_full = tl.load(pf + 1)
    p_val = tl.load(pf + 2)
    aux_i = tl.load(pi + 3)

    c_offs = tl.arange(0, 4096)
    c_mask = c_offs < cand_n
    cv = tl.load(
        CAND_VAL + row.to(tl.int64) * 4096 + c_offs, mask=c_mask, other=-float("inf")
    )
    ci = tl.load(CAND_IDX + row.to(tl.int64) * 4096 + c_offs, mask=c_mask, other=0)
    cu = _f32_to_ordered_u32(tl.where(c_mask, cv, 0.0))

    if mode == 3:
        c_keep = _solve_topk_in_regs(cu, c_mask, aux_i)
    elif mode == 4:
        c_keep = _solve_topk_in_regs(cu, c_mask, aux_i)
        cw = tl.where(c_keep, tl.exp(tl.where(c_keep, cv - max_val, -100.0)), 0.0)
        z_k = tl.sum(cw)
        c_keep = _solve_topp_in_regs(cu, cw, c_keep, p_val * z_k, False)
    elif mode == 5:
        cw = tl.where(c_mask, tl.exp(tl.where(c_mask, cv - max_val, -100.0)), 0.0)
        z_loc = tl.sum(cw)
        c_keep = _solve_topp_in_regs(cu, cw, c_mask, p_val * z_loc, False)
    else:
        if S == 1:
            mass_above = tl.load(PART_MASS + row)
            has_above = tl.load(PART_HAS_ABOVE + row)
        else:
            mass_above = tl.full((), 0.0, tl.float32)
            has_above = tl.full((), 0, tl.int32)
            for s in tl.static_range(S):
                slot = row * S + s
                mass_above += tl.load(PART_MASS + slot)
                has_above |= tl.load(PART_HAS_ABOVE + slot)
        cw = tl.where(c_mask, tl.exp(tl.where(c_mask, cv - max_val, -100.0)), 0.0)
        c_keep = _solve_topp_in_regs(
            cu, cw, c_mask, p_val * z_full - mass_above, has_above != 0
        )

    row_ptr = LOGITS + row.to(tl.int64) * LOGITS_STRIDE_0
    tl.store(row_ptr + ci, MASK_VALUE, mask=c_mask & (~c_keep))


@triton.jit
def _refine_wide_topk_exact(
    row_ptr,
    u_lo_init,
    u_hi_init,
    need_init,
    VOCAB_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact 1-ULP refinement for a wide top-k interval `[u_lo_init, u_hi_init]`."""
    offs0 = tl.arange(0, BLOCK)
    b_arange = tl.arange(0, 2048)
    u32_one = tl.full((), 1, tl.uint32)

    u_lo = u_lo_init
    u_hi = u_hi_init
    need = need_init
    done = tl.full((), 0, tl.int32)
    exact_bin = tl.full((), 0, tl.int32)

    for _ in range(4):
        if done == 0:
            span = u_hi - u_lo
            if span == 0:
                done = tl.full((), 1, tl.int32)
            else:
                width = (span >> 11) + u32_one
                sub_h = tl.zeros((2048,), dtype=tl.int32)
                for i in range(0, VOCAB_SIZE, BLOCK):
                    offs = i + offs0
                    mask_n = offs < VOCAB_SIZE
                    x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
                    fin = mask_n & (x > -float("inf")) & (x < float("inf"))
                    u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
                    in_b = fin & (u >= u_lo) & (u <= u_hi)
                    if tl.sum(in_b.to(tl.int32)) > 0:
                        sb = tl.where(in_b, ((u_hi - u) // width).to(tl.int32), 0)
                        sub_h += tl.histogram(sb, 2048, mask=in_b)

                cum = tl.cumsum(sub_h, axis=0)
                sb_k = tl.min(tl.where(cum >= need, b_arange, 2047))
                cnt_k = tl.sum(tl.where(b_arange == sb_k, sub_h, 0))
                cum_k = tl.sum(tl.where(b_arange == sb_k, cum, 0))
                above_k = cum_k - cnt_k
                need = need - above_k

                sb_u32 = sb_k.to(tl.uint32)
                next_hi = u_hi - sb_u32 * width
                dec = (sb_u32 + u32_one) * width - u32_one
                next_lo = tl.where(dec > u_hi - u_lo, u_lo, u_hi - dec)
                u_hi = next_hi
                u_lo = next_lo

                if need == cnt_k:
                    exact_bin = tl.full((), 1, tl.int32)
                    done = tl.full((), 1, tl.int32)
                elif u_lo == u_hi:
                    done = tl.full((), 1, tl.int32)

    if exact_bin != 0:
        for i in range(0, VOCAB_SIZE, BLOCK):
            offs = i + offs0
            mask_n = offs < VOCAB_SIZE
            x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
            fin = mask_n & (x > -float("inf")) & (x < float("inf"))
            u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
            tl.store(
                row_ptr + offs,
                tl.where(fin & (u >= u_lo), x, MASK_VALUE),
                mask=mask_n,
            )
    else:
        cut_u = u_lo
        seen_eq = tl.full((), 0, tl.int32)
        for i in range(0, VOCAB_SIZE, BLOCK):
            offs = i + offs0
            mask_n = offs < VOCAB_SIZE
            x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
            fin = mask_n & (x > -float("inf")) & (x < float("inf"))
            u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
            is_eq = fin & (u == cut_u)
            eq_rank = tl.cumsum(is_eq.to(tl.int32), axis=0) + seen_eq
            seen_eq += tl.sum(is_eq.to(tl.int32))
            keep = fin & ((u > cut_u) | (is_eq & (eq_rank <= need)))
            tl.store(row_ptr + offs, tl.where(keep, x, MASK_VALUE), mask=mask_n)


@triton.jit
def _refine_wide_topp_exact(
    row_ptr,
    max_val,
    z_row,
    p_val,
    u_lo_init,
    u_hi_init,
    VOCAB_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact 1-ULP refinement for a wide top-p interval `[u_lo_init, u_hi_init]`."""
    offs0 = tl.arange(0, BLOCK)
    b_arange = tl.arange(0, 2048)
    u32_one = tl.full((), 1, tl.uint32)
    u32_zero = tl.full((), 0, tl.uint32)
    u32_max = tl.full((), -1, tl.int32).to(tl.uint32, bitcast=True)

    target = p_val * z_row
    rem_target = (1.0 - p_val) * z_row
    u_lo = u_lo_init
    u_hi = u_hi_init
    done = tl.full((), 0, tl.int32)
    have_exact_mass = tl.full((), 0, tl.int32)
    mass_gt_known = tl.full((), 0.0, tl.float32)
    has_gt_known = tl.full((), 0, tl.int32)

    for _ in range(4):
        if done == 0:
            span = u_hi - u_lo
            if span == 0:
                done = tl.full((), 1, tl.int32)
            else:
                width = (span >> 11) + u32_one
                sub_h = tl.zeros((2048,), dtype=tl.int32)
                mass_above = tl.full((), 0.0, tl.float32)
                cnt_above = tl.full((), 0, tl.int32)
                b_min_u = u32_max
                b_max_u = u32_zero
                for i in range(0, VOCAB_SIZE, BLOCK):
                    offs = i + offs0
                    mask_n = offs < VOCAB_SIZE
                    x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
                    fin = mask_n & (x > -float("inf")) & (x < float("inf"))
                    u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
                    above_m = fin & (u > u_hi)
                    ca = tl.sum(above_m.to(tl.int32))
                    if ca > 0:
                        cnt_above += ca
                        mass_above += tl.sum(
                            tl.where(
                                above_m,
                                tl.exp(tl.where(above_m, x - max_val, -100.0)),
                                0.0,
                            )
                        )
                    in_b = fin & (u >= u_lo) & (u <= u_hi)
                    if tl.sum(in_b.to(tl.int32)) > 0:
                        sb = tl.where(in_b, ((u_hi - u) // width).to(tl.int32), 0)
                        sub_h += tl.histogram(sb, 2048, mask=in_b)
                        b_min_u = tl.minimum(
                            b_min_u, tl.min(tl.where(in_b, u, u32_max))
                        )
                        b_max_u = tl.maximum(
                            b_max_u, tl.max(tl.where(in_b, u, u32_zero))
                        )

                if b_min_u > b_max_u:
                    done = tl.full((), 1, tl.int32)
                else:
                    sb_u32 = b_arange.to(tl.uint32)
                    su_hi = u_hi - sb_u32 * width
                    dec = (sb_u32 + u32_one) * width - u32_one
                    su_lo = tl.where(dec > u_hi - u_lo, u_lo, u_hi - dec)
                    su_hi_c = tl.maximum(tl.minimum(su_hi, b_max_u), b_min_u)
                    su_lo_c = tl.maximum(tl.minimum(su_lo, b_max_u), b_min_u)
                    ub = _ordered_u32_to_f32(su_hi_c)
                    lb = _ordered_u32_to_f32(su_lo_c)
                    hf = sub_h.to(tl.float32)
                    e_hi = tl.where(sub_h > 0, hf * tl.exp(ub - max_val), 0.0)
                    e_lo = tl.where(sub_h > 0, hf * tl.exp(lb - max_val), 0.0)
                    cum_hi = mass_above + tl.cumsum(e_hi, axis=0)
                    cum_lo = mass_above + tl.cumsum(e_lo, axis=0)
                    mass_below = tl.maximum(z_row - mass_above - tl.sum(e_lo), 0.0)
                    tail_hi_strict = (
                        mass_below + tl.cumsum(e_hi, axis=0, reverse=True) - e_hi
                    )
                    sb_hi = tl.min(
                        tl.where(cum_hi >= target * 0.999999, b_arange, 2047)
                    )
                    sb_lo = tl.min(
                        tl.where(
                            (cum_lo >= target * 1.000001)
                            | (tail_hi_strict <= rem_target * 0.999999),
                            b_arange,
                            2047,
                        )
                    )
                    sb_lo = tl.maximum(sb_lo, sb_hi)

                    if width == u32_one:
                        # Exact 1-ULP histogram: e_hi == e_lo == exact mass per bin.
                        sb_cut = tl.min(tl.where(cum_hi >= target, b_arange, 2047))
                        u_hi = u_hi - sb_cut.to(tl.uint32)
                        u_lo = u_hi
                        mass_gt_known = mass_above + tl.sum(
                            tl.where(b_arange < sb_cut, e_hi, 0.0)
                        )
                        cnt_gt_band = tl.sum(tl.where(b_arange < sb_cut, sub_h, 0))
                        has_gt_known = tl.where(cnt_above + cnt_gt_band > 0, 1, 0)
                        have_exact_mass = tl.full((), 1, tl.int32)
                        done = tl.full((), 1, tl.int32)
                    else:
                        n_hi = u_hi - sb_hi.to(tl.uint32) * width
                        dec_lo = (sb_lo.to(tl.uint32) + u32_one) * width - u32_one
                        n_lo = tl.where(dec_lo > u_hi - u_lo, u_lo, u_hi - dec_lo)
                        u_hi = tl.minimum(n_hi, b_max_u)
                        u_lo = tl.maximum(n_lo, b_min_u)
                        if u_lo > u_hi:
                            u_lo = u_hi
                        if u_lo == u_hi:
                            done = tl.full((), 1, tl.int32)

    cut_u = u_lo
    mass_gt = mass_gt_known
    has_gt = has_gt_known
    if have_exact_mass == 0:
        mass_gt = tl.full((), 0.0, tl.float32)
        has_gt = tl.full((), 0, tl.int32)
        for i in range(0, VOCAB_SIZE, BLOCK):
            offs = i + offs0
            mask_n = offs < VOCAB_SIZE
            x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
            fin = mask_n & (x > -float("inf")) & (x < float("inf"))
            u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
            gt = fin & (u > cut_u)
            if tl.sum(gt.to(tl.int32)) > 0:
                has_gt = tl.full((), 1, tl.int32)
                mass_gt += tl.sum(
                    tl.where(gt, tl.exp(tl.where(gt, x - max_val, -100.0)), 0.0)
                )
    w_eq = tl.exp(_ordered_u32_to_f32(cut_u) - max_val)
    rem = target - mass_gt
    seen_cnt = tl.full((), 0, tl.int32)
    for i in range(0, VOCAB_SIZE, BLOCK):
        offs = i + offs0
        mask_n = offs < VOCAB_SIZE
        x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
        fin = mask_n & (x > -float("inf")) & (x < float("inf"))
        u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
        is_eq = fin & (u == cut_u)
        eq_idx = tl.cumsum(is_eq.to(tl.int32), axis=0) - 1 + seen_cnt
        eq_prev = eq_idx.to(tl.float32) * w_eq
        keep_eq = is_eq & ((eq_prev < rem) | ((has_gt == 0) & (eq_idx == 0)))
        seen_cnt += tl.sum(is_eq.to(tl.int32))
        keep = fin & ((u > cut_u) | keep_eq)
        tl.store(row_ptr + offs, tl.where(keep, x, MASK_VALUE), mask=mask_n)


@triton.jit(do_not_specialize_on_alignment=["BATCH_SIZE"])
def _radix_wide_kernel(
    LOGITS,
    LOGITS_STRIDE_0,
    PLAN_F,
    PLAN_I,
    BATCH_SIZE,
    VOCAB_SIZE: tl.constexpr,
    MASK_VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Exact refinement for wide-band rows (mode >= 7); early-exits otherwise."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs0 = tl.arange(0, BLOCK)
    u32_zero = tl.full((), 0, tl.uint32)
    u32_max = tl.full((), -1, tl.int32).to(tl.uint32, bitcast=True)

    for row in range(pid, BATCH_SIZE, num_progs):
        pi = PLAN_I + row * 8
        mode = tl.load(pi + 0)
        if mode >= 7:
            row_i64 = row.to(tl.int64)  # type: ignore[attr-defined]
            row_ptr = LOGITS + row_i64 * LOGITS_STRIDE_0
            pf = PLAN_F + row * 4
            max_val = tl.load(pf + 0)
            z_full = tl.load(pf + 1)
            p_val = tl.load(pf + 2)
            min_val = tl.load(pf + 3)
            b_hi = tl.load(pi + 1)
            b_lo = tl.load(pi + 2)
            aux_i = tl.load(pi + 3)

            if (mode == 8) & (z_full > 0.0):
                # Derive exact [u_lo, u_hi] directly from bin endpoints, skipping
                # a full-vocab pre-scan.
                raw_lb = tl.where(
                    b_lo == 0,
                    31.984375,
                    tl.where(
                        b_lo == 4095,
                        min_val,
                        31.984375 - b_lo.to(tl.float32) * 0.015625,
                    ),
                )
                raw_ub = tl.where(
                    b_hi == 0,
                    max_val,
                    tl.where(
                        b_hi == 4095,
                        -31.984375,
                        31.984375 - (b_hi.to(tl.float32) - 1.0) * 0.015625,
                    ),
                )
                lb_c = tl.maximum(tl.minimum(raw_lb - 1e-5, max_val), min_val)
                ub_c = tl.minimum(tl.maximum(raw_ub + 1e-5, min_val), max_val)
                u_lo = _f32_to_ordered_u32(lb_c)
                u_hi = _f32_to_ordered_u32(ub_c)
                z_use = z_full
            else:
                u_lo = u32_max
                u_hi = u32_zero
                z_use = z_full
                need_z = (mode == 8) & (z_use <= 0.0)
                if need_z:
                    z_use = tl.full((), 0.0, tl.float32)
                for i in range(0, VOCAB_SIZE, BLOCK):
                    offs = i + offs0
                    mask_n = offs < VOCAB_SIZE
                    x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
                    fin = mask_n & (x > -float("inf")) & (x < float("inf"))
                    if tl.sum(fin.to(tl.int32)) > 0:
                        inv_b = _x_to_bin(tl.where(fin, x, 0.0))
                        in_band = fin & (inv_b >= b_hi) & (inv_b <= b_lo)
                        if tl.sum(in_band.to(tl.int32)) > 0:
                            u = _f32_to_ordered_u32(tl.where(in_band, x, 0.0))
                            u_lo = tl.minimum(
                                u_lo, tl.min(tl.where(in_band, u, u32_max))
                            )
                            u_hi = tl.maximum(
                                u_hi, tl.max(tl.where(in_band, u, u32_zero))
                            )
                        if need_z:
                            z_use += tl.sum(
                                tl.where(
                                    fin,
                                    tl.exp(tl.where(fin, x - max_val, -100.0)),
                                    0.0,
                                )
                            )

            if u_lo <= u_hi:
                if mode == 7:
                    _refine_wide_topk_exact(
                        row_ptr,
                        u_lo,
                        u_hi,
                        aux_i,
                        VOCAB_SIZE=VOCAB_SIZE,
                        MASK_VALUE=MASK_VALUE,
                        BLOCK=BLOCK,
                    )
                elif mode == 8:
                    _refine_wide_topp_exact(
                        row_ptr,
                        max_val,
                        z_use,
                        p_val,
                        u_lo,
                        u_hi,
                        VOCAB_SIZE=VOCAB_SIZE,
                        MASK_VALUE=MASK_VALUE,
                        BLOCK=BLOCK,
                    )
                else:
                    _refine_wide_topk_exact(
                        row_ptr,
                        u_lo,
                        u_hi,
                        aux_i,
                        VOCAB_SIZE=VOCAB_SIZE,
                        MASK_VALUE=MASK_VALUE,
                        BLOCK=BLOCK,
                    )
                    z_k = tl.full((), 0.0, tl.float32)
                    k_min_u = u32_max
                    k_max_u = u32_zero
                    for i in range(0, VOCAB_SIZE, BLOCK):
                        offs = i + offs0
                        mask_n = offs < VOCAB_SIZE
                        x = tl.load(row_ptr + offs, mask=mask_n, other=-float("inf"))
                        fin = mask_n & (x > -float("inf")) & (x < float("inf"))
                        if tl.sum(fin.to(tl.int32)) > 0:
                            u = _f32_to_ordered_u32(tl.where(fin, x, 0.0))
                            k_min_u = tl.minimum(
                                k_min_u, tl.min(tl.where(fin, u, u32_max))
                            )
                            k_max_u = tl.maximum(
                                k_max_u, tl.max(tl.where(fin, u, u32_zero))
                            )
                            z_k += tl.sum(
                                tl.where(
                                    fin,
                                    tl.exp(tl.where(fin, x - max_val, -100.0)),
                                    0.0,
                                )
                            )
                    if k_min_u <= k_max_u:
                        _refine_wide_topp_exact(
                            row_ptr,
                            max_val,
                            z_k,
                            p_val,
                            k_min_u,
                            k_max_u,
                            VOCAB_SIZE=VOCAB_SIZE,
                            MASK_VALUE=MASK_VALUE,
                            BLOCK=BLOCK,
                        )


# ---------------------------------------------------------------------------
# Warmup dispatchers
# ---------------------------------------------------------------------------


def _max_radix_batch(vllm_config: Any) -> int:
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    spec = vllm_config.speculative_config
    num_spec = spec.num_speculative_tokens if spec is not None else 0
    return min(_MAX_CHUNK_ROWS, max_reqs * (num_spec + 1))


def _radix_hist_warmup_inputs(vllm_config: Any) -> dict[str, Any]:
    vocab_size = vllm_config.model_config.get_vocab_size()
    _when(vocab_size > _SMALL_VOCAB_MAX)
    num_sm = num_compute_units()
    logits_stride: Any = WarmupChoices(16, 2)
    batch_size: Any = WarmupIntRange(1, _max_radix_batch(vllm_config) + 1)
    compute_z: Any = WarmupChoices(True, False)
    return dict(
        logits=TritonWarmupTensor(
            torch.float32, shape=(batch_size, vocab_size), strides=(logits_stride, 1)
        ),
        part_hist=TritonWarmupTensor(torch.int32),
        part_stats_f=TritonWarmupTensor(torch.float32),
        part_stats_i=TritonWarmupTensor(torch.int32),
        compute_z=compute_z,
        num_sm=num_sm,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_radix_hist_kernel,
    warmup_inputs=_radix_hist_warmup_inputs,
)
def _radix_hist(
    logits: torch.Tensor,
    part_hist: torch.Tensor,
    part_stats_f: torch.Tensor,
    part_stats_i: torch.Tensor,
    compute_z: bool,
    num_sm: int,
) -> DispatchSpec:
    batch_size, vocab_size = logits.shape
    splits = _radix_split_count(batch_size, vocab_size, num_sm)
    return (batch_size, splits), dict(
        VOCAB_SIZE=vocab_size,
        S=splits,
        BLOCK=8192,
        COMPUTE_Z=compute_z,
        num_warps=16 if splits == 1 else 8,
    )


def _radix_combine_warmup_inputs(vllm_config: Any) -> dict[str, Any]:
    vocab_size = vllm_config.model_config.get_vocab_size()
    _when(vocab_size > _SMALL_VOCAB_MAX)
    num_sm = num_compute_units()
    batch_size: Any = WarmupIntRange(1, _max_radix_batch(vllm_config) + 1)
    mode: Any = WarmupChoices(
        (True, False, False),
        (False, True, True),
        (True, True, True),
        (True, True, False),
    )
    return dict(
        logits=TritonWarmupTensor(torch.float32, shape=(batch_size, vocab_size)),
        part_hist=TritonWarmupTensor(torch.int32),
        part_stats_f=TritonWarmupTensor(torch.float32),
        part_stats_i=TritonWarmupTensor(torch.int32),
        k=TritonWarmupTensor(torch.int32) if mode[0] else None,
        p=TritonWarmupTensor(torch.float32) if mode[1] else None,
        plan_f=TritonWarmupTensor(torch.float32),
        plan_i=TritonWarmupTensor(torch.int32),
        cand_offs=TritonWarmupTensor(torch.int32),
        compute_z=mode[2],
        num_sm=num_sm,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_radix_combine_kernel,
    warmup_inputs=_radix_combine_warmup_inputs,
)
def _radix_combine(
    logits: torch.Tensor,
    part_hist: torch.Tensor,
    part_stats_f: torch.Tensor,
    part_stats_i: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    plan_f: torch.Tensor,
    plan_i: torch.Tensor,
    cand_offs: torch.Tensor,
    compute_z: bool,
    num_sm: int,
) -> DispatchSpec:
    batch_size, vocab_size = logits.shape
    splits = _radix_split_count(batch_size, vocab_size, num_sm)
    return (batch_size,), dict(
        K=k if k is not None else logits,
        P=p if p is not None else logits,
        VOCAB_SIZE=vocab_size,
        S=splits,
        TOPK_ENABLED=k is not None,
        TOPP_ENABLED=p is not None,
        COMPUTE_Z=compute_z,
        num_warps=8,
    )


def _radix_mask_warmup_inputs(vllm_config: Any) -> dict[str, Any]:
    vocab_size = vllm_config.model_config.get_vocab_size()
    _when(vocab_size > _SMALL_VOCAB_MAX)
    num_sm = num_compute_units()
    logits_stride: Any = WarmupChoices(16, 2)
    batch_size: Any = WarmupIntRange(1, _max_radix_batch(vllm_config) + 1)
    return dict(
        logits=TritonWarmupTensor(
            torch.float32, shape=(batch_size, vocab_size), strides=(logits_stride, 1)
        ),
        plan_f=TritonWarmupTensor(torch.float32),
        plan_i=TritonWarmupTensor(torch.int32),
        cand_offs=TritonWarmupTensor(torch.int32),
        cand_val=TritonWarmupTensor(torch.float32),
        cand_idx=TritonWarmupTensor(torch.int32),
        part_mass=TritonWarmupTensor(torch.float32),
        part_has_above=TritonWarmupTensor(torch.int32),
        mask_value=float("-inf"),
        num_sm=num_sm,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_radix_mask_kernel,
    warmup_inputs=_radix_mask_warmup_inputs,
)
def _radix_mask(
    logits: torch.Tensor,
    plan_f: torch.Tensor,
    plan_i: torch.Tensor,
    cand_offs: torch.Tensor,
    cand_val: torch.Tensor,
    cand_idx: torch.Tensor,
    part_mass: torch.Tensor,
    part_has_above: torch.Tensor,
    mask_value: float,
    num_sm: int,
) -> DispatchSpec:
    batch_size, vocab_size = logits.shape
    splits = _radix_split_count(batch_size, vocab_size, num_sm)
    return (batch_size, splits), dict(
        VOCAB_SIZE=vocab_size,
        MASK_VALUE=mask_value,
        S=splits,
        BLOCK=8192,
        num_warps=16 if splits == 1 else 8,
    )


def _radix_finalize_warmup_inputs(vllm_config: Any) -> dict[str, Any]:
    vocab_size = vllm_config.model_config.get_vocab_size()
    _when(vocab_size > _SMALL_VOCAB_MAX)
    num_sm = num_compute_units()
    logits_stride: Any = WarmupChoices(16, 2)
    batch_size: Any = WarmupIntRange(1, _max_radix_batch(vllm_config) + 1)
    return dict(
        logits=TritonWarmupTensor(
            torch.float32, shape=(batch_size, vocab_size), strides=(logits_stride, 1)
        ),
        plan_f=TritonWarmupTensor(torch.float32),
        plan_i=TritonWarmupTensor(torch.int32),
        cand_val=TritonWarmupTensor(torch.float32),
        cand_idx=TritonWarmupTensor(torch.int32),
        part_mass=TritonWarmupTensor(torch.float32),
        part_has_above=TritonWarmupTensor(torch.int32),
        mask_value=float("-inf"),
        num_sm=num_sm,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_radix_finalize_kernel,
    warmup_inputs=_radix_finalize_warmup_inputs,
)
def _radix_finalize(
    logits: torch.Tensor,
    plan_f: torch.Tensor,
    plan_i: torch.Tensor,
    cand_val: torch.Tensor,
    cand_idx: torch.Tensor,
    part_mass: torch.Tensor,
    part_has_above: torch.Tensor,
    mask_value: float,
    num_sm: int,
) -> DispatchSpec:
    batch_size, vocab_size = logits.shape
    splits = _radix_split_count(batch_size, vocab_size, num_sm)
    return (batch_size,), dict(
        MASK_VALUE=mask_value,
        S=splits,
        num_warps=8,
    )


def _radix_wide_warmup_inputs(vllm_config: Any) -> dict[str, Any]:
    vocab_size = vllm_config.model_config.get_vocab_size()
    _when(vocab_size > _SMALL_VOCAB_MAX)
    logits_stride: Any = WarmupChoices(16, 2)
    batch_size = _max_radix_batch(vllm_config)
    return dict(
        logits=TritonWarmupTensor(
            torch.float32, shape=(batch_size, vocab_size), strides=(logits_stride, 1)
        ),
        plan_f=TritonWarmupTensor(torch.float32),
        plan_i=TritonWarmupTensor(torch.int32),
        mask_value=float("-inf"),
        num_sm=num_compute_units(),
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_radix_wide_kernel,
    warmup_inputs=_radix_wide_warmup_inputs,
)
def _radix_wide(
    logits: torch.Tensor,
    plan_f: torch.Tensor,
    plan_i: torch.Tensor,
    mask_value: float,
    num_sm: int,
) -> DispatchSpec:
    batch_size, vocab_size = logits.shape
    num_progs = min(num_sm, batch_size)
    return (num_progs,), dict(
        BATCH_SIZE=batch_size,
        VOCAB_SIZE=vocab_size,
        MASK_VALUE=mask_value,
        BLOCK=8192,
        num_warps=8,
    )


def register_radix_top_k_top_p_warmups() -> None:
    """Register CUDA radix top-k/top-p kernels with the JIT warmup registry."""
    _radix_hist.register_warmup()
    _radix_combine.register_warmup()
    _radix_mask.register_warmup()
    _radix_finalize.register_warmup()
    _radix_wide.register_warmup()


def _get_workspace(
    device: torch.device, rows: int, slots: int
) -> dict[str, torch.Tensor]:
    ws = _RADIX_WS_CACHE.get(device)
    if ws is None:
        ws = {}
        _RADIX_WS_CACHE[device] = ws

    row_cap = ws.get("row_cap", 0)
    if rows > row_cap:
        new_cap = min(_MAX_CHUNK_ROWS, max(64, next_power_of_2(rows)))
        ws["row_cap"] = new_cap
        ws["plan_f"] = torch.empty((new_cap, 4), dtype=torch.float32, device=device)
        ws["plan_i"] = torch.empty((new_cap, 8), dtype=torch.int32, device=device)
        ws["cand_val"] = torch.empty(
            (new_cap, _CAND_CAP), dtype=torch.float32, device=device
        )
        ws["cand_idx"] = torch.empty(
            (new_cap, _CAND_CAP), dtype=torch.int32, device=device
        )

    if slots > ws.get("slot_cap", 0):
        new_slots = max(256, next_power_of_2(slots))
        ws["slot_cap"] = new_slots
        ws["part_hist"] = torch.empty(
            (new_slots, _NBINS), dtype=torch.int32, device=device
        )
        ws["part_stats_f"] = torch.empty(
            (new_slots, 3), dtype=torch.float32, device=device
        )
        ws["part_stats_i"] = torch.empty(
            (new_slots, 2), dtype=torch.int32, device=device
        )
        ws["cand_offs"] = torch.empty((new_slots,), dtype=torch.int32, device=device)
        ws["part_mass"] = torch.empty((new_slots,), dtype=torch.float32, device=device)
        ws["part_has_above"] = torch.empty(
            (new_slots,), dtype=torch.int32, device=device
        )
    return ws


def _run_radix_chunk(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float,
    compute_z: bool,
    num_sm: int,
) -> None:
    batch_size, vocab_size = logits.shape
    splits = _radix_split_count(batch_size, vocab_size, num_sm)
    ws = _get_workspace(logits.device, batch_size, batch_size * splits)

    _radix_hist(
        logits,
        ws["part_hist"],
        ws["part_stats_f"],
        ws["part_stats_i"],
        compute_z,
        num_sm,
    )
    _radix_combine(
        logits,
        ws["part_hist"],
        ws["part_stats_f"],
        ws["part_stats_i"],
        k,
        p,
        ws["plan_f"],
        ws["plan_i"],
        ws["cand_offs"],
        compute_z,
        num_sm,
    )
    _radix_mask(
        logits,
        ws["plan_f"],
        ws["plan_i"],
        ws["cand_offs"],
        ws["cand_val"],
        ws["cand_idx"],
        ws["part_mass"],
        ws["part_has_above"],
        mask_value,
        num_sm,
    )
    _radix_finalize(
        logits,
        ws["plan_f"],
        ws["plan_i"],
        ws["cand_val"],
        ws["cand_idx"],
        ws["part_mass"],
        ws["part_has_above"],
        mask_value,
        num_sm,
    )
    _radix_wide(
        logits,
        ws["plan_f"],
        ws["plan_i"],
        mask_value,
        num_sm,
    )


def apply_top_k_top_p_radix(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    """Apply exact top-k and/or top-p masking in-place using radix histograms."""
    batch_size, vocab_size = logits.shape
    topk_enabled = k is not None
    topp_enabled = p is not None
    num_sm = num_compute_units(logits.device.index)

    if vocab_size <= _SMALL_VOCAB_MAX:
        block = max(32, next_power_of_2(vocab_size))
        num_progs = min(num_sm * 2, batch_size)
        _radix_small_vocab_kernel[(num_progs,)](
            logits,
            logits.stride(0),
            k if topk_enabled else logits,
            p if topp_enabled else logits,
            batch_size,
            VOCAB_SIZE=vocab_size,
            MASK_VALUE=mask_value,
            BLOCK=block,
            TOPK_ENABLED=topk_enabled,
            TOPP_ENABLED=topp_enabled,
            num_warps=max(1, min(8, block // 128)),
        )
        return logits

    compute_z = topp_enabled and (not topk_enabled or has_topp_only_rows)
    if batch_size <= _MAX_CHUNK_ROWS:
        _run_radix_chunk(logits, k, p, mask_value, compute_z, num_sm)
        return logits

    # Cap workspace at <= 12 MiB for very large batches.
    for start in range(0, batch_size, _MAX_CHUNK_ROWS):
        end = min(start + _MAX_CHUNK_ROWS, batch_size)
        _run_radix_chunk(
            logits[start:end],
            k[start:end] if k is not None else None,
            p[start:end] if p is not None else None,
            mask_value,
            compute_z,
            num_sm,
        )
    return logits
