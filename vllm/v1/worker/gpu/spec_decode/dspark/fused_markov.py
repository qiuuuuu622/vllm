# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generalized fused probabilistic Markov sampling for DSpark speculators.

Replaces the stock per-step bias add + Gumbel-max sampling loop with two
Triton kernels per draft position:
  1. `_markov_sample_kernel`: computes `base_logits + bias`, writes the
     rounded logits to `DraftLogitsCache` (supporting both replicated and
     batch-sharded `row_mapping`), and accumulates per-block softmax/argmax
     statistics using one `exp2` per logit instead of Gumbel-max's Murmur3
     hash and two logarithms.
  2. `_markov_select_kernel`: draws a token via inverse CDF of
     `softmax(cached_logits / temperature)` (or leftmost argmax when
     `temperature == 0`), writes `out_tokens[:, step]`, and optionally
     gathers the next step's `markov_w1` embedding directly into a
     pre-allocated scratch buffer (including per-step embeddings for
     `DSparkConfidenceHead`).
"""

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, LOG2E, tl, triton
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    murmur3_uniform32,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row
from vllm.v1.worker.gpu.spec_decode.dspark.l2_persist import (
    get_markov_l2_persist_weight,
    markov_l2_persist_window,
    prepare_markov_l2_persist,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

_BLOCK_SIZE = 2048
_SM120_BLOCK_V = 128
_SM120_BLOCK_K = 64
_SM120_LOW_M_V2_MAX_ROWS = 8
_SM120_LOW_M_V2_BLOCK_V = 256
_SM120_LOW_M_V2_SUB_V = 32
_LOG2E = tl.constexpr(LOG2E)
# Temperature-0 stores the block argmax index in float32 partial_sum, which is
# exact for all integers strictly below 2**24.
_MAX_EXACT_FP32_VOCAB = 1 << 24


@triton.jit(do_not_specialize=["step"])
def _markov_sample_kernel(
    base_logits_ptr,
    base_stride_req,
    base_stride_step,
    bias_ptr,
    bias_stride,
    step,
    idx_map_ptr,
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    temp_ptr,
    cache_ptr,
    cache_stride_row,
    cache_stride_step,
    partial_max_ptr,
    partial_sum_ptr,
    VOCAB: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    step_i64 = tl.cast(step, tl.int64)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < VOCAB

    base = tl.load(
        base_logits_ptr + req * base_stride_req + step_i64 * base_stride_step + block,
        mask=mask,
        other=-float("inf"),
    )
    bias = tl.load(bias_ptr + req * bias_stride + block, mask=mask, other=0.0)
    # Round once to the draft logits cache dtype so the sampled distribution
    # matches the cached logits used during target verification.
    logits = (base.to(tl.float32) + bias.to(tl.float32)).to(cache_ptr.dtype.element_ty)

    req_state_idx = tl.load(
        idx_map_ptr + req * idx_map_stride_req + step_i64 * idx_map_stride_step
    ).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    cache_row_idx = draft_logits_row(req_state_idx, row_mapping_ptr)
    write_cache = cache_row_idx >= 0
    cache_row = (
        cache_ptr + cache_row_idx * cache_stride_row + step_i64 * cache_stride_step
    )
    tl.store(cache_row + block, logits, mask=mask & write_cache)

    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
        tl.float32
    )
    logits_f32 = logits.to(tl.float32)
    out = req * BLOCK_P + block_idx
    if temp != 0.0:
        scaled = tl.where(mask, logits_f32 * (_LOG2E / temp), -float("inf"))
        block_max = tl.max(scaled, axis=0)
        shifted = tl.where(
            mask & (scaled > -float("inf")), scaled - block_max, -float("inf")
        )
        tl.store(partial_max_ptr + out, block_max)
        tl.store(partial_sum_ptr + out, tl.sum(tl.exp2(shifted), axis=0))
    else:
        logits_masked = tl.where(mask, logits_f32, -float("inf"))
        value, idx = tl.max(
            logits_masked,
            axis=0,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        tl.store(partial_max_ptr + out, value)
        tl.store(partial_sum_ptr + out, (block_idx * BLOCK_SIZE + idx).to(tl.float32))


@triton.jit(do_not_specialize=["step"])
def _markov_select_kernel(
    base_logits_ptr,
    base_stride_req,
    base_stride_step,
    bias_ptr,
    bias_stride,
    step,
    idx_map_ptr,
    idx_map_stride_req,
    idx_map_stride_step,
    sample_pos_ptr,
    sample_pos_stride_req,
    sample_pos_stride_step,
    temp_ptr,
    seeds_ptr,
    cache_dtype_ptr,
    out_tokens_ptr,
    out_tokens_stride_req,
    out_tokens_stride_step,
    embed_weight_ptr,
    embed_weight_stride,
    embed_out_ptr,
    embed_out_stride,
    partial_max_ptr,
    partial_sum_ptr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    GATHER_NEXT_EMBED: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    step_i64 = tl.cast(step, tl.int64)
    req_state_idx = tl.load(
        idx_map_ptr + req * idx_map_stride_req + step_i64 * idx_map_stride_step
    ).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
        tl.float32
    )

    p = tl.arange(0, BLOCK_P)
    p_mask = p < tl.cdiv(VOCAB, BLOCK_SIZE)
    values = tl.load(
        partial_max_ptr + req * BLOCK_P + p, mask=p_mask, other=-float("inf")
    )
    sums = tl.load(partial_sum_ptr + req * BLOCK_P + p, mask=p_mask, other=0.0)

    if temp != 0.0:
        seed = spec_step_seed(
            tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0), step
        )
        # Keyed by the position before the predicted token, matching gumbel_sample.
        pos = (
            tl.load(
                sample_pos_ptr
                + req * sample_pos_stride_req
                + step_i64 * sample_pos_stride_step
            )
            - 1
            + _DRAFT_NOISE_SALT
        )
        top = tl.max(values, axis=0)
        mass = tl.where(
            (sums > 0.0) & (values > -float("inf")),
            sums * tl.exp2(values - top),
            0.0,
        )
        cum = tl.cumsum(mass, axis=0)
        target = murmur3_uniform32(seed, pos, tl.full((), VOCAB, tl.int32)) * tl.sum(
            mass, axis=0
        )
        # A rounding overshoot past the last block takes the last nonzero block.
        last = tl.max(tl.where(mass > 0.0, p, 0), axis=0)
        blk = tl.minimum(tl.sum((cum <= target).to(tl.int32)), last)
        at_blk = p == blk
        blk_max = tl.sum(tl.where(at_blk, values, 0.0))
        target = (target - tl.sum(tl.where(at_blk, cum - mass, 0.0))) * tl.exp2(
            top - blk_max
        )

        # Recompute the single winning block from L2-hot base + bias so this
        # works identically even when DraftLogitsCache is batch-sharded.
        i = tl.arange(0, BLOCK_SIZE)
        offs = blk * BLOCK_SIZE + i
        v_mask = offs < VOCAB
        base = tl.load(
            base_logits_ptr
            + req * base_stride_req
            + step_i64 * base_stride_step
            + offs,
            mask=v_mask,
            other=-float("inf"),
        )
        bias = tl.load(bias_ptr + req * bias_stride + offs, mask=v_mask, other=0.0)
        cached = (base.to(tl.float32) + bias.to(tl.float32)).to(
            cache_dtype_ptr.dtype.element_ty
        )
        scaled = cached.to(tl.float32) * (_LOG2E / temp)
        weights = tl.where(
            v_mask & (scaled > -float("inf")),
            tl.exp2(scaled - blk_max),
            0.0,
        )
        last_tok = tl.max(tl.where(weights > 0.0, i, 0), axis=0)
        idx = tl.sum((tl.cumsum(weights, axis=0) <= target).to(tl.int32))
        token = (blk * BLOCK_SIZE + tl.minimum(idx, last_tok)).to(tl.int64)
    else:
        winner = tl.argmax(values, axis=0, tie_break_left=True)
        token = tl.sum(tl.where(p == winner, sums, 0.0)).to(tl.int64)

    token = tl.minimum(tl.maximum(token, 0), VOCAB - 1)
    tl.store(
        out_tokens_ptr
        + req * out_tokens_stride_req
        + step_i64 * out_tokens_stride_step,
        token,
    )

    if GATHER_NEXT_EMBED:
        r = tl.arange(0, BLOCK_R)
        r_mask = r < RANK
        emb = tl.load(
            embed_weight_ptr + token * embed_weight_stride + r,
            mask=r_mask,
            other=0.0,
        )
        tl.store(
            embed_out_ptr + req * embed_out_stride + r,
            emb.to(embed_out_ptr.dtype.element_ty),
            mask=r_mask,
        )


_SM120_LOW_M_MAX_ROWS = 4


def _sm120_fused_markov_low_m_block(num_rows: int) -> int | None:
    """Return specialized `BLOCK_M` in `(1, 2, 4)` for low-M vectorized FMA,
    or `None` to use the Tensor-Core `BLOCK_M >= 16` kernel."""
    if num_rows <= 0 or num_rows > _SM120_LOW_M_MAX_ROWS:
        return None
    if num_rows == 1:
        return 1
    if num_rows == 2:
        return 2
    return 4


def _sm120_fused_markov_low_m_v2_block(num_rows: int) -> int | None:
    """Return opt-in (`VLLM_DSPARK_MARKOV_LOWM_OPT=1`) `BLOCK_M` in
    `(1, 2, 4, 8)` for the register-optimal sub-tiled low-M kernel."""
    if (
        not envs.VLLM_DSPARK_MARKOV_LOWM_OPT
        or num_rows <= 0
        or num_rows > _SM120_LOW_M_V2_MAX_ROWS
    ):
        return None
    if num_rows == 1:
        return 1
    if num_rows == 2:
        return 2
    if num_rows <= 4:
        return 4
    return 8


def _sm120_fused_markov_tile_config(num_rows: int) -> tuple[int, int, int, int]:
    """Return `(block_m, m_subs, num_warps, grid_m)` for
    `_sm120_fused_markov_w2_sample_kernel` (keeps `grid_m == 1` up to 128 rows
    via 2 sequential L1-reusing 64-row sub-tiles without register spills)."""
    block_m = 16 if num_rows <= 16 else (32 if num_rows <= 32 else 64)
    m_subs = 2 if num_rows > 64 else 1
    num_warps = 8 if block_m == 64 else 4
    grid_m = cdiv(num_rows, block_m * m_subs)
    return block_m, m_subs, num_warps, grid_m


@triton.jit
def _sm120_markov_row_epilogue(
    acc,  # [BLOCK_V] fp32
    w_scale,  # [BLOCK_V] fp32 (used if W2_IS_FP8)
    base_logits_ptr,
    base_stride_req,
    base_stride_step,
    step_i64,
    num_rows,
    rv,
    v_base,
    v_mask,
    pid_v,
    idx_map_ptr,
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    temp_ptr,
    cache_ptr,
    cache_stride_row,
    cache_stride_step,
    partial_max_ptr,
    partial_sum_ptr,
    ROW_IDX: tl.constexpr,
    BLOCK_P: tl.constexpr,
    W2_IS_FP8: tl.constexpr,
):
    if num_rows > ROW_IDX:
        if W2_IS_FP8:
            acc = acc * w_scale
        bias = acc.to(tl.bfloat16).to(tl.float32)
        row_i64 = tl.cast(ROW_IDX, tl.int64)
        base_vec = tl.load(
            base_logits_ptr
            + row_i64 * base_stride_req
            + step_i64 * base_stride_step
            + rv,
            mask=v_mask,
            other=0.0,
        ).to(tl.float32)
        logits = (base_vec + bias).to(cache_ptr.dtype.element_ty)

        req_state_idx = tl.load(
            idx_map_ptr + row_i64 * idx_map_stride_req + step_i64 * idx_map_stride_step
        ).to(tl.int64)
        is_valid = req_state_idx >= 0
        safe_req = tl.maximum(req_state_idx, 0)
        cache_row_idx = draft_logits_row(req_state_idx, row_mapping_ptr)
        write_cache = is_valid & (cache_row_idx >= 0)
        safe_cache_row = tl.maximum(cache_row_idx, 0)
        cache_ptrs = (
            cache_ptr
            + safe_cache_row * cache_stride_row
            + step_i64 * cache_stride_step
            + rv
        )
        tl.store(cache_ptrs, logits, mask=v_mask & write_cache)

        logits_f32 = tl.where(v_mask, logits.to(tl.float32), -float("inf"))
        temp = tl.load(temp_ptr + safe_req, mask=is_valid, other=0.0).to(tl.float32)
        out_off = row_i64 * BLOCK_P + pid_v
        if temp != 0.0:
            scaled = tl.where(v_mask, logits_f32 * (_LOG2E / temp), -float("inf"))
            s_max = tl.max(scaled, axis=0)
            shifted = tl.where(
                v_mask & (scaled > -float("inf")), scaled - s_max, -float("inf")
            )
            s_sum = tl.sum(tl.exp2(shifted), axis=0)
            tl.store(partial_max_ptr + out_off, s_max)
            tl.store(partial_sum_ptr + out_off, s_sum)
        else:
            g_val, g_idx = tl.max(
                logits_f32,
                axis=0,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            tl.store(partial_max_ptr + out_off, g_val)
            tl.store(partial_sum_ptr + out_off, (v_base + g_idx).to(tl.float32))


@triton.jit(do_not_specialize=["step", "num_rows"])
def _sm120_fused_markov_w2_sample_low_m_kernel(
    embed_ptr,  # [num_rows, RANK] bf16
    embed_stride,
    w2_ptr,  # [VOCAB, RANK] bf16 or fp8e4nv
    w2_stride,
    base_logits_ptr,  # [num_rows, n_spec, VOCAB] bf16
    base_stride_req,
    base_stride_step,
    step,
    num_rows,
    idx_map_ptr,  # [num_rows, n_spec]
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    temp_ptr,  # [max_num_reqs] fp32
    cache_ptr,  # [cache_rows, cache_steps, VOCAB]
    cache_stride_row,
    cache_stride_step,
    partial_max_ptr,  # [max_num_reqs, BLOCK_P] fp32
    partial_sum_ptr,  # [max_num_reqs, BLOCK_P] fp32
    w2_scale_ptr,  # [VOCAB] fp32 (keyword arg; used if W2_IS_FP8)
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    W2_IS_FP8: tl.constexpr = False,
):
    """Low-M (`1 <= num_rows <= 4`) vectorized-FMA markov_w2 + bias + cache +
    reduce with `row_mapping` (batch-sharded) and optional FP8 weight support."""
    pid_v = tl.program_id(0)
    step_i64 = tl.cast(step, tl.int64)
    v_base = pid_v * BLOCK_V
    rv = v_base + tl.arange(0, BLOCK_V)
    v_mask = rv < VOCAB
    rk_base = tl.arange(0, BLOCK_K)

    acc0 = tl.zeros((BLOCK_V,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_V,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_V,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_V,), dtype=tl.float32)

    for k0 in tl.static_range(0, RANK, BLOCK_K):
        rk = k0 + rk_base
        w_tile = tl.load(
            w2_ptr + rv[:, None].to(tl.int64) * w2_stride + rk[None, :],
            mask=v_mask[:, None],
            other=0.0,
        )
        if W2_IS_FP8:
            w_f32 = w_tile.to(tl.bfloat16).to(tl.float32)
        else:
            w_f32 = w_tile.to(tl.float32)

        e0 = tl.load(embed_ptr + rk).to(tl.float32)
        acc0 += tl.sum(w_f32 * e0[None, :], axis=1)
        if BLOCK_M >= 2:
            e1 = tl.load(
                embed_ptr + embed_stride + rk,
                mask=(rk >= 0) & (num_rows > 1),
                other=0.0,
            ).to(tl.float32)
            acc1 += tl.sum(w_f32 * e1[None, :], axis=1)
        if BLOCK_M >= 4:
            e2 = tl.load(
                embed_ptr + 2 * embed_stride + rk,
                mask=(rk >= 0) & (num_rows > 2),
                other=0.0,
            ).to(tl.float32)
            acc2 += tl.sum(w_f32 * e2[None, :], axis=1)
            e3 = tl.load(
                embed_ptr + 3 * embed_stride + rk,
                mask=(rk >= 0) & (num_rows > 3),
                other=0.0,
            ).to(tl.float32)
            acc3 += tl.sum(w_f32 * e3[None, :], axis=1)

    if W2_IS_FP8:
        w_scale = tl.load(w2_scale_ptr + rv, mask=v_mask, other=1.0).to(tl.float32)
    else:
        w_scale = tl.full((BLOCK_V,), 1.0, dtype=tl.float32)

    _sm120_markov_row_epilogue(
        acc0,
        w_scale,
        base_logits_ptr,
        base_stride_req,
        base_stride_step,
        step_i64,
        num_rows,
        rv,
        v_base,
        v_mask,
        pid_v,
        idx_map_ptr,
        idx_map_stride_req,
        idx_map_stride_step,
        row_mapping_ptr,
        temp_ptr,
        cache_ptr,
        cache_stride_row,
        cache_stride_step,
        partial_max_ptr,
        partial_sum_ptr,
        ROW_IDX=0,
        BLOCK_P=BLOCK_P,
        W2_IS_FP8=W2_IS_FP8,
    )
    if BLOCK_M >= 2:
        _sm120_markov_row_epilogue(
            acc1,
            w_scale,
            base_logits_ptr,
            base_stride_req,
            base_stride_step,
            step_i64,
            num_rows,
            rv,
            v_base,
            v_mask,
            pid_v,
            idx_map_ptr,
            idx_map_stride_req,
            idx_map_stride_step,
            row_mapping_ptr,
            temp_ptr,
            cache_ptr,
            cache_stride_row,
            cache_stride_step,
            partial_max_ptr,
            partial_sum_ptr,
            ROW_IDX=1,
            BLOCK_P=BLOCK_P,
            W2_IS_FP8=W2_IS_FP8,
        )
    if BLOCK_M >= 4:
        _sm120_markov_row_epilogue(
            acc2,
            w_scale,
            base_logits_ptr,
            base_stride_req,
            base_stride_step,
            step_i64,
            num_rows,
            rv,
            v_base,
            v_mask,
            pid_v,
            idx_map_ptr,
            idx_map_stride_req,
            idx_map_stride_step,
            row_mapping_ptr,
            temp_ptr,
            cache_ptr,
            cache_stride_row,
            cache_stride_step,
            partial_max_ptr,
            partial_sum_ptr,
            ROW_IDX=2,
            BLOCK_P=BLOCK_P,
            W2_IS_FP8=W2_IS_FP8,
        )
        _sm120_markov_row_epilogue(
            acc3,
            w_scale,
            base_logits_ptr,
            base_stride_req,
            base_stride_step,
            step_i64,
            num_rows,
            rv,
            v_base,
            v_mask,
            pid_v,
            idx_map_ptr,
            idx_map_stride_req,
            idx_map_stride_step,
            row_mapping_ptr,
            temp_ptr,
            cache_ptr,
            cache_stride_row,
            cache_stride_step,
            partial_max_ptr,
            partial_sum_ptr,
            ROW_IDX=3,
            BLOCK_P=BLOCK_P,
            W2_IS_FP8=W2_IS_FP8,
        )


@triton.jit
def _sm120_load_row_meta(
    idx_map_ptr,
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    temp_ptr,
    step_i64,
    num_rows,
    ROW_IDX: tl.constexpr,
):
    req_state_idx = tl.full((), -1, dtype=tl.int64)
    cache_row_idx = tl.full((), -1, dtype=tl.int64)
    temp = tl.full((), 0.0, dtype=tl.float32)
    if num_rows > ROW_IDX:
        row_i64 = tl.cast(ROW_IDX, tl.int64)
        req_state_idx = tl.load(
            idx_map_ptr + row_i64 * idx_map_stride_req + step_i64 * idx_map_stride_step
        ).to(tl.int64)
        is_valid = req_state_idx >= 0
        safe_req = tl.maximum(req_state_idx, 0)
        cache_row_idx = draft_logits_row(req_state_idx, row_mapping_ptr)
        temp = tl.load(temp_ptr + safe_req, mask=is_valid, other=0.0).to(tl.float32)
    return req_state_idx, cache_row_idx, temp


@triton.jit
def _sm120_markov_subtile_merge(
    acc,  # [SUB_V] fp32
    w_scale,  # [SUB_V] fp32
    base_logits_ptr,
    base_stride_req,
    base_stride_step,
    step_i64,
    num_rows,
    rv,
    sub_v_base,
    v_mask,
    req_state_idx,
    cache_row_idx,
    temp,
    cache_ptr,
    cache_stride_row,
    cache_stride_step,
    run_max,
    run_sum,
    run_arg,
    ROW_IDX: tl.constexpr,
    W2_IS_FP8: tl.constexpr,
):
    if num_rows > ROW_IDX:
        if W2_IS_FP8:
            acc = acc * w_scale
        bias = acc.to(tl.bfloat16).to(tl.float32)
        row_i64 = tl.cast(ROW_IDX, tl.int64)
        base_vec = tl.load(
            base_logits_ptr
            + row_i64 * base_stride_req
            + step_i64 * base_stride_step
            + rv,
            mask=v_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        logits = (base_vec + bias).to(cache_ptr.dtype.element_ty)

        write_cache = (req_state_idx >= 0) & (cache_row_idx >= 0)
        safe_cache_row = tl.maximum(cache_row_idx, 0)
        cache_ptrs = (
            cache_ptr
            + safe_cache_row * cache_stride_row
            + step_i64 * cache_stride_step
            + rv
        )
        tl.store(
            cache_ptrs,
            logits,
            mask=v_mask & write_cache,
            eviction_policy="evict_first",
        )

        logits_f32 = tl.where(v_mask, logits.to(tl.float32), -float("inf"))
        if temp != 0.0:
            scaled = tl.where(v_mask, logits_f32 * (_LOG2E / temp), -float("inf"))
            sub_max = tl.max(scaled, axis=0).to(tl.float32)
            shifted = tl.where(
                v_mask & (scaled > -float("inf")), scaled - sub_max, -float("inf")
            )
            sub_sum = tl.sum(tl.exp2(shifted), axis=0).to(tl.float32)
            new_max = tl.maximum(run_max, sub_max).to(tl.float32)
            run_scale = tl.where(
                run_max > -float("inf"), tl.exp2(run_max - new_max), 0.0
            ).to(tl.float32)
            sub_scale = tl.where(
                sub_max > -float("inf"), tl.exp2(sub_max - new_max), 0.0
            ).to(tl.float32)
            run_sum = (run_sum * run_scale + sub_sum * sub_scale).to(tl.float32)
            run_max = new_max
        else:
            g_val, g_idx = tl.max(
                logits_f32,
                axis=0,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            g_val = g_val.to(tl.float32)
            g_global = (sub_v_base + g_idx).to(tl.int32)
            take = g_val > run_max
            run_arg = tl.where(take, g_global, run_arg).to(tl.int32)
            run_max = tl.where(take, g_val, run_max).to(tl.float32)
    return run_max, run_sum, run_arg


@triton.jit
def _sm120_store_row_partial(
    num_rows,
    pid_v,
    temp,
    run_max,
    run_sum,
    run_arg,
    partial_max_ptr,
    partial_sum_ptr,
    ROW_IDX: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    if num_rows > ROW_IDX:
        out_off = tl.cast(ROW_IDX, tl.int64) * BLOCK_P + pid_v
        tl.store(partial_max_ptr + out_off, run_max)
        out_sum = tl.where(temp != 0.0, run_sum, run_arg.to(tl.float32))
        tl.store(partial_sum_ptr + out_off, out_sum)


@triton.jit(do_not_specialize=["step", "num_rows"])
def _sm120_fused_markov_w2_sample_low_m_v2_kernel(
    embed_ptr,  # [num_rows, RANK] bf16
    embed_stride,
    w2_ptr,  # [VOCAB, RANK] bf16 or fp8e4nv
    w2_stride,
    base_logits_ptr,  # [num_rows, n_spec, VOCAB] bf16
    base_stride_req,
    base_stride_step,
    step,
    num_rows,
    idx_map_ptr,  # [num_rows, n_spec]
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    temp_ptr,  # [max_num_reqs] fp32
    cache_ptr,  # [cache_rows, cache_steps, VOCAB]
    cache_stride_row,
    cache_stride_step,
    partial_max_ptr,  # [max_num_reqs, BLOCK_P] fp32
    partial_sum_ptr,  # [max_num_reqs, BLOCK_P] fp32
    w2_scale_ptr,  # [VOCAB] fp32 (keyword arg; used if W2_IS_FP8)
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SUB_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    W2_IS_FP8: tl.constexpr = False,
    IS_LAST_STEP: tl.constexpr = False,
):
    """Opt-in SM120 low-C (`1 <= num_rows <= 8`) register-optimal sub-tiled
    `markov_w2` + bias + cache + online-softmax/argmax reduction with
    `row_mapping` (batch-sharded) and L2 eviction hints."""
    pid_v = tl.program_id(0)
    step_i64 = tl.cast(step, tl.int64)
    v_base = pid_v * BLOCK_V
    rv_sub = tl.arange(0, SUB_V)
    rk_base = tl.arange(0, BLOCK_K)
    V_SUBS: tl.constexpr = BLOCK_V // SUB_V

    rs0, cr0, t0 = _sm120_load_row_meta(
        idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
        temp_ptr, step_i64, num_rows, 0,
    )
    rs1 = tl.full((), -1, dtype=tl.int64)
    cr1 = tl.full((), -1, dtype=tl.int64)
    t1 = tl.full((), 0.0, dtype=tl.float32)
    if BLOCK_M >= 2:
        rs1, cr1, t1 = _sm120_load_row_meta(
            idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
            temp_ptr, step_i64, num_rows, 1,
        )
    rs2 = tl.full((), -1, dtype=tl.int64)
    cr2 = tl.full((), -1, dtype=tl.int64)
    t2 = tl.full((), 0.0, dtype=tl.float32)
    rs3 = tl.full((), -1, dtype=tl.int64)
    cr3 = tl.full((), -1, dtype=tl.int64)
    t3 = tl.full((), 0.0, dtype=tl.float32)
    if BLOCK_M >= 4:
        rs2, cr2, t2 = _sm120_load_row_meta(
            idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
            temp_ptr, step_i64, num_rows, 2,
        )
        rs3, cr3, t3 = _sm120_load_row_meta(
            idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
            temp_ptr, step_i64, num_rows, 3,
        )
    rs4 = tl.full((), -1, dtype=tl.int64)
    cr4 = tl.full((), -1, dtype=tl.int64)
    t4 = tl.full((), 0.0, dtype=tl.float32)
    rs5 = tl.full((), -1, dtype=tl.int64)
    cr5 = tl.full((), -1, dtype=tl.int64)
    t5 = tl.full((), 0.0, dtype=tl.float32)
    rs6 = tl.full((), -1, dtype=tl.int64)
    cr6 = tl.full((), -1, dtype=tl.int64)
    t6 = tl.full((), 0.0, dtype=tl.float32)
    rs7 = tl.full((), -1, dtype=tl.int64)
    cr7 = tl.full((), -1, dtype=tl.int64)
    t7 = tl.full((), 0.0, dtype=tl.float32)
    if BLOCK_M >= 8:
        rs4, cr4, t4 = _sm120_load_row_meta(
            idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
            temp_ptr, step_i64, num_rows, 4,
        )
        rs5, cr5, t5 = _sm120_load_row_meta(
            idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
            temp_ptr, step_i64, num_rows, 5,
        )
        rs6, cr6, t6 = _sm120_load_row_meta(
            idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
            temp_ptr, step_i64, num_rows, 6,
        )
        rs7, cr7, t7 = _sm120_load_row_meta(
            idx_map_ptr, idx_map_stride_req, idx_map_stride_step, row_mapping_ptr,
            temp_ptr, step_i64, num_rows, 7,
        )

    rmax0 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum0 = tl.full((), 0.0, dtype=tl.float32)
    rarg0 = tl.cast(v_base, tl.int32)
    rmax1 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum1 = tl.full((), 0.0, dtype=tl.float32)
    rarg1 = tl.cast(v_base, tl.int32)
    rmax2 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum2 = tl.full((), 0.0, dtype=tl.float32)
    rarg2 = tl.cast(v_base, tl.int32)
    rmax3 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum3 = tl.full((), 0.0, dtype=tl.float32)
    rarg3 = tl.cast(v_base, tl.int32)
    rmax4 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum4 = tl.full((), 0.0, dtype=tl.float32)
    rarg4 = tl.cast(v_base, tl.int32)
    rmax5 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum5 = tl.full((), 0.0, dtype=tl.float32)
    rarg5 = tl.cast(v_base, tl.int32)
    rmax6 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum6 = tl.full((), 0.0, dtype=tl.float32)
    rarg6 = tl.cast(v_base, tl.int32)
    rmax7 = tl.full((), -float("inf"), dtype=tl.float32)
    rsum7 = tl.full((), 0.0, dtype=tl.float32)
    rarg7 = tl.cast(v_base, tl.int32)

    for vs in tl.static_range(0, V_SUBS):
        sub_v_base = v_base + vs * SUB_V
        rv = sub_v_base + rv_sub
        v_mask = rv < VOCAB

        acc0 = tl.zeros((SUB_V,), dtype=tl.float32)
        acc1 = tl.zeros((SUB_V,), dtype=tl.float32)
        acc2 = tl.zeros((SUB_V,), dtype=tl.float32)
        acc3 = tl.zeros((SUB_V,), dtype=tl.float32)
        acc4 = tl.zeros((SUB_V,), dtype=tl.float32)
        acc5 = tl.zeros((SUB_V,), dtype=tl.float32)
        acc6 = tl.zeros((SUB_V,), dtype=tl.float32)
        acc7 = tl.zeros((SUB_V,), dtype=tl.float32)

        for k0 in tl.static_range(0, RANK, BLOCK_K):
            rk = k0 + rk_base
            if IS_LAST_STEP:
                w_tile = tl.load(
                    w2_ptr + rv[:, None].to(tl.int64) * w2_stride + rk[None, :],
                    mask=v_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
            else:
                w_tile = tl.load(
                    w2_ptr + rv[:, None].to(tl.int64) * w2_stride + rk[None, :],
                    mask=v_mask[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
            if W2_IS_FP8:
                w_f32 = w_tile.to(tl.bfloat16).to(tl.float32)
            else:
                w_f32 = w_tile.to(tl.float32)

            e0 = tl.load(embed_ptr + rk).to(tl.float32)
            acc0 += tl.sum(w_f32 * e0[None, :], axis=1)
            if BLOCK_M >= 2:
                e1 = tl.load(
                    embed_ptr + embed_stride + rk,
                    mask=(rk >= 0) & (num_rows > 1),
                    other=0.0,
                ).to(tl.float32)
                acc1 += tl.sum(w_f32 * e1[None, :], axis=1)
            if BLOCK_M >= 4:
                e2 = tl.load(
                    embed_ptr + 2 * embed_stride + rk,
                    mask=(rk >= 0) & (num_rows > 2),
                    other=0.0,
                ).to(tl.float32)
                acc2 += tl.sum(w_f32 * e2[None, :], axis=1)
                e3 = tl.load(
                    embed_ptr + 3 * embed_stride + rk,
                    mask=(rk >= 0) & (num_rows > 3),
                    other=0.0,
                ).to(tl.float32)
                acc3 += tl.sum(w_f32 * e3[None, :], axis=1)
            if BLOCK_M >= 8:
                e4 = tl.load(
                    embed_ptr + 4 * embed_stride + rk,
                    mask=(rk >= 0) & (num_rows > 4),
                    other=0.0,
                ).to(tl.float32)
                acc4 += tl.sum(w_f32 * e4[None, :], axis=1)
                e5 = tl.load(
                    embed_ptr + 5 * embed_stride + rk,
                    mask=(rk >= 0) & (num_rows > 5),
                    other=0.0,
                ).to(tl.float32)
                acc5 += tl.sum(w_f32 * e5[None, :], axis=1)
                e6 = tl.load(
                    embed_ptr + 6 * embed_stride + rk,
                    mask=(rk >= 0) & (num_rows > 6),
                    other=0.0,
                ).to(tl.float32)
                acc6 += tl.sum(w_f32 * e6[None, :], axis=1)
                e7 = tl.load(
                    embed_ptr + 7 * embed_stride + rk,
                    mask=(rk >= 0) & (num_rows > 7),
                    other=0.0,
                ).to(tl.float32)
                acc7 += tl.sum(w_f32 * e7[None, :], axis=1)

        if W2_IS_FP8:
            if IS_LAST_STEP:
                w_scale = tl.load(
                    w2_scale_ptr + rv,
                    mask=v_mask,
                    other=1.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                w_scale = tl.load(
                    w2_scale_ptr + rv,
                    mask=v_mask,
                    other=1.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
        else:
            w_scale = tl.full((SUB_V,), 1.0, dtype=tl.float32)

        rmax0, rsum0, rarg0 = _sm120_markov_subtile_merge(
            acc0, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
            step_i64, num_rows, rv, sub_v_base, v_mask, rs0, cr0, t0,
            cache_ptr, cache_stride_row, cache_stride_step,
            rmax0, rsum0, rarg0, 0, W2_IS_FP8,
        )
        if BLOCK_M >= 2:
            rmax1, rsum1, rarg1 = _sm120_markov_subtile_merge(
                acc1, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
                step_i64, num_rows, rv, sub_v_base, v_mask, rs1, cr1, t1,
                cache_ptr, cache_stride_row, cache_stride_step,
                rmax1, rsum1, rarg1, 1, W2_IS_FP8,
            )
        if BLOCK_M >= 4:
            rmax2, rsum2, rarg2 = _sm120_markov_subtile_merge(
                acc2, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
                step_i64, num_rows, rv, sub_v_base, v_mask, rs2, cr2, t2,
                cache_ptr, cache_stride_row, cache_stride_step,
                rmax2, rsum2, rarg2, 2, W2_IS_FP8,
            )
            rmax3, rsum3, rarg3 = _sm120_markov_subtile_merge(
                acc3, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
                step_i64, num_rows, rv, sub_v_base, v_mask, rs3, cr3, t3,
                cache_ptr, cache_stride_row, cache_stride_step,
                rmax3, rsum3, rarg3, 3, W2_IS_FP8,
            )
        if BLOCK_M >= 8:
            rmax4, rsum4, rarg4 = _sm120_markov_subtile_merge(
                acc4, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
                step_i64, num_rows, rv, sub_v_base, v_mask, rs4, cr4, t4,
                cache_ptr, cache_stride_row, cache_stride_step,
                rmax4, rsum4, rarg4, 4, W2_IS_FP8,
            )
            rmax5, rsum5, rarg5 = _sm120_markov_subtile_merge(
                acc5, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
                step_i64, num_rows, rv, sub_v_base, v_mask, rs5, cr5, t5,
                cache_ptr, cache_stride_row, cache_stride_step,
                rmax5, rsum5, rarg5, 5, W2_IS_FP8,
            )
            rmax6, rsum6, rarg6 = _sm120_markov_subtile_merge(
                acc6, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
                step_i64, num_rows, rv, sub_v_base, v_mask, rs6, cr6, t6,
                cache_ptr, cache_stride_row, cache_stride_step,
                rmax6, rsum6, rarg6, 6, W2_IS_FP8,
            )
            rmax7, rsum7, rarg7 = _sm120_markov_subtile_merge(
                acc7, w_scale, base_logits_ptr, base_stride_req, base_stride_step,
                step_i64, num_rows, rv, sub_v_base, v_mask, rs7, cr7, t7,
                cache_ptr, cache_stride_row, cache_stride_step,
                rmax7, rsum7, rarg7, 7, W2_IS_FP8,
            )

    _sm120_store_row_partial(
        num_rows, pid_v, t0, rmax0, rsum0, rarg0,
        partial_max_ptr, partial_sum_ptr, 0, BLOCK_P,
    )
    if BLOCK_M >= 2:
        _sm120_store_row_partial(
            num_rows, pid_v, t1, rmax1, rsum1, rarg1,
            partial_max_ptr, partial_sum_ptr, 1, BLOCK_P,
        )
    if BLOCK_M >= 4:
        _sm120_store_row_partial(
            num_rows, pid_v, t2, rmax2, rsum2, rarg2,
            partial_max_ptr, partial_sum_ptr, 2, BLOCK_P,
        )
        _sm120_store_row_partial(
            num_rows, pid_v, t3, rmax3, rsum3, rarg3,
            partial_max_ptr, partial_sum_ptr, 3, BLOCK_P,
        )
    if BLOCK_M >= 8:
        _sm120_store_row_partial(
            num_rows, pid_v, t4, rmax4, rsum4, rarg4,
            partial_max_ptr, partial_sum_ptr, 4, BLOCK_P,
        )
        _sm120_store_row_partial(
            num_rows, pid_v, t5, rmax5, rsum5, rarg5,
            partial_max_ptr, partial_sum_ptr, 5, BLOCK_P,
        )
        _sm120_store_row_partial(
            num_rows, pid_v, t6, rmax6, rsum6, rarg6,
            partial_max_ptr, partial_sum_ptr, 6, BLOCK_P,
        )
        _sm120_store_row_partial(
            num_rows, pid_v, t7, rmax7, rsum7, rarg7,
            partial_max_ptr, partial_sum_ptr, 7, BLOCK_P,
        )


@triton.jit(do_not_specialize=["step", "num_rows"])
def _sm120_fused_markov_w2_sample_kernel(
    embed_ptr,  # [num_rows, RANK] bf16
    embed_stride,
    w2_ptr,  # [VOCAB, RANK] bf16 or fp8e4nv
    w2_stride,
    base_logits_ptr,  # [num_rows, n_spec, VOCAB] bf16
    base_stride_req,
    base_stride_step,
    step,
    num_rows,
    idx_map_ptr,  # [num_rows, n_spec]
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    temp_ptr,  # [max_num_reqs] fp32
    cache_ptr,  # [cache_rows, cache_steps, VOCAB]
    cache_stride_row,
    cache_stride_step,
    partial_max_ptr,  # [max_num_reqs, BLOCK_P] fp32
    partial_sum_ptr,  # [max_num_reqs, BLOCK_P] fp32
    w2_scale_ptr,  # [VOCAB] fp32 (keyword arg; used if W2_IS_FP8)
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    M_SUBS: tl.constexpr = 1,
    W2_IS_FP8: tl.constexpr = False,
):
    """Single-pass SM120 Tensor-Core `markov_w2` GEMM + bias-add + cache write +
    block reduction with `row_mapping` (batch-sharded) support.

    Eliminates materializing `[num_rows, VOCAB]` bias per Markov step so the
    66.2 MB `markov_w2` weight stays L2-resident across all draft steps; for
    `64 < num_rows <= 128`, `M_SUBS=2` covers 128 rows per CTA (`grid_m == 1`)
    with L1 reuse of `w2` and zero register spills.
    """
    pid_v = tl.program_id(0)
    pid_m = tl.program_id(1)
    step_i64 = tl.cast(step, tl.int64)

    v_base = pid_v * BLOCK_V
    rv = v_base + tl.arange(0, BLOCK_V)
    v_mask = rv < VOCAB
    rk_base = tl.arange(0, BLOCK_K)

    for m_sub in range(M_SUBS):
        row_base = (pid_m * M_SUBS + m_sub) * BLOCK_M
        if row_base < num_rows:
            rm = row_base + tl.arange(0, BLOCK_M)
            m_mask = rm < num_rows

            acc = tl.zeros((BLOCK_M, BLOCK_V), dtype=tl.float32)
            for k0 in tl.static_range(0, RANK, BLOCK_K):
                rk = k0 + rk_base
                e_tile = tl.load(
                    embed_ptr + rm[:, None].to(tl.int64) * embed_stride + rk[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                )
                w_tile = tl.load(
                    w2_ptr + rv[:, None].to(tl.int64) * w2_stride + rk[None, :],
                    mask=v_mask[:, None],
                    other=0.0,
                )
                if W2_IS_FP8:
                    w_tile = w_tile.to(tl.bfloat16)
                acc = tl.dot(e_tile, tl.trans(w_tile), acc)

            if W2_IS_FP8:
                w_scale = tl.load(w2_scale_ptr + rv, mask=v_mask, other=1.0).to(
                    tl.float32
                )
                acc = acc * w_scale[None, :]

            bias = acc.to(tl.bfloat16).to(tl.float32)
            base_tile = tl.load(
                base_logits_ptr
                + rm[:, None].to(tl.int64) * base_stride_req
                + step_i64 * base_stride_step
                + rv[None, :],
                mask=m_mask[:, None] & v_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            logits = (base_tile + bias).to(cache_ptr.dtype.element_ty)

            req_state_idx = tl.load(
                idx_map_ptr
                + rm.to(tl.int64) * idx_map_stride_req
                + step_i64 * idx_map_stride_step,
                mask=m_mask,
                other=-1,
            ).to(tl.int64)
            is_valid = m_mask & (req_state_idx >= 0)
            safe_req = tl.maximum(req_state_idx, 0)
            cache_row_idx = draft_logits_row(req_state_idx, row_mapping_ptr)
            write_cache = is_valid & (cache_row_idx >= 0)
            safe_cache_row = tl.maximum(cache_row_idx, 0)
            cache_ptrs = (
                cache_ptr
                + safe_cache_row[:, None] * cache_stride_row
                + step_i64 * cache_stride_step
                + rv[None, :]
            )
            tl.store(cache_ptrs, logits, mask=write_cache[:, None] & v_mask[None, :])

            logits_f32 = tl.where(v_mask[None, :], logits.to(tl.float32), -float("inf"))
            temp = tl.load(temp_ptr + safe_req, mask=is_valid, other=0.0).to(
                tl.float32
            )
            is_stoch = temp != 0.0
            safe_temp = tl.where(is_stoch, temp, 1.0)

            g_val, g_idx = tl.max(
                logits_f32,
                axis=1,
                return_indices=True,
                return_indices_tie_break_left=True,
            )
            scaled = tl.where(
                v_mask[None, :],
                logits_f32 * (_LOG2E / safe_temp[:, None]),
                -float("inf"),
            )
            s_max = tl.max(scaled, axis=1)
            shifted = tl.where(
                v_mask[None, :] & (scaled > -float("inf")),
                scaled - s_max[:, None],
                -float("inf"),
            )
            s_sum = tl.sum(tl.exp2(shifted), axis=1)

            out_max = tl.where(is_stoch, s_max, g_val)
            out_sum = tl.where(is_stoch, s_sum, (v_base + g_idx).to(tl.float32))
            out_offs = rm.to(tl.int64) * BLOCK_P + pid_v
            tl.store(partial_max_ptr + out_offs, out_max, mask=m_mask)
            tl.store(partial_sum_ptr + out_offs, out_sum, mask=m_mask)


@triton.jit(do_not_specialize=["step"])
def _sm120_markov_select_kernel(
    step,
    idx_map_ptr,
    idx_map_stride_req,
    idx_map_stride_step,
    row_mapping_ptr,
    sample_pos_ptr,
    sample_pos_stride_req,
    sample_pos_stride_step,
    temp_ptr,
    seeds_ptr,
    cache_ptr,
    cache_stride_row,
    cache_stride_step,
    out_tokens_ptr,
    out_tokens_stride_req,
    out_tokens_stride_step,
    embed_weight_ptr,
    embed_weight_stride,
    embed_out_ptr,
    embed_out_stride,
    partial_max_ptr,
    partial_sum_ptr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    GATHER_NEXT_EMBED: tl.constexpr,
):
    """Select token from SM120 fused `markov_w2` partials, reading only the
    winning `BLOCK_SIZE` slice from `DraftLogitsCache` (L2-hot) when
    `temp != 0.0`, supporting both replicated and sharded `row_mapping`."""
    req = tl.program_id(0).to(tl.int64)
    step_i64 = tl.cast(step, tl.int64)
    req_state_idx = tl.load(
        idx_map_ptr + req * idx_map_stride_req + step_i64 * idx_map_stride_step
    ).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
        tl.float32
    )

    p = tl.arange(0, BLOCK_P)
    p_mask = p < tl.cdiv(VOCAB, BLOCK_SIZE)
    values = tl.load(
        partial_max_ptr + req * BLOCK_P + p, mask=p_mask, other=-float("inf")
    )
    sums = tl.load(partial_sum_ptr + req * BLOCK_P + p, mask=p_mask, other=0.0)

    if temp != 0.0:
        seed = spec_step_seed(
            tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0), step
        )
        pos = (
            tl.load(
                sample_pos_ptr
                + req * sample_pos_stride_req
                + step_i64 * sample_pos_stride_step
            )
            - 1
            + _DRAFT_NOISE_SALT
        )
        top = tl.max(values, axis=0)
        mass = tl.where(
            (sums > 0.0) & (values > -float("inf")),
            sums * tl.exp2(values - top),
            0.0,
        )
        cum = tl.cumsum(mass, axis=0)
        target = murmur3_uniform32(seed, pos, tl.full((), VOCAB, tl.int32)) * tl.sum(
            mass, axis=0
        )
        last = tl.max(tl.where(mass > 0.0, p, 0), axis=0)
        blk = tl.minimum(tl.sum((cum <= target).to(tl.int32)), last)
        at_blk = p == blk
        blk_max = tl.sum(tl.where(at_blk, values, 0.0))
        target = (target - tl.sum(tl.where(at_blk, cum - mass, 0.0))) * tl.exp2(
            top - blk_max
        )

        i = tl.arange(0, BLOCK_SIZE)
        offs = blk * BLOCK_SIZE + i
        v_mask = offs < VOCAB
        cache_row_idx = draft_logits_row(req_state_idx, row_mapping_ptr)
        safe_cache_row = tl.maximum(cache_row_idx, 0)
        has_cache_row = cache_row_idx >= 0
        cached = tl.load(
            cache_ptr
            + safe_cache_row * cache_stride_row
            + step_i64 * cache_stride_step
            + offs,
            mask=v_mask & has_cache_row,
            other=-float("inf"),
        )
        scaled = cached.to(tl.float32) * (_LOG2E / temp)
        weights = tl.where(
            v_mask & (scaled > -float("inf")),
            tl.exp2(scaled - blk_max),
            0.0,
        )
        last_tok = tl.max(tl.where(weights > 0.0, i, 0), axis=0)
        idx = tl.sum((tl.cumsum(weights, axis=0) <= target).to(tl.int32))
        token = (blk * BLOCK_SIZE + tl.minimum(idx, last_tok)).to(tl.int64)
    else:
        winner = tl.argmax(values, axis=0, tie_break_left=True)
        token = tl.sum(tl.where(p == winner, sums, 0.0)).to(tl.int64)

    token = tl.minimum(tl.maximum(token, 0), VOCAB - 1)
    tl.store(
        out_tokens_ptr
        + req * out_tokens_stride_req
        + step_i64 * out_tokens_stride_step,
        token,
    )

    if GATHER_NEXT_EMBED:
        r = tl.arange(0, BLOCK_R)
        r_mask = r < RANK
        emb = tl.load(
            embed_weight_ptr + token * embed_weight_stride + r,
            mask=r_mask,
            other=0.0,
        )
        tl.store(
            embed_out_ptr + req * embed_out_stride + r,
            emb.to(embed_out_ptr.dtype.element_ty),
            mask=r_mask,
        )


def _get_markov_w1_weight(model: nn.Module) -> torch.Tensor | None:
    """Return contiguous 2-D `markov_w1.weight` for non-recurrent Markov heads."""
    if getattr(model, "has_recurrent_markov_head", False):
        return None
    inner = getattr(model, "model", None)
    markov_head = getattr(inner, "markov_head", None)
    markov_w1 = getattr(markov_head, "markov_w1", None)
    if not isinstance(markov_w1, nn.Embedding):
        return None
    weight = markov_w1.weight
    if weight.ndim != 2 or weight.stride(-1) != 1:
        return None
    return weight


class FusedMarkovChainSampler:
    """Fused sequential Markov chain sampler for `DSparkSpeculator`.

    Pre-allocates its scratch buffers once at `load_model` so CUDA graphs see
    fixed addresses across replays. Supports probabilistic (`temperature > 0`)
    and greedy (`temperature == 0`) requests in the same batch, replicated and
    batch-sharded `DraftLogitsCache`, narrowed draft blocks (`n_spec <=
    num_steps`), `DSparkConfidenceHead`, arbitrary `markov_rank`, and
    recurrent Markov heads.
    """

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        vocab_size: int,
        device: torch.device,
        *,
        markov_rank: int | None = None,
        embed_dtype: torch.dtype | None = None,
        record_markov_embeds: bool = False,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.num_steps = num_steps
        self.vocab_size = vocab_size
        self.num_blocks = cdiv(vocab_size, _BLOCK_SIZE)
        self.block_p = next_power_of_2(self.num_blocks)
        self.record_markov_embeds = record_markov_embeds
        self.rank = markov_rank
        self.block_r = next_power_of_2(markov_rank) if markov_rank else 1

        self.partial_max = torch.empty(
            (max_num_reqs, self.block_p), dtype=torch.float32, device=device
        )
        self.partial_sum = torch.empty_like(self.partial_max)

        self.sm120_num_blocks = cdiv(vocab_size, _SM120_BLOCK_V)
        self.sm120_block_p = next_power_of_2(self.sm120_num_blocks)
        self.sm120_v2_num_blocks = cdiv(vocab_size, _SM120_LOW_M_V2_BLOCK_V)
        self.sm120_v2_block_p = next_power_of_2(self.sm120_v2_num_blocks)
        self.sm120_partial_max: torch.Tensor | None = None
        self.sm120_partial_sum: torch.Tensor | None = None
        if (
            envs.VLLM_DSPARK_SHARDED_FUSED_MARKOV
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            self.sm120_partial_max = torch.empty(
                (max_num_reqs, self.sm120_block_p),
                dtype=torch.float32,
                device=device,
            )
            self.sm120_partial_sum = torch.empty_like(self.sm120_partial_max)

        self.markov_embeds: torch.Tensor | None = None
        self.markov_embed: torch.Tensor | None = None
        if markov_rank is not None and embed_dtype is not None:
            if record_markov_embeds:
                # Layout [num_steps, max_num_reqs, rank] keeps each step slice
                # contiguous for quantized (FP8/FP4) markov_bias GEMMs.
                self.markov_embeds = torch.empty(
                    (num_steps, max_num_reqs, markov_rank),
                    dtype=embed_dtype,
                    device=device,
                )
            else:
                self.markov_embed = torch.empty(
                    (max_num_reqs, markov_rank),
                    dtype=embed_dtype,
                    device=device,
                )

    @classmethod
    def maybe_create(cls, spec: "DSparkSpeculator") -> "FusedMarkovChainSampler | None":
        if (
            not HAS_TRITON
            or spec.device.type == "cpu"
            or not current_platform.is_cuda_alike()
        ):
            return None
        if (
            spec.draft_logits is None
            or spec._d2t_scatter_index is not None
            or spec.draft_watermarker is not None
            or spec.acceptance_estimator is not None
            or spec.use_fp64_gumbel
            or spec._draft_topk is not None
            or hasattr(spec.model, "apply_output_logit_transform")
        ):
            return None

        vocab_size = spec.draft_logits.values.shape[-1]
        if vocab_size <= 0 or vocab_size >= _MAX_EXACT_FP32_VOCAB:
            return None

        w1_weight = _get_markov_w1_weight(spec.model)
        markov_rank: int | None = None
        embed_dtype: torch.dtype | None = None
        if w1_weight is not None:
            if w1_weight.shape[0] < vocab_size:
                return None
            markov_rank = int(w1_weight.shape[1])
            embed_dtype = w1_weight.dtype
        elif spec.use_confidence_head:
            # Recurrent heads compute markov_embed via model.markov_step; infer
            # rank lazily via Python list stacking when markov_w1 is absent.
            markov_rank = None

        if envs.VLLM_DSPARK_MARKOV_L2_PERSIST:
            prepare_markov_l2_persist(get_markov_l2_persist_weight(spec.model))

        return cls(
            max_num_reqs=spec.max_num_reqs,
            num_steps=spec.num_speculative_steps,
            vocab_size=vocab_size,
            device=spec.device,
            markov_rank=markov_rank,
            embed_dtype=embed_dtype,
            record_markov_embeds=spec.use_confidence_head,
        )

    def run(
        self,
        spec: "DSparkSpeculator",
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> tuple[bool, torch.Tensor | None]:
        """Run the fused Markov chain, writing drafts into `out_tokens`.

        Returns:
            `(ran_fused, markov_embeds)`. When `ran_fused` is False, nothing
            was modified and the caller must run the stock loop. When True,
            `markov_embeds` is `[num_rows, n_spec, rank]` if
            `spec.use_confidence_head` is True, otherwise `None`.

        """
        assert spec.draft_logits is not None
        num_rows, n_spec, vocab_size = base_logits.shape
        if (
            num_rows == 0
            or num_rows > self.max_num_reqs
            or n_spec <= 0
            or n_spec > self.num_steps
            or vocab_size != self.vocab_size
            or base_logits.stride(-1) != 1
        ):
            return False, None

        cache = spec.draft_logits.values
        if cache.stride(-1) != 1:
            return False, None
        row_mapping = spec.draft_logits.row_mapping

        prev_tokens = prev[prev_indices] if prev_indices is not None else prev
        hidden_by_step = hidden.view(num_rows, n_spec, -1)
        model: Any = spec.model
        w1_weight = _get_markov_w1_weight(model)
        can_fuse_w1 = (
            w1_weight is not None
            and self.rank is not None
            and w1_weight.shape[1] == self.rank
        )

        state: torch.Tensor | None = None
        markov_embed, state = spec._markov_step(
            prev_tokens, hidden_by_step[:, 0], state
        )
        collected_embeds: list[torch.Tensor] | None = None
        if spec.use_confidence_head:
            if self.markov_embeds is not None and markov_embed.shape[-1] == self.rank:
                self.markov_embeds[0, :num_rows].copy_(markov_embed)
            else:
                collected_embeds = [markov_embed]

        sm120_eligible = (
            envs.VLLM_DSPARK_SHARDED_FUSED_MARKOV
            and self.sm120_partial_max is not None
            and self.sm120_partial_sum is not None
            # Every valid row (`req_state_idx >= 0`) must have a local row
            # in `DraftLogitsCache` so `_sm120_markov_select_kernel` can
            # read back the winning block without materializing `bias`.
            and (row_mapping is None or spec._sharded_sequential_comm is not None)
            and not getattr(model, "has_recurrent_markov_head", False)
        )
        embed_rank = int(markov_embed.shape[-1])
        w2_fp8_pair = (
            model.markov_bias_weight_fp8()
            if (sm120_eligible and hasattr(model, "markov_bias_weight_fp8"))
            else None
        )
        w2_is_fp8 = False
        w2_scale = self.sm120_partial_max
        if w2_fp8_pair is not None:
            w2_q, w2_s = w2_fp8_pair
            if (
                w2_q.is_cuda
                and w2_q.dtype == torch.float8_e4m3fn
                and w2_q.is_contiguous()
                and w2_q.shape == (self.vocab_size, embed_rank)
                and w2_s.is_cuda
                and w2_s.dtype == torch.float32
                and w2_s.is_contiguous()
                and w2_s.shape == (self.vocab_size,)
            ):
                w2 = w2_q
                w2_scale = w2_s
                w2_is_fp8 = True
            else:
                w2 = None
        else:
            w2 = (
                model.markov_bias_weight()
                if (sm120_eligible and hasattr(model, "markov_bias_weight"))
                else None
            )
        use_sm120_fused_w2 = (
            w2 is not None
            and w2.is_cuda
            and (w2_is_fp8 or w2.dtype == torch.bfloat16)
            and w2.is_contiguous()
            and w2.shape == (self.vocab_size, embed_rank)
            and embed_rank > 0
            and embed_rank % _SM120_BLOCK_K == 0
            and base_logits.is_cuda
            and base_logits.dtype == torch.bfloat16
            and markov_embed.is_cuda
            and markov_embed.dtype == torch.bfloat16
            and markov_embed.stride(-1) == 1
        )
        low_m_v2_block = _sm120_fused_markov_low_m_v2_block(num_rows)
        low_m_block = (
            None
            if low_m_v2_block is not None
            else _sm120_fused_markov_low_m_block(num_rows)
        )
        if use_sm120_fused_w2:
            block_m, m_subs, num_warps_w2, grid_m = _sm120_fused_markov_tile_config(
                num_rows
            )

        dummy_embed = markov_embed
        persist_w2 = (
            w2
            if w2 is not None
            else (
                get_markov_l2_persist_weight(model)
                if envs.VLLM_DSPARK_MARKOV_L2_PERSIST
                else None
            )
        )
        with markov_l2_persist_window(persist_w2, num_steps=n_spec) as persist_win:
            for step in range(n_spec):
                is_last_step = step == n_spec - 1
                if n_spec > 1 and is_last_step:
                    persist_win.demote_to_streaming()
                gather_next = (step + 1 < n_spec) and can_fuse_w1
                if gather_next:
                    assert w1_weight is not None
                    if self.markov_embeds is not None:
                        next_embed = self.markov_embeds[step + 1, :num_rows]
                    else:
                        assert self.markov_embed is not None
                        next_embed = self.markov_embed[:num_rows]
                    embed_weight_ptr = w1_weight
                    embed_weight_stride = w1_weight.stride(0)
                    embed_out_ptr = next_embed
                    embed_out_stride = next_embed.stride(0)
                else:
                    next_embed = dummy_embed
                    embed_weight_ptr = dummy_embed
                    embed_weight_stride = 0
                    embed_out_ptr = dummy_embed
                    embed_out_stride = 0

                if use_sm120_fused_w2:
                    assert w2 is not None
                    assert w2_scale is not None
                    assert self.sm120_partial_max is not None
                    assert self.sm120_partial_sum is not None
                    if markov_embed.stride(-1) != 1:
                        markov_embed = markov_embed.contiguous()
                    select_block_v = (
                        _SM120_LOW_M_V2_BLOCK_V
                        if low_m_v2_block is not None
                        else _SM120_BLOCK_V
                    )
                    select_block_p = (
                        self.sm120_v2_block_p
                        if low_m_v2_block is not None
                        else self.sm120_block_p
                    )
                    if low_m_v2_block is not None:
                        _sm120_fused_markov_w2_sample_low_m_v2_kernel[
                            (self.sm120_v2_num_blocks,)
                        ](
                            markov_embed,
                            markov_embed.stride(0),
                            w2,
                            w2.stride(0),
                            base_logits,
                            base_logits.stride(0),
                            base_logits.stride(1),
                            step,
                            num_rows,
                            idx_map,
                            idx_map.stride(0),
                            idx_map.stride(1),
                            row_mapping,
                            spec.temperature,
                            cache,
                            cache.stride(0),
                            cache.stride(1),
                            self.sm120_partial_max,
                            self.sm120_partial_sum,
                            w2_scale_ptr=w2_scale,
                            VOCAB=self.vocab_size,
                            RANK=embed_rank,
                            BLOCK_M=low_m_v2_block,
                            BLOCK_V=_SM120_LOW_M_V2_BLOCK_V,
                            SUB_V=_SM120_LOW_M_V2_SUB_V,
                            BLOCK_K=_SM120_BLOCK_K,
                            BLOCK_P=select_block_p,
                            W2_IS_FP8=w2_is_fp8,
                            IS_LAST_STEP=is_last_step,
                            num_warps=4,
                            num_stages=2,
                        )
                    elif low_m_block is not None:
                        _sm120_fused_markov_w2_sample_low_m_kernel[
                            (self.sm120_num_blocks,)
                        ](
                            markov_embed,
                            markov_embed.stride(0),
                            w2,
                            w2.stride(0),
                            base_logits,
                            base_logits.stride(0),
                            base_logits.stride(1),
                            step,
                            num_rows,
                            idx_map,
                            idx_map.stride(0),
                            idx_map.stride(1),
                            row_mapping,
                            spec.temperature,
                            cache,
                            cache.stride(0),
                            cache.stride(1),
                            self.sm120_partial_max,
                            self.sm120_partial_sum,
                            w2_scale_ptr=w2_scale,
                            VOCAB=self.vocab_size,
                            RANK=embed_rank,
                            BLOCK_M=low_m_block,
                            BLOCK_V=_SM120_BLOCK_V,
                            BLOCK_K=_SM120_BLOCK_K,
                            BLOCK_P=self.sm120_block_p,
                            W2_IS_FP8=w2_is_fp8,
                            num_warps=4,
                            num_stages=2,
                        )
                    else:
                        _sm120_fused_markov_w2_sample_kernel[
                            (self.sm120_num_blocks, grid_m)
                        ](
                            markov_embed,
                            markov_embed.stride(0),
                            w2,
                            w2.stride(0),
                            base_logits,
                            base_logits.stride(0),
                            base_logits.stride(1),
                            step,
                            num_rows,
                            idx_map,
                            idx_map.stride(0),
                            idx_map.stride(1),
                            row_mapping,
                            spec.temperature,
                            cache,
                            cache.stride(0),
                            cache.stride(1),
                            self.sm120_partial_max,
                            self.sm120_partial_sum,
                            w2_scale_ptr=w2_scale,
                            VOCAB=self.vocab_size,
                            RANK=embed_rank,
                            BLOCK_M=block_m,
                            BLOCK_V=_SM120_BLOCK_V,
                            BLOCK_K=_SM120_BLOCK_K,
                            BLOCK_P=self.sm120_block_p,
                            M_SUBS=m_subs,
                            W2_IS_FP8=w2_is_fp8,
                            num_warps=num_warps_w2,
                            num_stages=3,
                        )
                    _sm120_markov_select_kernel[(num_rows,)](
                        step,
                        idx_map,
                        idx_map.stride(0),
                        idx_map.stride(1),
                        row_mapping,
                        sample_pos,
                        sample_pos.stride(0),
                        sample_pos.stride(1),
                        spec.temperature,
                        spec.seeds,
                        cache,
                        cache.stride(0),
                        cache.stride(1),
                        out_tokens,
                        out_tokens.stride(0),
                        out_tokens.stride(1),
                        embed_weight_ptr,
                        embed_weight_stride,
                        embed_out_ptr,
                        embed_out_stride,
                        self.sm120_partial_max,
                        self.sm120_partial_sum,
                        VOCAB=self.vocab_size,
                        RANK=self.rank or 1,
                        BLOCK_R=self.block_r,
                        BLOCK_SIZE=select_block_v,
                        BLOCK_P=select_block_p,
                        GATHER_NEXT_EMBED=gather_next,
                    )
                else:
                    bias = model.markov_bias(markov_embed)
                    if bias.stride(-1) != 1:
                        bias = bias.contiguous()

                    _markov_sample_kernel[(num_rows, self.num_blocks)](
                        base_logits,
                        base_logits.stride(0),
                        base_logits.stride(1),
                        bias,
                        bias.stride(0),
                        step,
                        idx_map,
                        idx_map.stride(0),
                        idx_map.stride(1),
                        row_mapping,
                        spec.temperature,
                        cache,
                        cache.stride(0),
                        cache.stride(1),
                        self.partial_max,
                        self.partial_sum,
                        VOCAB=self.vocab_size,
                        BLOCK_SIZE=_BLOCK_SIZE,
                        BLOCK_P=self.block_p,
                        num_warps=2,
                    )

                    _markov_select_kernel[(num_rows,)](
                        base_logits,
                        base_logits.stride(0),
                        base_logits.stride(1),
                        bias,
                        bias.stride(0),
                        step,
                        idx_map,
                        idx_map.stride(0),
                        idx_map.stride(1),
                        sample_pos,
                        sample_pos.stride(0),
                        sample_pos.stride(1),
                        spec.temperature,
                        spec.seeds,
                        cache,
                        out_tokens,
                        out_tokens.stride(0),
                        out_tokens.stride(1),
                        embed_weight_ptr,
                        embed_weight_stride,
                        embed_out_ptr,
                        embed_out_stride,
                        self.partial_max,
                        self.partial_sum,
                        VOCAB=self.vocab_size,
                        RANK=self.rank or 1,
                        BLOCK_R=self.block_r,
                        BLOCK_SIZE=_BLOCK_SIZE,
                        BLOCK_P=self.block_p,
                        GATHER_NEXT_EMBED=gather_next,
                    )

                if step + 1 < n_spec:
                    if gather_next:
                        markov_embed = next_embed
                    else:
                        markov_embed, state = spec._markov_step(
                            out_tokens[:, step], hidden_by_step[:, step + 1], state
                        )
                        if spec.use_confidence_head:
                            if collected_embeds is not None:
                                collected_embeds.append(markov_embed)
                            elif self.markov_embeds is not None:
                                self.markov_embeds[step + 1, :num_rows].copy_(
                                    markov_embed
                                )

        if not spec.use_confidence_head:
            return True, None
        if collected_embeds is not None:
            return True, torch.stack(collected_embeds, dim=1)
        assert self.markov_embeds is not None
        return True, self.markov_embeds[:n_spec, :num_rows].transpose(0, 1)
