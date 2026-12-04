# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for vocab-sharded fused DSpark Markov sampling."""

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    _log1p_neg_stable,
    gumbel_noised_argmax,
    murmur3_uniform32,
    murmur3_uniform64,
    spec_step_seed,
)


@triton.jit
def _argmax_index(values, indices, mask, INVALID: tl.constexpr, NAN_WINS: tl.constexpr):
    if NAN_WINS:
        nan_idx = tl.min(tl.where(values != values, indices, INVALID), axis=0)
        if nan_idx < INVALID:
            return nan_idx
        maximum = tl.max(values, axis=0)
        return tl.min(tl.where(mask & (values == maximum), indices, INVALID), axis=0)
    clean = tl.where(values != values, float("-inf"), values)
    maximum = tl.max(clean, axis=0)
    return tl.min(tl.where(mask & (clean == maximum), indices, INVALID), axis=0)


@triton.jit
def _markov_init_embed_kernel(
    input_ids_ptr,
    anchor_idx_ptr,
    w1_ptr,
    w1_stride,
    embed_ptr,
    embed_stride,
    step_embeds_ptr,
    step_embeds_stride0,
    RANK: tl.constexpr,
    RANK_POW2: tl.constexpr,
    STEP_EMBEDS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    anchor_pos = tl.load(anchor_idx_ptr + r).to(tl.int64)
    tok = tl.maximum(tl.load(input_ids_ptr + anchor_pos).to(tl.int64), 0)
    k = tl.arange(0, RANK_POW2)
    kmask = k < RANK
    emb = tl.load(w1_ptr + tok * w1_stride + k, mask=kmask, other=0.0)
    tl.store(embed_ptr + r * embed_stride + k, emb, mask=kmask)
    if STEP_EMBEDS:
        tl.store(step_embeds_ptr + r * step_embeds_stride0 + k, emb, mask=kmask)


@triton.jit(do_not_specialize=["step", "shard_width"])
def _fill_empty_shard_cache_kernel(
    cache_ptr,
    cache_stride0,
    cache_stride1,
    idx_mapping_ptr,
    step,
    shard_width,
    NUM_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    step64 = tl.cast(step, tl.int64)
    req_state_idx = tl.load(idx_mapping_ptr + r * NUM_STEPS + step64).to(tl.int64)
    if req_state_idx < 0:
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    neg_inf = tl.full([BLOCK], float("-inf"), cache_ptr.dtype.element_ty)
    tl.store(
        cache_ptr + req_state_idx * cache_stride0 + step64 * cache_stride1 + cols,
        neg_inf,
        mask=cols < shard_width,
    )


@triton.jit(
    do_not_specialize=["step", "num_reqs", "valid_width", "shard_width", "vocab_start"]
)
def _vocab_sharded_markov_gemv_kernel(
    embed_ptr,
    embed_stride,
    w2_ptr,
    w2_stride,
    base_ptr,
    base_stride,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    idx_mapping_ptr,
    sample_pos_ptr,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,
    out_max_stride,
    out_arg_ptr,
    out_arg_stride,
    step,
    num_reqs,
    valid_width,
    shard_width,
    vocab_start,
    NUM_STEPS: tl.constexpr,
    RANK: tl.constexpr,
    RANK_POW2: tl.constexpr,
    VB: tl.constexpr,
    VT: tl.constexpr,
    K_CHUNK: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    v0 = pid * VB
    step64 = tl.cast(step, tl.int64)
    vocab_start64 = tl.cast(vocab_start, tl.int64)
    val_dtype = tl.float64 if USE_FP64 else tl.float32
    for r in range(num_reqs):
        r64 = tl.cast(r, tl.int64)
        row = r64 * NUM_STEPS + step64
        if HAS_CACHE:
            req_state_idx = tl.load(idx_mapping_ptr + row).to(tl.int64)
            is_valid_req = req_state_idx >= 0
            temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
                tl.float32
            )
            seed = spec_step_seed(
                tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0), step
            )
            pos = tl.load(sample_pos_ptr + row).to(tl.int64) - 1
        else:
            req_state_idx = tl.full((), -1, tl.int64)
            is_valid_req = False
            temp = tl.full((), 0.0, tl.float32)
            seed = tl.full((), 0, tl.int64)
            pos = tl.full((), 0, tl.int64)

        best_val = tl.full((), float("-inf"), val_dtype)
        best_idx = tl.full((), 0, tl.int64) + vocab_start64 + v0
        for t in tl.static_range(0, VB, VT):
            v = v0 + t + tl.arange(0, VT)
            v_valid = v < valid_width
            v_in_shard = v < shard_width
            acc = tl.zeros([VT], dtype=tl.float32)
            for k0 in tl.static_range(0, RANK_POW2, K_CHUNK):
                k = k0 + tl.arange(0, K_CHUNK)
                kmask = k < RANK
                w = tl.load(
                    w2_ptr + v[:, None].to(tl.int64) * w2_stride + k[None, :],
                    mask=v_valid[:, None] & kmask[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                e = tl.load(embed_ptr + r64 * embed_stride + k, mask=kmask, other=0.0)
                acc += tl.sum(w.to(tl.float32) * e[None, :].to(tl.float32), axis=1)
            bias = acc.to(tl.bfloat16).to(tl.float32)
            base = tl.load(
                base_ptr + r64 * base_stride + v,
                mask=v_valid,
                other=float("-inf"),
                eviction_policy="evict_first",
            )
            logits_dt = tl.where(v_valid, base.to(tl.float32) + bias, float("-inf")).to(
                base_ptr.dtype.element_ty
            )
            if HAS_CACHE:
                tl.store(
                    cache_ptr
                    + req_state_idx * cache_stride0
                    + step64 * cache_stride1
                    + v,
                    logits_dt,
                    mask=v_in_shard & is_valid_req,
                )
            lf = logits_dt.to(tl.float32)
            if HAS_CACHE:
                bv, bi = gumbel_noised_argmax(
                    lf,
                    v + vocab_start,
                    v_valid,
                    seed,
                    pos,
                    temp,
                    IS_DRAFTING=True,
                    USE_FP64=USE_FP64,
                    APPLY_TEMPERATURE=True,
                )
                take = ((bv != bv) & (best_val == best_val)) | (
                    (best_val == best_val) & (bv > best_val)
                )
            else:
                lf = tl.where(v_valid & (lf == lf), lf, float("-inf"))
                bv, bi = tl.max(
                    lf, axis=0, return_indices=True, return_indices_tie_break_left=True
                )
                take = bv > best_val
            best_val = tl.where(take, bv, best_val)
            best_idx = tl.where(
                take, (vocab_start64 + v0 + t + bi).to(tl.int64), best_idx
            )
        tl.store(out_max_ptr + r64 * out_max_stride + pid, best_val)
        tl.store(out_arg_ptr + r64 * out_arg_stride + pid, best_idx)


@triton.jit(
    do_not_specialize=["step", "num_reqs", "valid_width", "shard_width", "vocab_start"]
)
def _vocab_sharded_markov_gemm_kernel(
    embed_ptr,
    embed_stride,
    w2_ptr,
    w2_stride,
    base_ptr,
    base_stride,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    idx_mapping_ptr,
    sample_pos_ptr,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,
    out_max_stride,
    out_arg_ptr,
    out_arg_stride,
    step,
    num_reqs,
    valid_width,
    shard_width,
    vocab_start,
    NUM_STEPS: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    K_CHUNK: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    USE_FP64: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_v = tl.program_id(1)
    rows = pid_r * RB + tl.arange(0, RB)
    rmask = rows < num_reqs
    rows64 = rows.to(tl.int64)
    step64 = tl.cast(step, tl.int64)
    vocab_start64 = tl.cast(vocab_start, tl.int64)
    val_dtype = tl.float64 if USE_FP64 else tl.float32

    if HAS_CACHE:
        sample_rows = rows64 * NUM_STEPS + step64
        req_state_idx = tl.load(idx_mapping_ptr + sample_rows, mask=rmask, other=-1).to(
            tl.int64
        )
        is_valid_req = rmask & (req_state_idx >= 0)
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(
            tl.float32
        )
        seed = spec_step_seed(
            tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0), step
        )
        pos = tl.load(sample_pos_ptr + sample_rows, mask=rmask, other=1).to(tl.int64)
        pos = pos - 1 + _DRAFT_NOISE_SALT
    else:
        req_state_idx = tl.full([RB], -1, tl.int64)
        is_valid_req = tl.zeros([RB], dtype=tl.int1)
        temp = tl.zeros([RB], dtype=tl.float32)
        seed = tl.zeros([RB], dtype=tl.int64)
        pos = tl.zeros([RB], dtype=tl.int64)

    v0 = pid_v * VB
    best_val = tl.full([RB], float("-inf"), val_dtype)
    best_idx = tl.full([RB], 0, tl.int64) + vocab_start64 + v0
    for t in tl.static_range(0, VB, VT):
        v = v0 + t + tl.arange(0, VT)
        v_valid = v < valid_width
        v_in_shard = v < shard_width
        acc = tl.zeros([RB, VT], dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, K_CHUNK):
            k = k0 + tl.arange(0, K_CHUNK)
            emb_k = tl.load(
                embed_ptr + rows64[:, None] * embed_stride + k[None, :],
                mask=rmask[:, None],
                other=0.0,
            )
            w_k = tl.load(
                w2_ptr + v[:, None].to(tl.int64) * w2_stride + k[None, :],
                mask=v_valid[:, None],
                other=0.0,
                eviction_policy="evict_last",
            )
            if USE_FP32_DOT:
                acc = tl.dot(
                    emb_k.to(tl.float32), tl.trans(w_k.to(tl.float32)), acc=acc
                )
            else:
                acc = tl.dot(emb_k, tl.trans(w_k), acc=acc)
        bias = acc.to(tl.bfloat16).to(tl.float32)
        base = tl.load(
            base_ptr + rows64[:, None] * base_stride + v[None, :],
            mask=rmask[:, None] & v_valid[None, :],
            other=float("-inf"),
            eviction_policy="evict_first",
        )
        logits_dt = tl.where(
            v_valid[None, :], base.to(tl.float32) + bias, float("-inf")
        ).to(base_ptr.dtype.element_ty)
        if HAS_CACHE:
            tl.store(
                cache_ptr
                + req_state_idx[:, None] * cache_stride0
                + step64 * cache_stride1
                + v[None, :],
                logits_dt,
                mask=is_valid_req[:, None] & v_in_shard[None, :],
            )
        lf = logits_dt.to(tl.float32)
        if HAS_CACHE:
            noisy = temp[:, None] != 0.0
            safe_temp = tl.where(noisy, temp[:, None], 1.0)
            lf = tl.where(noisy, lf / safe_temp, lf)
            if USE_FP64:
                lf = lf.to(tl.float64)
                u = murmur3_uniform64(
                    seed[:, None], pos[:, None], (v + vocab_start)[None, :]
                )
                g = -tl.log(-tl.log(u))
            else:
                u = murmur3_uniform32(
                    seed[:, None], pos[:, None], (v + vocab_start)[None, :]
                )
                g = -tl.log(-_log1p_neg_stable(u))
            score = tl.where(
                v_valid[None, :], tl.where(noisy, lf + g, lf), float("-inf")
            )
            bv, bi = tl.max(
                score, axis=1, return_indices=True, return_indices_tie_break_left=True
            )
            take = ((bv != bv) & (best_val == best_val)) | (
                (best_val == best_val) & (bv > best_val)
            )
        else:
            score = tl.where(v_valid[None, :] & (lf == lf), lf, float("-inf"))
            bv, bi = tl.max(
                score, axis=1, return_indices=True, return_indices_tie_break_left=True
            )
            take = bv > best_val
        best_val = tl.where(take, bv, best_val)
        best_idx = tl.where(take, (vocab_start64 + v0 + t + bi).to(tl.int64), best_idx)
    tl.store(out_max_ptr + rows64 * out_max_stride + pid_v, best_val, mask=rmask)
    tl.store(out_arg_ptr + rows64 * out_arg_stride + pid_v, best_idx, mask=rmask)


@triton.jit(do_not_specialize=["num_blocks"])
def _vocab_sharded_markov_pack_kernel(
    block_max_ptr,
    block_max_stride,
    block_arg_ptr,
    block_arg_stride,
    out_packed_ptr,
    num_blocks,
    PADDED_NUM_BLOCKS: tl.constexpr,
    USE_FP64: tl.constexpr,
    NAN_WINS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.arange(0, PADDED_NUM_BLOCKS)
    mask = block < num_blocks
    values = tl.load(
        block_max_ptr + row * block_max_stride + block,
        mask=mask,
        other=float("-inf"),
    )
    winner = _argmax_index(values, block, mask, PADDED_NUM_BLOCKS, NAN_WINS)
    win_val = tl.load(block_max_ptr + row * block_max_stride + winner)
    win_id = tl.load(block_arg_ptr + row * block_arg_stride + winner)
    out_dtype = tl.int64 if USE_FP64 else tl.int32
    tl.store(out_packed_ptr + row * 2, win_val.to(out_dtype, bitcast=True))
    tl.store(out_packed_ptr + row * 2 + 1, win_id.to(out_dtype))


@triton.jit(do_not_specialize=["step", "tp_size"])
def _vocab_sharded_markov_select_kernel(
    gathered_ptr,
    gathered_rank_stride,
    gathered_row_stride,
    draft_tokens_ptr,
    draft_tokens_stride,
    w1_ptr,
    w1_stride,
    embed_ptr,
    embed_stride,
    step_embeds_ptr,
    step_embeds_stride0,
    step_embeds_stride1,
    step,
    tp_size,
    NUM_STEPS: tl.constexpr,
    RANK: tl.constexpr,
    RANK_POW2: tl.constexpr,
    PADDED_TP: tl.constexpr,
    USE_FP64: tl.constexpr,
    NAN_WINS: tl.constexpr,
    STEP_EMBEDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ranks = tl.arange(0, PADDED_TP)
    mask = ranks < tp_size
    base = (
        gathered_ptr
        + ranks.to(tl.int64) * gathered_rank_stride
        + row * gathered_row_stride
    )
    raw_vals = tl.load(base, mask=mask, other=0)
    raw_ids = tl.load(base + 1, mask=mask, other=0)
    vals = raw_vals.to(tl.float64 if USE_FP64 else tl.float32, bitcast=True)
    vals = tl.where(mask, vals, float("-inf"))
    winner = _argmax_index(vals, ranks, mask, PADDED_TP, NAN_WINS)
    win_id = tl.sum(tl.where(ranks == winner, raw_ids, 0), axis=0).to(tl.int64)
    step64 = tl.cast(step, tl.int64)
    tl.store(draft_tokens_ptr + row * draft_tokens_stride + step64, win_id)
    if step + 1 < NUM_STEPS:
        k = tl.arange(0, RANK_POW2)
        kmask = k < RANK
        emb = tl.load(w1_ptr + win_id * w1_stride + k, mask=kmask, other=0.0)
        tl.store(embed_ptr + row * embed_stride + k, emb, mask=kmask)
        if STEP_EMBEDS:
            tl.store(
                step_embeds_ptr
                + row * step_embeds_stride0
                + (step64 + 1) * step_embeds_stride1
                + k,
                emb,
                mask=kmask,
            )
