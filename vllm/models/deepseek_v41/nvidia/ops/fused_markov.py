# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's sequential Markov sampling as the bias GEMM plus two kernels a step.
Tokens are drawn by inverse CDF of softmax(cached logits / temperature), one exp
per logit instead of Gumbel-max's hash and two logs; temperature 0 is argmax."""

import torch

import vllm.envs as envs
from vllm.triton_utils import LOG2E, tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    murmur3_uniform32,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.dspark.l2_persist import (
    get_markov_l2_persist_weight,
    markov_l2_persist_window,
)

_BLOCK_SIZE = 2048
_LOG2E = tl.constexpr(LOG2E)


@triton.jit(do_not_specialize=["step"])
def _markov_sample_kernel(
    base_logits_ptr,  # [num_reqs * NUM_STEPS, VOCAB], rows ordered (req, step)
    base_logits_stride,
    bias_ptr,  # [num_reqs, VOCAB]
    bias_stride,
    step,
    idx_mapping_ptr,
    temp_ptr,
    cache_ptr,  # [max_num_reqs, CACHE_STEPS, VOCAB], contiguous
    partial_max_ptr,  # [max_num_reqs, BLOCK_P]
    partial_sum_ptr,
    NUM_STEPS: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < VOCAB
    row = req * NUM_STEPS + step
    base = tl.load(
        base_logits_ptr + row * base_logits_stride + block,
        mask=mask,
        other=-float("inf"),
    )
    bias = tl.load(bias_ptr + req * bias_stride + block, mask=mask, other=0.0)
    # Rounded once to the cache dtype, as the loop's base_logits + bias.
    logits = (base.to(tl.float32) + bias.to(tl.float32)).to(cache_ptr.dtype.element_ty)

    req_state_idx = tl.load(idx_mapping_ptr + row).to(tl.int64)
    is_valid = req_state_idx >= 0
    cache_row = cache_ptr + (req_state_idx * CACHE_STEPS + step) * VOCAB
    tl.store(cache_row + block, logits, mask=mask & is_valid)
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid, other=0.0).to(tl.float32)
    logits = logits.to(tl.float32)
    out = req * BLOCK_P + block_idx
    if temp != 0.0:
        scaled = logits * (_LOG2E / temp)
        block_max = tl.max(scaled, axis=0)
        tl.store(partial_max_ptr + out, block_max)
        tl.store(partial_sum_ptr + out, tl.sum(tl.exp2(scaled - block_max), axis=0))
    else:
        value, idx = tl.max(logits, axis=0, return_indices=True)
        tl.store(partial_max_ptr + out, value)
        # Temperature 0 keeps the block's argmax in partial_sum (exact below 2^24).
        tl.store(partial_sum_ptr + out, (block_idx * BLOCK_SIZE + idx).to(tl.float32))


@triton.jit(do_not_specialize=["step"])
def _markov_select_kernel(
    step,
    idx_mapping_ptr,
    sample_pos_ptr,
    temp_ptr,
    seeds_ptr,
    cache_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    embed_weight_ptr,  # [VOCAB, RANK] markov_w1
    embed_ptr,  # [max_num_reqs, RANK], the next step's bias GEMM input
    step_embeds_ptr,  # [max_num_reqs, NUM_STEPS, RANK], read if STEP_EMBEDS
    partial_max_ptr,
    partial_sum_ptr,
    NUM_STEPS: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    STEP_EMBEDS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    row = req * NUM_STEPS + step
    req_state_idx = tl.load(idx_mapping_ptr + row).to(tl.int64)
    is_valid = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid, other=0.0).to(tl.float32)
    p = tl.arange(0, BLOCK_P)
    p_mask = p < tl.cdiv(VOCAB, BLOCK_SIZE)
    values = tl.load(
        partial_max_ptr + req * BLOCK_P + p, mask=p_mask, other=-float("inf")
    )
    sums = tl.load(partial_sum_ptr + req * BLOCK_P + p, mask=p_mask, other=0.0)
    if temp != 0.0:
        seed = spec_step_seed(
            tl.load(seeds_ptr + req_state_idx, mask=is_valid, other=0), step
        )
        # Keyed by the position before the predicted token, as gumbel_sample.
        pos = tl.load(sample_pos_ptr + row) - 1 + _DRAFT_NOISE_SALT
        top = tl.max(values, axis=0)
        mass = tl.where(sums > 0, sums * tl.exp2(values - top), 0.0)
        cum = tl.cumsum(mass, axis=0)
        target = murmur3_uniform32(seed, pos, tl.full((), VOCAB, tl.int32)) * tl.sum(
            mass, axis=0
        )
        # A rounding overshoot past the last block takes the last nonzero one.
        last = tl.max(tl.where(mass > 0, p, 0), axis=0)
        blk = tl.minimum(tl.sum((cum <= target).to(tl.int32)), last)
        at_blk = p == blk
        blk_max = tl.sum(tl.where(at_blk, values, 0.0))
        # The mass left inside the block, in units of its own weights.
        target = (target - tl.sum(tl.where(at_blk, cum - mass, 0.0))) * tl.exp2(
            top - blk_max
        )
        i = tl.arange(0, BLOCK_SIZE)
        offs = blk * BLOCK_SIZE + i
        cache_row = cache_ptr + (req_state_idx * CACHE_STEPS + step) * VOCAB
        cached = tl.load(
            cache_row + offs, mask=(offs < VOCAB) & is_valid, other=-float("inf")
        )
        # The same fp32 weights _markov_sample_kernel summed for this block.
        weights = tl.exp2(cached.to(tl.float32) * (_LOG2E / temp) - blk_max)
        last_tok = tl.max(tl.where(weights > 0, i, 0), axis=0)
        idx = tl.sum((tl.cumsum(weights, axis=0) <= target).to(tl.int32))
        token = (blk * BLOCK_SIZE + tl.minimum(idx, last_tok)).to(tl.int64)
    else:
        winner = tl.argmax(values, axis=0, tie_break_left=True)
        token = tl.sum(tl.where(p == winner, sums, 0.0)).to(tl.int64)
    tl.store(draft_tokens_ptr + req * draft_tokens_stride + step, token)
    r = tl.arange(0, RANK)
    embed = tl.load(embed_weight_ptr + token * RANK + r)
    tl.store(embed_ptr + req * RANK + r, embed)
    if STEP_EMBEDS:
        # The next step's Markov embedding, which the confidence head reads.
        last = step + 1 >= NUM_STEPS
        tl.store(step_embeds_ptr + (row + 1) * RANK + r, embed, mask=(r >= 0) & ~last)



# --- VLLM_DSPARK_FUSED_MARKOV ---
_SM120_BLOCK_V = 128
_SM120_BLOCK_K = 64
_SM120_LOW_M_MAX_REQS = 4
_SM120_LOW_M_V2_MAX_REQS = 8
_SM120_LOW_M_V2_BLOCK_V = 256
_SM120_LOW_M_V2_SUB_V = 32
_SM120_LOW_M_V2_V_SUBS = _SM120_LOW_M_V2_BLOCK_V // _SM120_LOW_M_V2_SUB_V
_FP8_BIAS_CHUNK_V = 16384


def markov_w2_quant_mode() -> str:
    """Resolve `VLLM_DSPARK_MARKOV_W2_QUANT`: `"bf16"` (default) or `"fp8"`."""
    raw = str(envs.VLLM_DSPARK_MARKOV_W2_QUANT).strip().lower()
    if not raw or raw in ("0", "false", "no", "off", "none", "bf16"):
        return "bf16"
    if raw in ("1", "true", "yes", "on", "fp8", "e4m3"):
        return "fp8"
    raise ValueError(
        f"Unknown VLLM_DSPARK_MARKOV_W2_QUANT={raw!r}; expected bf16 or fp8"
    )


def quantize_markov_w2_fp8(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric FP8 E4M3 quantization of `[VOCAB, RANK]` `markov_w2`.

    Returns `(w_fp8 [VOCAB, RANK] float8_e4m3fn, row_scale [VOCAB] float32)`
    satisfying `w_fp8.float() * row_scale[:, None] ~= weight.float()`.
    """
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    w_f32 = weight.float()
    amax = w_f32.abs().amax(dim=-1)
    row_scale = torch.where(amax > 0, amax / fp8_max, torch.ones_like(amax))
    w_fp8 = (
        (w_f32 / row_scale[:, None])
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    return w_fp8, row_scale.contiguous()


def markov_bias_from_fp8(
    markov_embed: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    """Fallback `[B, RANK] @ [VOCAB, RANK].T` from per-row FP8 `markov_w2`.

    De-quantizes in bounded vocab chunks to avoid materializing a full 66 MB
    BF16 copy when an auxiliary path calls `model.markov_bias()` directly.
    """
    vocab_size = w2_fp8.shape[0]
    e_f32 = markov_embed.float()
    out = torch.empty(
        (markov_embed.shape[0], vocab_size),
        dtype=torch.bfloat16,
        device=markov_embed.device,
    )
    for v0 in range(0, vocab_size, _FP8_BIAS_CHUNK_V):
        v1 = min(v0 + _FP8_BIAS_CHUNK_V, vocab_size)
        w_chunk = w2_fp8[v0:v1].to(torch.bfloat16).float()
        acc = e_f32 @ w_chunk.t()
        out[:, v0:v1] = (acc * w2_scale[v0:v1].unsqueeze(0)).to(torch.bfloat16)
    return out


def _sm120_fused_markov_low_m_block(num_reqs: int) -> int | None:
    """Return specialized `BLOCK_M` in `(1, 2, 4)` for low-M vectorized FMA,
    or `None` to use the Tensor-Core `BLOCK_M >= 16` kernel."""
    if num_reqs <= 0 or num_reqs > _SM120_LOW_M_MAX_REQS:
        return None
    if num_reqs == 1:
        return 1
    if num_reqs == 2:
        return 2
    return 4


def _sm120_fused_markov_low_m_v2_block(num_reqs: int) -> int | None:
    """Return opt-in (`VLLM_DSPARK_MARKOV_LOWM_OPT=1`) `BLOCK_M` in
    `(1, 2, 4, 8)` for the register-optimal sub-tiled low-M kernel."""
    if (
        not envs.VLLM_DSPARK_MARKOV_LOWM_OPT
        or num_reqs <= 0
        or num_reqs > _SM120_LOW_M_V2_MAX_REQS
    ):
        return None
    if num_reqs == 1:
        return 1
    if num_reqs == 2:
        return 2
    if num_reqs <= 4:
        return 4
    return 8


def _fused_markov_sm120_enabled() -> bool:
    if envs.is_set("VLLM_DSPARK_FUSED_MARKOV"):
        return envs.VLLM_DSPARK_FUSED_MARKOV
    from vllm.platforms import current_platform

    return bool(
        envs.VLLM_DSPARK_FUSED_MARKOV
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _sm120_fused_markov_tile_config(num_reqs: int) -> tuple[int, int, int, int]:
    """Return `(block_m, m_subs, num_warps, grid_m)` for
    `_sm120_fused_markov_w2_sample_kernel`.

    For `num_reqs <= 64`, keeps single-tile `block_m in (16, 32, 64)` and
    `m_subs = 1` (`grid_m == 1`). For `num_reqs > 64` (e.g. `B = 72/80..128`),
    covers 128 rows per CTA via `block_m = 64, m_subs = 2` so `grid_m == 1`
    up to 128 reqs: the 64 KiB `w2` tile stays L1-resident across both
    sequential 64-row sub-tiles (1.0x L2/DRAM read of 66.2 MB `markov_w2`)
    while preserving SM120 zero-spill `REG:206 STACK:0 SMEM:24KB` (direct
    `BLOCK_M=128` spills 976 B/thread to local memory).
    """
    block_m = 16 if num_reqs <= 16 else (32 if num_reqs <= 32 else 64)
    m_subs = 2 if num_reqs > 64 else 1
    num_warps = 8 if block_m == 64 else 4
    grid_m = triton.cdiv(num_reqs, block_m * m_subs)
    return block_m, m_subs, num_warps, grid_m


@triton.jit
def _sm120_markov_row_epilogue(
    acc,  # [BLOCK_V] fp32
    w_scale,  # [BLOCK_V] fp32 (used if W2_IS_FP8)
    base_ptr,
    base_stride,
    step,
    num_reqs,
    rv,  # [BLOCK_V]
    v_base,
    v_mask,  # [BLOCK_V] bool
    pid_v,
    idx_mapping_ptr,
    temp_ptr,
    cache_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_arg_ptr,
    ROW_IDX: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    W2_IS_FP8: tl.constexpr,
):
    if num_reqs > ROW_IDX:
        if W2_IS_FP8:
            acc = acc * w_scale
        bias = acc.to(tl.bfloat16).to(tl.float32)
        row_i64 = tl.cast(ROW_IDX, tl.int64)
        step_i64 = tl.cast(step, tl.int64)
        base_row = row_i64 * NUM_STEPS + step_i64
        base_vec = tl.load(
            base_ptr + base_row * base_stride + rv,
            mask=v_mask,
            other=0.0,
        ).to(tl.float32)
        logits_bf16 = (base_vec + bias).to(tl.bfloat16)
        out_off = row_i64 * BLOCK_P + pid_v

        if HAS_CACHE:
            req_state_idx = tl.load(idx_mapping_ptr + base_row).to(tl.int64)
            is_valid = req_state_idx >= 0
            safe_req = tl.maximum(req_state_idx, 0)
            cache_row = cache_ptr + (safe_req * CACHE_STEPS + step_i64) * VOCAB
            tl.store(cache_row + rv, logits_bf16, mask=v_mask & is_valid)

            logits_f32 = tl.where(v_mask, logits_bf16.to(tl.float32), -float("inf"))
            temp = tl.load(temp_ptr + safe_req, mask=is_valid, other=0.0).to(tl.float32)
            if temp != 0.0:
                scaled = logits_f32 * (_LOG2E / temp)
                s_max = tl.max(scaled, axis=0)
                s_sum = tl.sum(tl.exp2(scaled - s_max), axis=0)
                tl.store(partial_max_ptr + out_off, s_max)
                tl.store(partial_sum_ptr + out_off, s_sum)
            else:
                g_val, g_idx = tl.max(logits_f32, axis=0, return_indices=True)
                tl.store(partial_max_ptr + out_off, g_val)
                tl.store(partial_sum_ptr + out_off, (v_base + g_idx).to(tl.float32))
        else:
            logits_f32 = tl.where(v_mask, logits_bf16.to(tl.float32), -float("inf"))
            g_val, g_idx = tl.max(logits_f32, axis=0, return_indices=True)
            tl.store(partial_max_ptr + out_off, g_val)
            tl.store(partial_arg_ptr + out_off, (v_base + g_idx).to(tl.int32))


@triton.jit(do_not_specialize=["step", "num_reqs"])
def _sm120_fused_markov_w2_sample_low_m_kernel(
    embed_ptr,  # [num_reqs, RANK] bf16
    embed_stride,
    w2_ptr,  # [VOCAB, RANK] bf16 or fp8e4nv
    w2_stride,
    base_ptr,  # [num_reqs * NUM_STEPS, VOCAB] bf16
    base_stride,
    step,
    num_reqs,
    idx_mapping_ptr,  # [num_reqs * NUM_STEPS]
    temp_ptr,  # [max_num_reqs] fp32
    cache_ptr,  # [max_num_reqs, CACHE_STEPS, VOCAB] bf16 (unused if not HAS_CACHE)
    partial_max_ptr,  # [max_num_reqs, BLOCK_P] fp32
    partial_sum_ptr,  # [max_num_reqs, BLOCK_P] fp32 (HAS_CACHE=True)
    partial_arg_ptr,  # [max_num_reqs, BLOCK_P] int32 (HAS_CACHE=False)
    w2_scale_ptr,  # [VOCAB] fp32 (used if W2_IS_FP8)
    NUM_STEPS: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    W2_IS_FP8: tl.constexpr = False,
):
    """Low-M (`1 <= num_reqs <= 4`) vectorized-FMA markov_w2 + bias + reduce.

    Avoids `BLOCK_M=16` Tensor-Core lane padding and epilogue waste at M=1..4
    while reading `[BLOCK_V, BLOCK_K]` weights once via 128-bit coalesced loads
    (and half the bytes when `W2_IS_FP8=True`).
    """
    pid_v = tl.program_id(0)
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
                mask=(rk >= 0) & (num_reqs > 1),
                other=0.0,
            ).to(tl.float32)
            acc1 += tl.sum(w_f32 * e1[None, :], axis=1)
        if BLOCK_M >= 4:
            e2 = tl.load(
                embed_ptr + 2 * embed_stride + rk,
                mask=(rk >= 0) & (num_reqs > 2),
                other=0.0,
            ).to(tl.float32)
            acc2 += tl.sum(w_f32 * e2[None, :], axis=1)
            e3 = tl.load(
                embed_ptr + 3 * embed_stride + rk,
                mask=(rk >= 0) & (num_reqs > 3),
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
        base_ptr,
        base_stride,
        step,
        num_reqs,
        rv,
        v_base,
        v_mask,
        pid_v,
        idx_mapping_ptr,
        temp_ptr,
        cache_ptr,
        partial_max_ptr,
        partial_sum_ptr,
        partial_arg_ptr,
        ROW_IDX=0,
        NUM_STEPS=NUM_STEPS,
        CACHE_STEPS=CACHE_STEPS,
        VOCAB=VOCAB,
        BLOCK_P=BLOCK_P,
        HAS_CACHE=HAS_CACHE,
        W2_IS_FP8=W2_IS_FP8,
    )
    if BLOCK_M >= 2:
        _sm120_markov_row_epilogue(
            acc1,
            w_scale,
            base_ptr,
            base_stride,
            step,
            num_reqs,
            rv,
            v_base,
            v_mask,
            pid_v,
            idx_mapping_ptr,
            temp_ptr,
            cache_ptr,
            partial_max_ptr,
            partial_sum_ptr,
            partial_arg_ptr,
            ROW_IDX=1,
            NUM_STEPS=NUM_STEPS,
            CACHE_STEPS=CACHE_STEPS,
            VOCAB=VOCAB,
            BLOCK_P=BLOCK_P,
            HAS_CACHE=HAS_CACHE,
            W2_IS_FP8=W2_IS_FP8,
        )
    if BLOCK_M >= 4:
        _sm120_markov_row_epilogue(
            acc2,
            w_scale,
            base_ptr,
            base_stride,
            step,
            num_reqs,
            rv,
            v_base,
            v_mask,
            pid_v,
            idx_mapping_ptr,
            temp_ptr,
            cache_ptr,
            partial_max_ptr,
            partial_sum_ptr,
            partial_arg_ptr,
            ROW_IDX=2,
            NUM_STEPS=NUM_STEPS,
            CACHE_STEPS=CACHE_STEPS,
            VOCAB=VOCAB,
            BLOCK_P=BLOCK_P,
            HAS_CACHE=HAS_CACHE,
            W2_IS_FP8=W2_IS_FP8,
        )
        _sm120_markov_row_epilogue(
            acc3,
            w_scale,
            base_ptr,
            base_stride,
            step,
            num_reqs,
            rv,
            v_base,
            v_mask,
            pid_v,
            idx_mapping_ptr,
            temp_ptr,
            cache_ptr,
            partial_max_ptr,
            partial_sum_ptr,
            partial_arg_ptr,
            ROW_IDX=3,
            NUM_STEPS=NUM_STEPS,
            CACHE_STEPS=CACHE_STEPS,
            VOCAB=VOCAB,
            BLOCK_P=BLOCK_P,
            HAS_CACHE=HAS_CACHE,
            W2_IS_FP8=W2_IS_FP8,
        )


@triton.jit
def _sm120_load_row_meta(
    idx_mapping_ptr,
    temp_ptr,
    step_i64,
    num_reqs,
    ROW_IDX: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    HAS_CACHE: tl.constexpr,
):
    req_state_idx = tl.full((), -1, dtype=tl.int64)
    temp = tl.full((), 0.0, dtype=tl.float32)
    if HAS_CACHE:  # noqa: SIM102
        if num_reqs > ROW_IDX:
            row_i64 = tl.cast(ROW_IDX, tl.int64)
            base_row = row_i64 * NUM_STEPS + step_i64
            req_state_idx = tl.load(idx_mapping_ptr + base_row).to(tl.int64)
            is_valid = req_state_idx >= 0
            safe_req = tl.maximum(req_state_idx, 0)
            temp = tl.load(temp_ptr + safe_req, mask=is_valid, other=0.0).to(tl.float32)
    return req_state_idx, temp


@triton.jit
def _sm120_markov_subtile_merge(
    acc,  # [SUB_V] fp32
    w_scale,  # [SUB_V] fp32
    base_ptr,
    base_stride,
    step_i64,
    num_reqs,
    rv,  # [SUB_V]
    sub_v_base,
    v_mask,  # [SUB_V] bool
    req_state_idx,
    temp,
    cache_ptr,
    run_max,
    run_sum,
    run_arg,
    ROW_IDX: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    W2_IS_FP8: tl.constexpr,
):
    if num_reqs > ROW_IDX:
        if W2_IS_FP8:
            acc = acc * w_scale
        bias = acc.to(tl.bfloat16).to(tl.float32)
        row_i64 = tl.cast(ROW_IDX, tl.int64)
        base_row = row_i64 * NUM_STEPS + step_i64
        base_vec = tl.load(
            base_ptr + base_row * base_stride + rv,
            mask=v_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        logits_bf16 = (base_vec + bias).to(tl.bfloat16)

        if HAS_CACHE:
            is_valid = req_state_idx >= 0
            safe_req = tl.maximum(req_state_idx, 0)
            cache_row = cache_ptr + (safe_req * CACHE_STEPS + step_i64) * VOCAB
            tl.store(
                cache_row + rv,
                logits_bf16,
                mask=v_mask & is_valid,
                eviction_policy="evict_first",
            )
            logits_f32 = tl.where(v_mask, logits_bf16.to(tl.float32), -float("inf"))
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
        else:
            logits_f32 = tl.where(v_mask, logits_bf16.to(tl.float32), -float("inf"))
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
    num_reqs,
    pid_v,
    temp,
    run_max,
    run_sum,
    run_arg,
    partial_max_ptr,
    partial_sum_ptr,
    partial_arg_ptr,
    ROW_IDX: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_CACHE: tl.constexpr,
):
    if num_reqs > ROW_IDX:
        out_off = tl.cast(ROW_IDX, tl.int64) * BLOCK_P + pid_v
        tl.store(partial_max_ptr + out_off, run_max)
        if HAS_CACHE:
            out_sum = tl.where(temp != 0.0, run_sum, run_arg.to(tl.float32))
            tl.store(partial_sum_ptr + out_off, out_sum)
        else:
            tl.store(partial_arg_ptr + out_off, run_arg)


@triton.jit(do_not_specialize=["step", "num_reqs"])
def _sm120_fused_markov_w2_sample_low_m_v2_kernel(
    embed_ptr,  # [num_reqs, RANK] bf16
    embed_stride,
    w2_ptr,  # [VOCAB, RANK] bf16 or fp8e4nv
    w2_stride,
    base_ptr,  # [num_reqs * NUM_STEPS, VOCAB] bf16
    base_stride,
    step,
    num_reqs,
    idx_mapping_ptr,  # [num_reqs * NUM_STEPS]
    temp_ptr,  # [max_num_reqs] fp32
    cache_ptr,  # [max_num_reqs, CACHE_STEPS, VOCAB] bf16 (unused if not HAS_CACHE)
    partial_max_ptr,  # [max_num_reqs, BLOCK_P] fp32
    partial_sum_ptr,  # [max_num_reqs, BLOCK_P] fp32 (HAS_CACHE=True)
    partial_arg_ptr,  # [max_num_reqs, BLOCK_P] int32 (HAS_CACHE=False)
    w2_scale_ptr,  # [VOCAB] fp32 (used if W2_IS_FP8)
    NUM_STEPS: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    SUB_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    W2_IS_FP8: tl.constexpr = False,
    IS_LAST_STEP: tl.constexpr = False,
):
    """Opt-in SM120 low-C (`1 <= num_reqs <= 8`) register-optimal sub-tiled
    `markov_w2` + bias + cache + online-softmax/argmax reduction.

    Processes `BLOCK_V=256` vocab entries per CTA in `V_SUBS=8` sub-tiles of
    `SUB_V=32` rows (cutting per-thread weight registers 4x vs `BLOCK_V=128`),
    halving CTA count & select `BLOCK_P` (`1024 -> 512`), extending vectorized
    FMA to `M=5..8`, and applying L2 eviction hints (`evict_last` on steps
    `0..K-2`, `evict_first` on the final step and streaming `base`/`cache`).
    """
    pid_v = tl.program_id(0)
    step_i64 = tl.cast(step, tl.int64)
    v_base = pid_v * BLOCK_V
    rv_sub = tl.arange(0, SUB_V)
    rk_base = tl.arange(0, BLOCK_K)
    V_SUBS: tl.constexpr = BLOCK_V // SUB_V

    rs0, t0 = _sm120_load_row_meta(
        idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 0, NUM_STEPS, HAS_CACHE
    )
    rs1 = tl.full((), -1, dtype=tl.int64)
    t1 = tl.full((), 0.0, dtype=tl.float32)
    if BLOCK_M >= 2:
        rs1, t1 = _sm120_load_row_meta(
            idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 1, NUM_STEPS, HAS_CACHE
        )
    rs2 = tl.full((), -1, dtype=tl.int64)
    t2 = tl.full((), 0.0, dtype=tl.float32)
    rs3 = tl.full((), -1, dtype=tl.int64)
    t3 = tl.full((), 0.0, dtype=tl.float32)
    if BLOCK_M >= 4:
        rs2, t2 = _sm120_load_row_meta(
            idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 2, NUM_STEPS, HAS_CACHE
        )
        rs3, t3 = _sm120_load_row_meta(
            idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 3, NUM_STEPS, HAS_CACHE
        )
    rs4 = tl.full((), -1, dtype=tl.int64)
    t4 = tl.full((), 0.0, dtype=tl.float32)
    rs5 = tl.full((), -1, dtype=tl.int64)
    t5 = tl.full((), 0.0, dtype=tl.float32)
    rs6 = tl.full((), -1, dtype=tl.int64)
    t6 = tl.full((), 0.0, dtype=tl.float32)
    rs7 = tl.full((), -1, dtype=tl.int64)
    t7 = tl.full((), 0.0, dtype=tl.float32)
    if BLOCK_M >= 8:
        rs4, t4 = _sm120_load_row_meta(
            idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 4, NUM_STEPS, HAS_CACHE
        )
        rs5, t5 = _sm120_load_row_meta(
            idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 5, NUM_STEPS, HAS_CACHE
        )
        rs6, t6 = _sm120_load_row_meta(
            idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 6, NUM_STEPS, HAS_CACHE
        )
        rs7, t7 = _sm120_load_row_meta(
            idx_mapping_ptr, temp_ptr, step_i64, num_reqs, 7, NUM_STEPS, HAS_CACHE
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
                    mask=(rk >= 0) & (num_reqs > 1),
                    other=0.0,
                ).to(tl.float32)
                acc1 += tl.sum(w_f32 * e1[None, :], axis=1)
            if BLOCK_M >= 4:
                e2 = tl.load(
                    embed_ptr + 2 * embed_stride + rk,
                    mask=(rk >= 0) & (num_reqs > 2),
                    other=0.0,
                ).to(tl.float32)
                acc2 += tl.sum(w_f32 * e2[None, :], axis=1)
                e3 = tl.load(
                    embed_ptr + 3 * embed_stride + rk,
                    mask=(rk >= 0) & (num_reqs > 3),
                    other=0.0,
                ).to(tl.float32)
                acc3 += tl.sum(w_f32 * e3[None, :], axis=1)
            if BLOCK_M >= 8:
                e4 = tl.load(
                    embed_ptr + 4 * embed_stride + rk,
                    mask=(rk >= 0) & (num_reqs > 4),
                    other=0.0,
                ).to(tl.float32)
                acc4 += tl.sum(w_f32 * e4[None, :], axis=1)
                e5 = tl.load(
                    embed_ptr + 5 * embed_stride + rk,
                    mask=(rk >= 0) & (num_reqs > 5),
                    other=0.0,
                ).to(tl.float32)
                acc5 += tl.sum(w_f32 * e5[None, :], axis=1)
                e6 = tl.load(
                    embed_ptr + 6 * embed_stride + rk,
                    mask=(rk >= 0) & (num_reqs > 6),
                    other=0.0,
                ).to(tl.float32)
                acc6 += tl.sum(w_f32 * e6[None, :], axis=1)
                e7 = tl.load(
                    embed_ptr + 7 * embed_stride + rk,
                    mask=(rk >= 0) & (num_reqs > 7),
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
            acc0, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv, sub_v_base,
            v_mask, rs0, t0, cache_ptr, rmax0, rsum0, rarg0,
            0, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
        )
        if BLOCK_M >= 2:
            rmax1, rsum1, rarg1 = _sm120_markov_subtile_merge(
                acc1, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv,
                sub_v_base, v_mask, rs1, t1, cache_ptr, rmax1, rsum1, rarg1,
                1, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
            )
        if BLOCK_M >= 4:
            rmax2, rsum2, rarg2 = _sm120_markov_subtile_merge(
                acc2, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv,
                sub_v_base, v_mask, rs2, t2, cache_ptr, rmax2, rsum2, rarg2,
                2, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
            )
            rmax3, rsum3, rarg3 = _sm120_markov_subtile_merge(
                acc3, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv,
                sub_v_base, v_mask, rs3, t3, cache_ptr, rmax3, rsum3, rarg3,
                3, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
            )
        if BLOCK_M >= 8:
            rmax4, rsum4, rarg4 = _sm120_markov_subtile_merge(
                acc4, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv,
                sub_v_base, v_mask, rs4, t4, cache_ptr, rmax4, rsum4, rarg4,
                4, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
            )
            rmax5, rsum5, rarg5 = _sm120_markov_subtile_merge(
                acc5, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv,
                sub_v_base, v_mask, rs5, t5, cache_ptr, rmax5, rsum5, rarg5,
                5, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
            )
            rmax6, rsum6, rarg6 = _sm120_markov_subtile_merge(
                acc6, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv,
                sub_v_base, v_mask, rs6, t6, cache_ptr, rmax6, rsum6, rarg6,
                6, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
            )
            rmax7, rsum7, rarg7 = _sm120_markov_subtile_merge(
                acc7, w_scale, base_ptr, base_stride, step_i64, num_reqs, rv,
                sub_v_base, v_mask, rs7, t7, cache_ptr, rmax7, rsum7, rarg7,
                7, NUM_STEPS, CACHE_STEPS, VOCAB, HAS_CACHE, W2_IS_FP8,
            )

    _sm120_store_row_partial(
        num_reqs, pid_v, t0, rmax0, rsum0, rarg0,
        partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
        0, BLOCK_P, HAS_CACHE,
    )
    if BLOCK_M >= 2:
        _sm120_store_row_partial(
            num_reqs, pid_v, t1, rmax1, rsum1, rarg1,
            partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
            1, BLOCK_P, HAS_CACHE,
        )
    if BLOCK_M >= 4:
        _sm120_store_row_partial(
            num_reqs, pid_v, t2, rmax2, rsum2, rarg2,
            partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
            2, BLOCK_P, HAS_CACHE,
        )
        _sm120_store_row_partial(
            num_reqs, pid_v, t3, rmax3, rsum3, rarg3,
            partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
            3, BLOCK_P, HAS_CACHE,
        )
    if BLOCK_M >= 8:
        _sm120_store_row_partial(
            num_reqs, pid_v, t4, rmax4, rsum4, rarg4,
            partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
            4, BLOCK_P, HAS_CACHE,
        )
        _sm120_store_row_partial(
            num_reqs, pid_v, t5, rmax5, rsum5, rarg5,
            partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
            5, BLOCK_P, HAS_CACHE,
        )
        _sm120_store_row_partial(
            num_reqs, pid_v, t6, rmax6, rsum6, rarg6,
            partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
            6, BLOCK_P, HAS_CACHE,
        )
        _sm120_store_row_partial(
            num_reqs, pid_v, t7, rmax7, rsum7, rarg7,
            partial_max_ptr, partial_sum_ptr, partial_arg_ptr,
            7, BLOCK_P, HAS_CACHE,
        )


@triton.jit(do_not_specialize=["step", "num_reqs"])
def _sm120_fused_markov_w2_sample_kernel(
    embed_ptr,  # [num_reqs, RANK] bf16
    embed_stride,
    w2_ptr,  # [VOCAB, RANK] bf16 or fp8e4nv
    w2_stride,
    base_ptr,  # [num_reqs * NUM_STEPS, VOCAB] bf16
    base_stride,
    step,
    num_reqs,
    idx_mapping_ptr,  # [num_reqs * NUM_STEPS]
    temp_ptr,  # [max_num_reqs] fp32
    cache_ptr,  # [max_num_reqs, CACHE_STEPS, VOCAB] bf16 (unused if not HAS_CACHE)
    partial_max_ptr,  # [max_num_reqs, BLOCK_P] fp32
    partial_sum_ptr,  # [max_num_reqs, BLOCK_P] fp32 (HAS_CACHE=True)
    partial_arg_ptr,  # [max_num_reqs, BLOCK_P] int32 (HAS_CACHE=False)
    w2_scale_ptr,  # [VOCAB] fp32 (keyword arg; used if W2_IS_FP8)
    NUM_STEPS: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_P: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    M_SUBS: tl.constexpr = 1,
    W2_IS_FP8: tl.constexpr = False,
):
    """Single-pass SM120 Tensor-Core markov_w2 GEMM + bias-add + block reduction.

    For all M <= 128 (`M_SUBS=1` for M <= 64, `M_SUBS=2` with `BLOCK_M=64` for
    64 < M <= 128), `grid_m == 1` so 66.2 MB `markov_w2` is read 1.0x from
    L2/DRAM per step (the second 64-row sub-tile reuses the 64 KiB `w2` tile
    directly from SM L1 with zero register spills), bias is never materialized,
    and for HAS_CACHE=False (Track 1A greedy) zero streaming writes occur —
    keeping markov_w2 resident in SM120's 128 MB L2 across all draft steps.
    """
    pid_v = tl.program_id(0)
    pid_m = tl.program_id(1)

    v_base = pid_v * BLOCK_V
    rv = v_base + tl.arange(0, BLOCK_V)
    v_mask = rv < VOCAB
    rk_base = tl.arange(0, BLOCK_K)

    for m_sub in range(M_SUBS):
        row_base = (pid_m * M_SUBS + m_sub) * BLOCK_M
        if row_base < num_reqs:
            rm = row_base + tl.arange(0, BLOCK_M)
            m_mask = rm < num_reqs

            acc = tl.zeros((BLOCK_M, BLOCK_V), dtype=tl.float32)
            for k0 in tl.static_range(0, RANK, BLOCK_K):
                rk = k0 + rk_base
                e_tile = tl.load(
                    embed_ptr + rm[:, None].to(tl.int64) * embed_stride + rk[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                )
                # Coalesced [BLOCK_V, BLOCK_K] load along RANK; transposed into dot.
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

            # Match vLLM: GEMM bias rounded to bf16, added to bf16 base in fp32 -> bf16.
            bias = acc.to(tl.bfloat16).to(tl.float32)
            base_rows = rm.to(tl.int64) * NUM_STEPS + step
            base_tile = tl.load(
                base_ptr + base_rows[:, None] * base_stride + rv[None, :],
                mask=m_mask[:, None] & v_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            logits_bf16 = (base_tile + bias).to(tl.bfloat16)

            if HAS_CACHE:
                req_state_idx = tl.load(
                    idx_mapping_ptr + base_rows, mask=m_mask, other=-1
                ).to(tl.int64)
                is_valid = m_mask & (req_state_idx >= 0)
                safe_req = tl.maximum(req_state_idx, 0)
                cache_ptrs = (
                    cache_ptr
                    + (safe_req[:, None] * CACHE_STEPS + step) * VOCAB
                    + rv[None, :]
                )
                tl.store(
                    cache_ptrs, logits_bf16, mask=is_valid[:, None] & v_mask[None, :]
                )

                logits_f32 = tl.where(
                    v_mask[None, :], logits_bf16.to(tl.float32), -float("inf")
                )
                temp = tl.load(temp_ptr + safe_req, mask=is_valid, other=0.0).to(
                    tl.float32
                )
                is_stoch = temp != 0.0
                safe_temp = tl.where(is_stoch, temp, 1.0)

                g_val, g_idx = tl.max(logits_f32, axis=1, return_indices=True)
                scaled = logits_f32 * (_LOG2E / safe_temp[:, None])
                s_max = tl.max(scaled, axis=1)
                s_sum = tl.sum(tl.exp2(scaled - s_max[:, None]), axis=1)

                out_max = tl.where(is_stoch, s_max, g_val)
                out_sum = tl.where(is_stoch, s_sum, (v_base + g_idx).to(tl.float32))
                out_offs = rm.to(tl.int64) * BLOCK_P + pid_v
                tl.store(partial_max_ptr + out_offs, out_max, mask=m_mask)
                tl.store(partial_sum_ptr + out_offs, out_sum, mask=m_mask)
            else:
                logits_f32 = tl.where(
                    v_mask[None, :], logits_bf16.to(tl.float32), -float("inf")
                )
                g_val, g_idx = tl.max(logits_f32, axis=1, return_indices=True)
                out_offs = rm.to(tl.int64) * BLOCK_P + pid_v
                tl.store(partial_max_ptr + out_offs, g_val, mask=m_mask)
                tl.store(
                    partial_arg_ptr + out_offs,
                    (v_base + g_idx).to(tl.int32),
                    mask=m_mask,
                )


@triton.jit(do_not_specialize=["step"])
def _sm120_markov_select_greedy_kernel(
    step,
    draft_tokens_ptr,
    draft_tokens_stride,
    embed_weight_ptr,
    embed_ptr,
    step_embeds_ptr,
    partial_max_ptr,
    partial_arg_ptr,
    NUM_STEPS: tl.constexpr,
    VOCAB: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    STEP_EMBEDS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    row = req * NUM_STEPS + step
    p = tl.arange(0, BLOCK_P)
    p_mask = p < tl.cdiv(VOCAB, BLOCK_SIZE)
    values = tl.load(
        partial_max_ptr + req * BLOCK_P + p, mask=p_mask, other=-float("inf")
    )
    args = tl.load(partial_arg_ptr + req * BLOCK_P + p, mask=p_mask, other=0)
    winner = tl.argmax(values, axis=0, tie_break_left=True)
    token = tl.sum(tl.where(p == winner, args, 0), axis=0).to(tl.int64)
    tl.store(draft_tokens_ptr + req * draft_tokens_stride + step, token)
    r = tl.arange(0, RANK)
    embed = tl.load(embed_weight_ptr + token * RANK + r)
    tl.store(embed_ptr + req * RANK + r, embed)
    if STEP_EMBEDS:
        last = step + 1 >= NUM_STEPS
        tl.store(step_embeds_ptr + (row + 1) * RANK + r, embed, mask=(r >= 0) & ~last)


class FusedMarkovSampler:
    """`DSparkSpeculator._sample_sequential`'s hook. Its scratch is allocated
    at model init, so CUDA graphs keep the addresses."""

    _exclude_from_weight_snapshot = True
    supports_narrow_draft_block: bool = True

    def __init__(
        self,
        max_num_reqs: int,
        vocab_size: int,
        rank: int,
        dtype: torch.dtype,
        num_steps: int,
    ):
        assert rank & (rank - 1) == 0, rank
        self.vocab_size, self.rank = vocab_size, rank
        self.num_blocks = triton.cdiv(vocab_size, _BLOCK_SIZE)
        self.block_p = triton.next_power_of_2(self.num_blocks)
        self.markov_embed = torch.empty(max_num_reqs, rank, dtype=dtype)
        self.partial_max = torch.empty(max_num_reqs, self.block_p, dtype=torch.float32)
        self.partial_sum = torch.empty_like(self.partial_max)
        # SM120 fused markov_w2 GEMM+sample scratch (BLOCK_V=128; v2 uses 256
        # which fits in the same buffers since block_p_v2 <= sm120_block_p).
        self.sm120_num_blocks = triton.cdiv(vocab_size, _SM120_BLOCK_V)
        self.sm120_block_p = triton.next_power_of_2(self.sm120_num_blocks)
        self.sm120_v2_num_blocks = triton.cdiv(vocab_size, _SM120_LOW_M_V2_BLOCK_V)
        self.sm120_v2_block_p = triton.next_power_of_2(self.sm120_v2_num_blocks)
        self.sm120_partial_max = torch.empty(
            max_num_reqs, self.sm120_block_p, dtype=torch.float32
        )
        self.sm120_partial_sum = torch.empty_like(self.sm120_partial_max)
        self.sm120_partial_arg = torch.empty(
            max_num_reqs, self.sm120_block_p, dtype=torch.int32
        )
        # Every step's Markov embedding, which a confidence head reads.
        self.step_embeds = torch.empty(max_num_reqs, num_steps, rank, dtype=dtype)

    def materialize(self, device: torch.device) -> None:
        """Allocate scratch tensors on `device` when created under meta init."""
        for attr in (
            "markov_embed",
            "partial_max",
            "partial_sum",
            "sm120_partial_max",
            "sm120_partial_sum",
            "sm120_partial_arg",
            "step_embeds",
        ):
            tensor = getattr(self, attr)
            if tensor.is_meta:
                setattr(self, attr, torch.empty_like(tensor, device=device))

    def __call__(self, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        if num_reqs == 0:
            return True
        has_cache = spec.draft_logits is not None
        use_sm120_fused = _fused_markov_sm120_enabled()
        if (
            (not has_cache and not use_sm120_fused)
            or (has_cache and spec.draft_logits.row_mapping is not None)
            or getattr(spec, "use_fp64_gumbel", False)
            or spec.acceptance_estimator is not None
            or spec.draft_watermarker is not None
            or spec._d2t_scatter_index is not None
            or hasattr(spec.model, "apply_output_logit_transform")
        ):
            return False
        model = spec.model
        w2_fp8_pair = (
            model.markov_bias_weight_fp8()
            if (use_sm120_fused and hasattr(model, "markov_bias_weight_fp8"))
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
                and w2_q.shape == (self.vocab_size, self.rank)
                and w2_s.is_cuda
                and w2_s.dtype == torch.float32
                and w2_s.is_contiguous()
                and w2_s.shape == (self.vocab_size,)
                and self.rank % _SM120_BLOCK_K == 0
            ):
                w2 = w2_q
                w2_scale = w2_s
                w2_is_fp8 = True
                can_fuse_w2 = True
            else:
                w2 = None
                can_fuse_w2 = False
        else:
            w2 = (
                model.markov_bias_weight()
                if (use_sm120_fused and hasattr(model, "markov_bias_weight"))
                else None
            )
            can_fuse_w2 = (
                w2 is not None
                and w2.is_cuda
                and w2.dtype == torch.bfloat16
                and w2.is_contiguous()
                and w2.shape == (self.vocab_size, self.rank)
                and self.rank % _SM120_BLOCK_K == 0
            )
        if not has_cache and not can_fuse_w2:
            return False
        n_spec = getattr(spec, "num_draft_steps", spec.num_speculative_steps)
        gather_fn = getattr(spec, "_gather_sample_hidden_for_logits", None)
        scale_ctx_fn = getattr(spec, "_draft_lm_head_act_scale_ctx", None)
        if callable(gather_fn) and callable(scale_ctx_fn):
            sample_hidden, act_scale_inv = gather_fn(
                head_hidden, spec.sample_indices[: num_reqs * n_spec]
            )
            with scale_ctx_fn(sample_hidden, act_scale_inv):
                base_logits = model.compute_draft_logits(sample_hidden)
        else:
            sample_hidden = head_hidden[spec.sample_indices[: num_reqs * n_spec]]
            base_logits = model.compute_draft_logits(sample_hidden)
        if can_fuse_w2 and (
            base_logits.dtype != torch.bfloat16 or not base_logits.is_contiguous()
        ):
            can_fuse_w2 = False
            if not has_cache:
                return False
        markov_embed = model.markov_embed(
            spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
        )
        step_embeds = None
        if spec.use_confidence_head:
            # Contiguous prefix view so narrowed steps keep fixed addresses and
            # match `row = req * NUM_STEPS + step` in `_markov_select_kernel`.
            step_embeds = self.step_embeds.view(-1, self.rank)[
                : num_reqs * n_spec
            ].view(num_reqs, n_spec, self.rank)
            step_embeds[:, 0] = markov_embed

        if can_fuse_w2:
            assert w2 is not None
            low_m_v2_block = _sm120_fused_markov_low_m_v2_block(num_reqs)
            low_m_block = (
                None
                if low_m_v2_block is not None
                else _sm120_fused_markov_low_m_block(num_reqs)
            )
            block_m, m_subs, num_warps_w2, grid_m = _sm120_fused_markov_tile_config(
                num_reqs
            )
            cache_vals = spec.draft_logits.values if has_cache else self.markov_embed
            cache_steps = spec.draft_logits.values.shape[1] if has_cache else n_spec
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
            sm120_consts = dict(
                NUM_STEPS=n_spec,
                CACHE_STEPS=cache_steps,
                VOCAB=self.vocab_size,
                BLOCK_SIZE=select_block_v,
                BLOCK_P=select_block_p,
            )
            with markov_l2_persist_window(w2, num_steps=n_spec) as persist_win:
                for step in range(n_spec):
                    is_last_step = step == n_spec - 1
                    if n_spec > 1 and is_last_step:
                        persist_win.demote_to_streaming()
                    if markov_embed.stride(-1) != 1:
                        markov_embed = markov_embed.contiguous()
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
                            step,
                            num_reqs,
                            spec.sample_idx_mapping,
                            spec.temperature,
                            cache_vals,
                            self.sm120_partial_max,
                            self.sm120_partial_sum,
                            self.sm120_partial_arg,
                            w2_scale_ptr=w2_scale,
                            NUM_STEPS=n_spec,
                            CACHE_STEPS=cache_steps,
                            VOCAB=self.vocab_size,
                            RANK=self.rank,
                            BLOCK_M=low_m_v2_block,
                            BLOCK_V=_SM120_LOW_M_V2_BLOCK_V,
                            SUB_V=_SM120_LOW_M_V2_SUB_V,
                            BLOCK_K=_SM120_BLOCK_K,
                            BLOCK_P=select_block_p,
                            HAS_CACHE=has_cache,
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
                            step,
                            num_reqs,
                            spec.sample_idx_mapping,
                            spec.temperature,
                            cache_vals,
                            self.sm120_partial_max,
                            self.sm120_partial_sum,
                            self.sm120_partial_arg,
                            w2_scale_ptr=w2_scale,
                            NUM_STEPS=n_spec,
                            CACHE_STEPS=cache_steps,
                            VOCAB=self.vocab_size,
                            RANK=self.rank,
                            BLOCK_M=low_m_block,
                            BLOCK_V=_SM120_BLOCK_V,
                            BLOCK_K=_SM120_BLOCK_K,
                            BLOCK_P=self.sm120_block_p,
                            HAS_CACHE=has_cache,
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
                            step,
                            num_reqs,
                            spec.sample_idx_mapping,
                            spec.temperature,
                            cache_vals,
                            self.sm120_partial_max,
                            self.sm120_partial_sum,
                            self.sm120_partial_arg,
                            w2_scale_ptr=w2_scale,
                            NUM_STEPS=n_spec,
                            CACHE_STEPS=cache_steps,
                            VOCAB=self.vocab_size,
                            RANK=self.rank,
                            BLOCK_M=block_m,
                            BLOCK_V=_SM120_BLOCK_V,
                            BLOCK_K=_SM120_BLOCK_K,
                            BLOCK_P=self.sm120_block_p,
                            HAS_CACHE=has_cache,
                            M_SUBS=m_subs,
                            W2_IS_FP8=w2_is_fp8,
                            num_warps=num_warps_w2,
                            num_stages=3,
                        )
                    if has_cache:
                        _markov_select_kernel[(num_reqs,)](
                            step,
                            spec.sample_idx_mapping,
                            spec.sample_pos,
                            spec.temperature,
                            spec.seeds,
                            spec.draft_logits.values,
                            spec.draft_tokens,
                            spec.draft_tokens.stride(0),
                            model.model.markov_head.markov_w1.weight,
                            self.markov_embed,
                            self.markov_embed if step_embeds is None else step_embeds,
                            self.sm120_partial_max,
                            self.sm120_partial_sum,
                            RANK=self.rank,
                            STEP_EMBEDS=step_embeds is not None,
                            **sm120_consts,
                            num_warps=4,
                        )
                    else:
                        _sm120_markov_select_greedy_kernel[(num_reqs,)](
                            step,
                            spec.draft_tokens,
                            spec.draft_tokens.stride(0),
                            model.model.markov_head.markov_w1.weight,
                            self.markov_embed,
                            self.markov_embed if step_embeds is None else step_embeds,
                            self.sm120_partial_max,
                            self.sm120_partial_arg,
                            NUM_STEPS=n_spec,
                            VOCAB=self.vocab_size,
                            RANK=self.rank,
                            BLOCK_SIZE=select_block_v,
                            BLOCK_P=select_block_p,
                            STEP_EMBEDS=step_embeds is not None,
                            num_warps=4,
                        )
                    markov_embed = self.markov_embed[:num_reqs]
        else:
            consts = dict(
                NUM_STEPS=n_spec,
                CACHE_STEPS=spec.draft_logits.values.shape[1],
                VOCAB=self.vocab_size,
                BLOCK_SIZE=_BLOCK_SIZE,
                BLOCK_P=self.block_p,
            )
            persist_w2 = (
                get_markov_l2_persist_weight(model)
                if envs.VLLM_DSPARK_MARKOV_L2_PERSIST
                else None
            )
            with markov_l2_persist_window(persist_w2, num_steps=n_spec) as persist_win:
                for step in range(n_spec):
                    if n_spec > 1 and step == n_spec - 1:
                        persist_win.demote_to_streaming()
                    bias = model.markov_bias(markov_embed)
                    _markov_sample_kernel[(num_reqs, self.num_blocks)](
                        base_logits,
                        base_logits.stride(0),
                        bias,
                        bias.stride(0),
                        step,
                        spec.sample_idx_mapping,
                        spec.temperature,
                        spec.draft_logits.values,
                        self.partial_max,
                        self.partial_sum,
                        **consts,
                        num_warps=2,
                    )
                    _markov_select_kernel[(num_reqs,)](
                        step,
                        spec.sample_idx_mapping,
                        spec.sample_pos,
                        spec.temperature,
                        spec.seeds,
                        spec.draft_logits.values,
                        spec.draft_tokens,
                        spec.draft_tokens.stride(0),
                        model.model.markov_head.markov_w1.weight,
                        self.markov_embed,
                        self.markov_embed if step_embeds is None else step_embeds,
                        self.partial_max,
                        self.partial_sum,
                        RANK=self.rank,
                        STEP_EMBEDS=step_embeds is not None,
                        **consts,
                    )
                    markov_embed = self.markov_embed[:num_reqs]
        if step_embeds is not None:
            spec.draft_token_confidence_probs[:num_reqs, :n_spec] = spec._confidence(
                sample_hidden,
                step_embeds,
                spec.draft_tokens[:num_reqs, :n_spec].shape,
            )
        return True
