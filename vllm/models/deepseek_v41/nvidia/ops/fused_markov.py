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


@triton.jit(do_not_specialize=["step", "num_reqs"])
def _sm120_fused_markov_w2_sample_kernel(
    embed_ptr,  # [num_reqs, RANK] bf16
    embed_stride,
    w2_ptr,  # [VOCAB, RANK] bf16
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
                acc = tl.dot(e_tile, tl.trans(w_tile), acc)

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
        # SM120 fused markov_w2 GEMM+sample scratch (BLOCK_V=128).
        self.sm120_num_blocks = triton.cdiv(vocab_size, _SM120_BLOCK_V)
        self.sm120_block_p = triton.next_power_of_2(self.sm120_num_blocks)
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
            block_m, m_subs, num_warps_w2, grid_m = _sm120_fused_markov_tile_config(
                num_reqs
            )
            cache_vals = spec.draft_logits.values if has_cache else self.markov_embed
            cache_steps = spec.draft_logits.values.shape[1] if has_cache else n_spec
            sm120_consts = dict(
                NUM_STEPS=n_spec,
                CACHE_STEPS=cache_steps,
                VOCAB=self.vocab_size,
                BLOCK_SIZE=_SM120_BLOCK_V,
                BLOCK_P=self.sm120_block_p,
            )
            for step in range(n_spec):
                _sm120_fused_markov_w2_sample_kernel[(self.sm120_num_blocks, grid_m)](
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
                        BLOCK_SIZE=_SM120_BLOCK_V,
                        BLOCK_P=self.sm120_block_p,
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
            for step in range(n_spec):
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
