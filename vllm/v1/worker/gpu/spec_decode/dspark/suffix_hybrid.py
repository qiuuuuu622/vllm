# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU suffix-copy hybrid overlay for DSpark speculative decoding.

Scans each active request's GPU token history for the longest (``min_n``..``max_n``),
rightmost suffix match that has at least ``num_steps`` follow-up tokens available.
Matched rows replace DSpark's drafts at the same verification width ``K`` and write
one-hot ``draft_logits`` (``0.0`` at the copied token, ``-inf`` elsewhere) so
probabilistic rejection sampling preserves the exact target distribution.

When ``num_reqs <= skip_max_reqs`` (single-DP) and every active request matches,
DSpark skips its query backbone forward and Markov sampling while still syncing
its context KV cache via ``DFlashSpeculator``'s ``num_speculative_tokens=0`` path.
Larger batches stay completely free of CPU-GPU synchronization.
"""

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

_SCAN_BLOCK_L = 512
_LOGITS_BLOCK_V = 4096


@triton.jit
def _suffix_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32 | *int64  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    max_model_len,
    num_steps,
    max_window,
    MIN_N: tl.constexpr,
    MAX_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req_state_idx).to(tl.int64)
    ns = tl.load(num_sampled_ptr + b)
    scratch_off = b * scratch_stride + blk

    min_end_pos = tl.cast(MIN_N - 1, tl.int64)
    win_start = tl.maximum(min_end_pos, seq_len - tl.cast(max_window, tl.int64))
    win_end = seq_len - 1 - tl.cast(num_steps, tl.int64)
    blk_start = win_start + blk * BLOCK_L

    if not ((ns > 0) & (seq_len >= MIN_N + num_steps) & (blk_start <= win_end)):
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    row_off = req_state_idx * token_ids_stride
    suf0 = tl.load(token_ids_ptr + row_off + seq_len - 1).to(tl.int32)
    suf1 = tl.load(token_ids_ptr + row_off + seq_len - 2).to(tl.int32)

    end_pos = blk_start + tl.arange(0, BLOCK_L).to(tl.int64)
    valid_pos = end_pos <= win_end

    # Two-token tail filter rejects >99.9% of blocks after two coalesced loads.
    t0 = tl.load(token_ids_ptr + row_off + end_pos, mask=valid_pos, other=-1).to(
        tl.int32
    )
    t1 = tl.load(token_ids_ptr + row_off + end_pos - 1, mask=valid_pos, other=-1).to(
        tl.int32
    )
    cand = valid_pos & (t0 == suf0) & (t1 == suf1)
    if tl.max(cand.to(tl.int32), axis=0) == 0:
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    match_len = tl.where(cand, 2, 0)
    still = cand
    for d in tl.static_range(2, MAX_N):
        can = still & (end_pos >= d) & (seq_len > d)
        td = tl.load(token_ids_ptr + row_off + end_pos - d, mask=can, other=-1).to(
            tl.int32
        )
        sd = tl.load(
            token_ids_ptr + row_off + seq_len - 1 - d,
            mask=seq_len > d,
            other=-2,
        ).to(tl.int32)
        still = can & (td == sd)
        match_len = tl.where(still, d + 1, match_len)

    # Pack (match_len, end_pos) so max selects longest-n, then rightmost-pos.
    Lp1 = tl.cast(max_model_len, tl.int64) + 1
    score = tl.where(
        match_len >= MIN_N,
        match_len.to(tl.int64) * Lp1 + end_pos + 1,
        tl.zeros([BLOCK_L], dtype=tl.int64),
    )
    tl.store(scratch_ptr + scratch_off, tl.max(score, axis=0))


@triton.jit
def _suffix_finalize_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int32 | *int64  [B]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    suffix_drafts_ptr,  # *int64  [max_num_reqs, suffix_stride]
    suffix_stride,
    matched_mask_ptr,  # *uint8  [max_num_reqs]
    max_model_len,
    vocab_size,
    num_steps,
    n_blocks,
    K_PO2: tl.constexpr,
    N_BLOCKS_PO2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    Lp1 = tl.cast(max_model_len, tl.int64) + 1

    nb_iota = tl.arange(0, N_BLOCKS_PO2).to(tl.int64)
    nb_mask = nb_iota < tl.cast(n_blocks, tl.int64)
    block_scores = tl.load(
        scratch_ptr + b * scratch_stride + nb_iota,
        mask=nb_mask,
        other=0,
    )
    score = tl.max(block_scores, axis=0)
    ns = tl.load(num_sampled_ptr + b)
    has_match = (score > 0) & (ns > 0)

    s1 = tl.where(has_match, score - 1, tl.zeros_like(score))
    best_n = s1 // Lp1
    best_end_pos = s1 - best_n * Lp1
    draft_start = best_end_pos + 1

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    row_off = req_state_idx * token_ids_stride
    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_mask = k_iota < tl.cast(num_steps, tl.int64)
    gather_pos = tl.minimum(draft_start + k_iota, tl.cast(max_model_len, tl.int64) - 1)
    gathered = tl.load(
        token_ids_ptr + row_off + gather_pos,
        mask=has_match & k_mask,
        other=0,
    ).to(tl.int64)

    in_vocab = tl.where(
        k_mask,
        ((gathered >= 0) & (gathered < tl.cast(vocab_size, tl.int64))).to(tl.int32),
        1,
    )
    valid_match = has_match & (tl.min(in_vocab, axis=0) != 0)
    tl.store(matched_mask_ptr + b, valid_match.to(tl.uint8))
    tl.store(
        suffix_drafts_ptr + b * suffix_stride + k_iota,
        gathered,
        mask=valid_match & k_mask,
    )


@triton.jit
def _apply_suffix_tokens_kernel(
    matched_mask_ptr,  # *uint8  [max_num_reqs]
    suffix_drafts_ptr,  # *int64  [max_num_reqs, suffix_stride]
    suffix_stride,
    draft_tokens_ptr,  # *int64  [max_num_reqs, draft_stride]
    draft_stride,
    confidence_probs_ptr,  # *fp32 | None  [max_num_reqs, conf_stride]
    conf_stride,
    num_steps,
    K_PO2: tl.constexpr,
    HAS_CONFIDENCE: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    if tl.load(matched_mask_ptr + b) == 0:
        return
    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_mask = k_iota < tl.cast(num_steps, tl.int64)
    toks = tl.load(suffix_drafts_ptr + b * suffix_stride + k_iota, mask=k_mask, other=0)
    tl.store(draft_tokens_ptr + b * draft_stride + k_iota, toks, mask=k_mask)
    if HAS_CONFIDENCE:
        tl.store(
            confidence_probs_ptr + b * conf_stride + k_iota,
            tl.full([K_PO2], 1.0, dtype=tl.float32),
            mask=k_mask,
        )


@triton.jit
def _write_one_hot_draft_logits_kernel(
    matched_mask_ptr,  # *uint8  [max_num_reqs]
    idx_mapping_ptr,  # *int32 | *int64  [B]
    suffix_drafts_ptr,  # *int64  [max_num_reqs, suffix_stride]
    suffix_stride,
    draft_logits_ptr,  # *bf16 | *fp32  [num_rows, max_steps, V]
    draft_logits_stride_0,
    draft_logits_stride_1,
    row_mapping_ptr,  # *int32 | None
    vocab_start,
    local_vocab_size,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    if tl.load(matched_mask_ptr + b) == 0:
        return
    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    row = draft_logits_row(req_state_idx, row_mapping_ptr)
    if row < 0:
        return
    step = tl.program_id(1).to(tl.int64)
    vb = tl.program_id(2).to(tl.int64)

    tok = tl.load(suffix_drafts_ptr + b * suffix_stride + step).to(tl.int64)
    local_v = vb * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
    mask = local_v < tl.cast(local_vocab_size, tl.int64)
    vals = tl.where(local_v + tl.cast(vocab_start, tl.int64) == tok, 0.0, float("-inf"))
    tl.store(
        draft_logits_ptr
        + row * draft_logits_stride_0
        + step * draft_logits_stride_1
        + local_v,
        vals,
        mask=mask,
    )


class DSparkSuffixHybrid:
    """GPU suffix-copy matcher + lossless one-hot overlay for DSpark."""

    def __init__(
        self,
        req_states: "RequestState",
        max_num_reqs: int,
        max_model_len: int,
        max_num_steps: int,
        vocab_size: int,
        device: torch.device,
        *,
        min_n: int,
        max_n: int,
        max_window: int,
        skip_max_reqs: int,
    ) -> None:
        if not HAS_TRITON:
            raise RuntimeError("DSpark GPU suffix hybrid requires Triton.")
        if min_n < 2:
            raise ValueError(f"VLLM_DSPARK_SUFFIX_MIN_N must be >= 2, got {min_n}")
        if max_n < min_n:
            raise ValueError(
                f"VLLM_DSPARK_SUFFIX_MAX_N ({max_n}) must be >= "
                f"VLLM_DSPARK_SUFFIX_MIN_N ({min_n})"
            )
        if max_window < min_n + max_num_steps:
            raise ValueError(
                f"VLLM_DSPARK_SUFFIX_MAX_WINDOW ({max_window}) must be >= "
                f"min_n + num_speculative_tokens ({min_n + max_num_steps})"
            )
        self.req_states = req_states
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.max_num_steps = max_num_steps
        self.vocab_size = vocab_size
        self.min_n = min_n
        self.max_n = max_n
        self.max_window = min(max_window, max_model_len)
        self.skip_max_reqs = max(0, skip_max_reqs)

        self.block_l = _SCAN_BLOCK_L
        self.n_blocks = triton.cdiv(self.max_window, self.block_l)
        self.n_blocks_po2 = max(1, triton.next_power_of_2(self.n_blocks))
        self.k_po2 = max(1, triton.next_power_of_2(self.max_num_steps))

        self.scratch = torch.zeros(
            (max_num_reqs, self.n_blocks), dtype=torch.int64, device=device
        )
        self.suffix_drafts = torch.zeros(
            (max_num_reqs, max_num_steps), dtype=torch.int64, device=device
        )
        self.matched_mask = torch.zeros(max_num_reqs, dtype=torch.uint8, device=device)

    def match(
        self,
        input_batch: "InputBatch",
        num_sampled: torch.Tensor,
        num_steps: int,
    ) -> None:
        """Scan GPU token histories and populate suffix drafts and mask."""
        num_reqs = input_batch.num_reqs
        if num_reqs == 0 or num_steps <= 0:
            return
        token_ids = self.req_states.all_token_ids.gpu
        total_len = self.req_states.total_len.gpu
        idx_mapping = input_batch.idx_mapping

        seq_lens_ub = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
        if seq_lens_ub is not None:
            max_seq_ub = int(seq_lens_ub[:num_reqs].max().item())
            scan_span = min(max_seq_ub + num_steps + self.max_n, self.max_window)
            active_blocks = min(
                self.n_blocks, max(1, triton.cdiv(scan_span, self.block_l))
            )
        else:
            active_blocks = self.n_blocks

        _suffix_scan_kernel[(num_reqs, active_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            self.max_model_len,
            num_steps,
            self.max_window,
            MIN_N=self.min_n,
            MAX_N=self.max_n,
            BLOCK_L=self.block_l,
            num_warps=4,
        )
        _suffix_finalize_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            self.suffix_drafts,
            self.suffix_drafts.stride(0),
            self.matched_mask,
            self.max_model_len,
            self.vocab_size,
            num_steps,
            active_blocks,
            K_PO2=self.k_po2,
            N_BLOCKS_PO2=self.n_blocks_po2,
            num_warps=4,
        )

    def all_matched(self, num_reqs: int) -> bool:
        """Return True if all active requests matched (small-batch D2H sync)."""
        if num_reqs <= 0 or num_reqs > self.skip_max_reqs:
            return False
        return bool(self.matched_mask[:num_reqs].all().item())

    def apply(
        self,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_steps: int,
        confidence_probs: torch.Tensor | None = None,
        vocab_start: int = 0,
    ) -> None:
        """Overwrite matched rows in ``draft_tokens`` and one-hot ``draft_logits``."""
        if num_reqs == 0 or num_steps <= 0:
            return
        has_conf = confidence_probs is not None
        _apply_suffix_tokens_kernel[(num_reqs,)](
            self.matched_mask,
            self.suffix_drafts,
            self.suffix_drafts.stride(0),
            draft_tokens,
            draft_tokens.stride(0),
            confidence_probs,
            confidence_probs.stride(0) if confidence_probs is not None else 0,
            num_steps,
            K_PO2=self.k_po2,
            HAS_CONFIDENCE=has_conf,
            num_warps=1,
        )
        if draft_logits is not None:
            values = draft_logits.values
            local_vocab_size = values.size(-1)
            vocab_blocks = triton.cdiv(local_vocab_size, _LOGITS_BLOCK_V)
            _write_one_hot_draft_logits_kernel[(num_reqs, num_steps, vocab_blocks)](
                self.matched_mask,
                idx_mapping,
                self.suffix_drafts,
                self.suffix_drafts.stride(0),
                values,
                values.stride(0),
                values.stride(1),
                draft_logits.row_mapping,
                vocab_start,
                local_vocab_size,
                BLOCK_V=_LOGITS_BLOCK_V,
                num_warps=4,
            )
