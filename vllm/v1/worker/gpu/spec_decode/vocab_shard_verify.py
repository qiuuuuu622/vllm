# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-TP vocab-sharded verification, sampling, and DSpark Markov selection.

Keeps target and draft logits in `[N, shard_width]` vocabulary shards across TP
ranks, replacing `all_to_all_vocab_shards` (e.g. ~6.3 MB/step across dual-socket
SYS PCIe on TP8 DeepSeek-V4.1) with compact scalar/statistic collectives.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vllm.triton_utils import HAS_TRITON
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.vocab_shard_topp import (
    _DEFAULT_K_TIER,
    VocabShardCollective,
    compute_vocab_sharded_top_p,
    extract_local_topk,
    scale_valid_shard_logits,
)

_DRAFT_NOISE_SALT = 1 << 30
_MIN_COIN = 4.6566127342e-10


@dataclass(frozen=True, slots=True)
class VocabShardLayout:
    """Uniform vocabulary shard geometry for one TP rank."""

    tp_rank: int
    tp_size: int
    vocab_size: int
    shard_width: int
    vocab_start: int
    valid_width: int

    def owner_of(self, token_id: torch.Tensor) -> torch.Tensor:
        return torch.clamp(token_id // self.shard_width, 0, self.tp_size - 1)


def resolve_vocab_shard_layout(
    model: Any, vocab_size: int, tp_rank: int, tp_size: int
) -> VocabShardLayout | None:
    """Resolve uniform vocab-shard layout from `model.lm_head`, or None."""
    if not hasattr(model, "compute_logits_local"):
        return None
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        lang_model = getattr(model, "language_model", None)
        lm_head = (
            getattr(lang_model, "lm_head", None) if lang_model is not None else None
        )
    if lm_head is None:
        return None
    if getattr(lm_head, "tp_size", None) != tp_size:
        return None
    shard = getattr(lm_head, "shard_indices", None)
    shard_width = getattr(lm_head, "num_embeddings_per_partition", None)
    if shard is None or shard_width is None or shard_width <= 0:
        return None
    if getattr(shard, "num_added_elements_padded", 0) != 0:
        return None
    expected_start = tp_rank * shard_width
    valid_width = max(0, min(int(shard_width), vocab_size - expected_start))
    # Last rank may have org_vocab_start_index == vocab_size when fully padded.
    if valid_width > 0 and shard.org_vocab_start_index != expected_start:
        return None
    if valid_width > 0 and shard.num_org_elements != valid_width:
        return None
    return VocabShardLayout(
        tp_rank=tp_rank,
        tp_size=tp_size,
        vocab_size=vocab_size,
        shard_width=int(shard_width),
        vocab_start=expected_start,
        valid_width=valid_width,
    )


@dataclass(slots=True)
class VocabShardVerifyResult:
    """Outputs and diagnostic statistics of vocab-sharded verification."""

    sampled: torch.Tensor  # [num_reqs, num_speculative_steps + 1] int64
    num_sampled: torch.Tensor  # [num_reqs] int32
    target_lse: torch.Tensor  # [num_logits] fp32 (post-top-p)
    draft_lse: torch.Tensor  # [num_logits] fp32
    target_logprob: torch.Tensor  # [num_logits] fp32
    draft_logprob: torch.Tensor  # [num_logits] fp32
    cum_log_p: torch.Tensor | None  # [num_logits] fp32 (block mode)
    residual_mass: torch.Tensor | None  # [num_logits] fp32 (block mode)
    topp_used_fallback: bool


def _murmur3_hash32_torch(
    seed: torch.Tensor, pos: torch.Tensor, offset: torch.Tensor, domain: int = 0
) -> torch.Tensor:
    """Bit-exact PyTorch int64 mirror of `gumbel.murmur3_hash32` (CPU & CUDA)."""
    mask32 = 0xFFFFFFFF
    shape = torch.broadcast_shapes(seed.shape, pos.shape, offset.shape)
    h = torch.full(shape, domain, dtype=torch.int64, device=seed.device)

    def mix(h_cur: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        k = ((key & mask32) * 0xCC9E2D51) & mask32
        k = (((k << 15) & mask32) | (k >> 17)) & mask32
        k = (k * 0x1B873593) & mask32
        h_cur = h_cur ^ k
        h_cur = (((h_cur << 13) & mask32) | (h_cur >> 19)) & mask32
        return (h_cur * 5 + 0xE6546B64) & mask32

    h = mix(h, seed & mask32)
    h = mix(h, (seed >> 32) & mask32)
    h = mix(h, pos & mask32)
    h = mix(h, offset & mask32)
    h = (h ^ 16) & mask32
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & mask32
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & mask32
    return (h ^ (h >> 16)) & mask32


def deterministic_gumbel_noise(
    seeds: torch.Tensor,  # [M] int64
    positions: torch.Tensor,  # [M] int64
    global_ids: torch.Tensor,  # [W] int64
    *,
    is_drafting: bool = False,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Vocab-shard-invariant Gumbel noise matching `gumbel.py`'s Murmur3 stream."""
    s = seeds.to(torch.int64).unsqueeze(1)
    p = positions.to(torch.int64).unsqueeze(1)
    if is_drafting:
        p = p + _DRAFT_NOISE_SALT
    g = global_ids.to(torch.int64).unsqueeze(0)
    if use_fp64:
        lo = _murmur3_hash32_torch(s, p, g, domain=0)
        hi = _murmur3_hash32_torch(s, p, g, domain=0x9E3779B9)
        r53 = ((hi << 32) | lo) >> 11
        u = (r53.to(torch.float64) + 0.5) * 1.1102230246251565e-16
        u = torch.where(u == 1.0, u - 1.1102230246251565e-16, u)
        return -torch.log(-torch.log(u))
    r32 = _murmur3_hash32_torch(s, p, g, domain=0)
    hi16 = (r32 >> 16).to(torch.float32)
    lo16 = (r32 & 0xFFFF).to(torch.float32)
    u32 = hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10
    poly = torch.full_like(u32, 1.0 / 8.0)
    for denom in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        poly = (1.0 / denom) + u32 * poly
    series = -u32 * poly
    direct = torch.log((1.0 - u32).clamp(min=5.960464477539063e-08))
    log1p_neg = torch.where(u32 < 0.25, series, direct)
    return -torch.log(-log1p_neg)


def deterministic_uniform_coin(
    seed: int, pos: int, step: int, use_block: bool
) -> float:
    """Rank-identical Uniform(0, 1] coin for accept/reject tests."""
    step_seed = (seed ^ (step << 32)) if use_block else seed
    r32 = int(
        _murmur3_hash32_torch(
            torch.tensor([step_seed], dtype=torch.int64),
            torch.tensor([pos], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
        )[0].item()
    )
    u = float((r32 + 0.5) * 2.3283064365386963e-10)
    return max(u, _MIN_COIN)


def deterministic_uniform_coins_tensor(
    seeds: torch.Tensor,  # [B] int64
    positions: torch.Tensor,  # [B, K] int64
    steps: torch.Tensor,  # [K] int64
    use_block: bool,
) -> torch.Tensor:
    """Zero-sync vectorized rank-identical Uniform(0, 1] coins `[B, K]` fp64."""
    s = seeds.to(torch.int64).unsqueeze(1)
    if use_block:
        s = s ^ (steps.to(torch.int64).unsqueeze(0) << 32)
    zero = torch.zeros(1, dtype=torch.int64, device=seeds.device)
    r32 = _murmur3_hash32_torch(s, positions.to(torch.int64), zero)
    u = (r32.to(torch.float64) + 0.5) * 2.3283064365386963e-10
    return u.clamp(min=_MIN_COIN)


def _pack_id_as_fp32(ids: torch.Tensor) -> torch.Tensor:
    return ids.to(torch.int32).view(torch.float32)


def _unpack_id_from_fp32(vals: torch.Tensor) -> torch.Tensor:
    return vals.contiguous().view(torch.int32).to(torch.int64)


def _all_gather_score_id_pair(
    local_score: torch.Tensor,  # [M] fp32 or fp64
    local_id: torch.Tensor,  # [M] int64
    collective: VocabShardCollective,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `(score, global_id)` into one collective all-gather."""
    if local_score.dtype == torch.float64:
        packed = torch.stack([local_score.view(torch.int64), local_id], dim=-1)
        gathered = collective.all_gather(packed)
        return gathered[:, :, 0].contiguous().view(torch.float64), gathered[:, :, 1]
    packed_f32 = torch.stack(
        [local_score.to(torch.float32), _pack_id_as_fp32(local_id)], dim=-1
    )
    gathered_f32 = collective.all_gather(packed_f32)
    return gathered_f32[:, :, 0], _unpack_id_from_fp32(gathered_f32[:, :, 1])


def _reduce_gathered_score_id(
    gathered_scores: torch.Tensor,  # [TP, M]
    gathered_ids: torch.Tensor,  # [TP, M] int64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-rank argmax breaking ties by smallest global token ID."""
    scores = torch.where(
        torch.isnan(gathered_scores),
        torch.full_like(gathered_scores, -float("inf")),
        gathered_scores,
    )
    gmax = scores.amax(dim=0)  # [M]
    is_best = scores == gmax.unsqueeze(0)
    # Tie-break by smallest global token ID (matching left-to-right full-vocab argmax).
    big = torch.iinfo(torch.int64).max
    win_id = torch.where(is_best, gathered_ids, big).amin(dim=0)
    return gmax, win_id


def _local_stats_and_optional_topk(
    local_target_logits: torch.Tensor,  # [N, V_shard]
    draft_logits: torch.Tensor | None,  # [max_reqs, K, V_shard]
    draft_sampled: torch.Tensor,  # [N]
    expanded_idx_mapping: torch.Tensor,  # [N]
    expanded_local_pos: torch.Tensor,  # [N]
    is_bonus: torch.Tensor,  # [N] bool
    row_temp: torch.Tensor,  # [N] fp32
    row_draft_temp: torch.Tensor,  # [N] fp32
    layout: VocabShardLayout,
    need_top_p: bool,
    k_tier: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute local Pass-1 stats `[N, 7]` (+ optional Tier-1 top-K packed)."""
    num_logits = int(local_target_logits.shape[0])
    device = local_target_logits.device
    scaled_t = scale_valid_shard_logits(
        local_target_logits, row_temp, layout.valid_width
    )

    if layout.valid_width > 0:
        t_max, t_local_arg = scaled_t.max(dim=-1)
        t_argmax = t_local_arg.to(torch.int64) + layout.vocab_start
        t_argmax = torch.where(t_max > -float("inf"), t_argmax, layout.vocab_start)
        t_finite = scaled_t > -float("inf")
        t_sumexp = torch.where(
            t_finite, torch.exp(scaled_t - t_max.unsqueeze(1)), 0.0
        ).sum(dim=-1)
        t_sumexp = torch.where(row_temp != 0.0, t_sumexp, torch.zeros_like(t_sumexp))
    else:
        t_max = torch.full(
            (num_logits,), -float("inf"), dtype=torch.float32, device=device
        )
        t_argmax = torch.full(
            (num_logits,), layout.vocab_size, dtype=torch.int64, device=device
        )
        t_sumexp = torch.zeros(num_logits, dtype=torch.float32, device=device)

    d_max = torch.full((num_logits,), -float("inf"), dtype=torch.float32, device=device)
    d_sumexp = torch.zeros(num_logits, dtype=torch.float32, device=device)
    t_draft_logit = torch.full(
        (num_logits,), -float("inf"), dtype=torch.float32, device=device
    )
    d_draft_logit = torch.full(
        (num_logits,), -float("inf"), dtype=torch.float32, device=device
    )

    non_bonus = ~is_bonus
    next_draft = torch.full((num_logits,), -1, dtype=torch.int64, device=device)
    if num_logits > 1:
        next_draft[:-1] = draft_sampled[1:].to(torch.int64)
    next_draft = torch.where(non_bonus, next_draft, -1)
    local_col = next_draft - layout.vocab_start
    in_shard = (next_draft >= 0) & (local_col >= 0) & (local_col < layout.valid_width)

    if layout.valid_width > 0 and num_logits > 0:
        safe_col = local_col.clamp(0, layout.valid_width - 1)
        gathered_t = scaled_t.gather(1, safe_col.unsqueeze(1)).squeeze(1)
        t_draft_logit = torch.where(in_shard, gathered_t, -float("inf"))

        if (
            draft_logits is not None
            and draft_logits.shape[0] > 0
            and draft_logits.shape[1] > 0
        ):
            stoch_non_bonus = non_bonus & (row_temp != 0.0)
            req_s = expanded_idx_mapping.to(torch.int64).clamp(
                0, draft_logits.shape[0] - 1
            )
            step_s = expanded_local_pos.to(torch.int64).clamp(
                0, draft_logits.shape[1] - 1
            )
            raw_d = draft_logits[req_s, step_s, : layout.valid_width].to(torch.float32)
            raw_d = torch.where(torch.isnan(raw_d), -float("inf"), raw_d)
            safe_dt = torch.where(row_draft_temp != 0.0, row_draft_temp, 1.0)
            scaled_d = raw_d / safe_dt.unsqueeze(1)
            dm = scaled_d.amax(dim=-1)
            ds = torch.where(
                scaled_d > -float("inf"), torch.exp(scaled_d - dm.unsqueeze(1)), 0.0
            ).sum(dim=-1)
            d_max = torch.where(stoch_non_bonus, dm, -float("inf"))
            d_sumexp = torch.where(stoch_non_bonus, ds, 0.0)
            gathered_d = scaled_d.gather(1, safe_col.unsqueeze(1)).squeeze(1)
            d_draft_logit = torch.where(
                stoch_non_bonus & in_shard, gathered_d, -float("inf")
            )

    stats = torch.stack(
        [
            t_max,
            _pack_id_as_fp32(t_argmax),
            t_sumexp,
            d_max,
            d_sumexp,
            t_draft_logit,
            d_draft_logit,
        ],
        dim=-1,
    )
    k_send = 0
    if need_top_p:
        k_send = min(k_tier, max(1, layout.shard_width))
        tk_vals, tk_ids = extract_local_topk(
            scaled_t, layout.vocab_start, layout.vocab_size, k_send
        )
        stats = torch.cat([stats, tk_vals, _pack_id_as_fp32(tk_ids)], dim=-1)
    return stats, scaled_t, k_send


def _compute_cum_log_p_vectorized(
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    next_draft: torch.Tensor,
    target_logprob: torch.Tensor,
    draft_logprob: torch.Tensor,
    num_logits: int,
    num_speculative_steps: int,
) -> torch.Tensor:
    """Zero-sync vectorized `cum_log_p [num_logits]` FP32 (CPU & CUDA fallback)."""
    device = cu_num_logits.device
    num_reqs = int(cu_num_logits.shape[0]) - 1
    if num_reqs == 0 or num_logits == 0 or num_speculative_steps == 0:
        return torch.zeros(num_logits, dtype=torch.float32, device=device)

    req_starts = cu_num_logits[:-1].to(torch.int64)
    req_ends = cu_num_logits[1:].to(torch.int64)
    req_n_draft = (req_ends - req_starts - 1).clamp(min=0)
    steps = torch.arange(num_speculative_steps, dtype=torch.int64, device=device)
    slot_valid = steps.unsqueeze(0) < req_n_draft.unsqueeze(1)
    slot_li = (req_starts.unsqueeze(1) + steps.unsqueeze(0)).clamp(
        max=max(num_logits - 1, 0)
    )
    slot_d_tok = torch.where(slot_valid, next_draft[slot_li], -1)
    slot_t_lp = target_logprob[slot_li]
    slot_d_lp = draft_logprob[slot_li]
    is_greedy = temperature[idx_mapping.to(torch.int64)].to(torch.float32) == 0.0

    slot_cum = torch.zeros(
        (num_reqs, num_speculative_steps), dtype=torch.float32, device=device
    )
    log_p = torch.zeros(num_reqs, dtype=torch.float32, device=device)
    for step in range(num_speculative_steps):
        active = (~is_greedy) & slot_valid[:, step]
        has_tok = active & (slot_d_tok[:, step] >= 0)
        log_p = torch.where(
            has_tok,
            torch.clamp(log_p + (slot_t_lp[:, step] - slot_d_lp[:, step]), max=0.0),
            log_p,
        )
        slot_cum[:, step] = torch.where(active, log_p, 0.0)

    cum_buf = torch.zeros(num_logits + 1, dtype=torch.float32, device=device)
    scatter_idx = torch.where(slot_valid, slot_li, num_logits).reshape(-1)
    cum_buf.scatter_(0, scatter_idx, slot_cum.reshape(-1))
    return cum_buf[:num_logits]


def _rejection_accept_vectorized(
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    pos: torch.Tensor,
    next_draft: torch.Tensor,
    target_global_argmax: torch.Tensor,
    target_logprob: torch.Tensor,
    draft_logprob: torch.Tensor,
    cum_log_p: torch.Tensor | None,
    residual_mass: torch.Tensor | None,
    uniform_coins: torch.Tensor | None,
    sampled: torch.Tensor,
    num_logits: int,
    num_speculative_steps: int,
    use_block_verification: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync vectorized mixed-batch rejection decision (CPU & CUDA fallback)."""
    device = cu_num_logits.device
    num_reqs = int(cu_num_logits.shape[0]) - 1
    req_starts = cu_num_logits[:-1].to(torch.int64)
    req_ends = cu_num_logits[1:].to(torch.int64)
    req_states = idx_mapping.to(torch.int64)
    is_greedy = temperature[req_states].to(torch.float32) == 0.0

    if num_reqs == 0 or num_speculative_steps == 0 or num_logits == 0:
        accepted_lens = torch.zeros(num_reqs, dtype=torch.int64, device=device)
        resample_rows = req_starts
        is_resample_bonus = torch.ones(num_reqs, dtype=torch.bool, device=device)
        needs_resample = torch.ones(num_reqs, dtype=torch.bool, device=device)
        return accepted_lens, resample_rows, is_resample_bonus, needs_resample

    k_spec = num_speculative_steps
    req_n_draft = (req_ends - req_starts - 1).clamp(min=0)
    steps = torch.arange(k_spec, dtype=torch.int64, device=device)
    slot_valid = steps.unsqueeze(0) < req_n_draft.unsqueeze(1)
    slot_li = (req_starts.unsqueeze(1) + steps.unsqueeze(0)).clamp(max=num_logits - 1)
    slot_d_tok = torch.where(slot_valid, next_draft[slot_li], -1)
    slot_is_valid_tok = slot_valid & (slot_d_tok >= 0)
    slot_t_arg = target_global_argmax[slot_li]

    # Greedy requests.
    g_acc = slot_is_valid_tok & (slot_t_arg == slot_d_tok)
    g_prefix_acc = torch.cumprod(g_acc.to(torch.int64), dim=1).to(torch.bool)
    g_acc_len = g_prefix_acc.sum(dim=1)
    g_cols = torch.where(
        slot_valid & (steps.unsqueeze(0) <= g_acc_len.unsqueeze(1)),
        torch.where(g_prefix_acc, slot_d_tok, slot_t_arg),
        0,
    )

    # Uniform coins [B, K] fp64 (exact mirror of deterministic_uniform_coin).
    if uniform_coins is not None:
        slot_u = uniform_coins[slot_li].to(torch.float64)
    else:
        slot_u = deterministic_uniform_coins_tensor(
            seeds[req_states], pos[slot_li], steps, use_block_verification
        )

    if use_block_verification:
        assert cum_log_p is not None and residual_mass is not None
        slot_cum = cum_log_p[slot_li].to(torch.float64)
        p_joint = torch.exp(slot_cum)
        next_slot_li = (slot_li + 1).clamp(max=num_logits - 1)
        has_next_step = (steps.unsqueeze(0) + 1) < req_n_draft.unsqueeze(1)
        slot_next_d = torch.where(has_next_step, next_draft[next_slot_li], -1)
        slot_rm_next = residual_mass[next_slot_li].to(torch.float64)
        denom = slot_rm_next + 1.0 - p_joint
        h_next = torch.where(denom > 0.0, slot_rm_next / denom.clamp(min=1e-38), 1.0)
        h = torch.where(slot_next_d >= 0, h_next, p_joint)
        prefix_valid = torch.cumprod(slot_is_valid_tok.to(torch.int64), dim=1).to(
            torch.bool
        )
        block_hit = prefix_valid & (slot_u <= h)
        stoch_acc_len = torch.where(block_hit, steps.unsqueeze(0) + 1, 0).amax(dim=1)
        stoch_cols = torch.where(prefix_valid, slot_d_tok, 0)
    else:
        slot_t_lp = target_logprob[slot_li].to(torch.float64)
        slot_d_lp = draft_logprob[slot_li].to(torch.float64)
        s_acc = slot_is_valid_tok & (slot_t_lp > torch.log(slot_u) + slot_d_lp)
        s_prefix_acc = torch.cumprod(s_acc.to(torch.int64), dim=1).to(torch.bool)
        stoch_acc_len = s_prefix_acc.sum(dim=1)
        stoch_cols = torch.where(
            slot_is_valid_tok & (steps.unsqueeze(0) <= stoch_acc_len.unsqueeze(1)),
            slot_d_tok,
            0,
        )

    accepted_lens = torch.where(is_greedy, g_acc_len, stoch_acc_len)
    sampled[:, :k_spec] = torch.where(is_greedy.unsqueeze(1), g_cols, stoch_cols)
    resample_rows = req_starts + accepted_lens
    is_resample_bonus = resample_rows == (req_ends - 1)
    needs_resample = (~is_greedy) | is_resample_bonus
    return accepted_lens, resample_rows, is_resample_bonus, needs_resample


def vocab_sharded_rejection_sample(
    local_target_logits: torch.Tensor,  # [num_logits, shard_width]
    draft_logits_cache: DraftLogitsCache | None,
    draft_sampled: torch.Tensor,  # [num_logits]
    cu_num_logits: torch.Tensor,  # [num_reqs + 1]
    pos: torch.Tensor,  # [num_logits]
    idx_mapping: torch.Tensor,  # [num_reqs]
    expanded_idx_mapping: torch.Tensor,  # [num_logits]
    expanded_local_pos: torch.Tensor,  # [num_logits]
    temperature: torch.Tensor,  # [max_num_reqs]
    seeds: torch.Tensor,  # [max_num_reqs]
    num_speculative_steps: int,
    layout: VocabShardLayout,
    collective: VocabShardCollective,
    *,
    top_p: torch.Tensor | None = None,  # [max_num_reqs]
    draft_temperature: torch.Tensor | None = None,
    use_block_verification: bool = False,
    use_fp64: bool = False,
    k_tier: int = _DEFAULT_K_TIER,
    need_top_p: bool | None = None,
    sync_free_top_p: bool = False,
    uniform_coins: torch.Tensor
    | None = None,  # Optional [num_logits] fp32 for parity tests
    gumbel_noise_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    | None = None,
) -> VocabShardVerifyResult:
    """Pure-TP vocab-sharded verification (greedy, standard, block, top_p <= 1.0)."""
    device = local_target_logits.device
    num_reqs = int(cu_num_logits.shape[0]) - 1
    num_logits = int(local_target_logits.shape[0])
    if draft_temperature is None:
        draft_temperature = temperature
    draft_logits = None if draft_logits_cache is None else draft_logits_cache.values
    has_draft_logits = draft_logits is not None

    exp_idx_i64 = expanded_idx_mapping.to(torch.int64)
    row_temp = temperature[exp_idx_i64].to(torch.float32)
    row_draft_temp = draft_temperature[exp_idx_i64].to(torch.float32)
    row_top_p = (
        top_p[exp_idx_i64].to(torch.float32)
        if top_p is not None
        else torch.ones(num_logits, dtype=torch.float32, device=device)
    )
    topp_active = (row_temp != 0.0) & (row_top_p < 1.0)
    if need_top_p is None:
        need_top_p_flag = False if top_p is None else bool(topp_active.any())
    else:
        need_top_p_flag = bool(need_top_p)

    # Identify bonus rows (last row of each request).
    is_bonus = torch.zeros(num_logits, dtype=torch.bool, device=device)
    if num_logits > 0:
        is_bonus[-1] = True
        if num_logits > 1:
            is_bonus[:-1] = expanded_local_pos[1:] == 0

    use_triton_cuda = (
        local_target_logits.is_cuda
        and HAS_TRITON
        and local_target_logits.stride(-1) == 1
        and (draft_logits is None or draft_logits.stride(-1) == 1)
    )

    # --- Pass 1: Local stats (+ Tier-1 top-K if top_p < 1.0) -> 1 all_gather ---
    scaled_t: torch.Tensor | None = None
    if use_triton_cuda:
        from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection_kernels import (
            launch_split_row_stats_triton,
        )

        packed_local = launch_split_row_stats_triton(
            target_logits=local_target_logits,
            draft_logits=draft_logits,
            draft_sampled=draft_sampled,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            temperature=temperature,
            draft_temperature=draft_temperature,
            vocab_start=layout.vocab_start,
            valid_width=layout.valid_width,
            vocab_size=layout.vocab_size,
        )
        k_send = 0
        if need_top_p_flag:
            k_send = min(k_tier, max(1, layout.shard_width))
            scaled_t = scale_valid_shard_logits(
                local_target_logits, row_temp, layout.valid_width
            )
            tk_vals, tk_ids = extract_local_topk(
                scaled_t, layout.vocab_start, layout.vocab_size, k_send
            )
            packed_local = torch.cat(
                [packed_local, tk_vals, _pack_id_as_fp32(tk_ids)], dim=-1
            )
    else:
        packed_local, scaled_t, k_send = _local_stats_and_optional_topk(
            local_target_logits,
            draft_logits,
            draft_sampled,
            expanded_idx_mapping,
            expanded_local_pos,
            is_bonus,
            row_temp,
            row_draft_temp,
            layout,
            need_top_p_flag,
            k_tier,
        )

    gathered = collective.all_gather(packed_local)  # [TP, N, 7 (+ 2*k_send)]
    g_stats = gathered[:, :, :7]

    t_m = g_stats[:, :, 0]
    t_ids = _unpack_id_from_fp32(g_stats[:, :, 1])
    t_s = g_stats[:, :, 2]
    target_global_max, target_global_argmax = _reduce_gathered_score_id(t_m, t_ids)
    target_global_argmax = torch.where(
        target_global_max > -float("inf"), target_global_argmax, 0
    ).clamp(0, layout.vocab_size - 1)
    t_w = torch.where(
        t_m > -float("inf"), torch.exp(t_m - target_global_max.unsqueeze(0)), 0.0
    )
    t_z = (t_s * t_w).sum(dim=0)
    target_lse = torch.where(
        (target_global_max > -float("inf")) & (t_z > 0.0),
        target_global_max + torch.log(t_z.clamp(min=1e-38)),
        -float("inf"),
    )

    draft_lse = torch.zeros(num_logits, dtype=torch.float32, device=device)
    if has_draft_logits:
        d_m = g_stats[:, :, 3]
        d_s = g_stats[:, :, 4]
        d_gm = d_m.amax(dim=0)
        d_w = torch.where(d_m > -float("inf"), torch.exp(d_m - d_gm.unsqueeze(0)), 0.0)
        d_z = (d_s * d_w).sum(dim=0)
        draft_lse = torch.where(
            (d_gm > -float("inf")) & (d_z > 0.0),
            d_gm + torch.log(d_z.clamp(min=1e-38)),
            -float("inf"),
        )

    # Extract each draft token's raw target/draft scaled logit from its owner rank.
    next_draft = torch.full((num_logits,), -1, dtype=torch.int64, device=device)
    if num_logits > 1:
        next_draft[:-1] = draft_sampled[1:].to(torch.int64)
    next_draft = torch.where(~is_bonus, next_draft, -1)
    valid_draft = next_draft >= 0
    owners = layout.owner_of(next_draft.clamp(min=0))
    row_arange = torch.arange(num_logits, device=device)
    raw_t_draft = torch.where(
        valid_draft, g_stats[owners, row_arange, 5], -float("inf")
    )
    raw_d_draft = (
        torch.where(valid_draft, g_stats[owners, row_arange, 6], -float("inf"))
        if has_draft_logits
        else torch.zeros(num_logits, dtype=torch.float32, device=device)
    )

    # --- Optional Distributed 2-Launch Split-Row Top-P ---
    tau_val = torch.full(
        (num_logits,), -float("inf"), dtype=torch.float32, device=device
    )
    tau_id = torch.full(
        (num_logits,), layout.vocab_size, dtype=torch.int64, device=device
    )
    topp_used_fallback = False
    if need_top_p_flag:
        g_tk_vals = gathered[:, :, 7 : 7 + k_send]
        g_tk_ids = _unpack_id_from_fp32(gathered[:, :, 7 + k_send : 7 + 2 * k_send])
        cutoff = compute_vocab_sharded_top_p(
            local_logits=local_target_logits,
            row_temp=row_temp,
            global_max=target_global_max,
            global_lse=target_lse,
            row_top_p=row_top_p,
            active_mask=topp_active,
            vocab_start=layout.vocab_start,
            valid_width=layout.valid_width,
            vocab_size=layout.vocab_size,
            collective=collective,
            gathered_tier1_topk=(g_tk_vals, g_tk_ids),
            k_tier=k_tier,
            sync_free=sync_free_top_p,
        )
        tau_val = cutoff.tau_val
        tau_id = cutoff.tau_id
        target_lse = cutoff.post_lse
        topp_used_fallback = cutoff.used_fallback

    # Apply top-p keep predicate to draft token target logit.
    draft_kept = (raw_t_draft > tau_val) | (
        (raw_t_draft == tau_val) & (next_draft <= tau_id)
    )
    eff_t_draft = torch.where(valid_draft & draft_kept, raw_t_draft, -float("inf"))
    target_logprob = torch.where(
        (row_temp != 0.0) & (eff_t_draft > -float("inf")),
        eff_t_draft - target_lse,
        -float("inf"),
    )
    draft_logprob = (
        torch.where(
            (row_temp != 0.0) & valid_draft & (raw_d_draft > -float("inf")),
            raw_d_draft - draft_lse,
            -float("inf"),
        )
        if has_draft_logits
        else torch.zeros(num_logits, dtype=torch.float32, device=device)
    )

    # --- Block verification: cumulative_log_p + sharded residual_mass (zero sync) ---
    cum_log_p: torch.Tensor | None = None
    residual_mass: torch.Tensor | None = None
    if use_block_verification:
        if use_triton_cuda:
            from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection_kernels import (
                launch_sharded_block_residual_mass_triton,
                launch_sharded_cum_log_p_triton,
            )

            cum_log_p = launch_sharded_cum_log_p_triton(
                cu_num_logits,
                idx_mapping,
                temperature,
                next_draft,
                target_logprob,
                draft_logprob,
                num_logits,
            )
        else:
            cum_log_p = _compute_cum_log_p_vectorized(
                cu_num_logits,
                idx_mapping,
                temperature,
                next_draft,
                target_logprob,
                draft_logprob,
                num_logits,
                num_speculative_steps,
            )

        if draft_logits is not None:
            if use_triton_cuda:
                local_rm = launch_sharded_block_residual_mass_triton(
                    cum_log_p=cum_log_p,
                    target_logits=local_target_logits,
                    target_lse=target_lse,
                    draft_logits=draft_logits,
                    draft_lse=draft_lse,
                    draft_sampled=draft_sampled,
                    expanded_idx_mapping=expanded_idx_mapping,
                    expanded_local_pos=expanded_local_pos,
                    temperature=temperature,
                    draft_temperature=draft_temperature,
                    tau_val=tau_val,
                    tau_id=tau_id,
                    vocab_start=layout.vocab_start,
                    valid_width=layout.valid_width,
                    has_top_p=need_top_p_flag,
                )
            else:
                local_rm = torch.zeros(num_logits, dtype=torch.float32, device=device)
                if (
                    layout.valid_width > 0
                    and num_logits > 1
                    and draft_logits.shape[0] > 0
                    and draft_logits.shape[1] > 0
                ):
                    assert scaled_t is not None
                    rm_rows = (
                        (expanded_local_pos > 0)
                        & (~is_bonus)
                        & valid_draft
                        & (row_temp != 0.0)
                    )
                    req_s = exp_idx_i64.clamp(0, draft_logits.shape[0] - 1)
                    step_s = expanded_local_pos.to(torch.int64).clamp(
                        0, draft_logits.shape[1] - 1
                    )
                    tx_rm = scaled_t
                    if need_top_p_flag:
                        gids_rm = torch.arange(
                            layout.vocab_start,
                            layout.vocab_start + layout.valid_width,
                            dtype=torch.int64,
                            device=device,
                        ).unsqueeze(0)
                        tv_rm = tau_val.unsqueeze(1)
                        ti_rm = tau_id.unsqueeze(1)
                        tx_rm = torch.where(
                            (tx_rm > tv_rm) | ((tx_rm == tv_rm) & (gids_rm <= ti_rm)),
                            tx_rm,
                            -float("inf"),
                        )
                    raw_d_rm = draft_logits[req_s, step_s, : layout.valid_width].to(
                        torch.float32
                    )
                    raw_d_rm = torch.where(
                        torch.isnan(raw_d_rm), -float("inf"), raw_d_rm
                    )
                    safe_dt_rm = torch.where(row_draft_temp != 0.0, row_draft_temp, 1.0)
                    dx_rm = raw_d_rm / safe_dt_rm.unsqueeze(1)
                    prev_idx = (row_arange - 1).clamp(min=0)
                    p_prev = torch.exp(cum_log_p[prev_idx]).unsqueeze(1)
                    m_b = torch.where(
                        tx_rm > -float("inf"),
                        torch.exp(tx_rm - target_lse.unsqueeze(1)),
                        0.0,
                    )
                    m_s = torch.where(
                        dx_rm > -float("inf"),
                        torch.exp(dx_rm - draft_lse.unsqueeze(1)),
                        0.0,
                    )
                    rm_all = torch.clamp(p_prev * m_b - m_s, min=0.0).sum(dim=-1)
                    local_rm = torch.where(rm_rows, rm_all, 0.0)
            residual_mass = collective.all_reduce_sum(local_rm)
        else:
            # Closed-form one-hot residual mass: p_i * (1 - M_b(next_draft)).
            residual_mass = torch.zeros(num_logits, dtype=torch.float32, device=device)
            if num_logits > 1:
                rm_mask = (
                    (expanded_local_pos[1:] > 0)
                    & (~is_bonus[1:])
                    & (row_temp[1:] != 0.0)
                    & (next_draft[1:] >= 0)
                )
                p_prev = torch.exp(cum_log_p[:-1])
                t_lp_tail = target_logprob[1:]
                m_b = torch.where(
                    t_lp_tail > -1e30, torch.exp(t_lp_tail.clamp(min=-1e30)), 0.0
                )
                residual_mass[1:] = torch.where(rm_mask, p_prev * (1.0 - m_b), 0.0)

    # --- Rejection decision (identical across all TP ranks, zero comms, zero sync) ---
    sampled = torch.zeros(
        (num_reqs, num_speculative_steps + 1), dtype=torch.int64, device=device
    )
    if num_speculative_steps == 0 or num_reqs == 0 or num_logits == 0:
        accepted_lens = torch.zeros(num_reqs, dtype=torch.int64, device=device)
        resample_rows = cu_num_logits[:-1].to(torch.int64)
        is_resample_bonus = torch.ones(num_reqs, dtype=torch.bool, device=device)
        needs_resample = torch.ones(num_reqs, dtype=torch.bool, device=device)
    elif use_triton_cuda:
        from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection_kernels import (
            launch_sharded_rejection_accept_triton,
        )

        (
            accepted_lens,
            resample_rows,
            is_resample_bonus,
            needs_resample,
        ) = launch_sharded_rejection_accept_triton(
            cu_num_logits=cu_num_logits,
            idx_mapping=idx_mapping,
            temperature=temperature,
            seeds=seeds,
            pos=pos,
            next_draft=next_draft,
            target_argmax=target_global_argmax,
            target_logprob=target_logprob,
            draft_logprob=draft_logprob,
            cum_log_p=cum_log_p,
            residual_mass=residual_mass,
            uniform_coins=uniform_coins,
            sampled=sampled,
            use_block_verification=use_block_verification,
        )
    else:
        (
            accepted_lens,
            resample_rows,
            is_resample_bonus,
            needs_resample,
        ) = _rejection_accept_vectorized(
            cu_num_logits=cu_num_logits,
            idx_mapping=idx_mapping,
            temperature=temperature,
            seeds=seeds,
            pos=pos,
            next_draft=next_draft,
            target_global_argmax=target_global_argmax,
            target_logprob=target_logprob,
            draft_logprob=draft_logprob,
            cum_log_p=cum_log_p,
            residual_mass=residual_mass,
            uniform_coins=uniform_coins,
            sampled=sampled,
            num_logits=num_logits,
            num_speculative_steps=num_speculative_steps,
            use_block_verification=use_block_verification,
        )

    # --- Sharded Resample / Bonus step (1 tiny [num_reqs, 2] all_gather, zero sync) ---
    score_dtype = torch.float64 if use_fp64 else torch.float32
    if use_triton_cuda and gumbel_noise_fn is None:
        from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection_kernels import (
            launch_sharded_resample_gumbel_triton,
        )

        local_r_score, local_r_id = launch_sharded_resample_gumbel_triton(
            target_logits=local_target_logits,
            draft_logits=draft_logits,
            resample_rows=resample_rows,
            idx_mapping=idx_mapping,
            accepted_lens=accepted_lens,
            is_bonus=is_resample_bonus,
            needs_resample=needs_resample,
            next_draft=next_draft,
            pos=pos,
            temperature=temperature,
            draft_temperature=draft_temperature,
            seeds=seeds,
            target_lse=target_lse,
            draft_lse=draft_lse,
            cum_log_p=cum_log_p,
            tau_val=tau_val,
            tau_id=tau_id,
            vocab_start=layout.vocab_start,
            valid_width=layout.valid_width,
            vocab_size=layout.vocab_size,
            has_top_p=need_top_p_flag,
            use_block_verification=use_block_verification,
            use_fp64=use_fp64,
        )
    else:
        local_r_score = torch.full(
            (num_reqs,), -float("inf"), dtype=score_dtype, device=device
        )
        local_r_id = torch.full(
            (num_reqs,), layout.vocab_size, dtype=torch.int64, device=device
        )
        if layout.valid_width > 0 and num_reqs > 0 and num_logits > 0:
            req_states = idx_mapping.to(torch.int64)
            act_pos = pos[resample_rows].to(torch.int64)
            act_seeds = seeds[req_states].to(torch.int64)
            act_temp = temperature[req_states].to(torch.float32)
            gids = torch.arange(
                layout.vocab_start,
                layout.vocab_start + layout.valid_width,
                dtype=torch.int64,
                device=device,
            )
            if scaled_t is not None:
                tx = scaled_t[resample_rows]
            else:
                tx = scale_valid_shard_logits(
                    local_target_logits[resample_rows], act_temp, layout.valid_width
                )
            if need_top_p_flag:
                tv = tau_val[resample_rows].unsqueeze(1)
                ti = tau_id[resample_rows].unsqueeze(1)
                tx = torch.where(
                    (tx > tv) | ((tx == tv) & (gids.unsqueeze(0) <= ti)),
                    tx,
                    -float("inf"),
                )

            rej_tok = next_draft[resample_rows]
            is_rej_residual = needs_resample & (~is_resample_bonus) & (rej_tok >= 0)
            if (
                has_draft_logits
                and draft_logits is not None
                and draft_logits.shape[0] > 0
                and draft_logits.shape[1] > 0
            ):
                safe_req = req_states.clamp(0, draft_logits.shape[0] - 1)
                safe_step = accepted_lens.clamp(0, draft_logits.shape[1] - 1)
                dt_r = draft_temperature[req_states].to(torch.float32)
                safe_dt = torch.where(dt_r != 0.0, dt_r, 1.0)
                dx = draft_logits[safe_req, safe_step, : layout.valid_width].to(
                    torch.float32
                )
                dx = torch.where(
                    torch.isnan(dx), -float("inf"), dx
                ) / safe_dt.unsqueeze(1)
                tlp = tx - target_lse[resample_rows].unsqueeze(1)
                if use_block_verification:
                    assert cum_log_p is not None
                    prev_row = (resample_rows - 1).clamp(min=0)
                    prev_cum = torch.where(accepted_lens > 0, cum_log_p[prev_row], 0.0)
                    tlp = tlp + prev_cum.unsqueeze(1)
                dlp = dx - draft_lse[resample_rows].unsqueeze(1)
                t_fin = tx > -float("inf")
                ratio = torch.where(t_fin, torch.exp(dlp - tlp), 1.0)
                res_cand = torch.where(
                    t_fin & (ratio < 1.0),
                    tlp + torch.log1p(-ratio.clamp(max=1.0 - 1e-7)),
                    -float("inf"),
                )
                res_logits = torch.where(is_rej_residual.unsqueeze(1), res_cand, tx)
            else:
                res_cand = torch.where(
                    gids.unsqueeze(0) != rej_tok.unsqueeze(1), tx, -float("inf")
                )
                res_logits = torch.where(is_rej_residual.unsqueeze(1), res_cand, tx)

            noise = (
                gumbel_noise_fn(act_seeds, act_pos, gids)
                if gumbel_noise_fn is not None
                else deterministic_gumbel_noise(
                    act_seeds, act_pos, gids, is_drafting=False, use_fp64=use_fp64
                )
            )
            res_cast = res_logits.to(noise.dtype)
            is_stoch = (act_temp != 0.0).unsqueeze(1)
            scored = torch.where(
                is_stoch,
                torch.where(res_cast > -float("inf"), res_cast + noise, -float("inf")),
                res_cast,
            )
            best_s, best_col = scored.max(dim=-1)
            best_gid = torch.where(
                best_s > -float("inf"),
                best_col.to(torch.int64) + layout.vocab_start,
                layout.vocab_size,
            )
            local_r_score = torch.where(needs_resample, best_s, -float("inf"))
            local_r_id = torch.where(needs_resample, best_gid, layout.vocab_size)

    g_r_scores, g_r_ids = _all_gather_score_id_pair(
        local_r_score, local_r_id, collective
    )
    win_scores, win_ids = _reduce_gathered_score_id(g_r_scores, g_r_ids)

    num_sampled = (accepted_lens + 1).to(torch.int32)
    if num_reqs > 0 and num_logits > 0:
        # Empty residual or all-NaN/-inf bonus row: never emit sentinel vocab_size.
        fallback_tok = torch.where(
            is_resample_bonus, 0, target_global_argmax[resample_rows]
        )
        final_tok = torch.where(
            win_scores > -float("inf"),
            win_ids.clamp(0, layout.vocab_size - 1),
            fallback_tok,
        )
        req_arange = torch.arange(num_reqs, dtype=torch.int64, device=device)
        existing_tok = sampled[req_arange, accepted_lens]
        sampled[req_arange, accepted_lens] = torch.where(
            needs_resample, final_tok, existing_tok
        )

    return VocabShardVerifyResult(
        sampled=sampled,
        num_sampled=num_sampled,
        target_lse=target_lse,
        draft_lse=draft_lse,
        target_logprob=target_logprob,
        draft_logprob=draft_logprob,
        cum_log_p=cum_log_p,
        residual_mass=residual_mass,
        topp_used_fallback=topp_used_fallback,
    )


def vocab_sharded_sample(
    local_logits: torch.Tensor,  # [num_reqs, shard_width]
    idx_mapping: torch.Tensor,  # [num_reqs]
    pos: torch.Tensor,  # [num_reqs]
    temperature: torch.Tensor,  # [max_num_reqs]
    seeds: torch.Tensor,  # [max_num_reqs]
    layout: VocabShardLayout,
    collective: VocabShardCollective,
    *,
    top_p: torch.Tensor | None = None,
    use_fp64: bool = False,
    k_tier: int = _DEFAULT_K_TIER,
    need_top_p: bool | None = None,
    sync_free_top_p: bool = False,
    gumbel_noise_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    | None = None,
) -> tuple[torch.Tensor, bool]:
    """Single-token vocab-sharded sampling (no drafts, zero full-vocab comm)."""
    num_reqs = int(local_logits.shape[0])
    device = local_logits.device
    if num_reqs == 0:
        return torch.empty(0, dtype=torch.int64, device=device), False
    cu = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)
    draft_sampled = torch.full((num_reqs,), -1, dtype=torch.int64, device=device)
    local_pos = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    res = vocab_sharded_rejection_sample(
        local_target_logits=local_logits,
        draft_logits_cache=None,
        draft_sampled=draft_sampled,
        cu_num_logits=cu,
        pos=pos,
        idx_mapping=idx_mapping,
        expanded_idx_mapping=idx_mapping,
        expanded_local_pos=local_pos,
        temperature=temperature,
        seeds=seeds,
        num_speculative_steps=0,
        layout=layout,
        collective=collective,
        top_p=top_p,
        use_block_verification=False,
        use_fp64=use_fp64,
        k_tier=k_tier,
        need_top_p=need_top_p,
        sync_free_top_p=sync_free_top_p,
        gumbel_noise_fn=gumbel_noise_fn,
    )
    return res.sampled[:, 0], res.topp_used_fallback


def vocab_sharded_markov_step_sample(
    base_logits_shard: torch.Tensor,  # [num_reqs, shard_width]
    bias_shard: torch.Tensor,  # [num_reqs, valid_width]
    idx_map: torch.Tensor,  # [num_reqs]
    sample_pos: torch.Tensor,  # [num_reqs]
    step: int,
    temperature: torch.Tensor,  # [max_num_reqs]
    seeds: torch.Tensor,  # [max_num_reqs]
    draft_logits_cache: DraftLogitsCache | None,
    layout: VocabShardLayout,
    collective: VocabShardCollective,
    *,
    use_fp64: bool = False,
    gumbel_noise_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    | None = None,
) -> torch.Tensor:
    """One vocab-sharded DSpark Markov step: local bias add + cache write +
    Gumbel/greedy max + tiny `[num_reqs, 2]` all-gather (zero vocab all-to-all).
    """
    num_reqs = int(base_logits_shard.shape[0])
    device = base_logits_shard.device
    score_dtype = torch.float64 if use_fp64 else torch.float32
    if (
        base_logits_shard.is_cuda
        and HAS_TRITON
        and gumbel_noise_fn is None
        and base_logits_shard.stride(-1) == 1
        and bias_shard.stride(-1) == 1
    ):
        from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection_kernels import (
            launch_sharded_markov_step_triton,
        )

        local_score, local_id = launch_sharded_markov_step_triton(
            base_logits_shard=base_logits_shard,
            bias_shard=bias_shard,
            idx_map=idx_map,
            sample_pos=sample_pos,
            step=step,
            temperature=temperature,
            seeds=seeds,
            cache_values=(
                None if draft_logits_cache is None else draft_logits_cache.values
            ),
            vocab_start=layout.vocab_start,
            valid_width=layout.valid_width,
            vocab_size=layout.vocab_size,
            use_fp64=use_fp64,
        )
        g_scores, g_ids = _all_gather_score_id_pair(local_score, local_id, collective)
        win_scores, win_ids = _reduce_gathered_score_id(g_scores, g_ids)
        return torch.where(win_scores > -float("inf"), win_ids, 0).clamp(
            0, layout.vocab_size - 1
        )

    local_score = torch.full(
        (num_reqs,), -float("inf"), dtype=score_dtype, device=device
    )
    local_id = torch.full(
        (num_reqs,), layout.vocab_size, dtype=torch.int64, device=device
    )

    if layout.valid_width > 0 and num_reqs > 0:
        base_valid = base_logits_shard[:, : layout.valid_width]
        cache_dtype = (
            draft_logits_cache.values.dtype
            if draft_logits_cache is not None
            else base_valid.dtype
        )
        combined = (base_valid.to(torch.float32) + bias_shard.to(torch.float32)).to(
            cache_dtype
        )
        valid_req = idx_map >= 0
        if draft_logits_cache is not None:
            v_rows = torch.nonzero(valid_req, as_tuple=False).flatten()
            req_slots = idx_map.index_select(0, v_rows).to(torch.int64)
            draft_logits_cache.values[req_slots, step, : layout.valid_width] = (
                combined.index_select(0, v_rows)
            )
            if layout.valid_width < layout.shard_width:
                draft_logits_cache.values[
                    req_slots, step, layout.valid_width :
                ] = -float("inf")

        safe_idx = idx_map.clamp(min=0).to(torch.int64)
        req_temp = torch.where(
            valid_req, temperature.index_select(0, safe_idx).to(torch.float32), 0.0
        )
        scaled = scale_valid_shard_logits(combined, req_temp, layout.valid_width)
        if draft_logits_cache is None:
            # Greedy drafting (no draft logits cache): plain argmax.
            best_s, best_col = scaled.to(score_dtype).max(dim=-1)
        else:
            step_seeds = torch.where(
                valid_req,
                seeds.index_select(0, safe_idx).to(torch.int64) ^ (int(step) << 32),
                0,
            )
            draw_pos = sample_pos.to(torch.int64) - 1
            gids = torch.arange(
                layout.vocab_start,
                layout.vocab_start + layout.valid_width,
                dtype=torch.int64,
                device=device,
            )
            noise = (
                gumbel_noise_fn(step_seeds, draw_pos, gids)
                if gumbel_noise_fn is not None
                else deterministic_gumbel_noise(
                    step_seeds, draw_pos, gids, is_drafting=True, use_fp64=use_fp64
                )
            )
            s_cast = scaled.to(noise.dtype)
            is_stoch = (req_temp != 0.0).unsqueeze(1)
            scored = torch.where(
                is_stoch,
                torch.where(s_cast > -float("inf"), s_cast + noise, -float("inf")),
                s_cast,
            )
            best_s, best_col = scored.max(dim=-1)
        local_score = best_s
        local_id = torch.where(
            best_s > -float("inf"),
            best_col.to(torch.int64) + layout.vocab_start,
            layout.vocab_size,
        )

    g_scores, g_ids = _all_gather_score_id_pair(local_score, local_id, collective)
    win_scores, win_ids = _reduce_gathered_score_id(g_scores, g_ids)
    return torch.where(win_scores > -float("inf"), win_ids, 0).clamp(
        0, layout.vocab_size - 1
    )
