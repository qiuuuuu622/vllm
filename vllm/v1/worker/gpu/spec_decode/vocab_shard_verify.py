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

import numpy as np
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

    if bool(in_shard.any()):
        rows_in = torch.nonzero(in_shard, as_tuple=False).flatten()
        cols_in = local_col.index_select(0, rows_in)
        t_draft_logit.index_copy_(0, rows_in, scaled_t[rows_in, cols_in])

    if draft_logits is not None and layout.valid_width > 0:
        stoch_non_bonus = non_bonus & (row_temp != 0.0)
        if bool(stoch_non_bonus.any()):
            nb_rows = torch.nonzero(stoch_non_bonus, as_tuple=False).flatten()
            req_s = expanded_idx_mapping.index_select(0, nb_rows).to(torch.int64)
            step_s = expanded_local_pos.index_select(0, nb_rows).to(torch.int64)
            dt_s = row_draft_temp.index_select(0, nb_rows)
            raw_d = draft_logits[req_s, step_s, : layout.valid_width].to(torch.float32)
            raw_d = torch.where(
                torch.isnan(raw_d), torch.tensor(-float("inf"), device=device), raw_d
            )
            safe_dt = torch.where(dt_s != 0.0, dt_s, torch.ones_like(dt_s))
            scaled_d = raw_d / safe_dt.unsqueeze(1)
            dm = scaled_d.amax(dim=-1)
            ds = torch.where(
                scaled_d > -float("inf"), torch.exp(scaled_d - dm.unsqueeze(1)), 0.0
            ).sum(dim=-1)
            d_max.index_copy_(0, nb_rows, dm)
            d_sumexp.index_copy_(0, nb_rows, ds)
            in_s_nb = in_shard.index_select(0, nb_rows)
            if bool(in_s_nb.any()):
                sub = torch.nonzero(in_s_nb, as_tuple=False).flatten()
                d_vals = scaled_d[
                    sub, local_col.index_select(0, nb_rows.index_select(0, sub))
                ]
                d_draft_logit.index_copy_(0, nb_rows.index_select(0, sub), d_vals)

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

    row_temp = temperature[expanded_idx_mapping.to(torch.int64)].to(torch.float32)
    row_draft_temp = draft_temperature[expanded_idx_mapping.to(torch.int64)].to(
        torch.float32
    )
    row_top_p = (
        top_p[expanded_idx_mapping.to(torch.int64)].to(torch.float32)
        if top_p is not None
        else torch.ones(num_logits, dtype=torch.float32, device=device)
    )
    topp_active = (row_temp != 0.0) & (row_top_p < 1.0)
    need_top_p = bool(topp_active.any())

    # Identify bonus rows (last row of each request).
    is_bonus = torch.zeros(num_logits, dtype=torch.bool, device=device)
    if num_logits > 0:
        is_bonus[-1] = True
        if num_logits > 1:
            is_bonus[:-1] = expanded_local_pos[1:] == 0

    # --- Pass 1: Local stats (+ Tier-1 top-K if top_p < 1.0) -> 1 all_gather ---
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
        need_top_p,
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
    if need_top_p:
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

    # --- Block verification: cumulative_log_p + sharded residual_mass ---
    cu_list = cu_num_logits.detach().cpu().tolist()
    idx_list = idx_mapping.detach().cpu().tolist()
    temp_list = temperature.detach().cpu().tolist()
    seed_list = seeds.detach().cpu().tolist()
    pos_list = pos.detach().cpu().tolist()
    next_draft_list = next_draft.detach().cpu().tolist()
    t_lp_list = target_logprob.detach().cpu().tolist()
    d_lp_list = draft_logprob.detach().cpu().tolist()
    t_argmax_list = target_global_argmax.detach().cpu().tolist()
    coins_list = (
        uniform_coins.detach().cpu().tolist() if uniform_coins is not None else None
    )

    cum_log_p: torch.Tensor | None = None
    residual_mass: torch.Tensor | None = None
    if use_block_verification:
        cum_vals = [0.0] * num_logits
        for r in range(num_reqs):
            s_i, e_i = cu_list[r], cu_list[r + 1]
            if temp_list[idx_list[r]] == 0.0:
                continue
            log_p = 0.0
            for step in range(e_i - s_i - 1):
                li = s_i + step
                if next_draft_list[li] >= 0:
                    log_p = min(log_p + (t_lp_list[li] - d_lp_list[li]), 0.0)
                cum_vals[li] = log_p
        cum_log_p = torch.tensor(cum_vals, dtype=torch.float32, device=device)

        if draft_logits is not None:
            local_rm = torch.zeros(num_logits, dtype=torch.float32, device=device)
            if layout.valid_width > 0:
                rm_rows = (
                    (expanded_local_pos > 0)
                    & (~is_bonus)
                    & valid_draft
                    & (row_temp != 0.0)
                )
                if bool(rm_rows.any()):
                    r_idx = torch.nonzero(rm_rows, as_tuple=False).flatten()
                    req_s = expanded_idx_mapping.index_select(0, r_idx).to(torch.int64)
                    step_s = expanded_local_pos.index_select(0, r_idx).to(torch.int64)
                    tx = scaled_t.index_select(0, r_idx)
                    if need_top_p:
                        gids = torch.arange(
                            layout.vocab_start,
                            layout.vocab_start + layout.valid_width,
                            dtype=torch.int64,
                            device=device,
                        ).unsqueeze(0)
                        tv = tau_val.index_select(0, r_idx).unsqueeze(1)
                        ti = tau_id.index_select(0, r_idx).unsqueeze(1)
                        tx = torch.where(
                            (tx > tv) | ((tx == tv) & (gids <= ti)), tx, -float("inf")
                        )
                    dt_s = row_draft_temp.index_select(0, r_idx)
                    dx = draft_logits[req_s, step_s, : layout.valid_width].to(
                        torch.float32
                    ) / dt_s.unsqueeze(1)
                    p_prev = torch.exp(cum_log_p.index_select(0, r_idx - 1)).unsqueeze(
                        1
                    )
                    tlse = target_lse.index_select(0, r_idx).unsqueeze(1)
                    dlse = draft_lse.index_select(0, r_idx).unsqueeze(1)
                    m_b = torch.where(tx > -float("inf"), torch.exp(tx - tlse), 0.0)
                    m_s = torch.where(dx > -float("inf"), torch.exp(dx - dlse), 0.0)
                    local_rm.index_copy_(
                        0, r_idx, torch.clamp(p_prev * m_b - m_s, min=0.0).sum(dim=-1)
                    )
            residual_mass = collective.all_reduce_sum(local_rm)
        else:
            # Closed-form one-hot residual mass: p_i * (1 - M_b(next_draft)).
            row_temp_list = row_temp.detach().cpu().tolist()
            is_bonus_list = is_bonus.detach().cpu().tolist()
            exp_pos_list = expanded_local_pos.detach().cpu().tolist()
            rm_vals = [0.0] * num_logits
            for li in range(1, num_logits):
                if (
                    exp_pos_list[li] == 0
                    or is_bonus_list[li]
                    or row_temp_list[li] == 0.0
                    or next_draft_list[li] < 0
                ):
                    continue
                p_prev_val = float(np.exp(cum_vals[li - 1]))
                m_b_val = float(np.exp(t_lp_list[li])) if t_lp_list[li] > -1e30 else 0.0
                rm_vals[li] = p_prev_val * (1.0 - m_b_val)
            residual_mass = torch.tensor(rm_vals, dtype=torch.float32, device=device)

    rm_list = (
        residual_mass.detach().cpu().tolist() if residual_mass is not None else None
    )
    cum_list = cum_log_p.detach().cpu().tolist() if cum_log_p is not None else None

    # --- Rejection decision (identical across all TP ranks, zero comms) ---
    sampled = torch.zeros(
        (num_reqs, num_speculative_steps + 1), dtype=torch.int64, device=device
    )
    accepted_lens = [0] * num_reqs
    for r in range(num_reqs):
        s_i, e_i = cu_list[r], cu_list[r + 1]
        n_draft = e_i - s_i - 1
        req_state = idx_list[r]
        temp_r = temp_list[req_state]
        seed_r = seed_list[req_state]
        is_greedy = temp_r == 0.0
        acc_len = 0
        verifying = True
        for step in range(n_draft):
            li = s_i + step
            d_tok = next_draft_list[li]
            is_valid = d_tok >= 0
            if not is_greedy:
                verifying = verifying and is_valid
            if not verifying:
                continue
            u = (
                coins_list[li]
                if coins_list is not None
                else deterministic_uniform_coin(
                    seed_r, pos_list[li], step, use_block_verification
                )
            )
            if is_greedy:
                t_arg = t_argmax_list[li]
                accepted = is_valid and (t_arg == d_tok)
                sampled[r, step] = d_tok if accepted else t_arg
                verifying = accepted
                if accepted:
                    acc_len += 1
            elif use_block_verification:
                assert cum_list is not None and rm_list is not None
                p_joint = float(np.exp(cum_list[li]))
                next_d = next_draft_list[li + 1] if step < n_draft - 1 else -1
                if next_d >= 0:
                    rm_next = rm_list[li + 1]
                    denom = rm_next + 1.0 - p_joint
                    h = (rm_next / denom) if denom > 0.0 else 1.0
                else:
                    h = p_joint
                if u <= h:
                    acc_len = step + 1
                sampled[r, step] = d_tok
            else:
                accepted = is_valid and (
                    t_lp_list[li] > float(np.log(u)) + d_lp_list[li]
                )
                sampled[r, step] = d_tok
                verifying = accepted
                if accepted:
                    acc_len += 1
        accepted_lens[r] = acc_len

    # --- Sharded Resample / Bonus step (1 tiny [num_reqs, 2] all_gather) ---
    resample_rows = [cu_list[r] + accepted_lens[r] for r in range(num_reqs)]
    needs_resample = [
        (temp_list[idx_list[r]] != 0.0) or (resample_rows[r] == cu_list[r + 1] - 1)
        for r in range(num_reqs)
    ]
    local_r_score = torch.full(
        (num_reqs,),
        -float("inf"),
        dtype=torch.float64 if use_fp64 else torch.float32,
        device=device,
    )
    local_r_id = torch.full(
        (num_reqs,), layout.vocab_size, dtype=torch.int64, device=device
    )

    if layout.valid_width > 0 and any(needs_resample):
        active_reqs = [r for r in range(num_reqs) if needs_resample[r]]
        act_rows = torch.tensor(
            [resample_rows[r] for r in active_reqs], dtype=torch.int64, device=device
        )
        act_states = torch.tensor(
            [idx_list[r] for r in active_reqs], dtype=torch.int64, device=device
        )
        act_pos = pos.index_select(0, act_rows).to(torch.int64)
        act_seeds = seeds.index_select(0, act_states).to(torch.int64)
        act_temp = temperature.index_select(0, act_states).to(torch.float32)
        gids = torch.arange(
            layout.vocab_start,
            layout.vocab_start + layout.valid_width,
            dtype=torch.int64,
            device=device,
        )
        tx = scaled_t.index_select(0, act_rows)
        if need_top_p:
            tv = tau_val.index_select(0, act_rows).unsqueeze(1)
            ti = tau_id.index_select(0, act_rows).unsqueeze(1)
            tx = torch.where(
                (tx > tv) | ((tx == tv) & (gids.unsqueeze(0) <= ti)), tx, -float("inf")
            )

        res_logits = tx.clone()
        for k_i, r in enumerate(active_reqs):
            r_row = resample_rows[r]
            is_b = r_row == cu_list[r + 1] - 1
            rej_tok = next_draft_list[r_row]
            if is_b or rej_tok < 0:
                continue
            if has_draft_logits:
                assert draft_logits is not None
                req_state = idx_list[r]
                step_i = accepted_lens[r]
                dt_r = float(draft_temperature[req_state].item())
                dt_r = dt_r if dt_r != 0.0 else 1.0
                dx = draft_logits[req_state, step_i, : layout.valid_width].to(
                    torch.float32
                )
                dx = torch.where(torch.isnan(dx), -float("inf"), dx) / dt_r
                tlp = tx[k_i] - target_lse[r_row]
                if use_block_verification and step_i > 0:
                    assert cum_log_p is not None
                    tlp = tlp + cum_log_p[r_row - 1]
                dlp = dx - draft_lse[r_row]
                # Guard -inf - (-inf) -> NaN.
                t_fin = tx[k_i] > -float("inf")
                ratio = torch.where(t_fin, torch.exp(dlp - tlp), torch.ones_like(tlp))
                res_logits[k_i] = torch.where(
                    t_fin & (ratio < 1.0),
                    tlp + torch.log1p(-ratio.clamp(max=1.0 - 1e-7)),
                    -float("inf"),
                )
            else:
                res_logits[k_i] = torch.where(gids != rej_tok, tx[k_i], -float("inf"))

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
        act_t = torch.tensor(active_reqs, dtype=torch.int64, device=device)
        local_r_score.index_copy_(0, act_t, best_s)
        local_r_id.index_copy_(0, act_t, best_gid)

    g_r_scores, g_r_ids = _all_gather_score_id_pair(
        local_r_score, local_r_id, collective
    )
    win_scores, win_ids = _reduce_gathered_score_id(g_r_scores, g_r_ids)

    num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=device)
    win_scores_list = win_scores.detach().cpu().tolist()
    win_ids_list = win_ids.detach().cpu().tolist()
    for r in range(num_reqs):
        acc_len = accepted_lens[r]
        num_sampled[r] = acc_len + 1
        if not needs_resample[r]:
            continue
        r_row = resample_rows[r]
        is_b = r_row == cu_list[r + 1] - 1
        if win_scores_list[r] == -float("inf"):
            # Empty residual or all-NaN/-inf bonus row: never emit sentinel vocab_size.
            sampled[r, acc_len] = t_argmax_list[r_row] if not is_b else 0
        else:
            sampled[r, acc_len] = min(max(win_ids_list[r], 0), layout.vocab_size - 1)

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
        if draft_logits_cache is not None and bool(valid_req.any()):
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
