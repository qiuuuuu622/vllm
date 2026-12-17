# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-TP vocab-sharded 2-tier / 2-launch split-row distributed Top-P.

Eliminates full-vocabulary logits communication (`all_to_all_vocab_shards` /
`all_gather`) during speculative target verification and sampling:

- Tier 1 (0 extra collectives): piggybacks each rank's local top-K_tier
  `(value, global_id)` onto the Pass-1 stats all-gather. Whenever the merged
  global prefix reaching `top_p * Z` ends strictly above `max_r(floor_r)` (the
  highest un-sent logit across all ranks), the exact global nucleus cutoff
  `(tau_val, tau_id)` and exact `post_topp_lse` are certified with zero
  additional communication rounds.
- Tier 2 (2-launch split-row histogram fallback): only for rows unresolved by
  Tier 1 (flat / high-entropy / boundary-tie distributions). Refines a 64-bin
  mass histogram over `[M - 16, M]` (+ open tail) via compact `all_reduce`
  rounds (`64 * 4 B = 256 B/row`), then resolves the narrow cut bin exactly
  (including rank-prefix tie-breaking for identical logits) and computes
  `post_topp_lse` via a 2-launch split-row Triton reduction on CUDA.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.triton_utils import HAS_TRITON

_DEFAULT_K_TIER = 16
_HIST_BINS = 64
_CUT_CAND_C = 16
_INITIAL_SPAN_NATS = 16.0
_MAX_HIST_ROUNDS = 5


class VocabShardCollective(Protocol):
    """Minimal TP collective interface (real TP group or in-process simulator)."""

    tp_rank: int
    tp_size: int

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return `[tp_size, *tensor.shape]` gathered across TP ranks."""
        ...

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return element-wise SUM across TP ranks (same shape as `tensor`)."""
        ...


class TPVocabShardCollective:
    """Default TP-group collective backed by vLLM's calibrated TP comms."""

    def __init__(self) -> None:
        tp_group = get_tp_group()
        self.tp_rank: int = tp_group.rank_in_group
        self.tp_size: int = tp_group.world_size

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_gather(tensor.contiguous().unsqueeze(0), dim=0)

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_reduce(tensor.contiguous().clone())


@dataclass(slots=True)
class TopPCutoff:
    """Per-row exact nucleus cutoff predicate:
    keep token `(x, gid)` iff `x > tau_val or (x == tau_val and gid <= tau_id)`.
    """

    tau_val: torch.Tensor  # [N] float32 (-inf keeps all finite logits)
    tau_id: torch.Tensor  # [N] int64 (vocab_size keeps all ties)
    post_lse: torch.Tensor  # [N] float32
    used_fallback: bool


def scale_valid_shard_logits(
    local_logits: torch.Tensor,
    row_temp: torch.Tensor,
    valid_width: int,
) -> torch.Tensor:
    """Slice valid columns, sanitize NaNs to -inf, and apply temperature in FP32."""
    if valid_width == 0:
        return torch.empty(
            (local_logits.shape[0], 0), dtype=torch.float32, device=local_logits.device
        )
    x = local_logits[:, :valid_width].to(torch.float32)
    x = torch.where(torch.isnan(x), -float("inf"), x)
    needs_scale = (row_temp != 0.0) & (row_temp != 1.0)
    safe_t = torch.where(needs_scale, row_temp, 1.0)
    return x / safe_t.unsqueeze(1)


def extract_local_topk(
    scaled_shard: torch.Tensor,
    vocab_start: int,
    vocab_size: int,
    k_send: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `[N, k_send]` descending `(values, global_ids)` from a local shard."""
    num_rows, valid_width = scaled_shard.shape
    device = scaled_shard.device
    if k_send == 0 or num_rows == 0:
        return (
            torch.empty((num_rows, k_send), dtype=torch.float32, device=device),
            torch.empty((num_rows, k_send), dtype=torch.int64, device=device),
        )
    k_avail = min(k_send, valid_width)
    if k_avail > 0:
        vals, local_idx = torch.topk(
            scaled_shard, k_avail, dim=-1, largest=True, sorted=True
        )
        gids = local_idx.to(torch.int64) + vocab_start
        # Normalize -inf entries so padding ties always sort last.
        gids = torch.where(vals > -float("inf"), gids, vocab_size)
    else:
        vals = torch.empty((num_rows, 0), dtype=torch.float32, device=device)
        gids = torch.empty((num_rows, 0), dtype=torch.int64, device=device)
    if k_avail < k_send:
        pad = k_send - k_avail
        vals = torch.cat(
            [vals, torch.full((num_rows, pad), -float("inf"), device=device)], dim=-1
        )
        gids = torch.cat(
            [
                gids,
                torch.full(
                    (num_rows, pad), vocab_size, dtype=torch.int64, device=device
                ),
            ],
            dim=-1,
        )
    return vals, gids


def _sort_desc_val_asc_id(
    vals: torch.Tensor, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable sort along last dim by `(-val, id)`."""
    id_order = torch.argsort(ids, dim=-1, stable=True)
    vals_by_id = torch.gather(vals, -1, id_order)
    ids_by_id = torch.gather(ids, -1, id_order)
    val_order = torch.argsort(vals_by_id, dim=-1, descending=True, stable=True)
    return (
        torch.gather(vals_by_id, -1, val_order),
        torch.gather(ids_by_id, -1, val_order),
    )


def _try_resolve_from_candidates(
    cand_vals: torch.Tensor,  # [TP, M, K]
    cand_ids: torch.Tensor,  # [TP, M, K]
    global_max: torch.Tensor,  # [M]
    target_mass: torch.Tensor,  # [M]
    above_mass: torch.Tensor,  # [M]
    vocab_size: int,
    *,
    force_complete: torch.Tensor | None = None,  # [M] bool: candidates hold entire set
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Certify exact `(tau_val, tau_id, post_mass)` from gathered per-rank top-K.

    A row is certified iff the prefix reaching `target_mass` terminates at a
    value strictly greater than `floor = max_r(cand_vals[r, :, -1])` (or
    `floor == -inf`, or `force_complete[row]` is True).
    """
    _, num_rows, k = cand_vals.shape
    device = cand_vals.device
    floor = cand_vals[:, :, -1].amax(dim=0)  # [M]
    flat_vals = cand_vals.permute(1, 0, 2).reshape(num_rows, -1)
    flat_ids = cand_ids.permute(1, 0, 2).reshape(num_rows, -1)
    s_vals, s_ids = _sort_desc_val_asc_id(flat_vals, flat_ids)

    finite = s_vals > -float("inf")
    weights = torch.where(finite, torch.exp(s_vals - global_max.unsqueeze(1)), 0.0)
    cum = above_mass.unsqueeze(1) + torch.cumsum(weights, dim=-1)

    reached = (cum >= target_mass.unsqueeze(1)) & finite
    has_reached = reached.any(dim=-1)
    # First index where cum >= target_mass; if none reached, fall back to last finite.
    first_reach = reached.to(torch.int64).argmax(dim=-1)
    num_finite = finite.sum(dim=-1).clamp(min=1)
    last_finite = num_finite - 1
    chosen = torch.where(has_reached, first_reach, last_finite)

    row_arange = torch.arange(num_rows, device=device)
    tau_val = s_vals[row_arange, chosen]
    tau_id = s_ids[row_arange, chosen]
    post_mass = cum[row_arange, chosen]

    complete = (
        (floor == -float("inf"))
        if force_complete is None
        else (force_complete | (floor == -float("inf")))
    )
    # Strict `>` guarantees no unsent token on any rank can precede or tie `tau_id`.
    certified = (has_reached & (tau_val > floor)) | (complete & (num_finite > 0))
    tau_val = torch.where(certified, tau_val, -float("inf"))
    tau_id = torch.where(certified, tau_id, vocab_size)
    return certified, tau_val, tau_id, post_mass


def _local_hist_mass(
    x: torch.Tensor,  # [U, W]
    in_cut: torch.Tensor,  # [U, W] bool
    global_max: torch.Tensor,  # [U]
    hi: torch.Tensor,  # [U]
    step: torch.Tensor,  # [U]
    n_bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-row bin indices and local mass histogram `[U, n_bins]`."""
    num_u, width = x.shape
    device = x.device
    if width == 0 or num_u == 0:
        return (
            torch.zeros((num_u, width), dtype=torch.int64, device=device),
            torch.zeros((num_u, n_bins), dtype=torch.float32, device=device),
        )
    safe_step = torch.where(step > 0.0, step, torch.ones_like(step))
    raw_idx = torch.floor((hi.unsqueeze(1) - x) / safe_step.unsqueeze(1))
    raw_idx = torch.where(step.unsqueeze(1) > 0.0, raw_idx, torch.zeros_like(raw_idx))
    bin_idx = torch.where(
        in_cut,
        raw_idx.clamp(0, n_bins - 1).to(torch.int64),
        torch.zeros_like(x, dtype=torch.int64),
    )
    weights = torch.where(in_cut, torch.exp(x - global_max.unsqueeze(1)), 0.0)
    hist = torch.zeros((num_u, n_bins), dtype=torch.float32, device=device)
    hist.scatter_add_(1, bin_idx, weights)
    return bin_idx, hist


_SYNC_FREE_HIST_ROUNDS = 3


def _resolve_tier2_histogram(
    local_logits: torch.Tensor,  # [N, V_shard]
    row_temp: torch.Tensor,  # [N]
    row_indices: torch.Tensor,  # [U]
    global_max: torch.Tensor,  # [U]
    target_mass: torch.Tensor,  # [U]
    vocab_start: int,
    valid_width: int,
    vocab_size: int,
    collective: VocabShardCollective,
    *,
    initial_resolved: torch.Tensor | None = None,  # [U] bool
    sync_free: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coarse-to-fine 64-bin distributed histogram + exact cut-bin resolution."""
    device = local_logits.device
    num_u = int(row_indices.shape[0])
    sub_logits = (
        local_logits
        if sync_free and num_u == int(local_logits.shape[0])
        else local_logits.index_select(0, row_indices)
    )
    sub_temp = (
        row_temp
        if sync_free and num_u == int(row_temp.shape[0])
        else row_temp.index_select(0, row_indices)
    )
    x = scale_valid_shard_logits(sub_logits, sub_temp, valid_width)  # [U, valid_width]

    in_cut = x > -float("inf")
    above_mass = torch.zeros(num_u, dtype=torch.float32, device=device)
    resolved = (
        torch.zeros(num_u, dtype=torch.bool, device=device)
        if initial_resolved is None
        else initial_resolved.clone()
    )
    out_tau_val = torch.full(
        (num_u,), -float("inf"), dtype=torch.float32, device=device
    )
    out_tau_id = torch.full((num_u,), vocab_size, dtype=torch.int64, device=device)

    hi = global_max.clone()
    lo = global_max - _INITIAL_SPAN_NATS
    # Bin 0..62 span [lo, hi]; bin 63 is open tail (-inf, lo).
    step = torch.full((num_u,), _INITIAL_SPAN_NATS / (_HIST_BINS - 1), device=device)
    row_arange = torch.arange(num_u, device=device)
    bin_arange = torch.arange(_HIST_BINS, device=device).unsqueeze(0)
    num_rounds = _SYNC_FREE_HIST_ROUNDS if sync_free else _MAX_HIST_ROUNDS

    for rnd in range(num_rounds):
        active_in_cut = in_cut & (~resolved).unsqueeze(1)
        bin_idx, local_hist = _local_hist_mass(
            x, active_in_cut, global_max, hi, step, _HIST_BINS
        )
        global_hist = collective.all_reduce_sum(local_hist)  # [U, 64]

        cum = above_mass.unsqueeze(1) + torch.cumsum(global_hist, dim=-1)
        reached = (cum >= target_mass.unsqueeze(1)) & (global_hist > 0.0)
        has_reached = reached.any(dim=-1)
        first_bin = reached.to(torch.int64).argmax(dim=-1)
        nonzero_bins = torch.where(global_hist > 0.0, bin_arange, 0)
        last_nonzero = nonzero_bins.amax(dim=-1)
        b_star = torch.where(has_reached, first_bin, last_nonzero)

        # Strictly above b_star: prefix sum before b_star.
        prev_cum = cum - global_hist
        new_above = prev_cum[row_arange, b_star]
        above_mass = torch.where(resolved, above_mass, new_above)
        in_cut = torch.where(
            resolved.unsqueeze(1),
            in_cut,
            active_in_cut & (bin_idx == b_star.unsqueeze(1)),
        )

        # Round 0 only narrows the coarse span; subsequent rounds also check
        # exact cut-bin resolution so we stop as soon as the cut bin is small.
        if rnd == 0:
            hit_tail = (b_star == (_HIST_BINS - 1)) & (~resolved)
            new_hi = hi - b_star.to(torch.float32) * step
            new_lo = hi - (b_star.to(torch.float32) + 1.0) * step
            if sync_free or bool(hit_tail.any()):
                cut_vals_max = (
                    torch.where(in_cut, x, -float("inf")).amax(dim=-1)
                    if valid_width > 0
                    else torch.full((num_u,), -float("inf"), device=device)
                )
                cut_vals_min = (
                    torch.where(in_cut, x, float("inf")).amin(dim=-1)
                    if valid_width > 0
                    else torch.full((num_u,), float("inf"), device=device)
                )
                mm = collective.all_gather(
                    torch.stack([cut_vals_max, cut_vals_min], dim=-1)
                )
                g_cut_max = mm[:, :, 0].amax(dim=0)
                g_cut_min = mm[:, :, 1].amin(dim=0)
                new_hi = torch.where(hit_tail, g_cut_max, new_hi)
                new_lo = torch.where(hit_tail, g_cut_min, new_lo)
            hi = torch.where(resolved, hi, new_hi)
            lo = torch.where(resolved, lo, new_lo)
            step = torch.where(resolved, step, (hi - lo).clamp(min=0.0) / _HIST_BINS)
            continue

        # Attempt exact resolution of the narrow cut bin (width <= 0.004 nat).
        cut_x = torch.where(in_cut, x, -float("inf"))
        local_cnt = in_cut.sum(dim=-1).to(torch.int64)
        local_cmax = (
            cut_x.amax(dim=-1)
            if valid_width > 0
            else torch.full((num_u,), -float("inf"), device=device)
        )
        local_cmin = (
            torch.where(in_cut, x, float("inf")).amin(dim=-1)
            if valid_width > 0
            else torch.full((num_u,), float("inf"), device=device)
        )
        c_vals, c_ids = extract_local_topk(cut_x, vocab_start, vocab_size, _CUT_CAND_C)

        # Pack [local_cnt, local_cmax, local_cmin, c_vals..., bitcast(c_ids)...]
        # into one all-gather to minimize dual-socket PCIe collective RTTs.
        packed_cut = torch.cat(
            [
                torch.stack(
                    [local_cnt.to(torch.float32), local_cmax, local_cmin], dim=-1
                ),
                c_vals,
                c_ids.to(torch.int32).view(torch.float32),
            ],
            dim=-1,
        )
        g_packed = collective.all_gather(packed_cut)  # [TP, U, 3 + 2 * C]
        g_meta = g_packed[:, :, :3]
        g_cvals = g_packed[:, :, 3 : 3 + _CUT_CAND_C]
        g_cids = (
            g_packed[:, :, 3 + _CUT_CAND_C : 3 + 2 * _CUT_CAND_C]
            .contiguous()
            .view(torch.int32)
            .to(torch.int64)
        )

        per_rank_cnt = g_meta[:, :, 0].to(torch.int64)  # [TP, U]
        total_cnt = per_rank_cnt.sum(dim=0)  # [U]
        g_cmax = g_meta[:, :, 1].amax(dim=0)
        g_cmin = g_meta[:, :, 2].amin(dim=0)

        # Case A: all elements fit in candidates or prefix strictly above cut floor.
        all_fit = (per_rank_cnt <= _CUT_CAND_C).all(dim=0)
        cert, c_tval, c_tid, _ = _try_resolve_from_candidates(
            g_cvals,
            g_cids,
            global_max,
            target_mass,
            above_mass,
            vocab_size,
            force_complete=all_fit,
        )
        newly_a = (~resolved) & cert
        out_tau_val = torch.where(newly_a, c_tval, out_tau_val)
        out_tau_id = torch.where(newly_a, c_tid, out_tau_id)
        resolved = resolved | newly_a

        # Case B: all elements in the narrow cut bin are identical ties (vectorized,
        # zero GPU-CPU sync via per-row cumsum + argmax).
        all_equal = (
            (~resolved)
            & (total_cnt > 0)
            & (g_cmax == g_cmin)
            & (g_cmax > -float("inf"))
        )
        if sync_free or bool(all_equal.any()):
            w_each = torch.exp(g_cmax - global_max).clamp(min=1e-38)
            rem = (target_mass - above_mass).clamp(min=0.0)
            k_need = torch.ceil(rem / w_each).to(torch.int64).clamp(min=1)
            k_need = torch.minimum(k_need, total_cnt.clamp(min=1))
            rank_cum = torch.cumsum(per_rank_cnt, dim=0)  # [TP, U]
            rank_prev = rank_cum - per_rank_cnt
            in_my_rank = (
                all_equal
                & (rank_prev[collective.tp_rank] < k_need)
                & (k_need <= rank_cum[collective.tp_rank])
            )
            local_tie_id = torch.full((num_u,), -1, dtype=torch.int64, device=device)
            if valid_width > 0 and num_u > 0:
                k_local = (k_need - rank_prev[collective.tp_rank]).clamp(min=1)
                k_local = torch.minimum(k_local, local_cnt.clamp(min=1))
                cum_cnt = in_cut.to(torch.int32).cumsum(dim=-1)
                match = in_cut & (cum_cnt == k_local.to(torch.int32).unsqueeze(1))
                hit_col = match.to(torch.int32).argmax(dim=-1).to(torch.int64)
                local_tie_id = torch.where(
                    in_my_rank & (local_cnt > 0), vocab_start + hit_col, -1
                )
            global_tie_id = collective.all_gather(local_tie_id).amax(dim=0)
            out_tau_val = torch.where(all_equal, g_cmax, out_tau_val)
            out_tau_id = torch.where(all_equal, global_tie_id, out_tau_id)
            resolved = resolved | all_equal

        # Case C: empty cut bin (floating-point rounding) -> keep strictly above.
        empty_cut = (~resolved) & (total_cnt == 0)
        out_tau_val = torch.where(empty_cut, hi, out_tau_val)
        out_tau_id = torch.where(empty_cut, vocab_size, out_tau_id)
        resolved = resolved | empty_cut

        if not sync_free and bool(resolved.all()):
            break

        # Narrow further to [g_cmin, g_cmax] for any still-crowded distinct-FP32 rows.
        hi = torch.where(resolved, hi, g_cmax)
        lo = torch.where(resolved, lo, g_cmin)
        step = torch.where(resolved, step, (hi - lo).clamp(min=0.0) / _HIST_BINS)

    # Final safety clamp if max rounds exhausted: keep cut bin's lower bound.
    out_tau_val = torch.where(resolved, out_tau_val, lo)
    out_tau_id = torch.where(resolved, out_tau_id, vocab_size)

    # 2-launch split-row post-top-p kept mass over the local shard -> 1 tiny all_reduce.
    if local_logits.is_cuda and HAS_TRITON and valid_width > 0:
        from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection_kernels import (
            compute_split_row_masked_mass_triton,
        )

        local_kept_mass = compute_split_row_masked_mass_triton(
            local_logits,
            row_indices.to(torch.int64),
            sub_temp,
            global_max,
            out_tau_val,
            out_tau_id,
            vocab_start,
            valid_width,
        )
    else:
        if valid_width > 0:
            gids = torch.arange(
                vocab_start, vocab_start + valid_width, dtype=torch.int64, device=device
            ).unsqueeze(0)
            keep = (x > -float("inf")) & (
                (x > out_tau_val.unsqueeze(1))
                | ((x == out_tau_val.unsqueeze(1)) & (gids <= out_tau_id.unsqueeze(1)))
            )
            local_kept_mass = torch.where(
                keep, torch.exp(x - global_max.unsqueeze(1)), 0.0
            ).sum(dim=-1)
        else:
            local_kept_mass = torch.zeros(num_u, dtype=torch.float32, device=device)

    global_kept_mass = collective.all_reduce_sum(local_kept_mass)
    post_lse = torch.where(
        global_kept_mass > 0.0,
        global_max + torch.log(global_kept_mass.clamp(min=1e-38)),
        global_max,
    )
    return out_tau_val, out_tau_id, post_lse


def compute_vocab_sharded_top_p(
    local_logits: torch.Tensor,  # [N, V_shard]
    row_temp: torch.Tensor,  # [N] fp32
    global_max: torch.Tensor,  # [N] fp32
    global_lse: torch.Tensor,  # [N] fp32
    row_top_p: torch.Tensor,  # [N] fp32
    active_mask: torch.Tensor,  # [N] bool (temp > 0 and top_p < 1.0)
    vocab_start: int,
    valid_width: int,
    vocab_size: int,
    collective: VocabShardCollective,
    *,
    gathered_tier1_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
    k_tier: int = _DEFAULT_K_TIER,
    sync_free: bool = False,
) -> TopPCutoff:
    """Resolve exact distributed Top-P cutoffs across TP vocab shards."""
    num_rows = int(local_logits.shape[0])
    device = local_logits.device
    tau_val = torch.full((num_rows,), -float("inf"), dtype=torch.float32, device=device)
    tau_id = torch.full((num_rows,), vocab_size, dtype=torch.int64, device=device)
    post_lse = global_lse.clone()

    effective_active = active_mask & (global_max > -float("inf"))
    if num_rows == 0 or (not sync_free and not bool(effective_active.any())):
        return TopPCutoff(
            tau_val=tau_val, tau_id=tau_id, post_lse=post_lse, used_fallback=False
        )

    total_mass = torch.where(
        global_max > -float("inf"), torch.exp(global_lse - global_max), 0.0
    )
    target_mass = row_top_p * total_mass

    # Tier 1: reuse piggybacked top-K candidates if provided, else gather once.
    if gathered_tier1_topk is not None:
        g_vals, g_ids = gathered_tier1_topk
    else:
        shard_width = int(local_logits.shape[-1])
        k_send = min(k_tier, max(1, shard_width))
        scaled = scale_valid_shard_logits(local_logits, row_temp, valid_width)
        l_vals, l_ids = extract_local_topk(scaled, vocab_start, vocab_size, k_send)
        g_vals = collective.all_gather(l_vals)
        g_ids = collective.all_gather(l_ids)

    zeros = torch.zeros(num_rows, dtype=torch.float32, device=device)
    cert, t1_val, t1_id, t1_mass = _try_resolve_from_candidates(
        g_vals, g_ids, global_max, target_mass, zeros, vocab_size
    )
    hit_t1 = effective_active & cert
    tau_val = torch.where(hit_t1, t1_val, tau_val)
    tau_id = torch.where(hit_t1, t1_id, tau_id)
    t1_lse = torch.where(
        t1_mass > 0.0, global_max + torch.log(t1_mass.clamp(min=1e-38)), global_max
    )
    post_lse = torch.where(hit_t1, t1_lse, post_lse)

    unresolved = effective_active & (~hit_t1)
    if sync_free:
        # Zero-sync GPU hot path: run fixed-round masked Tier-2 directly on all N
        # rows so no GPU->CPU sync ever stalls the async decode pipeline.
        all_rows = torch.arange(num_rows, dtype=torch.int64, device=device)
        u_tau_val, u_tau_id, u_post_lse = _resolve_tier2_histogram(
            local_logits=local_logits,
            row_temp=row_temp,
            row_indices=all_rows,
            global_max=global_max,
            target_mass=target_mass,
            vocab_start=vocab_start,
            valid_width=valid_width,
            vocab_size=vocab_size,
            collective=collective,
            initial_resolved=~unresolved,
            sync_free=True,
        )
        tau_val = torch.where(unresolved, u_tau_val, tau_val)
        tau_id = torch.where(unresolved, u_tau_id, tau_id)
        post_lse = torch.where(unresolved, u_post_lse, post_lse)
        return TopPCutoff(
            tau_val=tau_val, tau_id=tau_id, post_lse=post_lse, used_fallback=True
        )

    if not bool(unresolved.any()):
        return TopPCutoff(
            tau_val=tau_val, tau_id=tau_id, post_lse=post_lse, used_fallback=False
        )

    # Tier 2: 2-launch split-row histogram fallback on unresolved rows only.
    u_idx = torch.nonzero(unresolved, as_tuple=False).flatten()
    u_tau_val, u_tau_id, u_post_lse = _resolve_tier2_histogram(
        local_logits=local_logits,
        row_temp=row_temp,
        row_indices=u_idx,
        global_max=global_max.index_select(0, u_idx),
        target_mass=target_mass.index_select(0, u_idx),
        vocab_start=vocab_start,
        valid_width=valid_width,
        vocab_size=vocab_size,
        collective=collective,
    )
    tau_val.index_copy_(0, u_idx, u_tau_val)
    tau_id.index_copy_(0, u_idx, u_tau_id)
    post_lse.index_copy_(0, u_idx, u_post_lse)
    return TopPCutoff(
        tau_val=tau_val, tau_id=tau_id, post_lse=post_lse, used_fallback=True
    )
