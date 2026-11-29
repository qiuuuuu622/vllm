# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distributed vocab-sharded top-p masking across tensor-parallel ranks.

Two-stage zero-host-sync pipeline:
1. Fast candidate stage: each TP rank extracts local stats + top-64 candidates
   and exchanges them in a single all-gather. Any row whose top-64 mass covers
   `p` gets an exact `(cutoff_val, cutoff_gid)` on round 0 and skips all
   subsequent ladder sweeps immediately.
2. Exact ladder fallback: remaining high-entropy/flat rows run 5 rounds of an
   8-pivot geometric ladder (`F=8`, 2D-split across `S_LOCAL=4` slices) with
   deterministic rank-ordered tie-breaking.
"""

import torch

from vllm.model_executor.layers.logits_processor import _topk as _local_topk
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo, all_gather_rank_major
from vllm.v1.worker.gpu.sample.vocab_shard_topp_kernels import (
    _dist_topp_stats_kernel,
    _solve_topp_fast_candidates_kernel,
)
from vllm.v1.worker.gpu.sample.vocab_shard_topp_step import (
    _dist_topp_mask_kernel,
    _dist_topp_split_step_kernel,
)

_FAST_TOPP_C = 64
_DIST_TOPP_FANOUT = 8
_DIST_TOPP_ROUNDS = 5
_LOCAL_SPLITS = 4


@triton.jit
def _reduce_local_splits_kernel(
    split_parts_ptr,
    out_local_parts_ptr,
    fast_done_ptr,
    S_LOCAL: tl.constexpr,
    F: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if tl.load(fast_done_ptr + row) != 0:
        return
    sidx = tl.arange(0, S_LOCAL)
    fidx = tl.arange(0, F)
    offs = (row * S_LOCAL + sidx[:, None]) * (F * 3) + fidx[None, :] * 3
    mass_s = tl.load(split_parts_ptr + offs + 0)
    minl_s = tl.load(split_parts_ptr + offs + 1)
    nmin_s = tl.load(split_parts_ptr + offs + 2)
    mass = tl.sum(mass_s, axis=0)
    gmin = tl.min(minl_s, axis=0)
    nmin = tl.sum(tl.where(tl.abs(minl_s - gmin[None, :]) < 1e-9, nmin_s, 0.0), axis=0)
    out_base = out_local_parts_ptr + row * (F * 3)
    tl.store(out_base + fidx * 3 + 0, mass)
    tl.store(out_base + fidx * 3 + 1, gmin)
    tl.store(out_base + fidx * 3 + 2, nmin)


def apply_sharded_top_p(
    local_logits: torch.Tensor,
    top_p: torch.Tensor,
    shard_info: VocabShardInfo,
) -> None:
    """Apply exact vocab-sharded top-p masking in place on `[M, shard_width]` fp32."""
    num_rows = local_logits.shape[0]
    if num_rows == 0:
        return
    device = local_logits.device
    tp_size = shard_info.tp_size
    padded_tp = triton.next_power_of_2(tp_size)
    p = top_p.to(torch.float32).contiguous()

    c = min(_FAST_TOPP_C, shard_info.shard_width)
    local_stats = torch.empty((num_rows, 4), dtype=torch.float32, device=device)
    _dist_topp_stats_kernel[(num_rows,)](
        local_logits,
        local_logits.stride(0),
        p,
        local_stats,
        shard_info.valid_width,
        BLOCK=4096,
        num_warps=8,
    )
    vals, local_ids = _local_topk(local_logits, c)
    global_ids = local_ids.to(torch.int32) + shard_info.vocab_start
    cands_i32 = torch.stack(
        [vals.float().contiguous().view(torch.int32), global_ids], dim=-1
    ).view(num_rows, 2 * c)
    gathered_r0 = all_gather_rank_major(
        torch.cat([local_stats.view(torch.int32), cands_i32], dim=-1)
    )
    gathered_stats = gathered_r0[:, :, :4].contiguous().view(torch.float32)
    gathered_cands = gathered_r0[:, :, 4:].view(tp_size, num_rows, c, 2)

    fast_done = torch.empty(num_rows, dtype=torch.int32, device=device)
    fast_cutoff_val = torch.empty(num_rows, dtype=torch.float32, device=device)
    fast_cutoff_gid = torch.empty(num_rows, dtype=torch.int32, device=device)
    fast_hi = torch.empty(num_rows, dtype=torch.float32, device=device)
    padded_n = triton.next_power_of_2(tp_size * c)
    _solve_topp_fast_candidates_kernel[(num_rows,)](
        gathered_cands,
        gathered_cands.stride(0),
        gathered_cands.stride(1),
        gathered_cands.stride(2),
        gathered_stats,
        gathered_stats.stride(0),
        p,
        fast_done,
        fast_cutoff_val,
        fast_cutoff_gid,
        fast_hi,
        tp_size,
        c,
        PADDED_N=padded_n,
        PADDED_TP=padded_tp,
        num_warps=4 if padded_n <= 256 else 8,
    )

    all_parts = torch.empty(
        (_DIST_TOPP_ROUNDS, tp_size, num_rows, _DIST_TOPP_FANOUT, 3),
        dtype=torch.float32,
        device=device,
    )
    split_parts = torch.empty(
        (num_rows, _LOCAL_SPLITS, _DIST_TOPP_FANOUT, 3),
        dtype=torch.float32,
        device=device,
    )
    local_parts = torch.empty(
        (num_rows, _DIST_TOPP_FANOUT, 3), dtype=torch.float32, device=device
    )
    for round_idx in range(_DIST_TOPP_ROUNDS):
        _dist_topp_split_step_kernel[(num_rows, _LOCAL_SPLITS)](
            local_logits,
            local_logits.stride(0),
            gathered_stats,
            gathered_stats.stride(0),
            all_parts,
            all_parts.stride(0),
            all_parts.stride(1),
            all_parts.stride(2),
            split_parts,
            p,
            fast_done,
            fast_hi,
            round_idx,
            shard_info.valid_width,
            tp_size,
            PADDED_TP=padded_tp,
            S_LOCAL=_LOCAL_SPLITS,
            F=_DIST_TOPP_FANOUT,
            BLOCK=2048,
            num_warps=8,
        )
        _reduce_local_splits_kernel[(num_rows,)](
            split_parts,
            local_parts,
            fast_done,
            S_LOCAL=_LOCAL_SPLITS,
            F=_DIST_TOPP_FANOUT,
            num_warps=1,
        )
        all_parts[round_idx].copy_(all_gather_rank_major(local_parts))

    _dist_topp_mask_kernel[(num_rows,)](
        local_logits,
        local_logits.stride(0),
        gathered_stats,
        gathered_stats.stride(0),
        all_parts,
        all_parts.stride(0),
        all_parts.stride(1),
        all_parts.stride(2),
        p,
        fast_done,
        fast_cutoff_val,
        fast_cutoff_gid,
        fast_hi,
        shard_info.valid_width,
        shard_info.vocab_start,
        shard_info.tp_rank,
        tp_size,
        PADDED_TP=padded_tp,
        F=_DIST_TOPP_FANOUT,
        NUM_ROUNDS=_DIST_TOPP_ROUNDS,
        BLOCK=4096,
        num_warps=8,
    )
