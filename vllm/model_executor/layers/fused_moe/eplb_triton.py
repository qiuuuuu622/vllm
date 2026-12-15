# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB replica mapping and expert-load recording shared by Triton kernels."""

from vllm.distributed.eplb.replica_routing import (
    KNUTH_MULTIPLIER,
    RANK_HASH_AVAL1,
    RANK_HASH_AVAL2,
    RANK_HASH_EXPERT_MIX,
    RANK_HASH_RANK_MIX,
    RANK_HASH_SEED,
    RANK_HASH_TOKEN_MIX,
    REPLICA_ROUTING_ATOMIC_RR,
    REPLICA_ROUTING_LEGACY,
    REPLICA_ROUTING_MODES,
    REPLICA_ROUTING_RANK_HASH,
    SPILL_EXPERT_MIX,
    SPILL_MULTIPLIER,
    parse_replica_routing_mode,
)
from vllm.triton_utils import tl, triton

__all__ = [
    "KNUTH_MULTIPLIER",
    "RANK_HASH_AVAL1",
    "RANK_HASH_AVAL2",
    "RANK_HASH_EXPERT_MIX",
    "RANK_HASH_RANK_MIX",
    "RANK_HASH_SEED",
    "RANK_HASH_TOKEN_MIX",
    "REPLICA_ROUTING_ATOMIC_RR",
    "REPLICA_ROUTING_LEGACY",
    "REPLICA_ROUTING_MODES",
    "REPLICA_ROUTING_RANK_HASH",
    "SPILL_EXPERT_MIX",
    "SPILL_MULTIPLIER",
    "eplb_map_and_record",
    "parse_replica_routing_mode",
]


@triton.jit
def eplb_map_and_record(
    logical_ids,
    token_idx,
    mask,
    logical_to_physical,
    replica_count,
    num_logical,
    map_stride,
    expert_load,
    num_physical,
    record_enabled,
    num_unpadded_tokens,
    local_logical_to_physical=None,
    local_replica_count=None,
    local_map_stride=0,
    local_spillover_pct: tl.constexpr = 0,
    ep_rank=0,
    rr_cursor=None,
    routing_mode: tl.constexpr = 0,
):
    """Map logical expert ids to physical replicas and record expert load.

    `token_idx` broadcasts against `logical_ids`; masked-off or
    out-of-range ids map to -1. When `local_logical_to_physical` is provided
    (node-locality mode), tokens prefer intra-node physical replicas with
    optional `local_spillover_pct` spillover to global replicas.

    `routing_mode` selects how tokens choose among redundant replicas:
    - `0` (`legacy`): `(token_idx * KNUTH_MULTIPLIER & 0xFFFFFFFF) % replicas`.
    - `1` (`rank_hash`): mixes `token_idx`, `ep_rank`, and `logical_id` with
      a 32-bit avalanche mixer and Lemire fast-range `((h * replicas) >> 32)`.
    - `2` (`atomic_rr`): increments persistent `[num_logical]` `int32`
      `rr_cursor` via relaxed `tl.atomic_add` only where `valid & (replicas > 1)`,
      wrapping via `(prev & 0x7FFFFFFF) % replicas`. Falls back to `rank_hash`
      if `rr_cursor` is `None`.
    """
    valid = mask & (logical_ids >= 0) & (logical_ids < num_logical)
    safe_ids = tl.where(valid, logical_ids, 0).to(tl.int64)
    token_idx_i64 = token_idx.to(tl.int64)

    if routing_mode == 2 and rr_cursor is not None:
        hashed = token_idx_i64
    elif routing_mode == 1 or routing_mode == 2:
        ep_rank_i64 = tl.cast(ep_rank, tl.int64)
        h = (
            ((token_idx_i64 & 0xFFFFFFFF) * 0x6C8E9CF5)
            ^ ((ep_rank_i64 & 0xFFFFFFFF) * 0x27D4EB2D)
            ^ ((safe_ids & 0xFFFFFFFF) * 0x165667B1)
            ^ 0x5BF03635
        ) & 0xFFFFFFFF
        h = ((h ^ (h >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        h = ((h ^ (h >> 15)) * 0x45D9F3B) & 0xFFFFFFFF
        hashed = (h ^ (h >> 16)) & 0xFFFFFFFF
    else:
        # floor(2^32 / phi), classic Knuth multiplicative hash multiplier.
        KNUTH_MULTIPLIER = 2654435769
        hashed = (token_idx_i64 * KNUTH_MULTIPLIER) & 0xFFFFFFFF

    if local_logical_to_physical is not None:
        local_replicas = tl.load(local_replica_count + safe_ids, mask=valid, other=0)
        has_local = valid & (local_replicas > 0)
        if local_spillover_pct > 0:
            SPILL_MULTIPLIER = 2246822519
            SPILL_EXPERT_MIX = 2654435761
            if routing_mode == 0:
                spill_hash = (
                    (token_idx_i64 ^ (safe_ids * SPILL_EXPERT_MIX)) * SPILL_MULTIPLIER
                ) & 0xFFFFFFFF
            else:
                ep_rank_i64 = tl.cast(ep_rank, tl.int64)
                spill_mix = (
                    (token_idx_i64 & 0xFFFFFFFF)
                    ^ ((safe_ids & 0xFFFFFFFF) * 0x165667B1)
                    ^ ((ep_rank_i64 & 0xFFFFFFFF) * 0x27D4EB2D)
                ) & 0xFFFFFFFF
                spill_hash = (spill_mix * 0x6C8E9CF5) & 0xFFFFFFFF
            spill_bucket = (spill_hash * 100) >> 32
            use_local = has_local & (spill_bucket >= local_spillover_pct)
        else:
            use_local = has_local

        safe_local_reps = tl.where(use_local, local_replicas, 1).to(tl.int64)
        use_global = valid & (~use_local)
        global_replicas = tl.load(
            replica_count + safe_ids, mask=use_global, other=1
        ).to(tl.int64)
        safe_global_reps = tl.where(
            use_global & (global_replicas > 0), global_replicas, 1
        )

        if routing_mode == 2 and rr_cursor is not None:
            eff_reps = tl.where(use_local, safe_local_reps, safe_global_reps)
            need_rr = valid & (eff_reps > 1)
            prev = tl.atomic_add(rr_cursor + safe_ids, 1, mask=need_rr, sem="relaxed")
            rr_pos = prev.to(tl.int64) & 0x7FFFFFFF
            local_slot = tl.where(need_rr & use_local, rr_pos % safe_local_reps, 0)
            global_slot = tl.where(need_rr & use_global, rr_pos % safe_global_reps, 0)
        elif routing_mode == 1 or routing_mode == 2:
            local_slot = (hashed * safe_local_reps) >> 32
            global_slot = (hashed * safe_global_reps) >> 32
        else:
            local_slot = hashed % safe_local_reps
            global_slot = hashed % safe_global_reps

        local_phys = tl.load(
            local_logical_to_physical + safe_ids * local_map_stride + local_slot,
            mask=use_local,
            other=-1,
        )
        global_phys = tl.load(
            logical_to_physical + safe_ids * map_stride + global_slot,
            mask=use_global,
            other=-1,
        )
        physical_ids = tl.where(use_local, local_phys, global_phys)
    else:
        replicas = tl.load(replica_count + safe_ids, mask=valid, other=1).to(tl.int64)
        safe_reps = tl.where(valid & (replicas > 0), replicas, 1)
        if routing_mode == 2 and rr_cursor is not None:
            need_rr = valid & (safe_reps > 1)
            prev = tl.atomic_add(rr_cursor + safe_ids, 1, mask=need_rr, sem="relaxed")
            slot = tl.where(need_rr, (prev.to(tl.int64) & 0x7FFFFFFF) % safe_reps, 0)
        elif routing_mode == 1 or routing_mode == 2:
            slot = (hashed * safe_reps) >> 32
        else:
            slot = hashed % safe_reps
        physical_ids = tl.load(
            logical_to_physical + safe_ids * map_stride + slot,
            mask=valid,
            other=-1,
        )

    record = (
        (tl.load(record_enabled) != 0)
        & (physical_ids >= 0)
        & (physical_ids < num_physical)
    )
    if num_unpadded_tokens is not None:
        record &= token_idx < tl.load(num_unpadded_tokens)
    tl.atomic_add(expert_load + tl.where(record, physical_ids, 0), 1, mask=record)
    return physical_ids
