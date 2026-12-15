# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EPLB replica mapping and expert-load recording shared by Triton kernels."""

from vllm.triton_utils import tl, triton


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
):
    """Map logical expert ids to physical replicas and record expert load.

    `token_idx` broadcasts against `logical_ids`; masked-off or
    out-of-range ids map to -1. When `local_logical_to_physical` is provided
    (D27-A node-locality mode), tokens prefer intra-node physical replicas
    with optional `local_spillover_pct` spillover to global replicas.
    """
    valid = mask & (logical_ids >= 0) & (logical_ids < num_logical)
    safe_ids = tl.where(valid, logical_ids, 0)
    # floor(2^32 / phi), classic Knuth multiplicative hash multiplier.
    KNUTH_MULTIPLIER = 2654435769
    token_idx_i64 = token_idx.to(tl.int64)
    hashed = (token_idx_i64 * KNUTH_MULTIPLIER) & 0xFFFFFFFF

    if local_logical_to_physical is not None:
        local_replicas = tl.load(local_replica_count + safe_ids, mask=valid, other=0)
        has_local = valid & (local_replicas > 0)
        if local_spillover_pct > 0:
            SPILL_MULTIPLIER = 2246822519
            SPILL_EXPERT_MIX = 2654435761
            spill_hash = (
                (token_idx_i64 ^ (safe_ids * SPILL_EXPERT_MIX)) * SPILL_MULTIPLIER
            ) & 0xFFFFFFFF
            spill_bucket = (spill_hash * 100) >> 32
            use_local = has_local & (spill_bucket >= local_spillover_pct)
        else:
            use_local = has_local

        safe_local_reps = tl.where(use_local, local_replicas, 1)
        local_phys = tl.load(
            local_logical_to_physical
            + safe_ids * local_map_stride
            + hashed % safe_local_reps,
            mask=use_local,
            other=-1,
        )
        use_global = valid & (~use_local)
        global_replicas = tl.load(replica_count + safe_ids, mask=use_global, other=1)
        global_phys = tl.load(
            logical_to_physical + safe_ids * map_stride + hashed % global_replicas,
            mask=use_global,
            other=-1,
        )
        physical_ids = tl.where(use_local, local_phys, global_phys)
    else:
        replicas = tl.load(replica_count + safe_ids, mask=valid, other=1)
        physical_ids = tl.load(
            logical_to_physical + safe_ids * map_stride + hashed % replicas,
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
