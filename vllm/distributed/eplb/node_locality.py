# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""D27-A Node-Locality-Aware EPLB placement and per-node routing tables.

Strictly opt-in via ``VLLM_EPLB_NODE_LOCALITY=1`` (default OFF).
On multi-node EP deployments (e.g. 2n EP16, 3n EP24), this module:

1. Places replicas so Top-K hot logical experts have at least one physical
   replica on every node while preserving GPU-level and wave-level balance.
2. Builds per-node static local replica lookup tables
   (``local_logical_to_physical_map``, ``local_replica_count``) updated
   in-place via ``.copy_()`` on EPLB commits for FULL CUDA Graph safety.
3. Provides the bit-exact CPU reference for ``eplb_map_and_record`` with
   node-local preference and configurable spillover protection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm import envs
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
    REPLICA_ROUTING_RANK_HASH,
    SPILL_EXPERT_MIX,
    SPILL_MULTIPLIER,
    parse_replica_routing_mode,
)
from vllm.distributed.parallel_state import (
    get_ep_group,
    get_node_count,
    get_node_ranks,
    get_world_group,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.models.interfaces import MixtureOfExperts

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class EpNodeTopology:
    """Multi-node EP topology for the local rank."""

    ep_rank: int
    ep_size: int
    num_nodes: int
    node_rank: int
    local_rank_in_node: int
    same_node_ep_ranks: tuple[int, ...] | None = None


def resolve_ep_node_topology() -> EpNodeTopology | None:
    """Resolve this rank's uniform multi-node EP topology, or None if single-node
    or heterogeneous across nodes."""
    try:
        ep_group = get_ep_group()
        world_num_nodes = get_node_count()
        world_group = get_world_group()
    except Exception:
        return None

    ep_size = ep_group.world_size
    ep_rank = ep_group.rank_in_group
    if world_num_nodes <= 1 or ep_size <= 1:
        return None

    world_size = world_group.world_size
    ep_ranks = getattr(ep_group, "ranks", None)
    node_ranks = get_node_ranks()

    rank_nodes: list[int] | None = None
    if node_ranks is not None:
        effective_ep_ranks = (
            ep_ranks
            if ep_ranks is not None and len(ep_ranks) == ep_size
            else (list(range(ep_size)) if world_size == ep_size else None)
        )
        if effective_ep_ranks is not None:
            rank_to_node = {
                r: nid for nid, grp in enumerate(node_ranks) for r in grp
            }
            if all(r in rank_to_node for r in effective_ep_ranks):
                rank_nodes = [rank_to_node[r] for r in effective_ep_ranks]

    if (
        rank_nodes is None
        and ep_ranks is not None
        and len(ep_ranks) == ep_size
        and world_size > 0
        and world_size % world_num_nodes == 0
    ):
        world_gpus_per_node = world_size // world_num_nodes
        rank_nodes = [r // world_gpus_per_node for r in ep_ranks]

    if rank_nodes is not None:
        node_to_ep_indices: dict[int, list[int]] = {}
        for idx, nid in enumerate(rank_nodes):
            node_to_ep_indices.setdefault(nid, []).append(idx)
        unique_nodes = sorted(
            node_to_ep_indices, key=lambda nid: node_to_ep_indices[nid][0]
        )
        num_nodes = len(unique_nodes)
        if num_nodes <= 1 or ep_size % num_nodes != 0:
            return None
        gpus_per_node = ep_size // num_nodes
        # Require uniform EP rank count on every node so all ranks agree.
        if any(len(idxs) != gpus_per_node for idxs in node_to_ep_indices.values()):
            return None
        my_node = rank_nodes[ep_rank]
        node_rank = unique_nodes.index(my_node)
        same_node_ep_ranks = tuple(node_to_ep_indices[my_node])
        local_rank_in_node = same_node_ep_ranks.index(ep_rank)
        contiguous = same_node_ep_ranks == tuple(
            range(node_rank * gpus_per_node, (node_rank + 1) * gpus_per_node)
        )
        return EpNodeTopology(
            ep_rank=ep_rank,
            ep_size=ep_size,
            num_nodes=num_nodes,
            node_rank=node_rank,
            local_rank_in_node=local_rank_in_node,
            same_node_ep_ranks=None if contiguous else same_node_ep_ranks,
        )

    if ep_size % world_num_nodes != 0:
        return None
    gpus_per_node = ep_size // world_num_nodes
    return EpNodeTopology(
        ep_rank=ep_rank,
        ep_size=ep_size,
        num_nodes=world_num_nodes,
        node_rank=ep_rank // gpus_per_node,
        local_rank_in_node=ep_rank % gpus_per_node,
    )


def resolve_wave_caps(
    phy_experts_per_gpu: int, num_logical_experts: int
) -> tuple[int, ...] | None:
    """Compute per-GPU wave capacities matching DefaultEplbPolicy."""
    if not envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE or phy_experts_per_gpu < 2:
        return None
    num_waves = max(2, envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES)
    draft_pipe_mode = envs.VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE
    draft_pipe_on = draft_pipe_mode not in ("", "0", "false", "no", "off")
    allow_uneven_target = envs.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN
    is_draft_layer = phy_experts_per_gpu <= 8 and num_logical_experts <= 192
    uniform_ok = (
        phy_experts_per_gpu >= num_waves and phy_experts_per_gpu % num_waves == 0
    )
    if allow_uneven_target and not is_draft_layer and not uniform_ok:
        eff_waves = min(num_waves, phy_experts_per_gpu)
        q, r = divmod(phy_experts_per_gpu, eff_waves)
        if q >= 1:
            return tuple(q + (1 if i < r else 0) for i in range(eff_waves))
    elif draft_pipe_on and (not uniform_ok or is_draft_layer):
        d_waves = min(3 if draft_pipe_mode == "3" else 2, phy_experts_per_gpu)
        q, r = divmod(phy_experts_per_gpu, d_waves)
        return tuple(q + (1 if i < r else 0) for i in range(d_waves))
    elif uniform_ok:
        return (phy_experts_per_gpu // num_waves,) * num_waves
    return None


def _pack_capacities_1d(
    weights: np.ndarray,
    capacities: tuple[int, ...],
    expert_ids: np.ndarray | None = None,
) -> list[list[int]]:
    """Capacity-constrained LPT packing; prefers distinct bins for same expert."""
    num_packs = len(capacities)
    order = np.argsort(-weights, kind="stable")
    pack_w = np.zeros(num_packs, dtype=np.float64)
    pack_c = np.zeros(num_packs, dtype=np.int64)
    packs: list[list[int]] = [[] for _ in range(num_packs)]
    pack_seen: list[set[int]] | None = (
        [set() for _ in range(num_packs)] if expert_ids is not None else None
    )
    for item_idx in order:
        idx = int(item_idx)
        exp = int(expert_ids[idx]) if expert_ids is not None else -1
        best_pack = -1
        best_key = (2, float("inf"), num_packs)
        for p in range(num_packs):
            if pack_c[p] >= capacities[p]:
                continue
            dup = 1 if (pack_seen is not None and exp in pack_seen[p]) else 0
            key = (dup, float(pack_w[p]), p)
            if key < best_key:
                best_key = key
                best_pack = p
        packs[best_pack].append(idx)
        pack_w[best_pack] += float(weights[idx])
        pack_c[best_pack] += 1
        if pack_seen is not None:
            pack_seen[best_pack].add(exp)
    return packs


def _allocate_replica_counts(
    w: np.ndarray,
    num_physical_experts: int,
    num_nodes: int,
    hot_experts: int,
) -> np.ndarray:
    """Allocate per-expert replica counts ensuring Top-K hot node coverage."""
    num_logical = w.shape[0]
    num_redundant = num_physical_experts - num_logical
    assert num_redundant >= 0
    counts = np.ones(num_logical, dtype=np.int64)
    if num_redundant == 0 or num_nodes <= 1:
        return counts

    max_full_k = min(num_logical, num_redundant // (num_nodes - 1))
    order_w = np.argsort(-w, kind="stable")
    if hot_experts > 0:
        target_k = min(hot_experts, max_full_k)
        hot_candidates = [int(e) for e in order_w[:target_k]]
    else:
        target_k = min(num_logical, num_redundant // num_nodes, max_full_k)
        total_w = float(w.sum())
        if total_w > 0.0:
            mean_w = total_w / num_logical
            hot_candidates = [int(e) for e in order_w[:target_k] if w[e] > mean_w]
        else:
            hot_candidates = [int(e) for e in order_w[:target_k]]

    used = 0
    for e in hot_candidates:
        counts[e] = num_nodes
        used += num_nodes - 1

    rem_budget = num_redundant - used
    for _ in range(rem_budget):
        idx = int(np.argmax(w / counts))
        counts[idx] += 1
    return counts


def _effective_replica_load(
    w_e: float,
    rn: int,
    total_replicas: int,
    n_zero: int,
    num_nodes: int,
    spillover: float,
) -> float:
    """Expected load per replica of expert e on a node holding rn > 0 copies."""
    return w_e * (
        (1.0 - spillover) / (num_nodes * rn)
        + (n_zero + spillover * (num_nodes - n_zero)) / (num_nodes * total_replicas)
    )


def _place_layer_node_locality(
    w: np.ndarray,
    num_physical_experts: int,
    num_nodes: int,
    num_gpus: int,
    hot_experts: int,
    spillover: float,
    wave_caps: tuple[int, ...] | None,
) -> np.ndarray:
    """Place one MoE layer across nodes, GPUs, and optional pipeline waves."""
    num_logical = w.shape[0]
    gpus_per_node = num_gpus // num_nodes
    slots_per_gpu = num_physical_experts // num_gpus
    slots_per_node = num_physical_experts // num_nodes

    counts = _allocate_replica_counts(w, num_physical_experts, num_nodes, hot_experts)

    node_experts: list[list[int]] = [[] for _ in range(num_nodes)]
    node_counts = np.zeros((num_nodes, num_logical), dtype=np.int64)
    node_load = np.zeros(num_nodes, dtype=np.float64)

    # Stage 2a: full-node rounds q = counts // num_nodes (every node gets q).
    for e in range(num_logical):
        q = int(counts[e] // num_nodes)
        if q > 0:
            for n in range(num_nodes):
                node_experts[n].extend([e] * q)
                node_counts[n, e] += q

    rem_cap = np.array(
        [slots_per_node - len(node_experts[n]) for n in range(num_nodes)],
        dtype=np.int64,
    )
    rems = counts % num_nodes

    def _account_expert_node_load(e: int) -> None:
        total_r = int(counts[e])
        nz = int((node_counts[:, e] == 0).sum())
        w_e = float(w[e])
        for n in range(num_nodes):
            rn = int(node_counts[n, e])
            if rn > 0:
                node_load[n] += rn * _effective_replica_load(
                    w_e, rn, total_r, nz, num_nodes, spillover
                )

    for e in range(num_logical):
        if counts[e] >= num_nodes and rems[e] == 0:
            _account_expert_node_load(e)

    # Stage 2b: experts with 2 <= rem < num_nodes on distinct nodes.
    # Picking the r nodes with largest remaining capacity preserves
    # max(rem_cap) - min(rem_cap) <= 1, guaranteeing r distinct valid nodes.
    multi_rem = sorted(
        (e for e in range(num_logical) if rems[e] >= 2),
        key=lambda e: (-int(rems[e]), -float(w[e]), e),
    )
    for e in multi_rem:
        r = int(rems[e])
        cand = sorted(
            range(num_nodes),
            key=lambda n: (-int(rem_cap[n]), float(node_load[n]), n),
        )
        for n in cand[:r]:
            node_experts[n].append(e)
            node_counts[n, e] += 1
            rem_cap[n] -= 1
        _account_expert_node_load(e)

    # Stage 2c: extra single remainders on full-coverage experts (c > N, rem == 1).
    multi_q_rem1 = sorted(
        (e for e in range(num_logical) if counts[e] > num_nodes and rems[e] == 1),
        key=lambda e: (-float(w[e]), e),
    )
    for e in multi_q_rem1:
        best_n = min(
            (n for n in range(num_nodes) if rem_cap[n] > 0),
            key=lambda n: (-int(rem_cap[n]), float(node_load[n]), n),
        )
        node_experts[best_n].append(e)
        node_counts[best_n, e] += 1
        rem_cap[best_n] -= 1
        _account_expert_node_load(e)

    # Stage 2d: single-replica experts (c == 1) packed by projected final load.
    single_exp = sorted(
        (e for e in range(num_logical) if counts[e] == 1),
        key=lambda e: (-float(w[e]), e),
    )
    rem_weight_sum = float(sum(float(w[e]) for e in single_exp))
    rem_items = len(single_exp)
    for e in single_exp:
        rem_weight_sum -= float(w[e])
        rem_items -= 1
        avg_rem = (rem_weight_sum / rem_items) if rem_items > 0 else 0.0
        best_n = min(
            (n for n in range(num_nodes) if rem_cap[n] > 0),
            key=lambda n: (
                float(node_load[n]) + (int(rem_cap[n]) - 1) * avg_rem,
                -int(rem_cap[n]),
                n,
            ),
        )
        node_experts[best_n].append(e)
        node_counts[best_n, e] += 1
        rem_cap[best_n] -= 1
        _account_expert_node_load(e)

    assert int(rem_cap.max()) == 0 and int(rem_cap.min()) == 0

    # Stage 3: intra-node GPU packing + optional per-GPU wave balancing.
    n_zero = (node_counts == 0).sum(axis=0)
    gpu_caps = (slots_per_gpu,) * gpus_per_node
    out_parts: list[np.ndarray] = []
    for n in range(num_nodes):
        exps = np.array(node_experts[n], dtype=np.int64)
        eff = np.empty(len(exps), dtype=np.float64)
        for i, e in enumerate(exps):
            eff[i] = _effective_replica_load(
                float(w[e]),
                int(node_counts[n, e]),
                int(counts[e]),
                int(n_zero[e]),
                num_nodes,
                spillover,
            )
        gpu_packs = _pack_capacities_1d(eff, gpu_caps, expert_ids=exps)
        for pack in gpu_packs:
            gpu_exps = exps[pack]
            if wave_caps is not None:
                gpu_w = eff[pack]
                wave_packs = _pack_capacities_1d(gpu_w, wave_caps)
                gpu_exps = np.concatenate([gpu_exps[wp] for wp in wave_packs])
            out_parts.append(gpu_exps)
    return np.concatenate(out_parts)


def rebalance_experts_node_locality(
    weight: np.ndarray,
    num_physical_experts: int,
    num_nodes: int,
    num_gpus: int,
    *,
    hot_experts: int | None = None,
    spillover_pct: int | None = None,
    wave_caps: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Topology-aware multi-node EPLB placement maximizing intra-node routing."""
    num_layers, num_logical = weight.shape
    assert num_nodes > 1
    assert num_gpus % num_nodes == 0
    assert num_physical_experts % num_gpus == 0
    assert num_physical_experts >= num_logical

    hot_k = (
        envs.VLLM_EPLB_NODE_LOCALITY_HOT_EXPERTS if hot_experts is None else hot_experts
    )
    spill_pct = (
        envs.VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT
        if spillover_pct is None
        else spillover_pct
    )
    spillover = max(0, min(100, int(spill_pct))) / 100.0
    if wave_caps is None:
        wave_caps = resolve_wave_caps(num_physical_experts // num_gpus, num_logical)

    out = np.empty((num_layers, num_physical_experts), dtype=np.int64)
    for layer_idx in range(num_layers):
        out[layer_idx] = _place_layer_node_locality(
            weight[layer_idx],
            num_physical_experts,
            num_nodes,
            num_gpus,
            hot_k,
            spillover,
            wave_caps,
        )
    return out


def compute_local_logical_maps(
    physical_to_logical_map: torch.Tensor,
    num_logical_experts: int,
    ep_rank: int,
    ep_size: int,
    num_nodes: int,
    *,
    same_node_ep_ranks: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive node-local logical->physical lookup tables for one EP rank.

    Replicas on this rank's node are left-packed and cyclically rotated by
    ``local_rank_in_node`` so even batch_size=1 spreads evenly across intra-node
    replicas. Experts absent from this node get ``local_replica_count == 0``.
    """
    assert physical_to_logical_map.device.type == "cpu"
    dtype = physical_to_logical_map.dtype
    per_layer = physical_to_logical_map.dim() == 1
    p2l = physical_to_logical_map.unsqueeze(0) if per_layer else physical_to_logical_map
    assert p2l.dim() == 2
    num_layers, num_physical = p2l.shape

    local_p2l = torch.full_like(p2l, -1)
    local_rank_in_node = 0
    if (
        num_nodes > 1
        and ep_size > 0
        and ep_size % num_nodes == 0
        and num_physical % ep_size == 0
    ):
        slots_per_gpu = num_physical // ep_size
        if same_node_ep_ranks is not None:
            local_rank_in_node = same_node_ep_ranks.index(ep_rank)
            for r in same_node_ep_ranks:
                s = r * slots_per_gpu
                local_p2l[:, s : s + slots_per_gpu] = p2l[:, s : s + slots_per_gpu]
        else:
            gpus_per_node = ep_size // num_nodes
            node_rank = ep_rank // gpus_per_node
            local_rank_in_node = ep_rank % gpus_per_node
            s = node_rank * gpus_per_node * slots_per_gpu
            e = s + gpus_per_node * slots_per_gpu
            local_p2l[:, s:e] = p2l[:, s:e]

    valid_mask = (local_p2l >= 0) & (local_p2l < num_logical_experts)
    local_rc = torch.zeros(
        (num_layers, num_logical_experts), dtype=dtype, device=p2l.device
    )
    local_rc.scatter_add_(
        1,
        local_p2l.clamp(min=0, max=max(0, num_logical_experts - 1)),
        valid_mask.to(dtype),
    )
    max_local_replicas = max(1, int(local_rc.max().item()))
    local_l2p = torch.full(
        (num_layers, num_logical_experts, max_local_replicas),
        -1,
        dtype=dtype,
        device=p2l.device,
    )

    if bool(valid_mask.any()):
        sanitized = torch.where(valid_mask, local_p2l, -1)
        logical_ids, physical_slots = torch.sort(sanitized, dim=1, stable=True)
        valid_layers, sorted_pos = (logical_ids >= 0).nonzero(as_tuple=True)
        valid_experts = logical_ids[valid_layers, sorted_pos]
        expert_offsets = local_rc.cumsum(dim=1) - local_rc
        num_inactive = (~valid_mask).sum(dim=1)
        replica_indices = (
            sorted_pos
            - num_inactive[valid_layers]
            - expert_offsets[valid_layers, valid_experts]
        )
        if local_rank_in_node > 0:
            counts_for_entries = local_rc[valid_layers, valid_experts]
            replica_indices = (
                replica_indices - local_rank_in_node
            ) % counts_for_entries
        local_l2p[valid_layers, valid_experts, replica_indices] = physical_slots[
            valid_layers, sorted_pos
        ].to(dtype)

    if per_layer:
        return local_l2p.squeeze(0), local_rc.squeeze(0)
    return local_l2p, local_rc


def _rank_hash_cpu(
    token_idx: torch.Tensor,
    ep_rank: int,
    safe_ids: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact CPU mirror of the `rank_hash` mixer in `eplb_map_and_record`."""
    ep_rank_u32 = int(ep_rank) & 0xFFFFFFFF
    h = (
        ((token_idx & 0xFFFFFFFF) * RANK_HASH_TOKEN_MIX)
        ^ (ep_rank_u32 * RANK_HASH_RANK_MIX)
        ^ ((safe_ids & 0xFFFFFFFF) * RANK_HASH_EXPERT_MIX)
        ^ RANK_HASH_SEED
    ) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * RANK_HASH_AVAL1) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * RANK_HASH_AVAL2) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def _atomic_rr_slots_cpu(
    safe_ids: torch.Tensor,
    eff_reps: torch.Tensor,
    valid: torch.Tensor,
    rr_cursor: torch.Tensor,
) -> torch.Tensor:
    """Deterministic row-major CPU mirror of `atomic_rr` cursor increments.

    Only mutates `rr_cursor` where `valid & (eff_reps > 1)`, matching the
    masked `tl.atomic_add` predicate and signed int32 wraparound in Triton.
    """
    slots = torch.zeros_like(safe_ids, dtype=torch.int64)
    need_rr = valid & (eff_reps > 1)
    if not bool(need_rr.any()):
        return slots
    cursor_cpu = rr_cursor.detach().to("cpu", dtype=torch.int32)
    ids_flat = safe_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).tolist()
    reps_flat = eff_reps.detach().to("cpu", dtype=torch.int64).reshape(-1).tolist()
    need_flat = need_rr.detach().to("cpu").reshape(-1).tolist()
    slots_flat = [0] * len(ids_flat)
    cursor_list = cursor_cpu.tolist()
    for idx, do_rr in enumerate(need_flat):
        if not do_rr:
            continue
        lid = ids_flat[idx]
        prev = cursor_list[lid]
        # Signed 32-bit wrap matching hardware `atom.global.add.s32`.
        nxt = ((prev + 1 + 0x80000000) & 0xFFFFFFFF) - 0x80000000
        cursor_list[lid] = nxt
        slots_flat[idx] = (prev & 0x7FFFFFFF) % reps_flat[idx]
    rr_cursor.copy_(
        torch.tensor(cursor_list, dtype=torch.int32, device=rr_cursor.device)
    )
    return torch.tensor(slots_flat, dtype=torch.int64, device=safe_ids.device).reshape(
        safe_ids.shape
    )


def map_logical_to_physical_cpu(
    logical_ids: torch.Tensor,
    logical_to_physical: torch.Tensor,
    replica_count: torch.Tensor,
    expert_load: torch.Tensor | None = None,
    record_enabled: torch.Tensor | None = None,
    num_unpadded_tokens: torch.Tensor | None = None,
    *,
    local_logical_to_physical: torch.Tensor | None = None,
    local_replica_count: torch.Tensor | None = None,
    local_spillover_pct: int = 0,
    ep_rank: int = 0,
    rr_cursor: torch.Tensor | None = None,
    routing_mode: str | int = REPLICA_ROUTING_LEGACY,
) -> torch.Tensor:
    """Bit-exact CPU reference matching ``eplb_triton.eplb_map_and_record``."""
    mode = parse_replica_routing_mode(routing_mode)
    use_atomic_rr = mode == REPLICA_ROUTING_ATOMIC_RR and rr_cursor is not None
    use_rank_hash = mode == REPLICA_ROUTING_RANK_HASH or (
        mode == REPLICA_ROUTING_ATOMIC_RR and rr_cursor is None
    )

    num_tokens = logical_ids.shape[0]
    num_logical = logical_to_physical.shape[0]
    ids_i64 = logical_ids.to(torch.int64)
    valid = (ids_i64 >= 0) & (ids_i64 < num_logical)
    safe_ids = torch.where(valid, ids_i64, 0)
    token_idx = torch.arange(num_tokens, device=logical_ids.device, dtype=torch.int64)

    if use_rank_hash:
        hashed = _rank_hash_cpu(token_idx[:, None], ep_rank, safe_ids)
    elif not use_atomic_rr:
        hashed = (token_idx[:, None] * KNUTH_MULTIPLIER) & 0xFFFFFFFF
    else:
        hashed = token_idx[:, None]

    if local_logical_to_physical is not None and local_replica_count is not None:
        local_reps = torch.where(
            valid, local_replica_count[safe_ids].to(torch.int64), 0
        )
        has_local = valid & (local_reps > 0)
        if local_spillover_pct > 0:
            if mode == REPLICA_ROUTING_LEGACY:
                spill_hash = (
                    (token_idx[:, None] ^ (safe_ids * SPILL_EXPERT_MIX))
                    * SPILL_MULTIPLIER
                ) & 0xFFFFFFFF
            else:
                ep_rank_u32 = int(ep_rank) & 0xFFFFFFFF
                spill_mix = (
                    (token_idx[:, None] & 0xFFFFFFFF)
                    ^ ((safe_ids & 0xFFFFFFFF) * RANK_HASH_EXPERT_MIX)
                    ^ (ep_rank_u32 * RANK_HASH_RANK_MIX)
                ) & 0xFFFFFFFF
                spill_hash = (spill_mix * RANK_HASH_TOKEN_MIX) & 0xFFFFFFFF
            spill_bucket = (spill_hash * 100) >> 32
            use_local = has_local & (spill_bucket >= local_spillover_pct)
        else:
            use_local = has_local
        safe_local_reps = torch.where(use_local, local_reps, 1)
        use_global = valid & (~use_local)
        global_reps = torch.where(
            use_global, replica_count[safe_ids].to(torch.int64), 1
        )
        safe_global_reps = torch.where(use_global & (global_reps > 0), global_reps, 1)
        if use_atomic_rr:
            assert rr_cursor is not None
            eff_reps = torch.where(use_local, safe_local_reps, safe_global_reps)
            rr_slots = _atomic_rr_slots_cpu(safe_ids, eff_reps, valid, rr_cursor)
            local_slot = torch.where(use_local, rr_slots, 0)
            global_slot = torch.where(use_global, rr_slots, 0)
        elif use_rank_hash:
            local_slot = (hashed * safe_local_reps) >> 32
            global_slot = (hashed * safe_global_reps) >> 32
        else:
            local_slot = hashed % safe_local_reps
            global_slot = hashed % safe_global_reps
        local_phys = torch.where(
            use_local,
            local_logical_to_physical[safe_ids, local_slot].to(torch.int64),
            -1,
        )
        global_phys = torch.where(
            use_global,
            logical_to_physical[safe_ids, global_slot].to(torch.int64),
            -1,
        )
        physical_ids = torch.where(use_local, local_phys, global_phys)
    else:
        replicas = torch.where(valid, replica_count[safe_ids].to(torch.int64), 1)
        safe_reps = torch.where(valid & (replicas > 0), replicas, 1)
        if use_atomic_rr:
            assert rr_cursor is not None
            slot = _atomic_rr_slots_cpu(safe_ids, safe_reps, valid, rr_cursor)
        elif use_rank_hash:
            slot = (hashed * safe_reps) >> 32
        else:
            slot = hashed % safe_reps
        physical_ids = torch.where(
            valid,
            logical_to_physical[safe_ids, slot].to(torch.int64),
            -1,
        )

    if (
        expert_load is not None
        and record_enabled is not None
        and bool(record_enabled.item())
    ):
        num_physical = expert_load.numel()
        record = (physical_ids >= 0) & (physical_ids < num_physical)
        if num_unpadded_tokens is not None:
            record &= token_idx[:, None] < num_unpadded_tokens.to(torch.int64)
        recorded = physical_ids[record]
        if recorded.numel() > 0:
            expert_load.scatter_add_(
                0,
                recorded,
                torch.ones(
                    recorded.shape, dtype=expert_load.dtype, device=expert_load.device
                ),
            )
    return physical_ids


def estimate_cross_node_fraction(
    physical_to_logical_map: torch.Tensor,
    logical_loads: torch.Tensor,
    num_nodes: int,
    ep_size: int,
    *,
    local_routing: bool = True,
    spillover_pct: int = 0,
) -> float:
    """Expected fraction of routed tokens crossing nodes under uniform DP load."""
    if (
        num_nodes <= 1
        or ep_size % num_nodes != 0
        or physical_to_logical_map.numel() == 0
        or logical_loads.numel() == 0
    ):
        return 0.0
    p2l = physical_to_logical_map.detach().cpu().numpy()
    loads = logical_loads.detach().float().cpu().numpy()
    num_layers, num_logical = loads.shape
    num_physical = p2l.shape[1]
    if num_physical % num_nodes != 0:
        return 0.0
    slots_per_node = num_physical // num_nodes
    spill = max(0, min(100, int(spillover_pct))) / 100.0
    total_w = float(loads.sum())
    if total_w <= 0.0:
        return 0.0

    cross_w = 0.0
    for layer in range(num_layers):
        row = p2l[layer]
        w = loads[layer]
        node_counts = np.zeros((num_nodes, num_logical), dtype=np.int64)
        for n in range(num_nodes):
            seg = row[n * slots_per_node : (n + 1) * slots_per_node]
            valid = seg[(seg >= 0) & (seg < num_logical)]
            if valid.size > 0:
                np.add.at(node_counts[n], valid, 1)
        total_c = np.maximum(node_counts.sum(axis=0), 1)
        for n in range(num_nodes):
            rn = node_counts[n]
            remote_frac_global = (total_c - rn) / total_c
            if local_routing:
                cross_prob = np.where(rn > 0, spill * remote_frac_global, 1.0)
            else:
                cross_prob = remote_frac_global
            cross_w += float(np.sum((w / num_nodes) * cross_prob))
    return cross_w / total_w


def should_rearrange_for_locality(
    old_physical_to_logical_map: torch.Tensor,
    logical_loads: torch.Tensor,
    num_nodes: int,
    ep_size: int,
    min_gain: float,
    *,
    proposed_physical_to_logical_map: torch.Tensor | None = None,
    spillover_pct: int | None = None,
) -> bool:
    """Whether locality placement reduces cross-node traffic by >= min_gain."""
    if not envs.VLLM_EPLB_NODE_LOCALITY or num_nodes <= 1:
        return False
    if ep_size % num_nodes != 0 or old_physical_to_logical_map.numel() == 0:
        return False
    if not bool((old_physical_to_logical_map >= 0).all()):
        return False
    spill = (
        envs.VLLM_EPLB_NODE_LOCALITY_SPILLOVER_PCT
        if spillover_pct is None
        else spillover_pct
    )
    current_cross = estimate_cross_node_fraction(
        old_physical_to_logical_map,
        logical_loads,
        num_nodes,
        ep_size,
        local_routing=True,
        spillover_pct=spill,
    )
    if current_cross <= 1e-6:
        return False
    if proposed_physical_to_logical_map is not None:
        target_cross = estimate_cross_node_fraction(
            proposed_physical_to_logical_map,
            logical_loads,
            num_nodes,
            ep_size,
            local_routing=True,
            spillover_pct=spill,
        )
    else:
        proposed = torch.from_numpy(
            rebalance_experts_node_locality(
                logical_loads.detach().float().cpu().numpy(),
                old_physical_to_logical_map.shape[1],
                num_nodes,
                ep_size,
                spillover_pct=spill,
            )
        )
        target_cross = estimate_cross_node_fraction(
            proposed,
            logical_loads,
            num_nodes,
            ep_size,
            local_routing=True,
            spillover_pct=spill,
        )
    rel_reduction = (current_cross - target_cross) / current_cross
    return rel_reduction >= min_gain


def propagate_locality_layer_state(
    model: MixtureOfExperts,
    local_logical_to_physical_map: torch.Tensor | None,
    local_replica_count: torch.Tensor | None,
    local_spillover_pct: int,
) -> None:
    """Attach per-layer local-table views onto each MoE layer's EplbLayerState."""
    for layer_idx, layer in enumerate(model.moe_layers):
        ls = getattr(layer, "eplb_state", None)
        if ls is None:
            continue
        if (
            local_logical_to_physical_map is not None
            and local_replica_count is not None
        ):
            ls.local_logical_to_physical_map = local_logical_to_physical_map[layer_idx]
            ls.local_replica_count = local_replica_count[layer_idx]
            ls.local_spillover_pct = local_spillover_pct
        else:
            ls.local_logical_to_physical_map = None
            ls.local_replica_count = None
            ls.local_spillover_pct = 0
