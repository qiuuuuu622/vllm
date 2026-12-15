# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared constants and helpers for EPLB redundant-replica routing."""

from __future__ import annotations

import torch

REPLICA_ROUTING_LEGACY = 0
REPLICA_ROUTING_RANK_HASH = 1
REPLICA_ROUTING_ATOMIC_RR = 2

REPLICA_ROUTING_MODES: dict[str, int] = {
    "legacy": REPLICA_ROUTING_LEGACY,
    "rank_hash": REPLICA_ROUTING_RANK_HASH,
    "atomic_rr": REPLICA_ROUTING_ATOMIC_RR,
}

# floor(2^32 / phi), classic Knuth multiplicative hash multiplier (legacy mode).
KNUTH_MULTIPLIER = 2654435769
SPILL_MULTIPLIER = 2246822519
SPILL_EXPERT_MIX = 2654435761

# 31-bit odd constants (< 2^31) so every (u32 * C) product stays strictly
# below 2^63 - 1 in signed int64 across Triton, PyTorch, and NumPy.
RANK_HASH_TOKEN_MIX = 0x6C8E9CF5
RANK_HASH_RANK_MIX = 0x27D4EB2D
RANK_HASH_EXPERT_MIX = 0x165667B1
RANK_HASH_SEED = 0x5BF03635
RANK_HASH_AVAL1 = 0x7FEB352D
RANK_HASH_AVAL2 = 0x45D9F3B


def parse_replica_routing_mode(mode: str | int | None) -> int:
    """Resolve an env/config replica routing mode to its constexpr int code."""
    if mode is None:
        return REPLICA_ROUTING_LEGACY
    if isinstance(mode, int) and not isinstance(mode, bool):
        if mode in (
            REPLICA_ROUTING_LEGACY,
            REPLICA_ROUTING_RANK_HASH,
            REPLICA_ROUTING_ATOMIC_RR,
        ):
            return mode
        raise ValueError(
            f"Invalid replica routing mode code {mode!r}; "
            f"valid codes: {sorted(REPLICA_ROUTING_MODES.values())}."
        )
    key = str(mode).strip().lower()
    if key not in REPLICA_ROUTING_MODES:
        raise ValueError(
            f"Invalid replica routing mode {mode!r}; "
            f"valid options: {list(REPLICA_ROUTING_MODES)}."
        )
    return REPLICA_ROUTING_MODES[key]


def init_replica_rr_cursor(
    num_moe_layers: int,
    num_logical_experts: int,
    ep_rank: int,
    device: torch.device,
) -> torch.Tensor:
    """Initialize persistent per-layer int32 round-robin replica cursors.

    Each logical expert starts at ``(ep_rank * 7 + logical_id) & 0x7FFFFFFF``
    so distinct EP ranks begin at staggered replica phases without per-step
    memset (CUDA Graph safe).
    """
    logical_ids = torch.arange(num_logical_experts, dtype=torch.int64, device=device)
    base = ((int(ep_rank) * 7 + logical_ids) & 0x7FFFFFFF).to(torch.int32)
    return base.unsqueeze(0).expand(num_moe_layers, -1).contiguous()
