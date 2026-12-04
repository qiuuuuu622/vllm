# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless DCP candidate wire formats and position bounds."""

import os
from dataclasses import dataclass

import torch

from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    DCP_TOPK_U16_SENTINEL,
)
from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    dcp_decode_logits_width,
)

_SHARDED_DCP_TOPK_MIN_ROWS = 256


_DCP_TOPK_U16_SENTINEL = DCP_TOPK_U16_SENTINEL


DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS = 18


DCP_TOPK_COMPACT_MIN_SCORE_BITS = 32 - DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS


@dataclass(frozen=True, slots=True)
class DCPTopkCompactWireSpec:
    """Bit split for a 4-byte (`int32`) compact DCP top-k candidate word.

    High `wire_score_bits` bits store the order-preserving unsigned score key
    (clamped to >=1 for valid candidates; 0 marks an invalid `-1` candidate).
    Low `local_id_bits` bits store the rank-local KV position `0..local_max-1`;
    the receiver reconstructs the exact global id from `(src_rank, local_id)`.
    """

    wire_score_bits: int
    local_id_bits: int


def dcp_topk_compact_wire_enabled() -> bool:
    """Whether the 4-byte compact DCP candidate wire is enabled.

    Set `VLLM_DCP_TOPK_COMPACT_WIRE=0` to force the legacy 8-byte `(fp32 score,
    fp32 global_id)` wire.
    """
    val = os.environ.get("VLLM_DCP_TOPK_COMPACT_WIRE", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def dcp_topk_compact_max_positions(
    dcp_world_size: int,
    cp_interleave: int,
    extra_rank_bits: int = 0,
) -> int:
    """Maximum global position count whose per-rank local ids fit in
    `DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS - extra_rank_bits` bits."""
    max_local_bits = DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS - extra_rank_bits
    if (
        dcp_world_size <= 1
        or cp_interleave <= 0
        or extra_rank_bits < 0
        or max_local_bits < 1
    ):
        return 0
    max_local_width = 1 << max_local_bits
    full_cycles = max_local_width // cp_interleave
    return (
        full_cycles * dcp_world_size * cp_interleave
        if full_cycles > 0
        else max_local_width
    )


def dcp_topk_compact_wire_spec(
    num_positions: int | None,
    dcp_world_size: int,
    cp_interleave: int,
    logits_dtype: torch.dtype = torch.float32,
    extra_rank_bits: int = 0,
) -> DCPTopkCompactWireSpec | None:
    """Return the 4-byte compact wire spec for static `num_positions`, or None
    to fall back to the 8-byte wire.

    `extra_rank_bits` reserves intermediate rank bits in the 32-bit wire word
    for bit-reversed recursive-halving reduce-scatter (`log2(W) - 1`).
    """
    if (
        not dcp_topk_compact_wire_enabled()
        or num_positions is None
        or num_positions <= 0
        or dcp_world_size <= 1
        or cp_interleave <= 0
        or extra_rank_bits < 0
    ):
        return None
    local_max = dcp_decode_logits_width(num_positions, dcp_world_size, cp_interleave)
    local_id_bits = max(1, (local_max - 1).bit_length())
    id_and_rank_bits = local_id_bits + extra_rank_bits
    if id_and_rank_bits > DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS:
        return None
    score_bits = 16 if logits_dtype == torch.bfloat16 else 32
    wire_score_bits = min(score_bits, 32 - id_and_rank_bits)
    return DCPTopkCompactWireSpec(
        wire_score_bits=wire_score_bits,
        local_id_bits=local_id_bits,
    )
