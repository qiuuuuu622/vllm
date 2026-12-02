# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded candidate exchange and recursive-halving merge."""

import torch

from vllm.distributed import (
    get_dcp_group,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
    DCPTopkCompactWireSpec,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    all_gather_topk_indices,
)
from vllm.utils.math_utils import round_up
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
)


def _rh_fits_slot_bytes(
    rows: int,
    topk_tokens: int,
    dcp_world_size: int,
    compact_spec: DCPTopkCompactWireSpec | None,
    slot_bytes: int,
) -> bool:
    rows_padded = round_up(rows, dcp_world_size)
    elem_bytes = 4 if compact_spec is not None else 8
    return (rows_padded // 2) * topk_tokens * elem_bytes <= slot_bytes


def _merge_dcp_topk_sharded(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
    score_bits: int,
    id_bits: int,
    num_positions: int | None,
    pack_fn,
    select_fn,
    *,
    compact_spec: DCPTopkCompactWireSpec | None = None,
    select_pair_fn=None,
    pairwise_exchange=None,
    dcp_group=None,
) -> None:
    """Owner-sharded DCP global top-k merge for large eager batches.

    Replaces the replicated `[world_size, rows, topk, 2]` all-gather with:
    1. Candidate reduce-scatter across ranks: either bit-reversed
       recursive-halving exact top-k over `pairwise_exchange` (PCIe DMA, 0 SMs
       during copy, 2x-4x less uplink/UPI traffic) or flat `all_to_all_single`
       plus local CuteDSL stable top-k on the owned row shard.
    2. Dim-0 `all_gather` of the winning ids (packed as 16-bit words viewed as
       BF16 when all valid ids fit below 65535, else int32).
    """
    rows = topk_indices.shape[0]
    rows_padded = round_up(rows, dcp_world_size)
    shard_rows = rows_padded // dcp_world_size
    bits = dcp_world_size.bit_length() - 1
    is_pow2_ge4 = dcp_world_size >= 4 and (dcp_world_size & (dcp_world_size - 1)) == 0
    rh_bits_ok = (
        compact_spec is None
        or compact_spec.wire_score_bits + compact_spec.local_id_bits + (bits - 1) <= 32
    )
    use_recursive_halving = (
        pairwise_exchange is not None
        and select_pair_fn is not None
        and is_pow2_ge4
        and rh_bits_ok
        and _rh_fits_slot_bytes(
            rows,
            topk_tokens,
            dcp_world_size,
            compact_spec,
            pairwise_exchange.slot_bytes,
        )
    )

    if use_recursive_halving:
        if compact_spec is not None:
            packed = torch.empty(
                (rows_padded, topk_tokens),
                dtype=torch.int32,
                device=topk_indices.device,
            )
            pack_fn(
                logits,
                topk_indices,
                packed,
                wire_score_bits=compact_spec.wire_score_bits,
                local_id_bits=compact_spec.local_id_bits,
                row_starts=row_starts,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        else:
            packed = torch.empty(
                (rows_padded, topk_tokens, 2),
                dtype=torch.float32,
                device=topk_indices.device,
            )
            pack_fn(
                logits,
                topk_indices,
                packed,
                dcp_rank,
                dcp_world_size,
                cp_interleave,
                row_starts,
                owner_shard_rows=shard_rows,
                bit_rev_bits=bits,
            )
        packed_wire = packed
    elif compact_spec is not None:
        packed = torch.empty(
            (rows_padded, topk_tokens),
            dtype=torch.int32,
            device=topk_indices.device,
        )
        pack_fn(
            logits,
            topk_indices,
            packed[:rows],
            wire_score_bits=compact_spec.wire_score_bits,
            local_id_bits=compact_spec.local_id_bits,
            row_starts=row_starts,
        )
        if rows_padded > rows:
            packed[rows:].zero_()
        # View as [rows_padded, topk * 2] BF16 so PyNccl transfers 4B words
        # verbatim without requiring unsigned integer NCCL types.
        packed_wire = packed.view(torch.bfloat16)
    else:
        packed = torch.empty(
            (rows_padded, topk_tokens, 2),
            dtype=torch.float32,
            device=topk_indices.device,
        )
        pack_fn(
            logits,
            topk_indices,
            packed[:rows],
            dcp_rank,
            dcp_world_size,
            cp_interleave,
            row_starts,
        )
        if rows_padded > rows:
            packed[rows:, :, 0].fill_(float("-inf"))
            packed[rows:, :, 1].fill_(-1.0)
        packed_wire = packed

    if dcp_group is None:
        dcp_group = get_dcp_group()

    def _exchange_and_merge() -> None:
        if use_recursive_halving:
            cur = packed
            for s in range(bits):
                stride = 1 << s
                partner = dcp_rank ^ stride
                bit_r = (dcp_rank >> s) & 1
                half = cur.shape[0] // 2
                keep = cur[:half] if bit_r == 0 else cur[half:]
                send = cur[half:] if bit_r == 0 else cur[:half]
                recv, mark_consumed = pairwise_exchange.exchange(send, partner)
                src0, src1 = (keep, recv) if bit_r == 0 else (recv, keep)
                if compact_spec is not None:
                    cur = select_pair_fn(
                        src0,
                        src1,
                        topk_tokens,
                        score_bits=compact_spec.wire_score_bits,
                        id_bits=id_bits,
                        local_id_bits=compact_spec.local_id_bits,
                        cp_interleave=cp_interleave,
                        prev_rank_bits=s,
                        full_world_size=dcp_world_size,
                        return_packed=s < bits - 1,
                    )
                else:
                    cur = select_pair_fn(
                        src0,
                        src1,
                        topk_tokens,
                        score_bits=score_bits,
                        id_bits=id_bits,
                        return_packed=s < bits - 1,
                    )
                mark_consumed()
            local_topk = cur
        else:
            exchanged = dcp_group.all_to_all_single(packed_wire)
            if compact_spec is not None:
                local_topk = select_fn(
                    exchanged.view(torch.int32).view(
                        dcp_world_size, shard_rows, topk_tokens
                    ),
                    topk_tokens,
                    score_bits=compact_spec.wire_score_bits,
                    id_bits=id_bits,
                    local_id_bits=compact_spec.local_id_bits,
                    cp_interleave=cp_interleave,
                )
            else:
                local_topk = select_fn(
                    exchanged.view(dcp_world_size, shard_rows, topk_tokens, 2),
                    topk_tokens,
                    score_bits=score_bits,
                    id_bits=id_bits,
                )
        all_gather_topk_indices(
            local_topk,
            topk_indices,
            num_positions,
            dcp_group,
            use_handoff=False,
        )

    dbo_comm_handoff(_exchange_and_merge)
