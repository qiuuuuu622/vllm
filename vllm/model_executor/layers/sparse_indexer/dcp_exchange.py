# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Owner-sharded DCP candidate exchange."""

import torch

from vllm.distributed import (
    get_dcp_group,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    all_gather_topk_indices,
)
from vllm.utils.math_utils import round_up
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
)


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
    dcp_group=None,
) -> None:
    """Owner-sharded DCP global top-k merge for large eager batches.

    Replaces the replicated `[world_size, rows, topk, 2]` all-gather with:
    1. A flat `all_to_all_single` of the candidates, after which each rank runs
       the CuteDSL stable top-k on the row shard it owns.
    2. A dim-0 `all_gather` of the winning ids in the narrowest lossless wire
       format for `num_positions` (`all_gather_topk_indices`).
    """
    rows = topk_indices.shape[0]
    rows_padded = round_up(rows, dcp_world_size)
    shard_rows = rows_padded // dcp_world_size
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

    if dcp_group is None:
        dcp_group = get_dcp_group()

    def _exchange_and_merge() -> None:
        exchanged = dcp_group.all_to_all_single(packed)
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
