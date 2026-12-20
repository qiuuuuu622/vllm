# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Topology-bound DCP candidate aggregation."""

import importlib
import sys
from dataclasses import dataclass

import torch

from vllm.distributed import (
    get_dcp_group,
)
from vllm.forward_context import in_cudagraph_capture_or_warmup
from vllm.model_executor.layers.sparse_indexer.dcp_exchange import (
    _merge_dcp_topk_sharded,
)
from vllm.model_executor.layers.sparse_indexer.dcp_workspace import (
    _get_direct_dcp_topk_workspace,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
)

# Eager batches with at least this many rows merge by row owner (all-to-all)
# instead of all-gathering every rank's candidates.
_SHARDED_DCP_TOPK_MIN_ROWS = 256

_DCP_CUTEDSL_MOD = "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl"


def _load_dcp_cutedsl():
    mod = sys.modules.get(_DCP_CUTEDSL_MOD)
    if mod is None:
        mod = importlib.import_module(_DCP_CUTEDSL_MOD)
    return mod


def _dcp_topk_score_bits(logits_dtype: torch.dtype) -> int:
    return 16 if logits_dtype == torch.bfloat16 else 32


def _dcp_topk_id_bits(num_positions: int | None) -> int:
    if num_positions is None:
        return 32
    return max(1, min(32, (num_positions - 1).bit_length()))


def _assert_cutedsl_dcp_merge_supported(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    k: int,
) -> None:
    # The DCP merge only supports the CuteDSL path (Triton pack kernel + CuteDSL
    # stable-topk selector); there is no PyTorch fallback. The first cut targets
    # Blackwell/Hopper with index_topk in (512, 1024, 2048) (the selector's radix
    # sizing); the Triton pack itself has no shape/topk constraints.
    if not has_cutedsl():
        raise RuntimeError(
            "DCP sparse-indexer merge requires CuteDSL; install it or disable DCP."
        )
    if logits.device.type != "cuda":
        raise RuntimeError("DCP sparse-indexer merge requires CUDA tensors.")
    if logits.dtype != torch.float32 or topk_indices.dtype != torch.int32:
        raise RuntimeError(
            "DCP sparse-indexer merge requires fp32 logits and int32 indices."
        )
    if k not in (512, 1024, 2048):
        raise RuntimeError(
            f"DCP sparse-indexer merge requires index_topk in (512, 1024, 2048); "
            f"got {k}."
        )


@dataclass(frozen=True, slots=True)
class DcpTopkAggregator:
    """Exact candidate aggregation for one DCP topology."""

    rank: int
    world_size: int
    interleave: int
    direct_max_rows: int = 0

    def merge(
        self,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_tokens: int,
        row_starts: torch.Tensor | None = None,
        logits_dtype: torch.dtype = torch.float32,
        num_positions: int | None = None,
        ordered: bool = False,
        wire_num_positions: int | None = None,
    ) -> None:
        """Replace local candidates with global IDs, preserving the score key.

        The static position bound keys the selector; the per-chunk wire bound
        chooses the lossless winning-ID codec. Ordered output sorts IDs descending.
        """
        dcp_rank, dcp_world_size, cp_interleave = (
            self.rank,
            self.world_size,
            self.interleave,
        )
        direct_max_rows = self.direct_max_rows
        if dcp_world_size <= 1:
            return
        if logits.shape[0] != topk_indices.shape[0]:
            raise ValueError(
                "DCP sparse-indexer merge requires matching row counts: "
                f"logits has {logits.shape[0]} rows, "
                f"topk_indices has {topk_indices.shape[0]} rows."
            )
        if row_starts is not None and row_starts.shape[0] != topk_indices.shape[0]:
            raise ValueError(
                "DCP sparse-indexer merge requires row_starts length "
                f"({row_starts.shape[0]}) to match topk_indices rows "
                f"({topk_indices.shape[0]})."
            )

        if current_platform.is_rocm():
            from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
                pack_dcp_candidates,
                select_dcp_candidates,
            )

            packed = pack_dcp_candidates(
                logits,
                topk_indices,
                dcp_rank,
                dcp_world_size,
                cp_interleave,
                row_starts,
            )
            gathered = get_dcp_group().all_gather(packed, dim=1)
            select_dcp_candidates(gathered, topk_indices)
            return

        # CuteDSL-only path (no PyTorch fallback): Triton-pack each rank's
        # candidates on-device, exchange, then run the CuteDSL stable-topk selector.
        _assert_cutedsl_dcp_merge_supported(logits, topk_indices, topk_tokens)

        score_bits = _dcp_topk_score_bits(logits_dtype)
        id_bits = _dcp_topk_id_bits(num_positions)
        dcp_group = get_dcp_group()
        if 0 < topk_indices.shape[0] <= direct_max_rows:
            workspace = _get_direct_dcp_topk_workspace(
                topk_indices.device,
                direct_max_rows,
                topk_tokens,
                dcp_group=dcp_group,
            )
            assert workspace is not None
            workspace.merge(
                logits, topk_indices, cp_interleave, row_starts, score_bits, id_bits
            )
        elif (
            topk_indices.shape[0] >= _SHARDED_DCP_TOPK_MIN_ROWS
            and not in_cudagraph_capture_or_warmup()
        ):
            dcp_cutedsl = _load_dcp_cutedsl()
            _merge_dcp_topk_sharded(
                logits,
                topk_indices,
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_interleave,
                row_starts,
                score_bits,
                id_bits,
                num_positions if wire_num_positions is None else wire_num_positions,
                dcp_cutedsl.pack_dcp_topk_candidates_cutedsl,
                dcp_cutedsl.stable_topk_from_gathered_candidates_cutedsl,
                dcp_group=dcp_group,
            )
        else:
            dcp_cutedsl = _load_dcp_cutedsl()
            packed = torch.empty(
                (*topk_indices.shape, 2),
                dtype=torch.float32,
                device=topk_indices.device,
            )
            dcp_cutedsl.pack_dcp_topk_candidates_cutedsl(
                logits,
                topk_indices,
                packed,
                dcp_rank,
                dcp_world_size,
                cp_interleave,
                row_starts,
            )
            # Gather along dim 0 and let the selector read the rank-major
            # [world_size, rows, topk, 2] result: a dim-1 gather would reorder it into
            # [rows, world_size * topk, 2] with a full extra copy.
            gathered = dbo_comm_handoff(dcp_group.all_gather, packed, dim=0)
            dcp_cutedsl.stable_topk_from_gathered_candidates_cutedsl(
                gathered.view(dcp_world_size, *packed.shape),
                topk_tokens,
                out=topk_indices,
                score_bits=score_bits,
                id_bits=id_bits,
            )

        if ordered:
            # The stable key fixes membership; atomic writers can permute the slots.
            # Descending IDs keep the -1 padding at the end.
            topk_indices.copy_(topk_indices.sort(dim=-1, descending=True).values)
