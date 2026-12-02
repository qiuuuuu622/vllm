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
from vllm.model_executor.kernels.attention.dsa.dcp_topk_plan import (
    _SHARDED_DCP_TOPK_MIN_ROWS,
    dcp_topk_compact_max_positions,
    dcp_topk_compact_wire_spec,
)
from vllm.model_executor.layers.sparse_indexer.dcp_exchange import (
    _merge_dcp_topk_sharded,
    _rh_fits_slot_bytes,
)
from vllm.model_executor.layers.sparse_indexer.dcp_workspace import (
    _get_direct_dcp_topk_workspace,
    _lookup_pcie_sharded_dcp_topk_workspace,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.worker.ubatching import (
    dbo_comm_handoff,
    dbo_current_ubatch_id,
)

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
        owner_filtered: bool = False,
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
        compact_spec = dcp_topk_compact_wire_spec(
            num_positions, dcp_world_size, cp_interleave, logits_dtype
        )
        u16_wire_positions = (
            num_positions if wire_num_positions is None else wire_num_positions
        )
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
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm.distributed.device_communicators.pcie_dma_pairwise import (
                get_pcie_dma_pairwise_exchange,
            )

            dcp_cutedsl = _load_dcp_cutedsl()
            select_pair_fn = getattr(
                dcp_cutedsl, "stable_topk_from_pair_candidates_cutedsl", None
            )
            pairwise_exchange = (
                get_pcie_dma_pairwise_exchange(
                    dcp_group,
                    topk_indices.device,
                    channel_id=dbo_current_ubatch_id(),
                )
                if select_pair_fn is not None
                else None
            )
            sharded_compact_spec = compact_spec
            if pairwise_exchange is not None:
                bits = dcp_world_size.bit_length() - 1
                rh_max_positions = dcp_topk_compact_max_positions(
                    dcp_world_size, cp_interleave, extra_rank_bits=bits - 1
                )
                if (
                    u16_wire_positions is not None
                    and rh_max_positions > 0
                    and u16_wire_positions <= rh_max_positions
                ):
                    rh_positions = (
                        min(num_positions, rh_max_positions)
                        if num_positions is not None
                        else rh_max_positions
                    )
                    rh_compact_spec = dcp_topk_compact_wire_spec(
                        rh_positions,
                        dcp_world_size,
                        cp_interleave,
                        logits_dtype,
                        extra_rank_bits=bits - 1,
                    )
                else:
                    rh_compact_spec = None
                if compact_spec is not None and rh_compact_spec is None:
                    # Keep 4-byte flat all-to-all instead of downgrading to 8-byte RH.
                    pairwise_exchange = None
                elif _rh_fits_slot_bytes(
                    topk_indices.shape[0],
                    topk_tokens,
                    dcp_world_size,
                    rh_compact_spec,
                    pairwise_exchange.slot_bytes,
                ):
                    sharded_compact_spec = rh_compact_spec
                else:
                    pairwise_exchange = None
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
                u16_wire_positions,
                (
                    dcp_cutedsl.pack_dcp_topk_candidates_compact_cutedsl
                    if sharded_compact_spec is not None
                    else dcp_cutedsl.pack_dcp_topk_candidates_cutedsl
                ),
                dcp_cutedsl.stable_topk_from_gathered_candidates_cutedsl,
                compact_spec=sharded_compact_spec,
                select_pair_fn=select_pair_fn,
                pairwise_exchange=pairwise_exchange,
                dcp_group=dcp_group,
            )
        elif (
            pcie_ws := _lookup_pcie_sharded_dcp_topk_workspace(
                topk_tokens,
                compact_spec is not None,
                dcp_group=dcp_group,
            )
        ) is not None and pcie_ws.should_use(topk_indices.shape[0]):
            dbo_comm_handoff(
                pcie_ws.merge,
                logits,
                topk_indices,
                cp_interleave,
                row_starts,
                score_bits,
                id_bits,
                wire_score_bits=(
                    compact_spec.wire_score_bits if compact_spec is not None else 0
                ),
                local_id_bits=(
                    compact_spec.local_id_bits if compact_spec is not None else 0
                ),
                owner_filtered=owner_filtered,
            )
        elif compact_spec is not None:
            dcp_cutedsl = _load_dcp_cutedsl()
            packed = torch.empty(
                topk_indices.shape,
                dtype=torch.int32,
                device=topk_indices.device,
            )
            dcp_cutedsl.pack_dcp_topk_candidates_compact_cutedsl(
                logits,
                topk_indices,
                packed,
                wire_score_bits=compact_spec.wire_score_bits,
                local_id_bits=compact_spec.local_id_bits,
                row_starts=row_starts,
            )
            # View as [rows, topk * 2] BF16 so FlashInfer PCIe IPC (4096 BF16 wide,
            # <=512 KiB/rank up to 64 rows at topk=2048), PcieDmaRing, and PyNccl
            # transfer 4B/candidate verbatim along dim 0.
            gathered_wire = dbo_comm_handoff(
                dcp_group.all_gather, packed.view(torch.bfloat16), dim=0
            )
            dcp_cutedsl.stable_topk_from_gathered_candidates_cutedsl(
                gathered_wire.view(torch.int32).view(dcp_world_size, *packed.shape),
                topk_tokens,
                out=topk_indices,
                score_bits=compact_spec.wire_score_bits,
                id_bits=id_bits,
                local_id_bits=compact_spec.local_id_bits,
                cp_interleave=cp_interleave,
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
