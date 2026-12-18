# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scoring backend preferences and cooperative-launch synchronization."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import torch

from vllm.model_executor.kernels.attention.dsa.indexer_layout import as_fp32_logits
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    can_use_sm120_dcp_kv_gather,
    sm120_dsa_indexer_prefill,
)
from vllm.model_executor.layers.indexer_topk import deep_select_topk, get_indexer_topk
from vllm.utils.deep_gemm import fp8_fp4_mqa_logits, mqa_logits_mx_inputs
from vllm.v1.attention.backends.mla.indexer import dense_logits_rows
from vllm.v1.worker.ubatching import dbo_wait_comm_stream

if TYPE_CHECKING:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
        DCPIndexerKVGatherMetadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
    )


@dataclass(frozen=True, slots=True)
class ScorerCapabilities:
    """Preferred workload envelope and launch synchronization contract."""

    max_query_rows: int | None = None
    max_kv_rows: int | None = None
    requires_comm_barrier_under_dbo: bool = False

    def prefers(self, query_rows: int, kv_rows: int) -> bool:
        return (self.max_query_rows is None or query_rows <= self.max_query_rows) and (
            self.max_kv_rows is None or kv_rows <= self.max_kv_rows
        )


class IndexerScorer(Enum):
    DEEP_GEMM = auto()
    SM120 = auto()

    @property
    def capabilities(self) -> ScorerCapabilities:
        return _CAPABILITIES[self]

    @classmethod
    def for_gathered_prefill(
        cls,
        num_query_rows: int,
        max_global_seqlen_k: int,
        topk_backend: str,
        *,
        num_heads: int,
        head_dim: int,
        topk: int,
        use_mx_scales: bool = False,
        use_fp4_cache: bool = False,
        has_ragged_bounds: bool = True,
    ) -> "IndexerScorer":
        if (
            has_ragged_bounds
            and (
                topk_backend == "flashinfer_sm120"
                or not cls.DEEP_GEMM.capabilities.prefers(
                    num_query_rows, max_global_seqlen_k
                )
            )
            and can_use_sm120_dcp_kv_gather(
                topk_backend,
                num_heads=num_heads,
                head_dim=head_dim,
                topk=topk,
                use_mx_scales=use_mx_scales,
                use_fp4_cache=use_fp4_cache,
            )
        ):
            return cls.SM120
        return cls.DEEP_GEMM

    def score_gathered_prefill(
        self,
        q_local_cast: torch.Tensor,
        q_scale_local: torch.Tensor | None,
        k_quant_cast: torch.Tensor,
        k_scale_cast: torch.Tensor,
        weights_local: torch.Tensor,
        local_topk_valid: torch.Tensor,
        chunk: "DeepseekV32IndexerPrefillChunkMetadata",
        kv_gather: "DCPIndexerKVGatherMetadata",
        topk_backend: str,
        logits_dtype: torch.dtype,
        use_fp4_cache: bool,
    ) -> None:
        local_m, topk_tokens = local_topk_valid.shape
        max_global_k = chunk.max_global_seqlen_k or chunk.max_seqlen_k
        if self.capabilities.requires_comm_barrier_under_dbo:
            # Cooperative kernels need all SMs; drain DMA's communication work.
            dbo_wait_comm_stream()
        if self is IndexerScorer.SM120:
            q_scale_sm120 = (
                q_scale_local.contiguous()
                .view(torch.int32)
                .reshape(local_m, q_local_cast.shape[1])
                if use_fp4_cache and q_scale_local is not None
                else None
            )
            assert kv_gather.local_cu_seqlens_q is not None
            assert kv_gather.local_q_causal_offsets is not None
            sm120_dsa_indexer_prefill(
                q_local_cast,
                k_quant_cast,
                k_scale_cast,
                weights_local,
                kv_gather.local_cu_seqlens_q,
                chunk.cu_seq_lens,
                kv_gather.local_q_causal_offsets,
                kv_gather.compress_ratio,
                max_global_k,
                local_topk_valid,
                q_scale=q_scale_sm120,
            )
        else:
            dense_rows = dense_logits_rows(max_global_k)
            ks_local = kv_gather.local_cu_seqlen_ks
            ke_local = kv_gather.local_cu_seqlen_ke
            for sub in range(0, local_m, dense_rows):
                rows = slice(sub, min(sub + dense_rows, local_m))
                q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                    q_local_cast[rows],
                    q_scale_local[rows] if q_scale_local is not None else None,
                    weights_local[rows],
                    logits_dtype,
                )
                row_ends = ke_local[rows] - ks_local[rows]
                logits = fp8_fp4_mqa_logits(
                    (q_local_cast[rows], q_scale_rows),
                    (k_quant_cast, k_scale_cast),
                    chunk_weights,
                    ks_local[rows],
                    ke_local[rows],
                    max_global_k,
                    logits_dtype=logits_dtype,
                )
                selector = get_indexer_topk(topk_backend)
                if selector.prefill_takes_bf16_logits(logits, topk_tokens, 1):
                    deep_select_topk(
                        logits,
                        topk_tokens,
                        end=row_ends,
                        output_idx=local_topk_valid[rows],
                        mask_out_of_range=True,
                    )
                else:
                    logits = as_fp32_logits(logits, row_ends)
                    selector.forward_prefill(
                        logits,
                        None,
                        row_ends,
                        local_topk_valid[rows],
                        topk_tokens,
                    )
                del logits


_CAPABILITIES = {
    IndexerScorer.DEEP_GEMM: ScorerCapabilities(8191, 96 * 1024),
    IndexerScorer.SM120: ScorerCapabilities(requires_comm_barrier_under_dbo=True),
}
