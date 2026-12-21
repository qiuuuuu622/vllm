# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-context KV gathering and query-sharded prefill scoring."""

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed import (
    get_dcp_group,
)
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
    DCP_INDEXER_GATHER_ROW_GROUP,
    deinterleave_indexer_kv,
    get_indexer_dcp_gather_workspace,
    indexer_kv_row_layout,
    pack_local_indexer_kv,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    all_gather_topk_indices,
    dcp_all_gather_into,
)
from vllm.model_executor.layers.sparse_indexer.scorer import IndexerScorer
from vllm.utils.deep_gemm import (
    mqa_logits_use_mx_scales,
)
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_yield_count,
)


def dcp_gather_kv_rows(
    local_padded: torch.Tensor,
    deinterleave_idx: torch.Tensor,
    gathered_buf: torch.Tensor,
    out_buf: torch.Tensor,
) -> torch.Tensor:
    """All-gather this rank's KV shard and return it in global token order."""
    dcp_group = get_dcp_group()
    gathered = gathered_buf[: dcp_group.world_size * local_padded.shape[0]]
    local_contig = local_padded.contiguous()
    if callable(getattr(dcp_group, "all_gather_into", None)):
        dcp_group.all_gather_into(gathered, local_contig)
    else:
        dist.all_gather_single(gathered, local_contig, group=dcp_group.device_group)
    return torch.index_select(
        gathered, 0, deinterleave_idx, out=out_buf[: deinterleave_idx.shape[0]]
    )


def _run_dcp_kv_gathered_prefill_chunk(
    *,
    chunk,
    kv_cache: torch.Tensor,
    k_quant_full: torch.Tensor,
    k_scale_full: torch.Tensor,
    q_slice: torch.Tensor,
    q_scale_slice: torch.Tensor | None,
    weights_slice: torch.Tensor,
    topk_indices: torch.Tensor,
    quant_block_size: int,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    use_fp4_cache: bool,
    dcp_world_size: int,
    topk_backend: str,
    logits_dtype: torch.dtype,
    k_gathered_at: int | None,
    q_is_local: bool = False,
) -> int | None:
    """Pure-prefill DCP 2a-shard: Indexer KV AG + M/W sharded compute + u20 AG.

    When `q_is_local=True`, `q_slice`, `q_scale_slice`, and `weights_slice`
    already hold only this rank's `[local_q_start:local_q_end]` rows; chunk
    row count comes from `chunk.token_end - chunk.token_start` so a rank with
    `local_m == 0` still participates in the DCP collectives.
    """
    kv_gather = chunk.dcp_kv_gather
    assert kv_gather is not None
    local_m = kv_gather.local_q_end - kv_gather.local_q_start
    if q_is_local:
        num_rows = chunk.token_end - chunk.token_start
        assert q_slice.shape[0] == local_m
        assert weights_slice.shape[0] == local_m
        if q_scale_slice is not None:
            assert q_scale_slice.shape[0] == local_m
    else:
        num_rows = q_slice.shape[0]
    if chunk.total_seq_lens == 0 or num_rows == 0:
        topk_indices.fill_(-1)
        return k_gathered_at

    dcp_group = get_dcp_group()
    val_bytes, scale_bytes, row_bytes = indexer_kv_row_layout(
        head_dim, quant_block_size, use_fp4_cache
    )
    k_quant = k_quant_full[: chunk.total_seq_lens]
    k_scale = k_scale_full[: chunk.total_seq_lens]

    if not chunk.skip_kv_gather or k_gathered_at != dbo_yield_count():
        ws = get_indexer_dcp_gather_workspace(
            dcp_group,
            kv_gather.shard_rows,
            row_bytes,
            2 if dbo_enabled() else 1,
            q_slice.device,
        )
        shard, gathered = ws.get_slot(dbo_current_ubatch_id(), kv_gather.shard_rows)
        assert chunk.local_cu_seq_lens is not None
        pack_local_indexer_kv(
            kv_cache,
            shard,
            chunk.block_table,
            chunk.local_cu_seq_lens,
            kv_gather.shard_req_starts,
            kv_gather.num_shard_rows,
            val_bytes,
            scale_bytes,
        )
        wire_rows = kv_gather.shard_rows // DCP_INDEXER_GATHER_ROW_GROUP
        wire_cols = row_bytes * DCP_INDEXER_GATHER_ROW_GROUP
        shard_wire = shard.view(wire_rows, wire_cols)
        gathered_wire = gathered.view(dcp_world_size * wire_rows, wire_cols)
        dcp_all_gather_into(dcp_group, gathered_wire, shard_wire, use_handoff=True)
        deinterleave_indexer_kv(
            gathered,
            k_quant,
            k_scale,
            chunk.cu_seq_lens,
            kv_gather.shard_req_starts,
            chunk.total_seq_lens,
            kv_gather.shard_rows,
            dcp_world_size,
            kv_gather.cp_interleave,
            val_bytes,
            scale_bytes,
        )
        k_gathered_at = dbo_yield_count()

    local_topk = torch.empty(
        (kv_gather.shard_q_rows, topk_tokens),
        dtype=torch.int32,
        device=q_slice.device,
    )
    if local_m < kv_gather.shard_q_rows:
        local_topk[local_m:].fill_(-1)

    max_global_k = chunk.max_global_seqlen_k or chunk.max_seqlen_k
    use_mx_scales = not use_fp4_cache and mqa_logits_use_mx_scales()
    scorer = IndexerScorer.for_gathered_prefill(
        num_rows,
        max_global_k,
        topk_backend,
        num_heads=q_slice.shape[1],
        head_dim=head_dim,
        topk=topk_tokens,
        use_mx_scales=use_mx_scales,
        use_fp4_cache=use_fp4_cache,
        has_ragged_bounds=(
            kv_gather.local_cu_seqlens_q is not None
            and kv_gather.local_q_causal_offsets is not None
        ),
    )

    pending_mla = None
    if (
        envs.VLLM_SM120_DSA_OVERLAP_MLA_KV_GATHER
        and scorer is IndexerScorer.DEEP_GEMM
        and num_rows >= dcp_world_size
    ):
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
            get_active_pending_mla_kv_gather,
        )

        cand = get_active_pending_mla_kv_gather()
        if cand is not None and not cand.started:
            cand.start()
            pending_mla = cand

    if local_m > 0:
        if q_is_local:
            q_local = q_slice
            q_scale_local = q_scale_slice
            weights_local = weights_slice
        else:
            q_local = q_slice[kv_gather.local_q_start : kv_gather.local_q_end]
            q_scale_local = (
                q_scale_slice[kv_gather.local_q_start : kv_gather.local_q_end]
                if q_scale_slice is not None
                else None
            )
            weights_local = weights_slice[
                kv_gather.local_q_start : kv_gather.local_q_end
            ]
        local_topk_valid = local_topk[:local_m]

        if use_fp4_cache:
            q_local_cast = q_local.view(torch.int8)
            k_quant_cast = k_quant.view(torch.int8)
            k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
        else:
            q_local_cast = q_local
            k_quant_cast = k_quant
            k_scale_cast = k_scale.view(
                torch.int32 if use_mx_scales else torch.float32
            ).squeeze(-1)

        try:
            scorer.score_gathered_prefill(
                q_local_cast,
                q_scale_local,
                k_quant_cast,
                k_scale_cast,
                weights_local,
                local_topk_valid,
                chunk,
                kv_gather,
                topk_backend,
                logits_dtype,
                use_fp4_cache,
            )
        finally:
            if pending_mla is not None:
                pending_mla.join()
    elif pending_mla is not None:
        pending_mla.join()

    wire_positions = max(1, min(max_model_len, max_global_k))
    all_gather_topk_indices(
        local_topk,
        topk_indices,
        wire_positions,
        dcp_group,
        use_handoff=True,
    )
    return k_gathered_at
