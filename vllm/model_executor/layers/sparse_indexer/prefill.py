# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill scoring over metadata-selected KV and query layouts."""

from typing import TYPE_CHECKING, cast

import torch

from vllm import _custom_ops as ops
from vllm.forward_context import ForwardContext, in_cudagraph_capture_or_warmup
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask as _apply_candidate_mask,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks as _select_candidate_blocks,
)
from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import (
    fused_mqa_topk_chunk,
    fused_mqa_topk_key_scales,
    fused_mqa_topk_prefill,
)
from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    _gather_workspace_shapes,
    as_fp32_logits,
)
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    sm120_dsa_indexer_prefill,
    use_sm120_dsa_indexer,
)
from vllm.model_executor.layers.indexer_topk import (
    deep_select_topk,
    get_indexer_topk,
)
from vllm.model_executor.layers.sparse_indexer.batch import (
    dcp_shardq_context,
)
from vllm.model_executor.layers.sparse_indexer.dcp_aggregate import (
    DcpTopkAggregator,
)
from vllm.model_executor.layers.sparse_indexer.prefill_gather import (
    _run_dcp_kv_gathered_prefill_chunk,
    dcp_gather_kv_rows,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    dense_logits_rows,
)
from vllm.v1.worker.ubatching import (
    dbo_enabled,
    dbo_wait_comm_stream,
    dbo_yield_count,
)
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )


def run_prefill(
    attn_metadata_narrowed: DeepseekV32IndexerMetadata,
    forward_context: ForwardContext,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    *,
    head_dim: int,
    quant_block_size: int,
    topk_tokens: int,
    max_model_len: int,
    use_fp4_cache: bool,
    dcp_rank: int,
    dcp_world_size: int,
    cp_kv_cache_interleave_size: int,
    dcp_direct_topk_max_rows: int,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    topk_backend: str,
    logits_dtype: torch.dtype,
    fused_mqa_topk: bool,
    compress_ratio: int = 1,
) -> None:
    """Score prefill chunks with their metadata-selected KV and query layouts."""
    attn_metadata = forward_context.attn_metadata
    assert isinstance(attn_metadata, dict)
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
    fp8_dtype = current_platform.fp8_dtype()
    prefill_metadata = attn_metadata_narrowed.prefill
    assert prefill_metadata is not None
    prefill_chunks = prefill_metadata.chunks
    prefill_kv_cache = kv_cache
    prefill_dcp_world_size = dcp_world_size
    indices = prefill_metadata.shardq_gather_indices
    if dcp_world_size > 1 and (
        dcp_shardq := dcp_shardq_context(forward_context, k_cache_prefix)
    ):
        # A DCP ShardQ step scores its prefill tokens over a gathered copy
        # of their keys, as a non-DCP ShardQ step does: no top-k merge
        # across ranks. Its decode tokens keep the DCP decode path.
        mla_layer_name, gathered_context = dcp_shardq
        assert num_decode_tokens == gathered_context.num_decode_tokens
        prefill_kv_cache = gathered_context.gather(
            forward_context.no_compile_layers[mla_layer_name].kv_cache,
            cast("SparseMLACommonMetadata", attn_metadata[mla_layer_name]).block_table,
            kv_cache,
            attn_metadata_narrowed.block_table,
        )
        prefill_chunks = gathered_context.indexer_chunks
        prefill_dcp_world_size = 1
        indices = gathered_context.gather_indices

    # Get the shared workspace buffers once, sized for this batch's largest
    # chunk rather than the profiled bound (total_seq_lens), so the scratch
    # stays at the workspace head and leaves retained tail spans intact.
    # Layout switches between FP8 (head_dim bytes + 4-byte fp32 scale) and
    # MXFP4 (head_dim/2 bytes packed + head_dim/MXFP4_BLOCK_SIZE ue8m0
    # scales) based on use_fp4_cache.
    workspace_manager = current_workspace_manager()
    k_buf_rows = max(
        c.total_seq_lens
        if (
            c.dcp_kv_gather is not None
            and prefill_dcp_world_size > 1
            and c.pcp_deinterleave_idx is None
            and candidate_blocks is None
        )
        else c.max_local_total_seq_lens
        for c in prefill_chunks
    )
    values_spec, scales_spec = _gather_workspace_shapes(
        k_buf_rows,
        head_dim,
        fp8_dtype,
        use_fp4_cache,
    )
    # PCP + DCP needs two more pairs: the rank-major all-gather destination
    # and the de-interleaved result.
    pcp_chunks = [
        (c, c.pcp_deinterleave_idx)
        for c in prefill_chunks
        if c.pcp_deinterleave_idx is not None
    ]
    gather_specs: list[tuple[tuple[int, int], torch.dtype]] = []
    if pcp_chunks:
        gathered_rows = max(
            dcp_world_size * c.local_total_seq_lens for c, _ in pcp_chunks
        )
        deinterleaved_rows = max(idx.shape[0] for _, idx in pcp_chunks)
        for rows in (gathered_rows, deinterleaved_rows):
            gather_specs.extend(
                _gather_workspace_shapes(rows, head_dim, fp8_dtype, use_fp4_cache)
            )
    k_quant_full, k_scale_full, *gather_bufs = workspace_manager.get_simultaneous(
        values_spec,
        scales_spec,
        *gather_specs,
    )
    # Under ShardQ the chunks index the shardq_gather_indices tokens. The
    # caller may have computed the query and weights of just those.
    prefill_q, prefill_q_scale, prefill_weights = q_quant, q_scale, weights
    assert indices is None or candidate_blocks is None
    if indices is not None and q_quant.shape[0] != indices.shape[0]:
        prefill_q, prefill_weights = q_quant[indices], weights[indices]
        if q_scale is not None:
            prefill_q_scale = q_scale[indices]
    # A chunk continuing a request reuses the K its first chunk gathered,
    # unless this microbatch yielded since (a DBO hand-off at the DCP
    # merge): the other microbatch gathers into the same workspace.
    sm120_dsa_indexer = use_sm120_dsa_indexer(
        topk_backend,
        num_heads=prefill_q.shape[1],
        head_dim=head_dim,
        topk=topk_tokens,
        full_context=prefill_dcp_world_size == 1 and indices is None,
        use_mx_scales=not use_fp4_cache and mqa_logits_use_mx_scales(),
        use_fp4_cache=use_fp4_cache,
    )
    # Pure-prefill DCP KV-gather callers (e.g. KimiK3DSAIndexer) may compact-
    # project and quantize only this rank's `[local_q_start:local_q_end]` rows
    # concatenated across `prefill_chunks`. Detect that strictly when every
    # chunk enters `_run_dcp_kv_gathered_prefill_chunk` and the row count
    # matches the exact sum of local_q spans (strictly < full_chunk_end).
    compact_dcp_kv_gather = False
    if (
        indices is None
        and prefill_dcp_world_size > 1
        and candidate_blocks is None
        and not in_cudagraph_capture_or_warmup()
        and prefill_chunks
        and all(
            c.dcp_kv_gather is not None and c.pcp_deinterleave_idx is None
            for c in prefill_chunks
        )
    ):
        full_chunk_end = max(c.token_end for c in prefill_chunks)
        total_local_q = sum(
            c.dcp_kv_gather.local_q_end - c.dcp_kv_gather.local_q_start
            for c in prefill_chunks
            if c.dcp_kv_gather is not None
        )
        if (
            total_local_q < full_chunk_end
            and prefill_q.shape[0] == total_local_q
            and prefill_weights.shape[0] == total_local_q
            and (prefill_q_scale is None or prefill_q_scale.shape[0] == total_local_q)
        ):
            compact_dcp_kv_gather = True

    # Track global (DCP KV-gathered) and rank-local K workspace occupancy
    # separately so a tail sub-chunk falling back from `dcp_kv_gather` to local
    # scoring (e.g. <256 rows with `skip_kv_gather=True` and DBO disabled)
    # never reuses global K rows with rank-local `cu_seqlen_ks/ke`.
    k_gathered_global_at: int | None = None
    k_gathered_local_at: int | None = None
    compact_q_offset = 0

    def _ensure_local_k_gathered(
        chunk,
        k_quant_buf: torch.Tensor,
        k_scale_buf: torch.Tensor,
        *,
        force: bool,
    ) -> None:
        nonlocal k_gathered_local_at, k_gathered_global_at
        if chunk.local_total_seq_lens > 0 and (
            force or k_gathered_local_at != dbo_yield_count()
        ):
            ops.cp_gather_indexer_k_quant_cache(
                prefill_kv_cache,
                k_quant_buf,
                k_scale_buf,
                chunk.block_table,
                chunk.local_cu_seq_lens,
            )
            k_gathered_local_at = dbo_yield_count()
            k_gathered_global_at = None

    for chunk in prefill_chunks:
        row_start, row_end = chunk.token_start, chunk.token_end
        if (
            chunk.dcp_kv_gather is not None
            and prefill_dcp_world_size > 1
            and chunk.pcp_deinterleave_idx is None
            and candidate_blocks is None
            and not in_cudagraph_capture_or_warmup()
        ):
            if compact_dcp_kv_gather:
                local_m = (
                    chunk.dcp_kv_gather.local_q_end - chunk.dcp_kv_gather.local_q_start
                )
                q_arg = prefill_q[compact_q_offset : compact_q_offset + local_m]
                q_scale_arg = (
                    prefill_q_scale[compact_q_offset : compact_q_offset + local_m]
                    if prefill_q_scale is not None
                    else None
                )
                weights_arg = prefill_weights[
                    compact_q_offset : compact_q_offset + local_m
                ]
                compact_q_offset += local_m
            else:
                q_arg = prefill_q[row_start:row_end]
                q_scale_arg = (
                    prefill_q_scale[row_start:row_end]
                    if prefill_q_scale is not None
                    else None
                )
                weights_arg = prefill_weights[row_start:row_end]
            k_gathered_global_at = _run_dcp_kv_gathered_prefill_chunk(
                chunk=chunk,
                kv_cache=prefill_kv_cache,
                k_quant_full=k_quant_full,
                k_scale_full=k_scale_full,
                q_slice=q_arg,
                q_scale_slice=q_scale_arg,
                weights_slice=weights_arg,
                topk_indices=topk_indices_buffer[row_start:row_end, :topk_tokens],
                quant_block_size=quant_block_size,
                topk_tokens=topk_tokens,
                head_dim=head_dim,
                max_model_len=max_model_len,
                use_fp4_cache=use_fp4_cache,
                dcp_world_size=prefill_dcp_world_size,
                topk_backend=topk_backend,
                logits_dtype=logits_dtype,
                k_gathered_at=k_gathered_global_at,
                q_is_local=compact_dcp_kv_gather,
            )
            if k_gathered_global_at is not None:
                k_gathered_local_at = None
            continue

        cu_seqlen_ks = chunk.cu_seqlen_ks
        cu_seqlen_ke = chunk.cu_seqlen_ke
        assert chunk.local_cu_seq_lens is not None
        k_quant = k_quant_full[: chunk.max_local_total_seq_lens]
        k_scale = k_scale_full[: chunk.max_local_total_seq_lens]
        _ensure_local_k_gathered(
            chunk, k_quant, k_scale, force=not chunk.skip_kv_gather
        )

        # PCP + DCP KV all-gather.
        deinterleave_idx = chunk.pcp_deinterleave_idx
        if deinterleave_idx is not None:
            # local_total_seq_lens is the PCP-padded extent here, so every
            # rank contributes an identically shaped shard.
            gathered_values, gathered_scales, out_values, out_scales = gather_bufs
            shard = k_quant[: chunk.local_total_seq_lens]
            k_quant = dcp_gather_kv_rows(
                shard, deinterleave_idx, gathered_values, out_values
            )
            k_scale = dcp_gather_kv_rows(
                k_scale[: chunk.local_total_seq_lens],
                deinterleave_idx,
                gathered_scales,
                out_scales,
            )

        q_slice = prefill_q[row_start:row_end]
        q_scale_slice = (
            prefill_q_scale[row_start:row_end] if prefill_q_scale is not None else None
        )
        topk_indices = topk_indices_buffer[row_start:row_end, :topk_tokens]

        # Rows per dense logits call under the logits budget (rank-invariant
        # under pure DCP because `chunk.max_seqlen_k` is the global max over
        # per-rank local lengths).
        dense_rows = dense_logits_rows(chunk.max_seqlen_k)
        # Under the PCP path the top-k already ran over the whole context.
        # chunk.max_global_seqlen_k is the rank-invariant global max compressed
        # seqlen for this chunk (falling back to chunk.max_seqlen_k for
        # synthetic chunks), so pass it for u16/u20 wire selection while
        # keeping num_positions=max_model_len static for the selector
        # CompileKey.
        needs_dcp_merge = deinterleave_idx is None and prefill_dcp_world_size > 1
        dcp_aggregator = (
            DcpTopkAggregator(
                dcp_rank,
                prefill_dcp_world_size,
                cp_kv_cache_interleave_size,
                direct_max_rows=dcp_direct_topk_max_rows,
            )
            if needs_dcp_merge
            else None
        )
        wire_max_seqlen = chunk.max_global_seqlen_k or chunk.max_seqlen_k
        wire_num_positions = max(1, min(max_model_len, wire_max_seqlen))
        ordered_dcp = (
            get_indexer_topk(topk_backend).uses_deterministic_topk(topk_tokens)
            if needs_dcp_merge
            else False
        )
        if chunk.local_total_seq_lens == 0 or q_slice.shape[0] == 0:
            topk_indices.fill_(-1)
            if candidate_blocks is not None and candidate_write:
                candidate_blocks[row_start:row_end].fill_(-1)
            if dcp_aggregator is not None and q_slice.shape[0] > 0:
                # Mirror the dense_rows sub-window schedule so a rank with 0
                # local keys executes the exact same merge collectives as peers
                # scoring the dense logits loop.
                for sub in range(0, q_slice.shape[0], dense_rows):
                    rows = slice(sub, min(sub + dense_rows, q_slice.shape[0]))
                    empty_logits = q_slice.new_empty(
                        (rows.stop - rows.start, 0), dtype=torch.float32
                    )
                    dcp_aggregator.merge(
                        empty_logits,
                        topk_indices[rows],
                        topk_tokens,
                        row_starts=None,
                        logits_dtype=logits_dtype,
                        num_positions=max_model_len,
                        ordered=ordered_dcp,
                        wire_num_positions=wire_num_positions,
                    )
        elif (
            sm120_dsa_indexer
            and chunk.cu_seqlens_q is not None
            and chunk.q_causal_offsets is not None
            and deinterleave_idx is None
        ):
            assert dcp_aggregator is None
            if dbo_enabled():
                # Cooperative SM120 indexer kernels need all SMs; drain DMA's
                # communication work before launching.
                dbo_wait_comm_stream()
            if use_fp4_cache:
                assert q_scale_slice is not None
                q_slice_cast = q_slice.view(torch.int8)
                k_quant_cast = k_quant.view(torch.int8)
                k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
                q_scale_sm120: torch.Tensor | None = (
                    q_scale_slice.contiguous()
                    .view(torch.int32)
                    .reshape(q_slice.shape[0], q_slice.shape[1])
                )
            else:
                q_slice_cast = q_slice
                k_quant_cast = k_quant
                k_scale_cast = k_scale.view(torch.float32).squeeze(-1)
                q_scale_sm120 = None
            chunk_candidates = (
                candidate_blocks[row_start:row_end]
                if candidate_blocks is not None
                else None
            )
            cand_out: torch.Tensor | None = None
            cand_in: torch.Tensor | None = None
            if chunk_candidates is not None:
                if candidate_write:
                    cand_out = (
                        chunk_candidates
                        if chunk_candidates.is_contiguous()
                        else torch.empty_like(chunk_candidates)
                    )
                else:
                    cand_in = chunk_candidates
            topk_out = (
                topk_indices
                if topk_indices.is_contiguous()
                else torch.empty_like(topk_indices)
            )
            sm120_dsa_indexer_prefill(
                q_slice_cast,
                k_quant_cast,
                k_scale_cast,
                prefill_weights[row_start:row_end],
                chunk.cu_seqlens_q,
                chunk.cu_seq_lens,
                chunk.q_causal_offsets,
                compress_ratio,
                chunk.max_seqlen_k,
                topk_out,
                q_scale=q_scale_sm120,
                candidate_blocks=cand_in,
                candidate_out=cand_out,
                candidate_block_size=(
                    candidate_block_size if chunk_candidates is not None else 8
                ),
            )
            if topk_out is not topk_indices:
                topk_indices.copy_(topk_out)
            if (
                cand_out is not None
                and chunk_candidates is not None
                and cand_out is not chunk_candidates
            ):
                chunk_candidates.copy_(cand_out)
        elif (
            fused_mqa_topk
            and dcp_aggregator is None
            and fused_mqa_topk_chunk(
                chunk.max_seqlen_k,
                k_quant.shape[0],
                topk_tokens,
                q_slice.shape[0],
                dense_rows,
            )
        ):
            fused_mqa_topk_prefill(
                q_slice,
                k_quant,
                fused_mqa_topk_key_scales(k_scale),
                prefill_weights[row_start:row_end],
                cu_seqlen_ks,
                cu_seqlen_ke,
                topk_indices,
            )
        else:
            # DeepGEMM scalar-type tags (zero-copy): MXFP4 values → int8
            # (kPackedFP4), scales → int32 squeezed to 1-D kv_sf / 2-D q_sf.
            if use_fp4_cache:
                q_slice_cast = q_slice.view(torch.int8)
                k_quant_cast = k_quant.view(torch.int8)
                k_scale_cast = k_scale.view(torch.int32).squeeze(-1)
            else:
                q_slice_cast = q_slice
                k_quant_cast = k_quant
                k_scale_cast = k_scale.view(
                    torch.int32 if mqa_logits_use_mx_scales() else torch.float32
                ).squeeze(-1)
            # Chunks not bounded by the logits budget (e.g. fused_mqa_topk or
            # dcp_kv_gather fallbacks) split their rows into dense_rows
            # sub-windows. Under pure DCP, merge each sub-window in place before
            # freeing its logits so `logits.shape[0] == topk_indices[rows].shape[0]`
            # always holds; if a DBO hand-off yields during a merge, re-gather
            # rank-local K into the shared workspace before the next window.
            for sub in range(0, q_slice.shape[0], dense_rows):
                if sub and deinterleave_idx is None:
                    _ensure_local_k_gathered(chunk, k_quant, k_scale, force=False)
                rows = slice(sub, min(sub + dense_rows, q_slice.shape[0]))
                tokens = slice(row_start + rows.start, row_start + rows.stop)
                # DeepGEMM returns compressed logits: row i starts at column 0
                # (`sub_row_starts is None`). XPU returns uncompressed logits
                # starting at `cu_seqlen_ks[rows]`.
                sub_row_starts: torch.Tensor | None = None
                use_deep_select = False
                if current_platform.is_xpu():
                    if q_scale_slice is not None:
                        raise RuntimeError("XPU fp8_mqa_logits does not support FP4 Q")
                    logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                        q_slice_cast[rows],
                        k_quant_cast,
                        k_scale_cast,
                        prefill_weights[tokens],
                        cu_seqlen_ks[rows],
                        cu_seqlen_ke[rows],
                    )
                    sub_row_starts = cu_seqlen_ks[rows]
                    row_ends = cu_seqlen_ke[rows]
                else:
                    q_scale_rows, chunk_weights = mqa_logits_mx_inputs(
                        q_slice_cast[rows],
                        q_scale_slice[rows] if q_scale_slice is not None else None,
                        prefill_weights[tokens],
                        logits_dtype,
                    )
                    row_ends = cu_seqlen_ke[rows] - cu_seqlen_ks[rows]
                    logits = fp8_fp4_mqa_logits(
                        (q_slice_cast[rows], q_scale_rows),
                        (k_quant_cast, k_scale_cast),
                        chunk_weights,
                        cu_seqlen_ks[rows],
                        cu_seqlen_ke[rows],
                        chunk.max_seqlen_k,
                        logits_dtype=logits_dtype,
                    )
                    # DeepSelect ranks the bf16 logits in place of their exact
                    # fp32 copy; fp32 logits keep the per-row top-k.
                    use_deep_select = get_indexer_topk(
                        topk_backend
                    ).prefill_takes_bf16_logits(
                        logits, topk_tokens, prefill_dcp_world_size
                    )
                    if not use_deep_select:
                        logits = as_fp32_logits(logits, row_ends)
                if candidate_blocks is not None:
                    # Two-level selection (v4.1): the candidate source
                    # publishes its top blocks; later indexers mask their
                    # scores to them. Both before the row top-k.
                    chunk_candidates = candidate_blocks[tokens]
                    if candidate_write:
                        _select_candidate_blocks(
                            logits,
                            sub_row_starts,
                            row_ends,
                            chunk_candidates.shape[1],
                            candidate_block_size,
                            chunk_candidates,
                        )
                    else:
                        _apply_candidate_mask(
                            logits,
                            sub_row_starts,
                            row_ends,
                            chunk_candidates,
                            candidate_block_size,
                        )
                if use_deep_select:
                    deep_select_topk(
                        logits,
                        topk_tokens,
                        end=row_ends,
                        output_idx=topk_indices[rows],
                        mask_out_of_range=True,
                    )
                else:
                    get_indexer_topk(topk_backend).forward_prefill(
                        logits,
                        sub_row_starts,
                        row_ends,
                        topk_indices[rows],
                        topk_tokens,
                    )
                if dcp_aggregator is not None:
                    dcp_aggregator.merge(
                        logits,
                        topk_indices[rows],
                        topk_tokens,
                        row_starts=sub_row_starts,
                        logits_dtype=logits_dtype,
                        num_positions=max_model_len,
                        ordered=ordered_dcp,
                        wire_num_positions=wire_num_positions,
                    )
                # Startup reserves logits for one window at a time.
                del logits
