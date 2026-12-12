# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged decode scoring and deferred DCP aggregation."""

import os
from dataclasses import dataclass

import torch

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask as _apply_candidate_mask,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks as _select_candidate_blocks,
)
from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    as_fp32_logits,
    dcp_decode_logits_width,
    kv_cache_as_quant_view,
)
from vllm.model_executor.kernels.attention.dsa.sparse_decode_sm120 import (
    sparse_decode_topk,
)
from vllm.model_executor.layers.indexer_topk import (
    get_indexer_topk,
)
from vllm.model_executor.layers.sparse_indexer.dcp_aggregate import (
    DcpTopkAggregator,
)
from vllm.model_executor.layers.sparse_indexer.decode_layout import (
    _decode_chunk_ranges,
    _decode_output_rows,
    _unpack_decode_rows,
    _varlen_decode_rows,
)
from vllm.model_executor.layers.sparse_indexer.sm120_decode import (
    _fused_sm120_decode_topk,
    _fused_sm120_indexer,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    mqa_logits_mx_inputs,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton
from vllm.v1.worker.ubatching import (
    dbo_enabled,
    dbo_wait_comm_stream,
)


@eager_break_during_capture
def _decode_topk_tp_split(
    q: tuple[torch.Tensor, torch.Tensor | None],
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk_dst: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    max_seq_len: int,
    logits_dtype: torch.dtype,
    topk_backend: str,
) -> None:
    """Decode logits and top-k with the requests split across TP ranks.

    The indexer and its K cache are replicated over the TP group, so each rank
    scores a contiguous share of the requests and one all-gather assembles
    every row's selection. Rows are scored independently, so the result equals
    every rank scoring every request.
    """
    from vllm.models.common.ops.sequence_parallel import tp_all_gather

    q_values, q_scale = q
    batch_size, next_n = q_values.shape[:2]
    per_rank = cdiv(batch_size, get_tensor_model_parallel_world_size())
    start = min(get_tensor_model_parallel_rank() * per_rank, batch_size)
    end = min(start + per_rank, batch_size)
    local = torch.full(
        (per_rank * next_n, topk_tokens),
        -1,
        dtype=topk_dst.dtype,
        device=q_values.device,
    )
    if end > start:
        local_seq_lens = seq_lens[start:end]
        schedule = get_paged_mqa_logits_metadata(
            local_seq_lens, kv_cache.shape[1], num_compute_units(q_values.device.index)
        )
        logits = fp8_fp4_paged_mqa_logits(
            (q_values[start:end], None if q_scale is None else q_scale[start:end]),
            kv_cache,
            weights[start * next_n : end * next_n],
            local_seq_lens,
            block_table[start:end],
            schedule,
            max_model_len=max_model_len,
            logits_dtype=logits_dtype,
        )
        if not get_indexer_topk(topk_backend).takes_bf16_logits(
            logits, topk_tokens, logits.shape[0]
        ):
            logits = as_fp32_logits(logits, local_seq_lens.view(-1))
        get_indexer_topk(topk_backend)(
            logits,
            local_seq_lens,
            next_n,
            local[: (end - start) * next_n],
            topk_tokens,
            max_seq_len,
        )
    # Every rank before the last non-empty one is full, so the real rows are
    # the gathered prefix.
    topk_dst[: batch_size * next_n, :topk_tokens] = tp_all_gather(local)[
        : batch_size * next_n
    ]


def _fused_sm120_decode_topk_tp_split(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_rows: torch.Tensor,
    topk_tokens: int,
    candidate_rows: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
) -> None:
    """CUDA-graph-safe TP request-sharded SM120 fused decode top-k.

    Each TP rank scores its contiguous `[start:end]` slice of `[batch_size,
    next_n]` rows and assembles all rows via one PCIe IPC `tp_all_gather`.
    For candidate source layers (`candidate_write=True`), top-k indices and
    candidate blocks are packed along the last dim into a single gather.
    """
    from vllm.models.common.ops.sequence_parallel import tp_all_gather

    batch_size, next_n = int(q.shape[0]), int(q.shape[1])
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    per_rank = cdiv(batch_size, tp_size)
    start = min(tp_rank * per_rank, batch_size)
    end = min(start + per_rank, batch_size)
    local_b = end - start
    local_rows = local_b * next_n
    per_rank_rows = per_rank * next_n
    total_rows = batch_size * next_n
    device = q.device

    if candidate_rows is not None and candidate_write:
        cand_w = int(candidate_rows.shape[1])
        if candidate_rows.dtype == topk_rows.dtype:
            local_packed = torch.empty(
                (per_rank_rows, topk_tokens + cand_w),
                dtype=topk_rows.dtype,
                device=device,
            )
            if local_rows < per_rank_rows:
                local_packed[local_rows:].fill_(-1)
            if local_rows > 0:
                # FlashInfer SM120 candidate_out requires contiguous [local_rows, C].
                local_topk = torch.empty(
                    (local_rows, topk_tokens),
                    dtype=topk_rows.dtype,
                    device=device,
                )
                local_cand = torch.empty(
                    (local_rows, cand_w),
                    dtype=candidate_rows.dtype,
                    device=device,
                )
                _fused_sm120_decode_topk(
                    q[start:end],
                    None if q_scale is None else q_scale[start:end],
                    weights[start * next_n : end * next_n],
                    kv_cache,
                    block_table[start:end],
                    seq_lens[start:end],
                    local_topk,
                    topk_tokens,
                    local_cand,
                    candidate_block_size,
                    True,
                    None,
                    next_n,
                )
                local_packed[:local_rows, :topk_tokens].copy_(local_topk)
                local_packed[:local_rows, topk_tokens:].copy_(local_cand)
            gathered = tp_all_gather(local_packed)
            topk_rows[:total_rows, :topk_tokens].copy_(
                gathered[:total_rows, :topk_tokens]
            )
            candidate_rows[:total_rows].copy_(gathered[:total_rows, topk_tokens:])
            return
        local_topk = torch.empty(
            (per_rank_rows, topk_tokens), dtype=topk_rows.dtype, device=device
        )
        local_cand = torch.empty(
            (per_rank_rows, cand_w), dtype=candidate_rows.dtype, device=device
        )
        if local_rows < per_rank_rows:
            local_topk[local_rows:].fill_(-1)
            local_cand[local_rows:].fill_(-1)
        if local_rows > 0:
            _fused_sm120_decode_topk(
                q[start:end],
                None if q_scale is None else q_scale[start:end],
                weights[start * next_n : end * next_n],
                kv_cache,
                block_table[start:end],
                seq_lens[start:end],
                local_topk[:local_rows],
                topk_tokens,
                local_cand[:local_rows],
                candidate_block_size,
                True,
                None,
                next_n,
            )
        topk_rows[:total_rows, :topk_tokens].copy_(
            tp_all_gather(local_topk)[:total_rows]
        )
        candidate_rows[:total_rows].copy_(tp_all_gather(local_cand)[:total_rows])
        return

    local_topk = torch.empty(
        (per_rank_rows, topk_tokens), dtype=topk_rows.dtype, device=device
    )
    if local_rows < per_rank_rows:
        local_topk[local_rows:].fill_(-1)
    if local_rows > 0:
        local_cand = (
            None
            if candidate_rows is None
            else candidate_rows[start * next_n : end * next_n]
        )
        _fused_sm120_decode_topk(
            q[start:end],
            None if q_scale is None else q_scale[start:end],
            weights[start * next_n : end * next_n],
            kv_cache,
            block_table[start:end],
            seq_lens[start:end],
            local_topk[:local_rows],
            topk_tokens,
            local_cand,
            candidate_block_size,
            False,
            None,
            next_n,
        )
    topk_rows[:total_rows, :topk_tokens].copy_(
        tp_all_gather(local_topk)[:total_rows]
    )


@dataclass(slots=True)
class DecodeIndexerMergeState:
    """Deferred DCP merge and row-unpack state from local decode scoring."""

    logits: torch.Tensor
    topk_indices: torch.Tensor
    topk_rows: torch.Tensor
    topk_indices_buffer: torch.Tensor
    candidate_blocks: torch.Tensor | None
    candidate_rows: torch.Tensor | None
    candidate_write: bool
    padded_rows: torch.Tensor | None
    num_decode_tokens: int
    topk_tokens: int
    max_model_len: int
    logits_dtype: torch.dtype
    ordered_dcp: bool


def _pack_seq_bytes(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """`pack_seq_triton` over `x`'s raw bytes, padded with zero bytes and
    returned in `x`'s dtype and trailing shape. The uint8 kernel is the one the
    MXFP4 cache warms, and integer scales such as int32-packed UE8M0 have no
    float pad."""
    rows = x.reshape(x.shape[0], -1).contiguous().view(torch.uint8)
    packed = pack_seq_triton(rows, lengths, pad_value=0)
    return packed.view(x.dtype).view(*packed.shape[:2], *x.shape[1:])


def run_decode_indexer_local(
    attn_metadata_narrowed: DeepseekV32IndexerMetadata,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    *,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    use_fp4_cache: bool = False,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    chunk_decode: bool = False,
    decode_budget: int = 0,
) -> DecodeIndexerMergeState | None:
    """Run local decode indexer scoring + local top-k; defer DCP merge."""
    decode_metadata = attn_metadata_narrowed.decode
    assert decode_metadata is not None
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
    kv_cache = kv_cache_as_quant_view(kv_cache, head_dim, use_fp4_cache)
    decode_lens = decode_metadata.decode_lens
    needs_padded_path = decode_metadata.requires_padding or (
        num_decode_tokens % decode_lens.shape[0] != 0
    )
    if num_decode_tokens == 0:
        padded_q_quant_decode_tokens = q_quant[:1].reshape(1, 1, *q_quant.shape[1:])
        padded_q_scale = (
            q_scale[:1].reshape(1, 1, *q_scale.shape[1:])
            if q_scale is not None
            else None
        )
    elif needs_padded_path:
        if q_scale is not None:
            padded_q_quant_decode_tokens = pack_seq_triton(
                q_quant[:num_decode_tokens], decode_lens, pad_value=0
            )
            padded_q_scale = _pack_seq_bytes(q_scale[:num_decode_tokens], decode_lens)
        else:
            padded_q_quant_decode_tokens = pack_seq_triton(
                q_quant[:num_decode_tokens], decode_lens
            )
            padded_q_scale = None
    else:
        padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
            decode_lens.shape[0], -1, *q_quant.shape[1:]
        )
        if q_scale is not None:
            padded_q_scale = q_scale[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_scale.shape[1:]
            )
        else:
            padded_q_scale = None
    batch_size = padded_q_quant_decode_tokens.shape[0]
    next_n = padded_q_quant_decode_tokens.shape[1]
    num_padded_tokens = batch_size * next_n
    if needs_padded_path and num_decode_tokens > 0:
        padded_weights = pack_seq_triton(
            weights[:num_decode_tokens], decode_lens, pad_value=0
        ).reshape(-1, *weights.shape[1:])
    else:
        padded_weights = weights[:num_padded_tokens]
    seq_lens = decode_metadata.seq_lens[:batch_size]
    padded_q_quant_cast = (
        padded_q_quant_decode_tokens.view(torch.int8)
        if use_fp4_cache
        else padded_q_quant_decode_tokens
    )
    if chunk_decode:
        assert decode_metadata.indices is not None
        assert decode_metadata.global_seq_lens is None
        assert not needs_padded_path
        ranges = _decode_chunk_ranges(
            num_padded_tokens,
            max_model_len,
            decode_budget,
            logits_dtype.itemsize,
        )
        if ranges:
            padded_q_scale, decode_weights = mqa_logits_mx_inputs(
                padded_q_quant_cast,
                padded_q_scale,
                padded_weights,
                logits_dtype,
            )
            for start, end in ranges:
                _varlen_decode_rows(
                    padded_q_quant_cast,
                    padded_q_scale,
                    decode_weights,
                    kv_cache,
                    decode_metadata,
                    max_model_len,
                    attn_metadata_narrowed.max_seq_len,
                    topk_backend,
                    topk_tokens,
                    topk_indices_buffer,
                    candidate_blocks,
                    candidate_block_size,
                    candidate_write,
                    logits_dtype,
                    start,
                    end,
                )
            return None
    decode_width = max_model_len
    if decode_metadata.global_seq_lens is not None:
        decode_width = dcp_decode_logits_width(
            max_model_len, dcp_world_size, cp_kv_cache_interleave_size
        )
    if current_platform.is_xpu():
        if padded_q_scale is not None:
            raise RuntimeError("XPU fp8_paged_mqa_logits does not support FP4 Q")
        seq_lens_xpu = seq_lens[:, -1].contiguous() if seq_lens.ndim == 2 else seq_lens
        logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
            padded_q_quant_cast,
            kv_cache,
            padded_weights,
            seq_lens_xpu,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            decode_width,
        )
    else:
        padded_q_scale, decode_weights = mqa_logits_mx_inputs(
            padded_q_quant_cast,
            padded_q_scale,
            padded_weights,
            logits_dtype,
        )
        if (
            dcp_world_size == 1
            and decode_metadata.indices is None
            and seq_lens.shape[1] == next_n
            and _fused_sm120_indexer()
        ):
            topk_rows, candidate_rows, padded_rows = _decode_output_rows(
                topk_indices_buffer,
                candidate_blocks,
                candidate_write,
                needs_padded_path,
                decode_lens,
                next_n,
                num_decode_tokens,
                num_padded_tokens,
            )
            # D16_INDEXER_OVERLAP_V1: allow grouped (varlen request-level) SM120
            # decode for candidate consumers too so all speculative tokens of a
            # request stream shared candidate blocks together in L2 (upr=4) and
            # unlock FlashInfer D16 kNextN=2 pair-union scoring.
            grouped = decode_metadata.flattened and (
                candidate_blocks is None
                or candidate_write
                or os.environ.get("VLLM_D16_GROUPED_CANDIDATE_DECODE", "0") == "1"
            )
            if dbo_enabled():
                # Drain any peer collectives queued on comm_stream before the
                # cooperative SM120 indexer takes the full GPU; no-op for
                # NIC-driven RDMA backends that never touch comm_stream.
                dbo_wait_comm_stream()
            tp_size = get_tensor_model_parallel_world_size()
            if (
                envs.VLLM_D19_SM120_INDEXER_TP_SPLIT
                and envs.VLLM_SPARSE_INDEXER_TP_SPLIT
                and tp_size > 1
                and batch_size >= tp_size
            ):
                _fused_sm120_decode_topk_tp_split(
                    padded_q_quant_cast,
                    padded_q_scale,
                    decode_weights,
                    kv_cache,
                    decode_metadata.block_table[:batch_size],
                    seq_lens,
                    topk_rows,
                    topk_tokens,
                    candidate_rows,
                    candidate_block_size,
                    candidate_write,
                )
            else:
                _fused_sm120_decode_topk(
                    padded_q_quant_cast,
                    padded_q_scale,
                    decode_weights,
                    kv_cache,
                    attn_metadata_narrowed.block_table
                    if grouped
                    else decode_metadata.block_table[:batch_size],
                    seq_lens,
                    topk_rows,
                    topk_tokens,
                    candidate_rows,
                    candidate_block_size,
                    candidate_write,
                    decode_metadata.query_start_loc if grouped else None,
                    decode_metadata.write_max_decode_len,
                )
            _unpack_decode_rows(
                topk_indices_buffer,
                topk_rows,
                candidate_blocks,
                candidate_rows,
                candidate_write,
                padded_rows,
                topk_tokens,
                num_decode_tokens,
            )
            return None
        if (
            envs.VLLM_SPARSE_INDEXER_TP_SPLIT
            and get_tensor_model_parallel_world_size() > 1
            and dcp_world_size == 1
            and candidate_blocks is None
            and not needs_padded_path
            and decode_metadata.indices is None
        ):
            _decode_topk_tp_split(
                (padded_q_quant_cast, padded_q_scale),
                decode_weights,
                kv_cache,
                seq_lens,
                decode_metadata.block_table,
                topk_indices_buffer,
                topk_tokens,
                max_model_len,
                attn_metadata_narrowed.max_seq_len,
                logits_dtype,
                topk_backend,
            )
            return None
        if (
            candidate_blocks is not None
            and not candidate_write
            and padded_q_scale is None
            and dcp_world_size == 1
            and not needs_padded_path
            and current_platform.is_device_capability_family(120)
        ):
            num_rows = num_padded_tokens
            expansions = decode_metadata.candidate_expansions
            row_ends_key = ("row_ends", seq_lens.data_ptr(), next_n, num_rows)
            row_ends = expansions.get(row_ends_key)
            if row_ends is None:
                row_ends = get_indexer_topk(topk_backend)._row_ends(
                    seq_lens, next_n, num_rows
                )
                expansions[row_ends_key] = row_ends
            sparse_decode_topk(
                padded_q_quant_cast.view(num_rows, *padded_q_quant_cast.shape[2:]),
                decode_weights,
                kv_cache,
                decode_metadata.block_table[:batch_size],
                row_ends,
                candidate_blocks[:num_rows],
                candidate_block_size,
                topk_indices_buffer[:num_rows, :topk_tokens],
                expansions,
            )
            return None
        logits = fp8_fp4_paged_mqa_logits(
            (padded_q_quant_cast, padded_q_scale),
            kv_cache,
            decode_weights,
            seq_lens,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            max_model_len=decode_width,
            logits_dtype=logits_dtype,
            indices=decode_metadata.indices,
        )
        if dcp_world_size != 1 or not get_indexer_topk(topk_backend).takes_bf16_logits(
            logits, topk_tokens, logits.shape[0]
        ):
            logits = as_fp32_logits(logits, seq_lens.view(-1))
    num_rows = logits.shape[0]
    topk_rows, candidate_rows, padded_rows = _decode_output_rows(
        topk_indices_buffer,
        candidate_blocks,
        candidate_write,
        needs_padded_path,
        decode_lens,
        next_n,
        num_decode_tokens,
        num_padded_tokens,
    )
    if candidate_blocks is not None:
        assert candidate_rows is not None
        vis = seq_lens.reshape(-1)
        row_repeat = next_n if vis.numel() != num_rows else 1
        vis = vis[:num_rows]
        decode_candidates = candidate_rows[:num_rows]
        if candidate_write:
            _select_candidate_blocks(
                logits,
                None,
                vis,
                decode_candidates.shape[1],
                candidate_block_size,
                decode_candidates,
                row_repeat,
                score_dtype=(
                    torch.float32
                    if topk_backend in ("auto", "cooperative", "persistent")
                    else None
                ),
            )
        else:
            _apply_candidate_mask(
                logits,
                None,
                vis,
                decode_candidates,
                candidate_block_size,
                row_repeat,
            )
    topk_indices = topk_rows[:num_padded_tokens, :topk_tokens]

    selector = get_indexer_topk(topk_backend)
    ordered_dcp = (
        decode_metadata.global_seq_lens is not None
        and selector.uses_deterministic_topk(topk_tokens)
    )
    if ordered_dcp:
        row_ends = selector._row_ends(seq_lens, next_n, num_padded_tokens)
        selector.forward_prefill(logits, None, row_ends, topk_indices, topk_tokens)
    else:
        selector(
            logits,
            seq_lens,
            next_n,
            topk_indices,
            topk_tokens,
            attn_metadata_narrowed.max_seq_len,
        )

    if decode_metadata.global_seq_lens is not None:
        return DecodeIndexerMergeState(
            logits=logits,
            topk_indices=topk_indices,
            topk_rows=topk_rows,
            topk_indices_buffer=topk_indices_buffer,
            candidate_blocks=candidate_blocks,
            candidate_rows=candidate_rows,
            candidate_write=candidate_write,
            padded_rows=padded_rows,
            num_decode_tokens=num_decode_tokens,
            topk_tokens=topk_tokens,
            max_model_len=max_model_len,
            logits_dtype=logits_dtype,
            ordered_dcp=ordered_dcp,
        )

    _unpack_decode_rows(
        topk_indices_buffer,
        topk_rows,
        candidate_blocks,
        candidate_rows,
        candidate_write,
        padded_rows,
        topk_tokens,
        num_decode_tokens,
    )
    return None


def finish_decode_indexer_local(
    state: DecodeIndexerMergeState | None,
    *,
    dcp_rank: int,
    dcp_world_size: int,
    cp_kv_cache_interleave_size: int,
    dcp_direct_topk_max_rows: int = 0,
) -> None:
    """Complete the deferred DCP top-k merge and padded-row unpack on main stream."""
    if state is None:
        return
    DcpTopkAggregator(
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        direct_max_rows=dcp_direct_topk_max_rows,
    ).merge(
        state.logits,
        state.topk_indices,
        state.topk_tokens,
        logits_dtype=state.logits_dtype,
        num_positions=state.max_model_len,
        ordered=state.ordered_dcp,
    )
    _unpack_decode_rows(
        state.topk_indices_buffer,
        state.topk_rows,
        state.candidate_blocks,
        state.candidate_rows,
        state.candidate_write,
        state.padded_rows,
        state.topk_tokens,
        state.num_decode_tokens,
    )
