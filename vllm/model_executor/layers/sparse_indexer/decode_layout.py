# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode row chunking, padding, and output restoration."""

import torch

from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask as _apply_candidate_mask,
)
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks as _select_candidate_blocks,
)
from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    as_fp32_logits,
)
from vllm.model_executor.layers.indexer_topk import (
    get_indexer_topk,
)
from vllm.utils.deep_gemm import (
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
)


def _decode_chunk_ranges(
    rows: int, width: int, budget: int, itemsize: int
) -> list[tuple[int, int]]:
    """Partition independent Q rows under a payload budget of logits whose
    elements take `itemsize` bytes."""
    if budget < 0:
        raise ValueError("Decode logits budget must be nonnegative")
    if not rows or not budget or rows * width * itemsize <= budget:
        return []
    limit = budget // (itemsize * width) // 16 * 16
    if limit < 16:
        raise ValueError("Decode logits budget must fit at least 16 logits rows")
    units = (rows + 15) // 16
    count = (units + limit // 16 - 1) // (limit // 16)
    base, extra = divmod(units, count)
    ranges = []
    start = 0
    # Allocate the largest scratch first so later graph nodes can reuse it.
    for i in range(count):
        end = min(rows, start + 16 * (base + (i < extra)))
        ranges.append((start, end))
        start = end
    return ranges


def _varlen_decode_rows(
    q: torch.Tensor,
    q_scale: torch.Tensor | None,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    decode: DeepSeekV32IndexerDecodeMetadata,
    max_model_len: int,
    max_seq_len: int,
    topk_backend: str,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
    candidate_write: bool,
    logits_dtype: torch.dtype,
    start: int,
    end: int,
) -> None:
    """The varlen (SM100) decode logits, candidate selection and top-k of rows
    `[start, end)`, with the slice's own DeepGEMM schedule."""
    assert decode.indices is not None
    seq_lens = decode.seq_lens[start:end]
    indices = decode.indices[start:end]
    schedule = decode.schedule_metadata
    if end - start < decode.seq_lens.shape[0]:
        schedule = get_paged_mqa_logits_metadata(
            seq_lens, kv_cache.shape[1], schedule.shape[0] - 1, indices=indices
        )
    logits = fp8_fp4_paged_mqa_logits(
        (q[start:end], q_scale[start:end] if q_scale is not None else None),
        kv_cache,
        weights[start:end],
        seq_lens,
        decode.block_table[start:end],
        schedule,
        max_model_len=max_model_len,
        logits_dtype=logits_dtype,
        indices=indices,
    )
    row_ends = seq_lens.view(-1)
    selector = get_indexer_topk(topk_backend)
    if not selector.takes_bf16_logits(logits, topk_tokens, end - start):
        logits = as_fp32_logits(logits, row_ends)
    if candidate_blocks is not None:
        candidates = candidate_blocks[start:end]
        if candidate_write:
            _select_candidate_blocks(
                logits,
                None,
                row_ends,
                candidates.shape[1],
                candidate_block_size,
                candidates,
                1,
                score_dtype=(
                    torch.float32 if topk_backend in ("auto", "persistent") else None
                ),
            )
        else:
            _apply_candidate_mask(
                logits, None, row_ends, candidates, candidate_block_size, 1
            )
    selector(
        logits,
        seq_lens,
        1,
        topk_indices_buffer[start:end, :topk_tokens],
        topk_tokens,
        max_seq_len,
    )


def _decode_output_rows(
    topk_indices_buffer: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_write: bool,
    needs_padded_path: bool,
    decode_lens: torch.Tensor,
    next_n: int,
    num_decode_tokens: int,
    num_padded_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The top-k and candidate rows a decode batch's selection writes, and the
    row of each real token in them. A padded batch scores `[batch_size,
    next_n]` rows: its top-k and candidates go through rows of their own, and
    only the real tokens' rows land in the buffers, whose later rows hold this
    step's prefill (or the next microbatch's) results."""
    if not needs_padded_path:
        return topk_indices_buffer, candidate_blocks, None
    padded_rows = _padded_decode_rows(decode_lens, next_n, num_decode_tokens)
    topk_rows = topk_indices_buffer.new_empty(
        (num_padded_tokens, topk_indices_buffer.shape[1])
    )
    candidate_rows = None
    if candidate_blocks is not None:
        candidate_rows = candidate_blocks.new_zeros(
            (num_padded_tokens, candidate_blocks.shape[1])
        )
        if not candidate_write:
            candidate_rows[padded_rows] = candidate_blocks[:num_decode_tokens]
    return topk_rows, candidate_rows, padded_rows


def _unpack_decode_rows(
    topk_indices_buffer: torch.Tensor,
    topk_rows: torch.Tensor,
    candidate_blocks: torch.Tensor | None,
    candidate_rows: torch.Tensor | None,
    candidate_write: bool,
    padded_rows: torch.Tensor | None,
    topk_tokens: int,
    num_decode_tokens: int,
) -> None:
    """Copy a padded batch's real-token rows into the buffers."""
    if padded_rows is None:
        return
    topk_indices_buffer[:num_decode_tokens, :topk_tokens] = topk_rows[
        padded_rows, :topk_tokens
    ]
    if candidate_blocks is not None and candidate_write:
        assert candidate_rows is not None
        candidate_blocks[:num_decode_tokens] = candidate_rows[padded_rows]


def _padded_decode_rows(
    decode_lens: torch.Tensor, next_n: int, num_tokens: int
) -> torch.Tensor:
    """The row of each decode token in the `[len(decode_lens), next_n]` layout
    of `pack_seq_triton`, which left-aligns each request's tokens."""
    device = decode_lens.device
    lens = decode_lens.long()
    requests = torch.repeat_interleave(
        torch.arange(lens.shape[0], device=device), lens, output_size=num_tokens
    )
    starts = torch.cumsum(lens, 0) - lens
    tokens = torch.arange(num_tokens, device=device)
    return requests * next_n + tokens - starts[requests]
