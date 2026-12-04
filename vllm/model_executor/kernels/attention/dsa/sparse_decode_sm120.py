# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate-only decode indexer for SM120 paged FP8 caches.

Candidate-consumer layers of the DeepSeek V4.1 two-level indexer keep only
the blocks the source layer published. SM100 scores just those tokens with
DeepGEMM's sparse MQA logits; on SM120 a Triton kernel scores them straight
from the paged cache into compact rows, the per-row top-k runs over each
row's valid prefix, and the columns are remapped to request-local positions.
"""

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
    _sparse_topk_remap_kernel,
    candidate_blocks_to_sparse_indices,
)
from vllm.triton_utils import tl, triton

# Tokens scored per program.
_TILE = 128


@triton.jit
def _sparse_logits_kernel(
    q,
    weights,
    kv,
    block_table,
    sparse_indices,
    end,
    out,
    q_stride,
    w_stride,
    page_stride,
    bt_stride,
    si_stride,
    out_stride,
    ROW_REPEAT: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    SBK: tl.constexpr,
    TILE: tl.constexpr,
):
    # logit = k_scale * sum_h w[h] * relu(q[h] . k), as DeepGEMM's paged kernel.
    row = tl.program_id(0).to(tl.int64)
    col0 = tl.program_id(1) * TILE
    row_end = tl.load(end + row)
    if col0 >= row_end:
        return
    idx = tl.arange(0, TILE)
    block = tl.load(sparse_indices + row * si_stride + (col0 + idx) // SBK)
    token = block * SBK + (col0 + idx) % SBK
    page = tl.load(block_table + row // ROW_REPEAT * bt_stride + token // PAGE)
    base = page.to(tl.int64) * page_stride
    slot = token % PAGE
    dims = tl.arange(0, D)
    kv_fp8 = kv.to(tl.pointer_type(tl.float8e4nv))
    k = tl.load(kv_fp8 + base[:, None] + slot[:, None] * D + dims[None, :])
    k_scale = tl.load(
        kv.to(tl.pointer_type(tl.float32)) + (base + PAGE * D) // 4 + slot
    )
    heads = tl.arange(0, H)
    q_rows = tl.load(q + row * q_stride + heads[:, None] * D + dims[None, :])
    scores = tl.dot(q_rows, tl.trans(k))
    w = tl.load(weights + row * w_stride + heads)
    logits = tl.sum(tl.maximum(scores, 0.0) * w[:, None], axis=0) * k_scale
    cols = col0 + idx
    tl.store(out + row * out_stride + cols, logits, mask=cols < row_end)


def sparse_decode_topk(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_ends: torch.Tensor,
    candidate_blocks: torch.Tensor,
    candidate_block_size: int,
    topk_indices: torch.Tensor,
    expansions: dict | None = None,
) -> None:
    """Top-k request-local positions of each decode row among its candidates.

    Args:
        q: [rows, H, D] FP8 E4M3 queries, one row per decode token.
        weights: [rows, H] fp32 per-head weights (Q scales folded in).
        kv_cache: [pages, page_kv, 1, D + 4] uint8 paged cache; each page
            holds `page_kv` FP8 rows followed by their fp32 scales.
        block_table: [requests, P] int32; rows map to requests in equal runs.
        row_ends: [rows] int32 context length of each row.
        candidate_blocks: [rows, K] int32 candidate block ids, -1 padded.
        candidate_block_size: Positions per candidate block.
        topk_indices: [rows, topk] int32 output, -1 padded.
        expansions: A step's cache of the expanded candidate blocks, shared
            by the layers that read the same candidates and row ends.

    """
    rows, heads, head_dim = q.shape
    topk = topk_indices.shape[1]
    page_kv = kv_cache.shape[1]
    assert kv_cache.dtype == torch.uint8 and kv_cache.stride(0) % 4 == 0
    assert page_kv % candidate_block_size == 0 and rows % block_table.shape[0] == 0
    key = (candidate_blocks.data_ptr(), rows, row_ends.data_ptr())
    cached = None if expansions is None else expansions.get(key)
    if cached is None:
        zeros = torch.zeros(rows, dtype=torch.int32, device=q.device)
        cached = (
            zeros,
            *candidate_blocks_to_sparse_indices(
                candidate_blocks,
                zeros,
                row_ends,
                candidate_block_size,
                candidate_block_size,
            ),
        )
        if expansions is not None:
            expansions[key] = cached
    zeros, sparse_indices, end = cached
    width = sparse_indices.shape[1] * candidate_block_size
    assert width >= topk and width % _TILE == 0
    logits = torch.empty(rows, width, dtype=torch.float32, device=q.device)
    _sparse_logits_kernel[(rows, width // _TILE)](
        q,
        weights,
        kv_cache,
        block_table,
        sparse_indices,
        end,
        logits,
        q.stride(0),
        weights.stride(0),
        kv_cache.stride(0),
        block_table.stride(0),
        sparse_indices.stride(0),
        logits.stride(0),
        ROW_REPEAT=rows // block_table.shape[0],
        H=heads,
        D=head_dim,
        PAGE=page_kv,
        SBK=candidate_block_size,
        TILE=_TILE,
        num_warps=4,
    )
    cols = torch.empty(rows, topk, dtype=torch.int32, device=q.device)
    ops.top_k_per_row_prefill(
        logits, zeros, end, cols, rows, logits.stride(0), logits.stride(1), topk
    )
    _sparse_topk_remap_kernel[(rows,)](
        cols,
        cols.stride(0),
        sparse_indices,
        sparse_indices.stride(0),
        zeros,
        zeros.stride(0),
        topk_indices,
        topk_indices.stride(0),
        topk,
        width,
        SBK=candidate_block_size,
        K_POW2=triton.next_power_of_2(topk),
    )
