# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fp8_ds_mla sparse core of a K3.1 DSA layer (FLASHMLA_SPARSE), as the stock decode:
the BF16 query rows [B, 64 (padded heads), 576], the logical -> physical top-k and
FlashMLA sparse decode over the packed fp8_ds_mla blocks; under DCP, FlashMLA over
this rank's compacted slots."""

import torch

# Top-k entries per query row (the K3.1 indexer's).
TOPK = 2048


def resolve_fp8_kv_pages(cache, block_size):
    """Resolve FlashMLA's 64-row KV pages and the physical row stride per logical
    block, matching `_fp8_kv_pages` + `_convert_logical_to_physical_topk`:
    - `block_size == 64`: returns `(cache, 64)` because FlashMLA indexes pages via
      `cache.stride(0)` and expects `physical = block_idx * 64 + offset`.
    - `block_size > 64`: flattens blocks via `flat_kv_row_view` into packed 64-row
      pages and returns `(pages, block_stride_rows)`.
    """
    from vllm.v1.attention.backends.mla.flashmla_sparse import _fp8_kv_pages

    pages, stride_rows = _fp8_kv_pages(cache, block_size)
    return pages, (block_size if stride_rows is None else stride_rows)


def flat_fp8_ds_mla_rows(pages: torch.Tensor) -> torch.Tensor | None:
    """View contiguous 64-row `fp8_ds_mla` KV `pages` as `[total_rows, 656]`
    uint8 for direct flat physical row addressing, or `None` if non-contiguous
    or not 656 B/row."""
    raw = pages.view(torch.uint8)
    if raw.ndim != 3 or raw.shape[-1] != 656 or not raw.is_contiguous():
        return None
    return raw.view(-1, 656)


def _launch_flashmla(impl, query, pages, physical, kernel_metadata):
    """Shared mixed-batch (batch=1) FlashMLA sparse decode invocation."""
    from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache

    latent, _ = flash_mla_with_kvcache(
        q=query.unsqueeze(0),
        k_cache=pages.view(torch.uint8).unsqueeze(-2),
        block_table=kernel_metadata.dummy_block_table,
        head_dim_v=512,
        cache_seqlens=kernel_metadata.cache_lens,
        tile_scheduler_metadata=kernel_metadata.scheduler_metadata,
        is_fp8_kvcache=True,
        indices=physical.unsqueeze(0),
        softmax_scale=impl.softmax_scale,
    )
    return latent[0]


def flashmla_core_physical(impl, query, pages, physical, metadata):
    """FlashMLA sparse decode over pre-resolved 64-row KV `pages` and pre-mapped
    physical KV rows `[B, topk]` emitted by `FusedIndexer` (-1 past valid count).

    Strictly targets the mixed-batch `FP8KernelMetadata` path (batch=1), matching
    `flashmla_core` and guarded by `use_fp8_mixed_batch` + DCP=1 in `PreparedDsa`.
    """
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseMetadata

    kernel_metadata = metadata.fp8_extra_metadata
    assert isinstance(kernel_metadata, FlashMLASparseMetadata.FP8KernelMetadata), (
        f"flashmla_core_physical requires mixed-batch FP8KernelMetadata, "
        f"got {type(kernel_metadata).__name__}"
    )
    return _launch_flashmla(impl, query, pages, physical, kernel_metadata)


def flashmla_core(impl, query, cache, topk, metadata):
    """As the stock decode: the packed blocks as 64-row pages of flat rows, the
    logical top-k -> physical, FlashMLA sparse decode -> [B, 64, 512]."""
    from vllm.v1.attention.backends.mla.flashmla_sparse import _fp8_kv_pages

    pages, stride_rows = _fp8_kv_pages(cache, metadata.block_size)
    impl.record_logical_topk_ready()
    physical = impl._convert_logical_to_physical_topk(
        topk,
        metadata,
        block_stride_rows=stride_rows,
        return_valid_counts=False,
    )
    return _launch_flashmla(impl, query, pages, physical, metadata.fp8_extra_metadata)


def flashmla_dcp_core(impl, query, pages, slots, valid, out, table, cache_lens):
    """DCP: FlashMLA sparse decode of every rank's BF16 query heads (the gathered q
    mailbox) over this rank's compacted `slots` (natural-log LSE; a fresh
    scheduler metadata per call follows the `valid` lengths) into `out`, its
    LSE and `valid` (DcpValue drops the rows this rank owns none of)."""
    from vllm.v1.attention.ops.flashmla import (
        flash_mla_with_kvcache,
        get_mla_metadata,
    )

    rows, lse = flash_mla_with_kvcache(
        q=query.unsqueeze(1),
        k_cache=pages.view(torch.uint8).unsqueeze(-2),
        block_table=table,
        head_dim_v=512,
        cache_seqlens=cache_lens,
        tile_scheduler_metadata=get_mla_metadata()[0],
        is_fp8_kvcache=True,
        indices=slots.unsqueeze(1),
        topk_length=valid,
        softmax_scale=impl.softmax_scale,
        out=out,
    )
    return rows, lse, valid
