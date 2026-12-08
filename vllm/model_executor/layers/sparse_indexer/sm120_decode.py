# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer SM120 paged decode scoring."""

from functools import cache
from importlib import resources

import torch

from vllm.platforms import current_platform


@cache
def _fused_sm120_indexer() -> bool:
    """Whether decode runs FlashInfer's fused SM120 indexer: an experimental
    backend whose kernel sources release wheels leave out."""
    if not current_platform.is_device_capability_family(120):
        return False
    try:
        from flashinfer.dsa_indexer import dsa_indexer_det_topk  # noqa: F401

        package = resources.files("flashinfer.experimental.sm120_dsa_indexer")
    except ImportError:
        return False
    sources = package / "csrc"
    return sources.is_dir() and any(sources.iterdir())


def _fused_sm120_decode_topk(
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
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int = 1,
) -> None:
    """Score the `[batch_size, next_n]` decode rows and select their top-k, and
    a candidate source layer's top blocks, in FlashInfer's fused SM120 indexer.
    It reads the paged cache in place with DeepGEMM's paged MQA logits bit for
    bit, ranks as the logits path does (score, then the larger id), and never
    writes the `[rows, max_model_len]` logits. A candidate consumer row ranks
    only the keys of its listed blocks.

    With `query_start_loc`, the `[rows, 1]` rows are requests' flattened
    verify rows: request b holds rows `[query_start_loc[b],
    query_start_loc[b + 1])`, at most `max_query_len`, and `block_table` row
    b. Its rows stream its keys together, as `next_n` rows do."""
    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    rows = q.shape[0] * q.shape[1]
    candidates = None if candidate_rows is None else candidate_rows[:rows]
    indices = topk_rows[:rows, :topk_tokens]
    out = indices if indices.is_contiguous() else torch.empty_like(indices)
    if query_start_loc is not None:
        q = q.flatten(0, 1)
        q_scale = None if q_scale is None else q_scale.flatten(0, 1)
        seq_lens = seq_lens.reshape(rows)
    dsa_indexer_det_topk(
        q,
        kv_cache,
        weights,
        query_start_loc,
        None,
        max_seqlen_q=max_query_len,
        top_k=topk_tokens,
        backend="sm120",
        q_scale=q_scale,
        block_table=block_table,
        context_lens=seq_lens,
        indices=out,
        return_scores=False,
        candidate_blocks=None if candidate_write else candidates,
        candidate_out=candidates if candidate_write else None,
        candidate_block_size=candidate_block_size if candidates is not None else 8,
    )
    if out is not indices:
        indices.copy_(out)
