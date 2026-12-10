# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer SM120 fused DSA indexer scoring + exact top-k integration."""

import torch

from vllm.logger import init_logger
from vllm.utils.flashinfer import has_flashinfer_sm120_dsa_indexer

logger = init_logger(__name__)

SM120_DSA_INDEXER_HEADS = (32, 64)
SM120_DSA_INDEXER_HEAD_DIM = 128
SM120_DSA_INDEXER_MAX_TOPK = 4096
SM120_DSA_INDEXER_MAX_NEXT_N = 16


def use_sm120_dsa_indexer(
    topk_backend: str,
    *,
    num_heads: int,
    head_dim: int,
    topk: int,
    full_context: bool,
    use_mx_scales: bool = False,
    use_fp4_cache: bool = False,
) -> bool:
    """Whether the FlashInfer SM120 fused DSA indexer backend is eligible."""
    backend_ok = topk_backend == "flashinfer_sm120" or (
        use_fp4_cache and topk_backend == "auto"
    )
    return (
        backend_ok
        and full_context
        and not use_mx_scales
        and num_heads in SM120_DSA_INDEXER_HEADS
        and head_dim == SM120_DSA_INDEXER_HEAD_DIM
        and 1 <= topk <= SM120_DSA_INDEXER_MAX_TOPK
        and has_flashinfer_sm120_dsa_indexer()
    )


def can_use_sm120_dcp_kv_gather(
    topk_backend: str,
    *,
    num_heads: int,
    head_dim: int,
    topk: int,
    use_mx_scales: bool = False,
    use_fp4_cache: bool = False,
) -> bool:
    """Whether the SM120 fused DSA indexer can score DCP-gathered full KV."""
    return (
        topk_backend in ("auto", "flashinfer_sm120")
        and not use_mx_scales
        and num_heads in SM120_DSA_INDEXER_HEADS
        and head_dim == SM120_DSA_INDEXER_HEAD_DIM
        and 1 <= topk <= SM120_DSA_INDEXER_MAX_TOPK
        and has_flashinfer_sm120_dsa_indexer()
    )


def warmup_sm120_dsa_indexer_decode(
    device: torch.device,
    max_decode_rows: int,
    *,
    has_candidate_source: bool = False,
) -> None:
    """Eagerly allocate SM120 paged-decode long-row state outside graph capture.

    `flashinfer.experimental.sm120_dsa_indexer` allocates and zeroes a
    per-device long-row selection workspace on first use (slot 0 for row top-k,
    slot 1 for candidate-source block top-k) and forbids doing so inside CUDA
    graph capture. Pre-allocating it during the profiling dummy run keeps
    subsequent graph captures self-contained.
    """
    if max_decode_rows <= 0 or device.type != "cuda":
        return
    if torch.cuda.is_current_stream_capturing():
        return
    try:
        from flashinfer.experimental.sm120_dsa_indexer._api import _decode_long_ws

        _decode_long_ws(device, max_decode_rows)
        if has_candidate_source:
            _decode_long_ws(device, max_decode_rows, slot=1)
    except Exception:
        logger.debug(
            "Skipping eager SM120 DSA indexer decode workspace pre-allocation.",
            exc_info=True,
        )


def sm120_dsa_indexer_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q_causal_offsets: torch.Tensor,
    ratio: int,
    max_seqlen_k: int,
    topk_dst: torch.Tensor,
    q_scale: torch.Tensor | None = None,
    *,
    candidate_blocks: torch.Tensor | None = None,
    candidate_out: torch.Tensor | None = None,
    candidate_block_size: int = 8,
) -> None:
    """Fused SM120 ragged prefill scoring + exact top-k (indices only)."""
    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    logger.info_once(
        "Using FlashInfer SM120 fused DSA indexer for ragged prefill "
        "(heads=%d, top_k=%d, ratio=%d).",
        q.shape[1],
        topk_dst.shape[1],
        ratio,
    )
    extra_kwargs: dict[str, object] = {}
    if candidate_blocks is not None or candidate_out is not None:
        extra_kwargs["candidate_blocks"] = candidate_blocks
        extra_kwargs["candidate_out"] = candidate_out
        extra_kwargs["candidate_block_size"] = candidate_block_size
    dsa_indexer_det_topk(
        q,
        k,
        weights,
        cu_seqlens_q,
        cu_seqlens_k,
        k_scale=k_scale,
        q_scale=q_scale,
        top_k=topk_dst.shape[1],
        q_causal_offsets=q_causal_offsets,
        ratio=ratio,
        max_seqlen_k=max_seqlen_k,
        indices=topk_dst,
        return_scores=False,
        backend="sm120",
        **extra_kwargs,
    )


def sm120_dsa_indexer_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    topk_dst: torch.Tensor,
    q_scale: torch.Tensor | None = None,
) -> None:
    """Fused SM120 paged decode scoring + exact top-k (indices only)."""
    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    logger.info_once(
        "Using FlashInfer SM120 fused DSA indexer for paged decode "
        "(heads=%d, next_n=%d, top_k=%d).",
        q.shape[2],
        q.shape[1],
        topk_dst.shape[1],
    )
    dsa_indexer_det_topk(
        q,
        kv_cache,
        weights,
        None,
        None,
        top_k=topk_dst.shape[1],
        q_scale=q_scale,
        block_table=block_table,
        context_lens=seq_lens,
        indices=topk_dst,
        return_scores=False,
        backend="sm120",
    )
