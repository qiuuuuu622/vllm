# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-level scoring and context-parallel layout decisions."""

from typing import TYPE_CHECKING

import torch

from vllm.config import (
    CUDAGraphMode,
    get_current_vllm_config_or_none,
)
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute

if TYPE_CHECKING:
    from vllm.v1.attention.ops.dcp_shardq.context import DcpShardQContext


def _is_hisparse_enabled() -> bool:
    cfg = get_current_vllm_config_or_none()
    return cfg is not None and cfg.attention_config.hisparse_config is not None


def dcp_shardq_context(
    forward_context, k_cache_prefix: str
) -> "tuple[str, DcpShardQContext] | None":
    """The MLA layer and gathered context of a DCP ShardQ step whose MLA
    layer this indexer cache follows (`shardq_layer_name`), or None."""
    k_cache = forward_context.no_compile_layers.get(k_cache_prefix)
    mla_layer_name = getattr(k_cache, "shardq_layer_name", "")
    if not mla_layer_name:
        return None
    mla_metadata = forward_context.attn_metadata[mla_layer_name]
    assert isinstance(mla_metadata, MLACommonMetadata)
    gathered_context = mla_metadata.dcp_gathered_context
    if gathered_context is None:
        return None
    return mla_layer_name, gathered_context


def should_skip_indexer_scoring(
    mla_metadata: object, cudagraph_runtime_mode: CUDAGraphMode
) -> bool:
    """Whether the indexer can skip scoring because the main MLA runs a pure
    prefill on dense MHA, which does not read the top-k indices.

    The indexer and main MLA may classify the same short extend differently
    because they use independent decode thresholds, so this takes the main MLA
    metadata. The indexer K cache must still be written.
    """
    prefill = getattr(mla_metadata, "prefill", None)
    return (
        cudagraph_runtime_mode != CUDAGraphMode.FULL
        and getattr(prefill, "route", None) is SparseMLAPrefillRoute.DENSE_MHA
        and getattr(mla_metadata, "num_decode_tokens", -1) == 0
        and not torch.cuda.is_current_stream_capturing()
    )
