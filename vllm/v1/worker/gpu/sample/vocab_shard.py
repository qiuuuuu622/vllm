# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-sharded sampling metadata, detection, and collective helpers.

Each TP rank keeps its local `[num_tokens, shard_width]` logits slice instead of
all-gathering full `[num_tokens, vocab_size]` logits. Only compact per-row
reductions (O(batch) bytes) are exchanged via rank-major all-gather, followed by
deterministic rank-ordered combination so every rank reaches bit-identical
sampling decisions.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache


@dataclass(slots=True, frozen=True)
class VocabShardInfo:
    """Vocabulary partition owned by this TP rank."""

    tp_rank: int
    tp_size: int
    vocab_start: int
    shard_width: int
    valid_width: int
    org_vocab_size: int

    def mask_padding_(self, local_logits: torch.Tensor) -> None:
        """Mask shard padding and any rows past `org_vocab_size` to -inf."""
        if self.valid_width < local_logits.shape[-1]:
            local_logits[..., self.valid_width :] = float("-inf")

    def slice_masked_token_ids(
        self, masked_token_ids: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Return shard-local indices of `masked_token_ids` owned by this rank."""
        if masked_token_ids is None:
            return None
        hi = self.vocab_start + self.valid_width
        owned = (masked_token_ids >= self.vocab_start) & (masked_token_ids < hi)
        local_ids = masked_token_ids[owned] - self.vocab_start
        return local_ids if local_ids.numel() > 0 else None


def _find_lm_head_and_processor(
    model: nn.Module,
) -> tuple[VocabParallelEmbedding | None, LogitsProcessor | None]:
    """Locate the parallel LM head and logits processor of a target or MTP model."""
    lm = model.get_language_model() if hasattr(model, "get_language_model") else model
    head = getattr(lm, "lm_head", None)
    processor = getattr(lm, "logits_processor", None)
    if head is None and hasattr(lm, "model"):
        inner = lm.model
        processor = processor or getattr(inner, "logits_processor", None)
        mtp_layers = getattr(inner, "_mtp_layers", None)
        if mtp_layers:
            sh = getattr(mtp_layers[0], "shared_head", None)
            head = getattr(sh, "head", None) if sh is not None else None
        elif hasattr(inner, "lm_head"):
            head = inner.lm_head
    if not isinstance(head, VocabParallelEmbedding):
        return None, None
    if processor is not None and not isinstance(processor, LogitsProcessor):
        return None, None
    return head, processor


def get_vocab_shard_info(model: nn.Module) -> VocabShardInfo | None:
    """Build `VocabShardInfo` for a model implementing `compute_logits_local`."""
    if not hasattr(model, "compute_logits_local"):
        return None
    head, processor = _find_lm_head_and_processor(model)
    if head is None or head.tp_size <= 1:
        return None
    si = head.shard_indices
    if si.num_added_elements_padded > 0:
        return None
    org_vocab_size = (
        processor.org_vocab_size if processor is not None else head.org_vocab_size
    )
    shard_width = si.num_org_elements_padded
    vocab_start = si.org_vocab_start_index
    valid_width = min(si.num_org_elements, max(0, org_vocab_size - vocab_start))
    if vocab_start != head.tp_rank * shard_width:
        return None
    return VocabShardInfo(
        tp_rank=head.tp_rank,
        tp_size=head.tp_size,
        vocab_start=vocab_start,
        shard_width=shard_width,
        valid_width=valid_width,
        org_vocab_size=org_vocab_size,
    )


def vocab_sharded_sampling_enabled(
    vllm_config: VllmConfig, target_model: nn.Module
) -> bool:
    """Whether target sampling/verification stays vocab-sharded across TP ranks."""
    return bool(
        vllm_config.parallel_config.enable_vocab_sharded_sampling
        and get_vocab_shard_info(target_model) is not None
    )


def all_gather_rank_major(tensor: torch.Tensor) -> torch.Tensor:
    """All-gather `tensor` across TP ranks into `[tp_size, *tensor.shape]`."""
    return tensor_model_parallel_all_gather(tensor.contiguous().unsqueeze(0), dim=0)


def gather_full_logits(
    local_logits: torch.Tensor, shard_info: VocabShardInfo
) -> torch.Tensor:
    """Fallback gather of `[M, shard_width]` into `[M, org_vocab_size]`."""
    gathered = tensor_model_parallel_all_gather(local_logits.contiguous(), dim=-1)
    return gathered[..., : shard_info.org_vocab_size]


def gather_full_draft_logits(
    draft_logits: "DraftLogitsCache",
    idx_mapping: torch.Tensor,
    max_num_reqs: int,
) -> "DraftLogitsCache":
    """Materialize full-vocab draft logits for active requests on a fallback step."""
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    active_local = draft_logits.values[idx_mapping]
    active_full = tensor_model_parallel_all_gather(active_local.contiguous(), dim=-1)
    if draft_logits.org_vocab_size < active_full.shape[-1]:
        active_full = active_full[..., : draft_logits.org_vocab_size].contiguous()
    row_mapping = torch.full(
        (max_num_reqs,), -1, dtype=torch.int32, device=active_full.device
    )
    row_mapping[idx_mapping] = torch.arange(
        idx_mapping.shape[0], dtype=torch.int32, device=active_full.device
    )
    cache = DraftLogitsCache.__new__(DraftLogitsCache)
    cache.row_mapping = row_mapping
    cache.values = active_full
    cache.vocab_sharded = False
    cache.vocab_start = 0
    cache.valid_vocab_width = active_full.shape[-1]
    cache.org_vocab_size = active_full.shape[-1]
    return cache
