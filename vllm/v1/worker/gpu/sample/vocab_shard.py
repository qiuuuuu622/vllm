# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocab-sharded sampling metadata, detection, and collective helpers.

Each TP rank keeps its local `[num_tokens, shard_width]` logits slice instead of
all-gathering full `[num_tokens, vocab_size]` logits. Only compact per-row
reductions (O(batch) bytes) are exchanged via rank-major all-gather, followed by
deterministic rank-ordered combination so every rank reaches bit-identical
sampling decisions.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group
from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.v1.worker.ubatching import dbo_enabled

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


def _find_mtp_shared_head(module: object) -> VocabParallelEmbedding | None:
    """Locate a shared vocab-parallel LM head across MTP predictor layers."""
    mtp_layers = getattr(module, "_mtp_layers", None)
    if not mtp_layers:
        layers = getattr(module, "layers", None)
        if isinstance(layers, nn.ModuleDict):
            mtp_layers = list(layers.values())
        elif isinstance(layers, (nn.ModuleList, list, tuple)):
            mtp_layers = list(layers)
    if not mtp_layers:
        return None
    first: VocabParallelEmbedding | None = None
    for layer in mtp_layers:
        sh = getattr(layer, "shared_head", None)
        h = getattr(sh, "head", None) if sh is not None else None
        if not isinstance(h, VocabParallelEmbedding):
            return None
        if first is None:
            first = h
        elif (
            h.tp_rank != first.tp_rank
            or h.tp_size != first.tp_size
            or h.org_vocab_size != first.org_vocab_size
            or h.shard_indices != first.shard_indices
        ):
            return None
    return first


def _find_lm_head_and_processor(
    model: nn.Module,
) -> tuple[VocabParallelEmbedding | None, LogitsProcessor | None]:
    """Locate the parallel LM head and logits processor of a target or MTP model."""
    lm = model.get_language_model() if hasattr(model, "get_language_model") else model
    head = getattr(lm, "lm_head", None)
    processor = getattr(lm, "logits_processor", None)
    inner = getattr(lm, "model", None)
    if inner is not None:
        processor = processor or getattr(inner, "logits_processor", None)
    if head is None:
        head = _find_mtp_shared_head(inner if inner is not None else lm)
        if head is None and inner is not None and hasattr(inner, "lm_head"):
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


def _pack_and_pcie_all_gather(
    tensor: torch.Tensor,
    width: int,
    dtype: torch.dtype,
    world_size: int,
    should_use: Callable[[torch.Tensor], bool],
    all_gather_fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor | None:
    row_bytes = width * dtype.itemsize
    nbytes = tensor.nbytes
    rows = (nbytes + row_bytes - 1) // row_bytes
    padded_bytes = rows * row_bytes
    if padded_bytes == nbytes and tensor.data_ptr() % 16 == 0:
        buf = tensor.reshape(-1).view(torch.uint8).view(dtype).view(rows, width)
        if not should_use(buf):
            return None
    else:
        buf = torch.empty((rows, width), dtype=dtype, device=tensor.device)
        if not should_use(buf):
            return None
        buf.view(torch.uint8).view(-1)[:nbytes].copy_(
            tensor.reshape(-1).view(torch.uint8)
        )
    gathered = all_gather_fn(buf)
    if padded_bytes == nbytes:
        return (
            gathered.reshape(-1)
            .view(torch.uint8)
            .view(tensor.dtype)
            .view(world_size, *tensor.shape)
        )
    out_u8 = (
        gathered.reshape(-1)
        .view(torch.uint8)
        .view(world_size, padded_bytes)[:, :nbytes]
        .contiguous()
    )
    return out_u8.view(tensor.dtype).view(world_size, *tensor.shape)


def _try_pcie_ipc_all_gather(
    tensor: torch.Tensor,
    *,
    dev_comm: Any | None = None,
) -> torch.Tensor | None:
    """Fast path via FlashInfer PCIe IPC all-gather when payload fits a workspace."""
    if not tensor.is_cuda or tensor.numel() == 0 or dbo_enabled("all-reduce-overlap"):
        return None
    if dev_comm is None:
        dev_comm = getattr(get_tp_group(), "device_communicator", None)
    if dev_comm is None:
        return None
    nbytes = tensor.nbytes
    candidates: list[
        tuple[
            int,
            int,
            torch.dtype,
            int,
            Callable[[torch.Tensor], bool],
            Callable[[torch.Tensor], torch.Tensor],
        ]
    ] = []

    ag_comm = getattr(dev_comm, "fi_pcie_ipc_ag_comm", None)
    if (
        ag_comm is not None
        and not ag_comm.disabled
        and ag_comm.workspace is not None
        and ag_comm.dtype is not None
    ):
        dt = ag_comm.dtype
        for width in ag_comm.widths:
            row_bytes = width * dt.itemsize
            rows = (nbytes + row_bytes - 1) // row_bytes
            if rows <= ag_comm.max_rows.get(width, 0):
                candidates.append(
                    (
                        rows * row_bytes,
                        width,
                        dt,
                        ag_comm.world_size,
                        ag_comm.should_use,
                        ag_comm.all_gather,
                    )
                )

    ar_comm = getattr(dev_comm, "fi_pcie_ipc_ar_comm", None)
    if (
        ar_comm is not None
        and not ar_comm.disabled
        and ar_comm.ag_workspace is not None
        and ar_comm.dtype is not None
        and ar_comm.hidden_dim > 0
    ):
        dt = ar_comm.dtype
        width = ar_comm.hidden_dim
        row_bytes = width * dt.itemsize
        rows = (nbytes + row_bytes - 1) // row_bytes
        sp_env = getattr(ar_comm, "sp_ag_envelope", None)
        sp_max = getattr(ar_comm, "sp_ag_max_rows", 0)
        if (sp_env is not None and sp_env.allows(rows)) or (
            sp_env is None and (sp_max <= 0 or rows <= sp_max)
        ):
            candidates.append(
                (
                    rows * row_bytes,
                    width,
                    dt,
                    ar_comm.world_size,
                    ar_comm.should_use_all_gather,
                    ar_comm.all_gather,
                )
            )

    candidates.sort(key=lambda item: (item[0], item[1]))
    for _, width, dt, world_size, should_use, ag_fn in candidates:
        out = _pack_and_pcie_all_gather(
            tensor, width, dt, world_size, should_use, ag_fn
        )
        if out is not None:
            return out
    return None


def all_gather_rank_major(
    tensor: torch.Tensor,
    *,
    dev_comm: Any | None = None,
) -> torch.Tensor:
    """All-gather `tensor` across TP ranks into `[tp_size, *tensor.shape]`."""
    src = tensor.contiguous()
    if dev_comm is not None and getattr(dev_comm, "world_size", None) == 1:
        return src.unsqueeze(0)
    fast = _try_pcie_ipc_all_gather(src, dev_comm=dev_comm)
    if fast is not None:
        return fast
    if dev_comm is not None:
        return dev_comm.all_gather(src.unsqueeze(0), dim=0)
    return tensor_model_parallel_all_gather(src.unsqueeze(0), dim=0)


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
    cache.org_vocab_size = active_full.shape[-1]
    return cache
