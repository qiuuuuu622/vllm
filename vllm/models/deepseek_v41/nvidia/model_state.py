# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.logger import init_logger
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.kv_transfer import resolve_dsv41_boundary_subgraph_plan
from vllm.distributed.parallel_state import (
    get_dp_group,
    get_pcp_group,
    get_pp_group,
    get_token_parallel_group,
)
from vllm.forward_context import (
    BatchDescriptor,
    DPMetadata,
    ForwardContext,
    create_forward_context,
)
from vllm.models.common.ops.sequence_parallel import sp_shard
from vllm.models.deepseek_v41.boundary_cache import (
    BoundarySkipBatch,
    DeepseekV4BoundaryCache,
    DeepseekV4BoundaryCacheMetadata,
    token_parallel_tail_rows,
)
from vllm.models.deepseek_v41.common.engram import DEAD_ID
from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
    BoundarySubgraphCudaGraphManager,
    boundary_decode_request_sizes,
)
from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
    DecoderReplayCudaGraphManager,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4SparseMLAMetadataBuilder,
    DeepseekV41SparseSWAMetadataBuilder,
)
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import PinnedH2DBufferPool, UvaBufferPool
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.tail_window import tail_window_mask
from vllm.v1.worker.ubatch_utils import UBatchSlice, get_num_ubatches
from vllm.v1.worker.utils import (
    AttentionGroup,
    get_uniform_decode_token_count,
    groups_with_metadata_builders,
)

logger = init_logger(__name__)


@triton.jit
def _gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    positions_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    # One program per lookback row; rows past the batch are filled with -1.
    batch_idx = tl.program_id(0)
    in_batch = batch_idx < num_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0)
    begin = tl.load(query_start_loc_ptr + batch_idx, mask=in_batch, other=0)
    end = tl.load(query_start_loc_ptr + batch_idx + 1, mask=in_batch, other=0)
    in_batch = in_batch & (end > begin)
    num_computed = tl.load(positions_ptr + begin, mask=in_batch, other=0)

    offs = tl.arange(0, BLOCK_DEPTH)
    pos = num_computed - 1 - offs
    valid = in_batch & (offs < DEPTH) & (pos >= 0)
    ids = tl.load(
        all_token_ids_ptr + req_state_idx.to(tl.int64) * all_token_ids_stride + pos,
        mask=valid,
        other=-1,
    )
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


@triton.jit
def _pad_replayed_slots_kernel(
    slot_mappings_ptr,  # [num_groups, num_tokens_padded]
    group_stride,
    cacheable_groups_ptr,  # [NUM_GROUPS] indices of the prefix-cacheable groups
    query_start_loc_ptr,  # [num_reqs + 1]
    positions_ptr,  # [num_tokens]
    replay_start_ptr,  # [num_reqs]
    boundary_replay_end_ptr,  # [num_reqs]
    window,
    pad_slot_id,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(replay_start_ptr + req)
    boundary_end = tl.load(boundary_replay_end_ptr + req)
    if start == 0 and boundary_end == 0:
        return
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    for tok in range(begin, end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        pos = tl.load(positions_ptr + offs, mask=offs < end, other=0)
        replayed = (offs < end) & (
            ((start > 0) & (pos >= start) & (pos < start + window))
            | ((boundary_end > 0) & (pos < boundary_end))
        )
        for i in tl.static_range(NUM_GROUPS):
            group = tl.load(cacheable_groups_ptr + i)
            tl.store(
                slot_mappings_ptr + group * group_stride + offs,
                pad_slot_id,
                mask=replayed,
            )


@triton.jit
def _gather_replay_batch_kernel(
    query_start_loc_ptr,  # [num_reqs + 1]
    dropped_before_ptr,  # [num_reqs + 1] rows trimmed before each boundary
    kv_floor_ptr,  # [num_reqs] lowest replay-layer window KV position to read
    replay_start_ptr,  # [num_reqs] the encoder-side replay start
    positions_ptr,
    slot_mappings_ptr,  # [num_groups, num_tokens]
    slot_mappings_stride,
    rows_ptr,  # out: [num_kept] batch row of every kept row
    kept_query_start_loc_ptr,  # out: [num_reqs + 1]
    kept_positions_ptr,  # out: [num_kept]
    kept_slot_mappings_ptr,  # out: [num_groups, num_kept]
    kept_slot_mappings_stride,
    kept_kv_start_ptr,  # out: [num_reqs]
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per request: its kept rows are the last ones before its
    boundary, and land at that boundary minus the rows trimmed before it."""
    req = tl.program_id(0)
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    kept_begin = begin - tl.load(dropped_before_ptr + req)
    kept_end = end - tl.load(dropped_before_ptr + req + 1)
    if req == 0:
        tl.store(kept_query_start_loc_ptr, kept_begin)
    tl.store(kept_query_start_loc_ptr + req + 1, kept_end)

    kv_start = tl.maximum(tl.load(replay_start_ptr + req), tl.load(kv_floor_ptr + req))
    tl.store(kept_kv_start_ptr + req, kv_start)

    first_row = end - (kept_end - kept_begin)
    for tok in range(kept_begin, kept_end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        mask = offs < kept_end
        row = first_row + (offs - kept_begin)
        tl.store(rows_ptr + offs, row.to(tl.int64), mask=mask)
        tl.store(
            kept_positions_ptr + offs,
            tl.load(positions_ptr + row, mask=mask),
            mask=mask,
        )
        for g in tl.static_range(NUM_GROUPS):
            tl.store(
                kept_slot_mappings_ptr + g * kept_slot_mappings_stride + offs,
                tl.load(slot_mappings_ptr + g * slot_mappings_stride + row, mask=mask),
                mask=mask,
            )


def _compute_replay_trim_plan(
    *,
    query_lens: np.ndarray,
    seq_lens: np.ndarray,
    prefilling: np.ndarray,
    keeps_rows: np.ndarray,
    prefill_len: np.ndarray,
    computed: np.ndarray,
    window: int,
    skip_tail_min_remaining: int | None,
    first_req_tokens_before: int = 0,
    last_req_tokens_after: int = 0,
    is_capture: bool = False,
    force_replay_batch: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    """Compute per-request replay trim plan for a step or DBO microbatch.

    Reconstructs the step-level query/sequence length for any request split
    across microbatches (`first_req_tokens_before` / `last_req_tokens_after`)
    so earlier and later microbatches derive the exact same `kv_floor`.
    Prefix-only microbatches keep 0 rows for trimmed requests (skipping L20..39
    via a 1-token padded dummy batch), while microbatches overlapping the
    trailing window keep the exact slice `[kv_floor, seq_len)` with consistent
    `kv_start` clamping.
    """
    num_reqs = query_lens.shape[0]
    step_query_lens = query_lens.copy()
    step_seq_lens = seq_lens.copy()
    if num_reqs > 0:
        if first_req_tokens_before > 0:
            step_query_lens[0] += first_req_tokens_before
        if last_req_tokens_after > 0:
            step_query_lens[-1] += last_req_tokens_after
            step_seq_lens[-1] += last_req_tokens_after

    # A trimmed request holds no replay-layer window KV below its kept rows.
    # A prefill keeps only rows in its prompt's tail, at least its last.
    kv_floor = np.where(
        ~keeps_rows & (step_query_lens > window),
        step_seq_lens - window,
        0,
    )
    if skip_tail_min_remaining is not None:
        tail_start = prefill_len - skip_tail_min_remaining
        kv_floor = np.where(
            prefilling & ~keeps_rows,
            np.minimum(
                np.maximum(kv_floor, tail_start),
                np.maximum(step_seq_lens - 1, 0),
            ),
            kv_floor,
        )
    kept_lens = np.where(
        keeps_rows,
        query_lens,
        np.clip(seq_lens - kv_floor, 0, query_lens),
    )
    floored = kv_floor > np.maximum(computed - window + 1, 0)
    # Idle DP batches have stale request slots and no context; keep one row
    # when available (otherwise a 1-token padded dummy replay batch is built).
    is_dummy = num_reqs == 0 or (
        not prefilling.any() and bool((step_seq_lens == step_query_lens).all())
    )
    if is_dummy and not is_capture:
        kept_lens = np.zeros_like(kept_lens)
        if num_reqs > 0 and query_lens[0] > 0:
            kept_lens[0] = 1
    needs_replay_batch = force_replay_batch or bool(
        ((kept_lens < query_lens) | floored)[prefilling].any()
    )
    return kept_lens, kv_floor, floored, is_dummy, needs_replay_batch


@dataclass
class _ReplayBatchBuffers:
    """A microbatch's replay batch inputs: its rows of the batch, query offsets,
    positions, MoE padding mask, slot mappings (sized with the KV cache groups
    on first use) and the position from which each request holds replay-layer
    window KV, plus the host-staged rows trimmed before each request boundary
    and KV floors."""

    rows: torch.Tensor
    query_start_loc: torch.Tensor
    positions: torch.Tensor
    is_padding: torch.Tensor
    kv_start: torch.Tensor
    dropped_before: UvaBufferPool
    kv_floor: UvaBufferPool
    slot_mappings: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls, max_reqs: int, max_tokens: int, device: torch.device
    ) -> "_ReplayBatchBuffers":
        return cls(
            rows=torch.zeros(max_tokens, dtype=torch.int64, device=device),
            query_start_loc=torch.zeros(max_reqs + 1, dtype=torch.int32, device=device),
            positions=torch.zeros(max_tokens, dtype=torch.int64, device=device),
            is_padding=torch.ones(max_tokens, dtype=torch.bool, device=device),
            kv_start=torch.zeros(max_reqs, dtype=torch.int32, device=device),
            dropped_before=UvaBufferPool(max_reqs + 1, torch.int32),
            kv_floor=UvaBufferPool(max_reqs, torch.int32),
        )


@dataclass
class _TokenParallelStaging:
    """Pinned host buffers of a microbatch's token-parallel request arrays: an
    upload from pageable memory waits for the stream to drain."""

    selected: UvaBufferPool
    query_start_loc: UvaBufferPool
    later: UvaBufferPool
    window_export: UvaBufferPool
    window_import: UvaBufferPool
    window_valid: UvaBufferPool
    boundary_export: UvaBufferPool
    boundary_import: UvaBufferPool
    boundary_valid: UvaBufferPool
    compressor_links: dict[int, tuple[UvaBufferPool, UvaBufferPool, UvaBufferPool]] = (
        field(default_factory=dict)
    )

    @classmethod
    def allocate(cls, max_reqs: int) -> "_TokenParallelStaging":
        return cls(
            selected=UvaBufferPool(max_reqs, torch.int64),
            query_start_loc=UvaBufferPool(max_reqs + 1, torch.int32),
            later=UvaBufferPool(max_reqs, torch.int32),
            window_export=UvaBufferPool(max_reqs, torch.int64),
            window_import=UvaBufferPool(max_reqs, torch.int64),
            window_valid=UvaBufferPool(max_reqs, torch.bool),
            boundary_export=UvaBufferPool(max_reqs, torch.int64),
            boundary_import=UvaBufferPool(max_reqs, torch.int64),
            boundary_valid=UvaBufferPool(max_reqs, torch.bool),
        )

    def compressor_link_pools(
        self, tail_size: int, min_elems: int
    ) -> tuple[UvaBufferPool, UvaBufferPool, UvaBufferPool]:
        pools = self.compressor_links.get(tail_size)
        if pools is None:
            cap = max(1, min_elems)
            pools = (
                UvaBufferPool(cap, torch.int64),
                UvaBufferPool(cap, torch.int64),
                UvaBufferPool(cap, torch.bool),
            )
            self.compressor_links[tail_size] = pools
        return pools


@dataclass
class _BoundarySkipStaging:
    """Pre-allocated pinned H2D staging pools for boundary-skip and replay
    request index uploads, eliminating pageable H2D stream-drain stalls."""

    is_boundary_req: PinnedH2DBufferPool
    full_req_idx: PinnedH2DBufferPool
    dummy_qsl: PinnedH2DBufferPool
    active_replay_reqs: PinnedH2DBufferPool
    active_replay_qsl: PinnedH2DBufferPool

    @classmethod
    def allocate(cls, max_reqs: int) -> "_BoundarySkipStaging":
        return cls(
            is_boundary_req=PinnedH2DBufferPool(max_reqs, torch.bool),
            full_req_idx=PinnedH2DBufferPool(max_reqs, torch.int64),
            dummy_qsl=PinnedH2DBufferPool(2, torch.int32),
            active_replay_reqs=PinnedH2DBufferPool(max_reqs, torch.int64),
            active_replay_qsl=PinnedH2DBufferPool(max_reqs + 1, torch.int32),
        )


def _upload_np(
    arr: np.ndarray,
    device: torch.device,
    pool: UvaBufferPool | None,
    *,
    device_copy: bool = False,
) -> torch.Tensor:
    """Upload a NumPy array without pageable HtoD sync when staging is available."""
    if pool is not None and device.type == current_platform.device_type:
        flat = arr.reshape(-1)
        uploaded = pool.copy_to_gpu(flat) if device_copy else pool.copy_to_uva(flat)
        return uploaded.view(arr.shape)
    return torch.from_numpy(arr).to(device, non_blocking=True)


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Hands the batch's replay starts to the sliding-window builders."""

    def __init__(self, replay_start: torch.Tensor) -> None:
        self.replay_start = replay_start

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if isinstance(attn_metadata_builder, DeepseekSparseSWAMetadataBuilder):
            return {"replay_start": self.replay_start[:num_reqs]}
        return {}


class TokenParallelAttnMetadata(ModelSpecificAttnMetadata):
    """Hands the token-parallel builders the metadata of every rank's rows
    that each rank can compute itself (the positions, compressed slot
    mappings, and compressor chunk-linking keys, which the builders would
    gather otherwise), and the batch's replay starts."""

    def __init__(
        self,
        replay_start: torch.Tensor | None,
        cache_positions: torch.Tensor,
        cache_slot_mappings: dict[int, torch.Tensor],
        compressor_links: dict[int, tuple[torch.Tensor, int]] | None = None,
    ) -> None:
        self.replay_start = replay_start
        self.cache_positions = cache_positions
        # By builder id.
        self.cache_slot_mappings = cache_slot_mappings
        self.compressor_links = {} if compressor_links is None else compressor_links

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if isinstance(attn_metadata_builder, DeepseekV41SparseSWAMetadataBuilder):
            kwargs: dict[str, Any] = {"cache_positions": self.cache_positions}
            if self.replay_start is not None:
                kwargs["replay_start"] = self.replay_start[:num_reqs]
            return kwargs
        if isinstance(attn_metadata_builder, CompressorMetadataBuilder):
            link = self.compressor_links.get(id(attn_metadata_builder))
            if link is not None:
                all_keys, num_rows = link
                return {"pcp_all_keys": all_keys, "pcp_num_rows": num_rows}
            return {}
        slot_mapping = self.cache_slot_mappings.get(id(attn_metadata_builder))
        return {} if slot_mapping is None else {"cache_slot_mapping": slot_mapping}


def token_parallel_cache_slot_mappings(
    attn_groups: list[list[AttentionGroup]],
    ubatch_idx: int,
    input_batch: InputBatch,
    block_tables: tuple[torch.Tensor, ...],
    slot_mappings: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """By builder id, the compressed slot mappings of every rank's rows
    (`slot_mappings`, padded to the ranks' shards) that the compressed-KV and
    compressed-indexer builders write: one kernel over the whole batch per KV
    cache group and ratio, the same values the ranks' shards would gather."""
    by_builder: dict[int, torch.Tensor] = {}
    by_key: dict[tuple[int, int, int, int, int], torch.Tensor] = {}
    num_reqs = input_batch.num_reqs_after_padding
    for group_idx, groups in enumerate(attn_groups):
        for attn_group in groups_with_metadata_builders(groups):
            builder = attn_group.get_metadata_builder(ubatch_idx)
            if (
                not isinstance(
                    builder,
                    (
                        DeepseekV4SparseMLAMetadataBuilder,
                        DeepseekV32IndexerMetadataBuilder,
                    ),
                )
                or builder.compress_ratio <= 1
            ):
                continue
            dcp_world_size = int(getattr(builder, "dcp_world_size", 1))
            cp_interleave = int(getattr(builder, "cp_kv_cache_interleave_size", 1))
            key = (
                group_idx,
                builder.compress_ratio,
                int(builder.kv_cache_spec.num_states),
                dcp_world_size,
                cp_interleave,
            )
            if key not in by_key:
                by_key[key] = get_compressed_slot_mapping(
                    slot_mappings.shape[1],
                    slot_mappings[group_idx],
                    input_batch.query_start_loc[: num_reqs + 1],
                    input_batch.seq_lens[:num_reqs],
                    block_tables[group_idx][:num_reqs].clamp(min=0),
                    key[2],
                    key[1],
                    dcp_world_size=dcp_world_size,
                    cp_interleave=cp_interleave,
                )
            by_builder[id(builder)] = by_key[key]
    return by_builder


def token_parallel_compressor_links(
    attn_groups: list[list[AttentionGroup]],
    ubatch_idx: int,
    query_start_loc: np.ndarray,
    num_tokens: int,
    num_padded: int,
    tp_size: int,
    block_tables: tuple[torch.Tensor, ...],
    cache_positions: torch.Tensor,
    staging: _TokenParallelStaging | None = None,
) -> dict[int, tuple[torch.Tensor, int]]:
    """By builder id, `(all_keys, num_rows)` for every `CompressorMetadataBuilder`
    in token-parallel mode, computed locally from the batch's full block table
    and positions so `_link_pcp_chunks` skips its key all-gather and sizes the
    runtime `prev_rows` tail gather to `num_rows` instead of `2 * max_num_seqs`."""
    if tp_size <= 1:
        return {}
    targets: list[tuple[int, CompressorMetadataBuilder]] = []
    for group_idx, groups in enumerate(attn_groups):
        for attn_group in groups_with_metadata_builders(groups):
            builder = attn_group.get_metadata_builder(ubatch_idx)
            if isinstance(builder, CompressorMetadataBuilder) and builder.pcp_size > 1:
                targets.append((group_idx, builder))
    if not targets:
        return {}

    shards = [
        token_parallel_shard(query_start_loc, num_tokens, num_padded, tp_size, rank)
        for rank in range(tp_size)
    ]
    shard = shards[0][3]
    if shard <= 0:
        return {}
    num_rows = min(shard, max(selected.size for selected, _, _, _ in shards))
    device = cache_positions.device

    by_tail: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    by_key: dict[tuple[int, int], tuple[torch.Tensor, int]] = {}
    by_builder: dict[int, tuple[torch.Tensor, int]] = {}
    for group_idx, builder in targets:
        tail_size = int(builder.tail_size)
        if tail_size not in by_tail:
            req_idx = np.zeros((tp_size, num_rows, tail_size), dtype=np.int64)
            tok_idx = np.zeros((tp_size, num_rows, tail_size), dtype=np.int64)
            valid = np.zeros((tp_size, num_rows, tail_size), dtype=bool)
            offsets = np.arange(tail_size, dtype=np.int64)
            for rank, (selected, local_lens, _, _) in enumerate(shards):
                n = min(selected.size, num_rows)
                if n == 0:
                    continue
                local_qsl = np.zeros(n + 1, dtype=np.int64)
                np.cumsum(local_lens[:n], out=local_qsl[1:])
                starts = local_qsl[:-1]
                ends = local_qsl[1:]
                nonempty = ends > starts
                last = np.maximum(ends - 1, 0)
                local_toks = last[:, None] - offsets[None, :]
                mask = nonempty[:, None] & (local_toks >= starts[:, None])
                req_idx[rank, :n] = selected[:n, None]
                tok_idx[rank, :n] = rank * shard + np.maximum(local_toks, 0)
                valid[rank, :n] = mask
            req_pool: UvaBufferPool | None = None
            tok_pool: UvaBufferPool | None = None
            valid_pool: UvaBufferPool | None = None
            if staging is not None and device.type == current_platform.device_type:
                req_pool, tok_pool, valid_pool = staging.compressor_link_pools(
                    tail_size, req_idx.size
                )
            req_gpu = _upload_np(req_idx, device, req_pool)
            tok_gpu = _upload_np(tok_idx, device, tok_pool)
            valid_gpu = _upload_np(valid, device, valid_pool)
            by_tail[tail_size] = (
                req_gpu,
                cache_positions[tok_gpu].to(torch.int64),
                valid_gpu,
            )

        key = (group_idx, tail_size)
        if key not in by_key:
            req_gpu, pos_gpu, valid_gpu = by_tail[tail_size]
            blocks = block_tables[group_idx][req_gpu, 0].to(torch.int64)
            all_keys = torch.where(
                valid_gpu & (blocks > 0), (blocks << 32) | pos_gpu, -1
            ).flatten()
            by_key[key] = (all_keys, num_rows)
        by_builder[id(builder)] = by_key[key]
    return by_builder


def graph_trim_threshold(
    configured: int, window: int, token_parallel_min_tokens: int | None
) -> int:
    """The smallest PIECEWISE graph that breaks out to the replay batch: the
    configured trim threshold, or the smallest token-parallel graph, whose
    hand-off to the replay layers is a graph break anyway."""
    if configured <= window:
        raise ValueError(
            "decoder_replay_trim_threshold must exceed the replay window "
            f"of {window} tokens: smaller graphs have nothing to trim"
        )
    if token_parallel_min_tokens is None:
        return configured
    return min(configured, token_parallel_min_tokens)


def _skip_tail_min_remaining(vllm_config: VllmConfig, window: int) -> int | None:
    """How many of a prompt's last tokens replay; None turns this off. A chunk ending
    before them replays one row (DeepInfer's clip_prefix), and rows they hold read
    none before them. A chunk whose window reaches back past them must run with a
    replay batch, which hides those rows: eager, or in a PIECEWISE graph that
    breaks out to one (`requires_eager`). The second window covers the few tokens
    MTP lookahead or max_model_len shave off a chunk."""
    scheduler = vllm_config.scheduler_config
    spec = vllm_config.speculative_config
    draft_slots = dropped_drafts = 0
    if spec is not None:
        draft_slots = spec.max_num_new_slots_for_drafting
        if spec.enable_adaptive_verification:
            dropped_drafts = spec.num_speculative_tokens
    # Each scheduled request takes draft_slots off the input budget, and
    # adaptive verification may drop every draft before graph dispatch.
    max_reqs = scheduler.max_num_seqs
    min_cut_step = (
        min(
            scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens,
            scheduler.max_num_batched_tokens - max_reqs * draft_slots,
        )
        - max_reqs * dropped_drafts
    )
    if scheduler.long_prefill_token_threshold > 0:
        min_cut_step = min(min_cut_step, scheduler.long_prefill_token_threshold)
    if min_cut_step <= window:
        return None
    return 2 * window


def token_parallel_shard(
    query_start_loc: np.ndarray,
    num_tokens: int,
    num_padded: int,
    tp_size: int,
    tp_rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """This rank's contiguous share of a batch's token rows, as requests.

    Every rank takes `ceil(num_padded / tp_size)` rows. Returns the requests
    with rows in this rank's share (the first request, with none, when the
    share holds no real row), their row counts in it, their rows past it, and
    the share size.
    """
    shard = -(-num_padded // tp_size)
    lo = tp_rank * shard
    hi = max(lo, min(lo + shard, num_tokens))
    local_ends = np.clip(query_start_loc[1:], lo, hi)
    local_lens = local_ends - np.clip(query_start_loc[:-1], lo, hi)
    selected = np.flatnonzero(local_lens > 0)
    later = query_start_loc[1:] - local_ends
    if selected.size == 0:
        selected = np.zeros(1, dtype=np.int64)
        later = np.diff(query_start_loc)
    return (
        selected,
        local_lens[selected].astype(np.int32),
        later[selected].astype(np.int32),
        shard,
    )


def replay_shard_row_sizes(
    query_start_loc: np.ndarray,
    kept_lens: np.ndarray,
    num_padded: int,
    tp_size: int,
) -> tuple[tuple[int, ...], int]:
    """Per-rank owned replay row counts and token-parallel shard width."""
    shard = -(-num_padded // tp_size)
    ends = query_start_loc[1:]
    starts = ends - kept_lens
    sizes = tuple(
        int(
            np.maximum(
                0,
                np.minimum(ends, (rank + 1) * shard) - np.maximum(starts, rank * shard),
            ).sum()
        )
        for rank in range(tp_size)
    )
    return sizes, shard


def token_parallel_window_rows(
    query_start_loc: np.ndarray,
    num_tokens: int,
    shard: int,
    tp_size: int,
    window: int,
) -> list[np.ndarray]:
    """Per rank, the rows of its share whose SWA KV the other ranks cache too.

    Each request's last `window` rows feed its next chunk's window (or the
    decoder's), and the `window` rows before a share's first row, within that
    row's request, feed the window of that share's first queries. The rows are
    local to the share, in order.
    """
    rows = tail_window_mask(query_start_loc, tp_size * shard, window)
    starts, ends = query_start_loc[:-1], query_start_loc[1:]
    for rank in range(1, tp_size):
        first = rank * shard
        if first >= num_tokens:
            break
        req = int(np.searchsorted(ends, first, side="right"))
        rows[max(int(starts[req]), first - window) : first] = True
    return [np.flatnonzero(rows[r * shard : (r + 1) * shard]) for r in range(tp_size)]


class DeepseekV41ModelState(DefaultModelState):
    """DefaultModelState plus the engram lookback window and SWA bounded replay.

    The engram n-gram hash needs the ids of the `depth` tokens preceding
    each request's chunk start (see `common/engram.py`). The runner keeps
    the full token history on device, so the window is gathered there every
    step: exact for prompt and generated tokens alike, whatever instance
    produced their KV.

    SWA bounded replay (`CacheConfig.swa_bounded_replay`) keeps the
    sliding-window KV out of prefix caching and rebuilds it after a prefix hit
    by recomputing the hit's last window; the scheduler tells each request the
    position from which it holds window KV (`NewRequestData.replay_start`).
    `prepare_attn` gathers those per batch, pads the replayed tokens' slots
    in the prefix-cacheable groups so the cached KV stays as is, and hands the
    starts to the sliding-window metadata builders, whose kernels read no
    window KV below them. With the decoder side on
    (`model.decoder_replay_layers`) it also prepares the replay layers'
    batch in eager steps: each prefill's last `window` rows (one row for a
    chunk far from its prompt's end) as a sub-batch with metadata and a forward
    context of its own, like a microbatch. Under dual batch overlap every
    microbatch has its own replay starts and replay batch.
    """

    request_inputs = ("lookback_token_ids",)
    request_history_inputs = request_inputs

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        max_local_reqs = self.max_num_reqs * (2 if self.pcp_size > 1 else 1)
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full(
                (max_local_reqs, depth), -1, dtype=torch.int32, device=device
            )

        num_ubatches = get_num_ubatches(vllm_config.parallel_config)
        # Per request state index; batches gather from it (see prepare_attn).
        self._replay_start_np = np.zeros(self.max_num_reqs, dtype=np.int32)
        # The step's replay starts, per microbatch.
        self._replay_start = [
            torch.zeros(max_local_reqs, dtype=torch.int32, device=device)
            for _ in range(num_ubatches)
        ]
        self._replay_start_staging = [
            UvaBufferPool(max_local_reqs, torch.int32) for _ in range(num_ubatches)
        ]
        self._replay_start_dirty: list[bool] = [False] * num_ubatches
        self._boundary_replay_end_np = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._boundary_replay_end = [
            torch.zeros(max_local_reqs, dtype=torch.int32, device=device)
            for _ in range(num_ubatches)
        ]
        self._boundary_replay_end_staging = [
            UvaBufferPool(max_local_reqs, torch.int32) for _ in range(num_ubatches)
        ]
        self._boundary_skip_staging = _BoundarySkipStaging.allocate(max_local_reqs)
        self._arange_tokens = torch.arange(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self._arange_tokens_i32 = torch.arange(
            self.max_num_tokens, dtype=torch.int32, device=device
        )
        self._arange_reqs = torch.arange(
            max_local_reqs, dtype=torch.int64, device=device
        )
        self._dummy_qsl_one = torch.tensor([0, 1], dtype=torch.int32, device=device)
        self._dp_boundary_skip_agreed: torch.Tensor | None = None
        self._dp_boundary_skip_remaining: int = 0
        self._dp_replay_agreed: torch.Tensor | None = None
        self._dp_replay_remaining: int = 0
        self._boundary_cache: DeepseekV4BoundaryCache | None = getattr(
            model, "boundary_cache", None
        )
        self._boundary_group_id: int | None = None
        self._encoder_prefix_metadata_prefixes: set[str] = getattr(
            model, "encoder_prefix_metadata_prefixes", set()
        )
        self._decoder_boundary_metadata_prefixes: set[str] = getattr(
            model, "decoder_boundary_metadata_prefixes", set()
        )
        self._encoder_prefix_attn_groups: list[list[AttentionGroup]] | None = None
        self._boundary_decoder_attn_groups: list[list[AttentionGroup]] | None = None
        # The replay window and the indices of the prefix-cacheable groups, from
        # the KV cache config on first use; None until then.
        self._replay: tuple[int, torch.Tensor] | None = None

        self.decoder_replay_layers: DecoderReplayLayers | None = getattr(
            model, "decoder_replay_layers", None
        )
        self.token_parallel_prefixes: set[str] = getattr(
            model, "token_parallel_prefixes", set()
        )
        from .model import token_parallel_min_tokens

        self.token_parallel_min_tokens = token_parallel_min_tokens(vllm_config)
        self._token_parallel_step = False
        self._token_parallel_attn_groups: list[list[AttentionGroup]] | None = None
        self._token_parallel_staging = [
            _TokenParallelStaging.allocate(max_local_reqs)
            for _ in range(num_ubatches if self.token_parallel_prefixes else 0)
        ]
        if self.decoder_replay_layers is not None:
            if self.pcp_size > 1:
                assert self.decoder_replay_layers.window >= 2 * self.pcp_size, (
                    "PCP replay requires window >= 2 * PCP size so each trimmed "
                    "request is represented on every rank."
                )
            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            # Requests whose earlier prefill chunk actually skipped replay rows.
            self._trimmed_replay_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._step_replay_max_tokens: list[int] = [0] * num_ubatches
            self._replay_batch_buffers = [
                _ReplayBatchBuffers.allocate(
                    max_local_reqs, self.max_num_tokens, device
                )
                for _ in range(num_ubatches)
            ]
            # The replay layers' and the first one's SWA attention groups, with a
            # metadata builder per microbatch.
            self._replay_attn_groups: (
                tuple[list[list[AttentionGroup]], list[list[AttentionGroup]]] | None
            ) = None
        layers = self.decoder_replay_layers
        compilation_config = vllm_config.compilation_config
        parallel_config = vllm_config.parallel_config
        # Replay graphs per microbatch slot.
        self.replay_cudagraphs: list[DecoderReplayCudaGraphManager] = []
        if (
            layers is not None
            and compilation_config.cudagraph_decoder_replay
            and not vllm_config.model_config.enforce_eager
            and is_breakable_cudagraph_enabled(compilation_config)
            and get_pp_group().is_first_rank
            # The graphs' fixed inputs hold no LoRA mapping and no None input ids.
            and vllm_config.lora_config is None
            and not vllm_config.model_config.enable_prompt_embeds
            # Microbatches take one hand-off in the replay layers, graph or not,
            # only under all-reduce-overlap (see DecoderReplayLayers).
            and (
                not parallel_config.use_ubatching
                or parallel_config.dbo_schedule == "all-reduce-overlap"
            )
        ):
            layers.trim_threshold = graph_trim_threshold(
                compilation_config.decoder_replay_trim_threshold,
                layers.window,
                self.token_parallel_min_tokens
                if self.token_parallel_prefixes
                else None,
            )
            self.replay_cudagraphs = [
                DecoderReplayCudaGraphManager(vllm_config, device, layers, ubatch_idx)
                for ubatch_idx in range(num_ubatches)
            ]
        # PIECEWISE CUDA graphs for DeepSeek-V4.1 encoder-only boundary-skip
        # subgraphs (`L0..19` on non-boundary decode rows, `L20..39` on all
        # rows), avoiding 25-42 ms eager Python dispatch stall on 8-GPU TP8.
        self.boundary_encoder_cudagraphs: list[BoundarySubgraphCudaGraphManager] = []
        self.boundary_decoder_cudagraphs: list[BoundarySubgraphCudaGraphManager] = []
        if (
            self._boundary_cache is not None
            and not vllm_config.is_dsv41_encoder_only_prefill
            and not vllm_config.model_config.enforce_eager
            and compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and is_breakable_cudagraph_enabled(compilation_config)
            and get_pp_group().is_first_rank
            and vllm_config.lora_config is None
            and not vllm_config.model_config.enable_prompt_embeds
            and not getattr(model, "use_sequence_parallel", False)
        ):
            hf_config = vllm_config.model_config.hf_config
            act_dtype = vllm_config.model_config.dtype
            assert isinstance(act_dtype, torch.dtype)
            hc_mult, hidden_size = hf_config.hc_mult, hf_config.hidden_size
            enc_specs: list[tuple[tuple[int, ...], torch.dtype, int | float | bool]] = [
                ((), torch.int32, 0),
                ((), torch.int64, 0),
            ]
            engram_hash = getattr(model, "engram_hash", None)
            if engram_hash is not None:
                num_engram_layers, max_ngram = engram_hash.multipliers.shape
                num_engram_heads = engram_hash.primes.shape[-1]
                enc_specs.append(
                    (
                        (num_engram_layers, (max_ngram - 1) * num_engram_heads),
                        torch.int32,
                        DEAD_ID,
                    )
                )
                enc_specs.append(((), torch.bool, False))
            dec_specs: list[tuple[tuple[int, ...], torch.dtype, int | float | bool]] = [
                ((hc_mult, hidden_size), act_dtype, 0),
                ((), torch.int64, 0),
                ((), torch.int32, 0),
                ((hc_mult,), torch.float32, 0),
            ]
            boundary_plan = resolve_dsv41_boundary_subgraph_plan(
                vllm_config, window=self._boundary_cache.window_size
            )
            encoder_sizes = list(boundary_plan.encoder_sizes)
            decoder_sizes = list(boundary_plan.decoder_sizes)
            decode_query_len = (
                vllm_config.num_scheduled_spec_tokens
                + self.num_new_sampled_tokens_per_step
            )
            enc_cg_mode = (
                CUDAGraphMode.FULL_AND_PIECEWISE
                if compilation_config.cudagraph_mode.has_full_cudagraphs()
                else CUDAGraphMode.PIECEWISE
            )
            enc_decode_query_lens = vllm_config.get_decode_cudagraph_query_lens(
                decode_query_len
            )
            enc_decode_req_sizes = (
                boundary_decode_request_sizes(vllm_config, encoder_sizes)
                if enc_cg_mode.has_full_cudagraphs()
                else None
            )
            spec_config = vllm_config.speculative_config
            enc_varlen_decode = enc_cg_mode.has_full_cudagraphs() and (
                (spec_config is not None and spec_config.enable_adaptive_verification)
                or (
                    decode_query_len > 1
                    and DeepseekV32IndexerMetadataBuilder.get_cudagraph_support(
                        vllm_config, cast(Any, None)
                    )
                    == AttentionCGSupport.ALWAYS
                )
            )
            # Boundary-skip steps always run single-batch (`disables_ubatching`),
            # so only ubatch slot 0 needs boundary subgraph CUDA graphs.
            boundary_cg_slots = 1
            self.boundary_encoder_cudagraphs = [
                BoundarySubgraphCudaGraphManager(
                    vllm_config,
                    device,
                    model,
                    cast(
                        Callable[..., tuple[torch.Tensor, ...]],
                        model._run_boundary_encoder_subgraph,
                    ),
                    encoder_sizes,
                    enc_specs,
                    cudagraph_mode=enc_cg_mode,
                    decode_query_lens=enc_decode_query_lens,
                    decode_request_sizes=enc_decode_req_sizes,
                    varlen_decode=enc_varlen_decode,
                    ubatch_idx=ubatch_idx,
                    label="boundary-skip encoder L0..19",
                )
                for ubatch_idx in range(boundary_cg_slots)
            ]
            self.boundary_decoder_cudagraphs = [
                BoundarySubgraphCudaGraphManager(
                    vllm_config,
                    device,
                    model,
                    cast(
                        Callable[..., tuple[torch.Tensor, ...]],
                        model._run_boundary_decoder_subgraph,
                    ),
                    decoder_sizes,
                    dec_specs,
                    ubatch_idx=ubatch_idx,
                    label="boundary-skip decoder L20..39",
                )
                for ubatch_idx in range(boundary_cg_slots)
            ]
        # Prefill steps replay PIECEWISE graphs (see `requires_eager`).
        self._piecewise_prefill = (
            compilation_config.cudagraph_mode.mixed_mode() == CUDAGraphMode.PIECEWISE
        )
        self._skip_tail_min_remaining: int | None = None
        if layers is not None:
            self._skip_tail_min_remaining = _skip_tail_min_remaining(
                vllm_config, layers.window
            )

    def _has_boundary_replay_reqs(
        self,
        num_computed_prefill_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        idx_mapping: np.ndarray | None,
    ) -> bool:
        if (
            idx_mapping is None
            or self._boundary_cache is None
            or self.vllm_config.is_dsv41_encoder_only_prefill
        ):
            return False
        boundary_end = self._boundary_replay_end_np[idx_mapping]
        return bool(
            (
                is_prefilling
                & (boundary_end > 0)
                & (num_computed_prefill_tokens < boundary_end)
            ).any()
        )

    def disables_ubatching(
        self,
        prefill_len: np.ndarray,
        num_computed_prefill_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        num_tokens: int,
        idx_mapping: np.ndarray | None = None,
    ) -> bool:
        """Disable DBO on encoder-only boundary-replay steps so ubatch 0 and
        ubatch 1 never diverge between 40L full forward and 20L boundary-skip."""
        return self._has_boundary_replay_reqs(
            num_computed_prefill_tokens, is_prefilling, idx_mapping
        )

    def _compute_boundary_skip_local_vote(
        self,
        *,
        is_dummy_batch: bool,
        num_tokens: int,
        num_reqs: int,
        prefilling: np.ndarray | None = None,
        idx_mapping_np: np.ndarray | None = None,
        start_pos: np.ndarray | None = None,
        num_drafts: np.ndarray | None = None,
        scheduled_upper: np.ndarray | None = None,
        q_lens: np.ndarray | None = None,
        req_ids: Sequence[str] | None = None,
    ) -> tuple[int, ...]:
        """Compute the 9-element int32 DP vote vector for boundary-skip."""
        if is_dummy_batch:
            return (0, 0, 1, max(num_tokens, 1), 0, 1, 0, 0, 0)
        assert prefilling is not None
        assert idx_mapping_np is not None
        assert start_pos is not None
        assert scheduled_upper is not None
        b_end = self._boundary_replay_end_np[idx_mapping_np]
        has_drafts = (
            num_drafts[:num_reqs] > 0
            if num_drafts is not None
            else np.zeros(num_reqs, dtype=bool)
        )
        is_boundary_req = (
            prefilling
            & ~has_drafts
            & (b_end > 0)
            & (start_pos + scheduled_upper <= b_end)
        )
        has_boundary = bool(is_boundary_req.any())
        full_req_idx_np = np.flatnonzero(~is_boundary_req)
        has_full = full_req_idx_np.size > 0
        if q_lens is not None:
            num_full_tokens = int(q_lens[full_req_idx_np].sum()) if has_full else 0
            local_full_max_q = (
                max(
                    int(q_lens[full_req_idx_np].max()),
                    int(scheduled_upper[full_req_idx_np].max()),
                )
                if has_full
                else 0
            )
        else:
            boundary_req_idx_np = np.flatnonzero(is_boundary_req)
            num_boundary_tokens = (
                int(scheduled_upper[boundary_req_idx_np].sum())
                if boundary_req_idx_np.size > 0
                else 0
            )
            num_full_tokens = (num_tokens - num_boundary_tokens) if has_full else 0
            local_full_max_q = (
                int(scheduled_upper[full_req_idx_np].max()) if has_full else 0
            )
        local_full_num_reqs = int(full_req_idx_np.size)
        local_full_has_prefill = (
            bool(prefilling[full_req_idx_np].any()) if has_full else False
        )
        local_enc_pure_decode = has_full and not local_full_has_prefill
        local_enc_uniform_q = get_uniform_decode_token_count(
            local_full_num_reqs,
            num_full_tokens,
            local_full_max_q,
            local_enc_pure_decode,
        )
        local_full_has_mm = False
        encoder_cache = (
            getattr(self, "encoder_cache", None)
            if getattr(self, "supports_mm_inputs", False)
            else None
        )
        if (
            has_full
            and local_full_has_prefill
            and encoder_cache is not None
            and req_ids is not None
        ):
            for req_i in full_req_idx_np:
                if not prefilling[req_i]:
                    continue
                mm_features = encoder_cache.mm_features.get(req_ids[req_i])
                if not mm_features:
                    continue
                s = int(start_pos[req_i])
                e = s + int(scheduled_upper[req_i])
                if s < e:
                    lo, hi = get_mm_features_in_window(mm_features, start=s, end=e)
                    if lo < hi:
                        local_full_has_mm = True
                        break
        return (
            int(has_boundary),
            int(has_full),
            max(num_full_tokens, 1),
            max(num_tokens, 1),
            int(local_full_has_prefill),
            max(local_full_num_reqs, 1),
            local_enc_uniform_q or 0,
            local_full_max_q,
            int(local_full_has_mm),
        )

    def _compute_replay_dp_local_vote(
        self,
        batch_req_state: Any,
        dummy_run: bool,
        num_computed_tokens_np: np.ndarray | None,
    ) -> tuple[int, int, int] | None:
        """Compute local 3-int replay vote `(local_need, num_padded, valid)` to
        piggyback onto `dispatch_cg_and_sync_dp` on unified DP8+EP8 runs,
        eliminating the second cross-DP `cpu_all_reduce_` barrier in
        `_prepare_replay_batch`."""
        layers = getattr(self, "decoder_replay_layers", None)
        keeps_rows_table = getattr(self, "_keeps_rows_np", None)
        if (
            layers is None
            or keeps_rows_table is None
            or getattr(self, "pcp_size", 1) > 1
            or self.vllm_config.parallel_config.data_parallel_size <= 1
        ):
            return None
        if dummy_run or batch_req_state is None:
            # Idle DP ranks construct a dummy batch (`seq_lens == query_lens`,
            # `prefilling` all False), which `_compute_replay_trim_plan` always
            # maps to `is_dummy=True`, `num_padded=1`, `local_need=False`.
            return (0, 1, 1)
        if num_computed_tokens_np is None:
            return (0, 1, 0)
        spec_config = self.vllm_config.speculative_config
        if (
            spec_config is not None
            and spec_config.enable_adaptive_verification
            and batch_req_state.num_draft_tokens_np is not None
        ):
            # Adaptive verification may resize decode query lengths after DP sync;
            # signal fallback so all ranks take `_agree_across_dp` instead.
            return (0, 1, 0)
        num_reqs = len(batch_req_state.req_ids)
        if num_reqs <= 0:
            return (0, 1, 1)
        idx_mapping_np = batch_req_state.idx_mapping_np[:num_reqs]
        query_lens = batch_req_state.num_scheduled_tokens[:num_reqs]
        seq_lens = num_computed_tokens_np[idx_mapping_np] + query_lens
        prefilling = batch_req_state.is_prefilling_np[:num_reqs]
        keeps_rows = keeps_rows_table[idx_mapping_np]
        kept_lens, _, _, is_dummy, local_need = _compute_replay_trim_plan(
            query_lens=query_lens,
            seq_lens=seq_lens,
            prefilling=prefilling,
            keeps_rows=keeps_rows,
            prefill_len=batch_req_state.prefill_len_np[:num_reqs],
            computed=batch_req_state.num_computed_prefill_tokens_np[:num_reqs],
            window=layers.window,
            skip_tail_min_remaining=self._skip_tail_min_remaining,
            is_capture=False,
            force_replay_batch=False,
        )
        num_tokens = int(kept_lens.sum())
        replay_cgs = getattr(self, "replay_cudagraphs", None)
        cudagraphs = replay_cgs[0] if replay_cgs else None
        if cudagraphs is not None and not is_dummy:
            local_need |= num_tokens <= cudagraphs.max_num_tokens
        return (int(local_need), max(num_tokens, 1), 1)

    def get_extra_dp_sync_values(
        self,
        batch_req_state: Any,
        num_tokens: int,
        dummy_run: bool,
        *,
        num_computed_tokens_np: np.ndarray | None = None,
    ) -> tuple[int, ...] | None:
        """Piggyback either the 9 boundary-skip DP agreement values or the 3
        unified-DP replay agreement values onto the step's primary
        `dispatch_cg_and_sync_dp` collective so `prepare_attn` never pays a
        second cross-DP `cpu_all_reduce_` barrier."""
        if (
            getattr(self, "_boundary_cache", None) is None
            or getattr(self, "_boundary_group_id", None) is None
            or self.vllm_config.is_dsv41_encoder_only_prefill
            or self.vllm_config.parallel_config.data_parallel_size <= 1
        ):
            if self.vllm_config.is_dsv41_encoder_only_prefill:
                return None
            return self._compute_replay_dp_local_vote(
                batch_req_state, dummy_run, num_computed_tokens_np
            )
        if dummy_run or batch_req_state is None:
            return self._compute_boundary_skip_local_vote(
                is_dummy_batch=True,
                num_tokens=num_tokens,
                num_reqs=0,
            )
        num_reqs = len(batch_req_state.req_ids)
        return self._compute_boundary_skip_local_vote(
            is_dummy_batch=False,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            prefilling=batch_req_state.is_prefilling_np[:num_reqs],
            idx_mapping_np=batch_req_state.idx_mapping_np[:num_reqs],
            start_pos=batch_req_state.num_computed_prefill_tokens_np[:num_reqs],
            num_drafts=batch_req_state.num_draft_tokens_np,
            scheduled_upper=batch_req_state.num_scheduled_tokens[:num_reqs],
            req_ids=batch_req_state.req_ids,
        )

    def on_dp_sync(self, dp_sync_state: Any, num_ubatches: int = 1) -> None:
        extra = (
            getattr(dp_sync_state, "extra_dp_sync", None)
            if dp_sync_state is not None
            else None
        )
        if extra is not None and extra.shape[0] == 9:
            self._dp_boundary_skip_agreed = extra
            self._dp_boundary_skip_remaining = max(1, int(num_ubatches))
            self._dp_replay_agreed = None
            self._dp_replay_remaining = 0
        elif (
            extra is not None
            and extra.shape[0] == 3
            and num_ubatches == 1
            and bool((extra[2] == 1).all())
        ):
            self._dp_boundary_skip_agreed = None
            self._dp_boundary_skip_remaining = 0
            self._dp_replay_agreed = extra[:2]
            self._dp_replay_remaining = 1
        else:
            self._dp_boundary_skip_agreed = None
            self._dp_boundary_skip_remaining = 0
            self._dp_replay_agreed = None
            self._dp_replay_remaining = 0

    def requires_eager(
        self,
        prefill_len: np.ndarray,
        num_computed_prefill_tokens: np.ndarray,
        is_prefilling: np.ndarray,
        num_tokens: int,
        idx_mapping: np.ndarray | None = None,
    ) -> bool:
        """A continuation chunk that starts before its prompt's tail ends its
        first window reads replay rows earlier chunks skipped
        (`_skip_tail_min_remaining`), which only a replay batch hides: eager
        steps and PIECEWISE graphs that break out to one have it.

        Steps containing DeepSeek-V4.1 encoder-only boundary-replay tokens also
        run eager so `DeepseekV4Model` can skip L0..19 for those tokens while
        keeping pure-decode steps on FULL CUDA graphs."""
        if self._has_boundary_replay_reqs(
            num_computed_prefill_tokens, is_prefilling, idx_mapping
        ):
            return True
        remaining = self._skip_tail_min_remaining
        if remaining is None:
            return False
        layers = self.decoder_replay_layers
        assert layers is not None
        if self._piecewise_prefill and layers.graph_uses_replay_batch(num_tokens):
            return False
        window = layers.window
        # Prefix-hit / P->D SWA-replayed requests (`replay_start > 0`) already
        # mask below `replay_start` inside SWA metadata and never ran earlier
        # trimmed local prefill chunks; excluding them prevents spurious eager
        # fallback on Decode when `long_prefill_token_threshold == 0`.
        not_replayed = (
            self._replay_start_np[idx_mapping] == 0 if idx_mapping is not None else True
        )
        # Only requests whose earlier chunk actually trimmed replay rows lack
        # replay-layer window KV. Continuation chunks of untrimmed micro-chunk
        # prefills (e.g. PIECEWISE graphs below trim_threshold) already wrote
        # full window KV and can stay on PIECEWISE graphs without forcing eager.
        trimmed_replay = getattr(self, "_trimmed_replay_np", None)
        has_trimmed_replay = (
            trimmed_replay[idx_mapping]
            if trimmed_replay is not None and idx_mapping is not None
            else True
        )
        return bool(
            (
                is_prefilling
                & not_replayed
                & has_trimmed_replay
                & (num_computed_prefill_tokens > 0)
                & (prefill_len > remaining)
                & (num_computed_prefill_tokens < prefill_len - remaining + window)
            ).any()
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self._replay_start_np[req_index] = new_req_data.replay_start
        self._boundary_replay_end_np[req_index] = new_req_data.boundary_replay_end
        if self.decoder_replay_layers is not None:
            self._trimmed_replay_np[req_index] = False
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (
                params is not None
                and (
                    params.prompt_logprobs is not None
                    or params.prompt_logprob_token_ids is not None
                )
            ) or self.vllm_config.aux_output_config.enable_return_routed_experts

    def _get_mm_gather_min_positions(
        self, input_batch: InputBatch
    ) -> np.ndarray | None:
        """Skip multimodal embedding gather for boundary-cached Decode tokens.

        On Decode (`boundary_cache is not None` and not encoder-only prefill),
        non-draft requests whose entire scheduled step lies within
        `boundary_replay_end` skip L0..19 via `boundary_cache` (`h_20`), so
        they never run `embed_tokens` or require cached vision embeddings.
        Requests running L0..19 (past `boundary_replay_end`, fallback full
        prefill, or unchunked straddling steps) gather embeddings normally.
        """
        if (
            self._boundary_cache is None
            or self.vllm_config.is_dsv41_encoder_only_prefill
        ):
            return None
        num_reqs = input_batch.num_reqs
        b_end = self._boundary_replay_end_np[input_batch.idx_mapping_np[:num_reqs]]
        if not b_end.any():
            return None
        q_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        scheduled_upper = (
            input_batch.num_scheduled_tokens[:num_reqs]
            if input_batch.num_scheduled_tokens is not None
            else q_lens
        )
        start_pos = input_batch.num_computed_tokens_np[:num_reqs]
        is_boundary_req = (b_end > 0) & (start_pos + scheduled_upper <= b_end)
        num_drafts = input_batch.num_draft_tokens_per_req
        if num_drafts is not None:
            is_boundary_req = is_boundary_req & (num_drafts[:num_reqs] <= 0)
        if not is_boundary_req.any():
            return None
        return np.where(is_boundary_req, b_end, 0)

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self.lookback_token_ids is None:
            return model_inputs
        self._fill_lookback(input_batch, req_states)
        model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def _fill_lookback(self, input_batch: InputBatch, req_states: RequestState) -> None:
        """Gather the batch's lookback windows into `lookback_token_ids`."""
        window = self.lookback_token_ids
        assert window is not None
        all_token_ids = req_states.all_token_ids.gpu
        depth = window.shape[1]
        _gather_lookback_kernel[(window.shape[0],)](
            window,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            all_token_ids,
            all_token_ids.stride(0),
            input_batch.idx_mapping.shape[0],
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.lookback_token_ids is not None:
            # The captured graph reads this buffer; replays refill it in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        if self._replay is None:
            self._replay = self._init_replay(kv_cache_config)
        if self._boundary_cache is not None and self._boundary_group_id is None:
            self._boundary_group_id = next(
                (
                    gid
                    for gid, group in enumerate(kv_cache_config.kv_cache_groups)
                    if self._boundary_cache.prefix in group.layer_names
                ),
                None,
            )
        is_target_attn = self._is_target_attn_groups(attn_groups)
        can_boundary_skip = (
            self._boundary_cache is not None
            and not self.vllm_config.is_dsv41_encoder_only_prefill
            and is_target_attn
        )
        if can_boundary_skip:
            self.model.set_boundary_skip_batch(None, ubatch_idx)
        if self.decoder_replay_layers is not None and self._replay_attn_groups is None:
            # Builder init uploads to the device: build on the first (warmup) batch.
            self._init_replay_attn_groups(attn_groups, kv_cache_config)
        window, cacheable_groups = self._replay
        replay_start: torch.Tensor | None = None
        if window or self.decoder_replay_layers is not None:
            num_reqs = input_batch.num_reqs
            # Decode rows sit above the hit, so only prefills carry a replay
            # start; dummy batches (captures, profiling) carry none.
            if not input_batch.has_prefill:
                replay_has_nonzero = False
                boundary_has_nonzero = False
                boundary_end_np: np.ndarray | None = None
                replay_start = self._zero_replay_start(num_reqs, ubatch_idx)
            else:
                idx_slice = input_batch.idx_mapping_np[:num_reqs]
                prefill_mask = input_batch.is_prefilling_np[:num_reqs]
                replay_start_np = np.where(
                    prefill_mask,
                    self._replay_start_np[idx_slice],
                    0,
                ).astype(np.int32)
                boundary_end_np = np.where(
                    prefill_mask,
                    self._boundary_replay_end_np[idx_slice],
                    0,
                ).astype(np.int32)
                replay_has_nonzero = bool(replay_start_np.any())
                boundary_has_nonzero = bool(boundary_end_np.any())
                replay_start = self._upload_replay_start(
                    replay_start_np,
                    num_reqs,
                    ubatch_idx,
                )
            local_slot_mappings = slot_mappings
            if window and self.pcp_size > 1:
                local_slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                    get_pcp_group().rank_in_group
                ]
            if window and (replay_has_nonzero or boundary_has_nonzero):
                assert boundary_end_np is not None
                boundary_end = self._upload_boundary_replay_end(
                    boundary_end_np, num_reqs, ubatch_idx
                )
                # The replayed tokens rebuild window KV only: their slots in the
                # prefix-cacheable groups are padded so the cached KV stays as is.
                _pad_replayed_slots_kernel[(num_reqs,)](
                    local_slot_mappings,
                    local_slot_mappings.stride(0),
                    cacheable_groups,
                    input_batch.query_start_loc,
                    input_batch.positions,
                    replay_start,
                    boundary_end,
                    window,
                    PAD_SLOT_ID,
                    NUM_GROUPS=cacheable_groups.numel(),
                    BLOCK=1024,
                )
            if window and self.pcp_size > 1:
                # Peers may have no replay rows. All ranks publish their masked
                # cacheable slots in the same order as the gathered KV payload.
                slot_mappings[cacheable_groups] = get_pcp_group().all_gather(
                    local_slot_mappings[cacheable_groups], dim=1
                )
            assert model_specific_attn_metadata is None
            model_specific_attn_metadata = ReplayAttnMetadata(replay_start)
        boundary_skip = (
            self._prepare_boundary_skip_batch(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
                ubatch_idx=ubatch_idx,
            )
            if can_boundary_skip and not for_capture
            else None
        )
        if boundary_skip is not None:
            if self.token_parallel_prefixes:
                self._token_parallel_step = False
                self.model.set_token_parallel_step(False)
            if self.decoder_replay_layers is not None:
                self.decoder_replay_layers.set_replay_batch(None, ubatch_idx)
            if boundary_skip.decoder_forward_context is not None:
                # Both L0..19 (`full_forward_context`) and L20..39
                # (`decoder_forward_context`) override the outer ForwardContext,
                # so skip the redundant outer 40-layer metadata build.
                return cast(
                    dict[str, Any],
                    boundary_skip.decoder_forward_context.attn_metadata,
                )
        shards_rows = (
            boundary_skip is None
            and is_target_attn
            and bool(self.token_parallel_prefixes)
            and self._shards_rows(
                input_batch.num_tokens_after_padding,
                CUDAGraphMode.FULL if for_capture else cudagraph_mode,
                ubatch_idx,
            )
        )
        outer_attn_groups = (
            self._non_token_parallel_attn_groups(attn_groups)
            if shards_rows
            else attn_groups
        )
        if shards_rows and not any(outer_attn_groups):
            attn_metadata: dict[str, Any] = {}
        else:
            attn_metadata = self._build_attn_metadata(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                outer_attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        if boundary_skip is not None or not is_target_attn:
            return attn_metadata
        shard_metadata: dict[str, Any] = {}
        if shards_rows:
            shard_metadata = self._token_parallel_attn_metadata(
                input_batch,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
                ubatch_idx,
            )
            attn_metadata.update(
                {
                    prefix: shard_metadata[prefix]
                    for prefix in self.token_parallel_prefixes
                }
            )
            if (
                self._boundary_cache is not None
                and self.vllm_config.is_dsv41_encoder_only_prefill
            ):
                self._attach_boundary_tail_rows(
                    input_batch,
                    slot_mappings,
                    attn_metadata,
                    get_token_parallel_group(),
                    ubatch_idx=ubatch_idx,
                )
        active_slice = getattr(self, "_active_layer_slice", None)
        replay_cut = getattr(self.model, "decoder_replay_start", None)
        skip_replay_prep = (
            active_slice is not None
            and replay_cut is not None
            and active_slice[1] <= replay_cut
        )
        if self.decoder_replay_layers is not None and skip_replay_prep:
            self.decoder_replay_layers.set_replay_batch(None, ubatch_idx)
        elif self.decoder_replay_layers is not None:
            assert replay_start is not None
            self._prepare_replay_batch(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
                ubatch_idx=ubatch_idx,
            )
            layers = self.decoder_replay_layers
            replay_batch = layers.get_replay_batch(ubatch_idx)
            # A replay batch of a quarter of the rows or fewer gathers only its
            # rows; the first replay layer writes every row's KV from the shards.
            if (
                shard_metadata
                and replay_batch is not None
                and 4 * replay_batch.rows.numel() <= input_batch.num_tokens
            ):
                replay_batch.shard_write = True
                attn_metadata.update(
                    {prefix: shard_metadata[prefix] for prefix in layers.write_prefixes}
                )
        return attn_metadata

    def _non_token_parallel_attn_groups(
        self, attn_groups: list[list[AttentionGroup]]
    ) -> list[list[AttentionGroup]]:
        """Filter out attention groups whose layers are all overwritten by the
        token-parallel metadata pass."""
        tp_prefixes = self.token_parallel_prefixes
        return [
            [
                group
                for group in groups
                if not set(group.layer_names).issubset(tp_prefixes)
            ]
            for groups in attn_groups
        ]

    def _shards_rows(
        self, num_tokens: int, cudagraph_mode: CUDAGraphMode, ubatch_idx: int
    ) -> bool:
        """Whether this step shards the token-parallel layers' rows, which the
        model's layers are set to: a graph replay runs no `forward` to set it.
        A step's later microbatches keep its first one's choice."""
        from .model import shards_token_parallel_rows

        if ubatch_idx == 0:
            self._token_parallel_step = shards_token_parallel_rows(
                num_tokens, self.token_parallel_min_tokens, cudagraph_mode
            )
            self.model.set_token_parallel_step(self._token_parallel_step)
        return self._token_parallel_step

    def _token_parallel_attn_metadata(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor | None,
        ubatch_idx: int,
    ) -> dict[str, Any]:
        """The token-parallel layers' metadata for this rank's token shard.

        The model shards the rows evenly across the TP ranks (`sp_shard`).
        A request keeps its rows inside this rank's shard, as a request that
        ends at its last local row; requests without local rows drop out, and
        an empty shard keeps the first request with none. Every rank caches
        the gathered KV of all rows, so the slot mappings stay the batch's,
        padded to the ranks' shards in rank order.
        """
        tp_group = get_token_parallel_group()
        prefixes = self.token_parallel_prefixes
        if self.decoder_replay_layers is not None:
            prefixes = prefixes | self.decoder_replay_layers.write_prefixes
        if self._token_parallel_attn_groups is None:
            groups = self._copy_attn_groups(attn_groups, kv_cache_config, prefixes)
            for group in (group for copies in groups for group in copies):
                for builder in group.metadata_builders:
                    set_group = getattr(builder, "set_token_parallel_group", None)
                    if set_group is None:
                        raise NotImplementedError(
                            f"{type(builder).__name__} has no token-parallel mode."
                        )
                    set_group(tp_group)
            self._token_parallel_attn_groups = groups
        tp_size = tp_group.world_size
        num_reqs, num_tokens = input_batch.num_reqs, input_batch.num_tokens
        selected, local_lens, later, shard = token_parallel_shard(
            input_batch.query_start_loc_np[: num_reqs + 1],
            num_tokens,
            input_batch.num_tokens_after_padding,
            tp_size,
            tp_group.rank_in_group,
        )
        staging = self._token_parallel_staging[ubatch_idx]
        selected_gpu = staging.selected.copy_to_gpu(selected)
        local_query_start_loc = np.zeros(selected.size + 1, dtype=np.int32)
        np.cumsum(local_lens, out=local_query_start_loc[1:])
        query_start_loc_cpu = torch.from_numpy(local_query_start_loc)
        seq_lens_cpu = input_batch.seq_lens_cpu_upper_bound[
            selected
        ] - torch.from_numpy(later)
        padded_slot_mappings = slot_mappings.new_full(
            (slot_mappings.shape[0], tp_size * shard), PAD_SLOT_ID
        )
        padded_slot_mappings[:, :num_tokens] = slot_mappings[:, :num_tokens]
        prompt_lens = input_batch.prompt_lens
        # Spans hold absolute positions, so a shard's request keeps its own.
        mm_req_doc_ranges = None
        if self.mm_prefix_ranges is not None:
            mm_req_doc_ranges = {
                j: self.mm_prefix_ranges.get(input_batch.req_ids[i], [])
                for j, i in enumerate(selected)
            }
        cache_positions = torch.nn.functional.pad(
            input_batch.positions[: input_batch.num_tokens_after_padding],
            (0, tp_size * shard - input_batch.num_tokens_after_padding),
        )
        metadata = build_attn_metadata(
            attn_groups=self._token_parallel_attn_groups,
            num_reqs=selected.size,
            num_tokens=int(local_lens.sum()),
            query_start_loc_gpu=staging.query_start_loc.copy_to_gpu(
                local_query_start_loc
            ),
            query_start_loc_cpu=query_start_loc_cpu,
            max_query_len=int(local_lens.max()),
            seq_lens=input_batch.seq_lens[selected_gpu]
            - staging.later.copy_to_gpu(later),
            max_seq_len=int(seq_lens_cpu.max()),
            block_tables=tuple(table[selected_gpu] for table in block_tables),
            slot_mappings=padded_slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu,
            positions=sp_shard(
                input_batch.positions[: input_batch.num_tokens_after_padding]
            ),
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np[selected]),
            mm_req_doc_ranges=mm_req_doc_ranges,
            rswa_prefix_lens=None
            if prompt_lens is None
            else (
                prompt_lens[selected]
                if prompt_lens.device.type == "cpu"
                else prompt_lens[selected_gpu]
                if prompt_lens.device == selected_gpu.device
                else prompt_lens[selected_gpu.to(prompt_lens.device)]
            ),
            req_idx=input_batch.idx_mapping_np[selected],
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=TokenParallelAttnMetadata(
                None if replay_start is None else replay_start[selected_gpu],
                cache_positions,
                token_parallel_cache_slot_mappings(
                    self._token_parallel_attn_groups,
                    ubatch_idx,
                    input_batch,
                    block_tables,
                    padded_slot_mappings,
                ),
                token_parallel_compressor_links(
                    self._token_parallel_attn_groups,
                    ubatch_idx,
                    input_batch.query_start_loc_np[: num_reqs + 1],
                    num_tokens,
                    input_batch.num_tokens_after_padding,
                    tp_size,
                    block_tables,
                    cache_positions,
                    staging=staging,
                ),
            ),
        )
        self._attach_window_rows(
            input_batch, metadata, shard, tp_group, staging=staging
        )
        return {prefix: metadata[prefix] for prefix in prefixes}

    def _attach_window_rows(
        self,
        input_batch: InputBatch,
        metadata: dict[str, Any],
        shard: int,
        tp_group: Any,
        staging: _TokenParallelStaging | None = None,
    ) -> None:
        """Have the token-parallel layers exchange only the SWA rows that the
        other ranks' windows read (`token_parallel_window_rows`) instead of
        gathering every row. Steps with image spans, whose windows widen
        inside the span, keep the full gather."""
        layers = self.decoder_replay_layers
        window = (
            layers.window
            if layers is not None
            else (
                getattr(
                    self.vllm_config.model_config.hf_text_config,
                    "sliding_window",
                    None,
                )
                if self.vllm_config.is_dsv41_encoder_only_prefill
                else None
            )
        )
        if window is None or (
            self.mm_prefix_ranges is not None
            and any(
                self.mm_prefix_ranges.get(req_id)
                for req_id in input_batch.req_ids[: input_batch.num_reqs]
            )
        ):
            return
        tp_size, rank = tp_group.world_size, tp_group.rank_in_group
        per_rank = token_parallel_window_rows(
            input_batch.query_start_loc_np[: input_batch.num_reqs + 1],
            input_batch.num_tokens,
            shard,
            tp_size,
            window,
        )
        width = max(8, -(-max(rows.size for rows in per_rank) // 8) * 8)
        if width >= shard:
            return
        export_rows = np.zeros(width, dtype=np.int64)
        export_rows[: per_rank[rank].size] = per_rank[rank]
        import_rows = np.zeros(tp_size * width, dtype=np.int64)
        valid = np.zeros(tp_size * width, dtype=bool)
        for r, rows in enumerate(per_rank):
            import_rows[r * width : r * width + rows.size] = r * shard + rows
            # This rank's own rows go into its cache with its queries.
            valid[r * width : r * width + rows.size] = r != rank
        export_gpu = _upload_np(
            export_rows,
            self.device,
            staging.window_export if staging is not None else None,
            device_copy=True,
        )
        import_gpu = _upload_np(
            import_rows,
            self.device,
            staging.window_import if staging is not None else None,
        )
        valid_gpu = _upload_np(
            valid,
            self.device,
            staging.window_valid if staging is not None else None,
        )
        built: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for prefix in self.token_parallel_prefixes:
            md = metadata.get(prefix)
            if not isinstance(md, DeepseekSparseSWAMetadata) or (
                md.cache_slot_mapping is None or md.cache_positions is None
            ):
                continue
            if id(md) not in built:
                slots = torch.where(
                    valid_gpu,
                    md.cache_slot_mapping.index_select(0, import_gpu),
                    PAD_SLOT_ID,
                )
                positions = md.cache_positions.index_select(0, import_gpu)
                built[id(md)] = (export_gpu, slots, positions)
            md.token_parallel_rows = built[id(md)]

    def _zero_replay_start(self, num_reqs: int, ubatch_idx: int = 0) -> torch.Tensor:
        """Fast zero-alloc path returning an all-zero replay_start slice."""
        out = self._replay_start[ubatch_idx][:num_reqs]
        dirty_flags = getattr(self, "_replay_start_dirty", None)
        if dirty_flags is not None:
            if dirty_flags[ubatch_idx]:
                self._replay_start[ubatch_idx].zero_()
                dirty_flags[ubatch_idx] = False
            return out
        out.zero_()
        return out

    def _upload_replay_start(
        self,
        values: np.ndarray,
        num_reqs: int,
        ubatch_idx: int = 0,
    ) -> torch.Tensor:
        """Copy the batch's replay starts to their device buffer."""
        out = self._replay_start[ubatch_idx][:num_reqs]
        dirty_flags = getattr(self, "_replay_start_dirty", None)
        if dirty_flags is not None and not bool(values.any()):
            if not dirty_flags[ubatch_idx]:
                return out
            self._replay_start[ubatch_idx].zero_()
            dirty_flags[ubatch_idx] = False
            return out
        if dirty_flags is not None:
            dirty_flags[ubatch_idx] = True
        return self._replay_start_staging[ubatch_idx].copy_to_gpu(values, out=out)

    def _get_arange_tokens(
        self, n: int, *, dtype: torch.dtype = torch.int64
    ) -> torch.Tensor:
        buf = getattr(
            self,
            "_arange_tokens_i32" if dtype == torch.int32 else "_arange_tokens",
            None,
        )
        if buf is not None and n <= buf.shape[0] and buf.device == self.device:
            return buf[:n]
        return torch.arange(n, dtype=dtype, device=self.device)

    def _get_arange_reqs(self, n: int) -> torch.Tensor:
        buf = getattr(self, "_arange_reqs", None)
        if buf is not None and n <= buf.shape[0] and buf.device == self.device:
            return buf[:n]
        return torch.arange(n, dtype=torch.int64, device=self.device)

    def _get_dummy_qsl(self, dummy_q: int) -> torch.Tensor:
        if dummy_q == 1:
            buf = getattr(self, "_dummy_qsl_one", None)
            if buf is not None and buf.device == self.device:
                return buf
        staging = getattr(self, "_boundary_skip_staging", None)
        if staging is not None:
            return staging.dummy_qsl.copy_to_device([0, dummy_q], device=self.device)
        return torch.tensor([0, dummy_q], dtype=torch.int32, device=self.device)

    def _upload_boundary_staged(
        self,
        pool_name: str,
        arr: np.ndarray,
        dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        staging = getattr(self, "_boundary_skip_staging", None)
        if staging is not None:
            pool: PinnedH2DBufferPool = getattr(staging, pool_name)
            return pool.copy_to_device(arr, device=self.device, out=out)
        t = torch.from_numpy(arr)
        if out is not None:
            return out.copy_(t, non_blocking=True)
        return t.to(dtype=dtype, device=self.device, non_blocking=True)

    def _upload_boundary_replay_end(
        self, values: np.ndarray, num_reqs: int, ubatch_idx: int = 0
    ) -> torch.Tensor:
        """Copy the batch's boundary replay end positions to their device buffer."""
        return self._boundary_replay_end_staging[ubatch_idx].copy_to_gpu(
            values, out=self._boundary_replay_end[ubatch_idx][:num_reqs]
        )

    def _attach_boundary_tail_rows(
        self,
        input_batch: InputBatch,
        slot_mappings: torch.Tensor,
        attn_metadata: dict[str, Any],
        tp_group: Any,
        ubatch_idx: int = 0,
    ) -> None:
        """Attach tail-row export indices and destination slots for
        `DeepseekV4BoundaryCache.store_token_parallel` on token-parallel P."""
        if self._boundary_cache is None or self._boundary_group_id is None:
            return
        md = attn_metadata.get(self._boundary_cache.prefix)
        if not isinstance(md, DeepseekV4BoundaryCacheMetadata):
            return
        tp_size = tp_group.world_size
        rank = tp_group.rank_in_group
        shard = (input_batch.num_tokens_after_padding + tp_size - 1) // tp_size
        per_rank = token_parallel_tail_rows(
            input_batch.query_start_loc_np[: input_batch.num_reqs + 1],
            input_batch.num_tokens,
            shard,
            tp_size,
            self._boundary_cache.window_size,
        )
        width = max((rows.size for rows in per_rank), default=0)
        if width == 0:
            md.token_parallel_export = (
                torch.empty(0, dtype=torch.int64, device=self.device),
                torch.empty(0, dtype=torch.int64, device=self.device),
            )
            return
        export_rows = np.zeros(width, dtype=np.int64)
        export_rows[: per_rank[rank].size] = per_rank[rank]
        import_rows = np.zeros(tp_size * width, dtype=np.int64)
        valid = np.zeros(tp_size * width, dtype=bool)
        for r, rows in enumerate(per_rank):
            import_rows[r * width : r * width + rows.size] = r * shard + rows
            valid[r * width : r * width + rows.size] = True
        tp_staging_list = getattr(self, "_token_parallel_staging", None)
        staging = (
            tp_staging_list[ubatch_idx]
            if tp_staging_list and ubatch_idx < len(tp_staging_list)
            else None
        )
        export_gpu = _upload_np(
            export_rows,
            self.device,
            staging.boundary_export if staging is not None else None,
            device_copy=True,
        )
        import_gpu = _upload_np(
            import_rows,
            self.device,
            staging.boundary_import if staging is not None else None,
        )
        valid_gpu = _upload_np(
            valid,
            self.device,
            staging.boundary_valid if staging is not None else None,
        )
        boundary_slots = slot_mappings[self._boundary_group_id]
        padded_slots = boundary_slots.new_full((tp_size * shard,), PAD_SLOT_ID)
        padded_slots[: input_batch.num_tokens] = boundary_slots[
            : input_batch.num_tokens
        ]
        import_slots = torch.where(
            valid_gpu, padded_slots.index_select(0, import_gpu), PAD_SLOT_ID
        )
        md.token_parallel_export = (export_gpu, import_slots)

    @staticmethod
    def _active_attn_groups_mask(
        attn_groups: Sequence[Sequence[AttentionGroup]], num_kv_groups: int
    ) -> tuple[bool, ...] | None:
        if len(attn_groups) != num_kv_groups:
            return None
        mask = tuple(
            bool(groups_with_metadata_builders(groups)) for groups in attn_groups
        )
        return mask if any(mask) else None

    @staticmethod
    def _dp_cpu_all_reduce_(tensor: torch.Tensor) -> None:
        """Low-latency CPU SUM all-reduce across DP ranks (recursive doubling
        over Gloo P2P when available, falling back to `dist.all_reduce`)."""
        dp_group = get_dp_group()
        fast_ar = getattr(dp_group, "cpu_all_reduce_", None)
        if fast_ar is not None:
            fast_ar(tensor)
        else:
            dist.all_reduce(tensor, group=dp_group.cpu_group)

    @staticmethod
    def _parse_boundary_skip_agreement(
        agreed: torch.Tensor,
    ) -> tuple[
        bool,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
        bool,
        int,
        int | None,
        int | None,
        bool,
    ]:
        if not bool(agreed[0].any()):
            return False, False, None, None, False, 0, None, None, False
        any_runs_encoder = bool(agreed[1].any())
        active_full = agreed[1] == 1
        enc_pure_decode = any_runs_encoder and not bool(agreed[4].any())
        enc_max_reqs = (
            max(int(agreed[5][active_full].max()), 1) if any_runs_encoder else 0
        )
        enc_uniform_q: int | None
        enc_max_q: int | None
        if enc_pure_decode:
            active_q = agreed[6][active_full]
            q0 = int(active_q[0])
            enc_uniform_q = q0 if q0 > 0 and bool((active_q == q0).all()) else None
            enc_max_q = int(agreed[7][active_full].max())
        else:
            enc_uniform_q = None
            enc_max_q = None
        enc_has_mm = bool(agreed[8].any())
        return (
            True,
            any_runs_encoder,
            agreed[2] if any_runs_encoder else None,
            agreed[3],
            enc_pure_decode,
            enc_max_reqs,
            enc_uniform_q,
            enc_max_q,
            enc_has_mm,
        )

    def _agree_boundary_skip_across_dp(
        self,
        has_boundary: bool,
        has_full: bool,
        num_full_tokens: int,
        num_decoder_tokens: int,
        full_has_prefill: bool,
        full_num_reqs: int,
        full_uniform_q: int,
        full_max_q: int,
        full_has_mm: bool = False,
    ) -> tuple[
        bool,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
        bool,
        int,
        int | None,
        int | None,
        bool,
    ]:
        """Coordinate boundary-skip activation, L0..19 / L20..39 subgraph token
        counts, and pure-decode FULL dispatch parameters across DP ranks so
        EP/DP collectives stay in lockstep."""
        parallel_config = self.vllm_config.parallel_config
        agreed = torch.zeros(9, parallel_config.data_parallel_size, dtype=torch.int32)
        agreed[:, parallel_config.data_parallel_rank] = torch.tensor(
            [
                int(has_boundary),
                int(has_full),
                max(num_full_tokens, 1),
                max(num_decoder_tokens, 1),
                int(full_has_prefill),
                max(full_num_reqs, 1),
                full_uniform_q,
                full_max_q,
                int(full_has_mm),
            ]
        )
        if not should_skip_dp_coordination():
            self._dp_cpu_all_reduce_(agreed)
        return self._parse_boundary_skip_agreement(agreed)

    def _prepare_boundary_decoder_graph(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor | None,
        dp_decoder_tokens: torch.Tensor | None,
        ubatch_idx: int,
        *,
        is_dummy_batch: bool = False,
    ) -> tuple[
        ForwardContext | None,
        Any | None,
    ]:
        """Dispatch a PIECEWISE CUDA graph for `L20..39` on a boundary-skip step."""
        decoder_cg = (
            self.boundary_decoder_cudagraphs[ubatch_idx]
            if self.boundary_decoder_cudagraphs
            else None
        )
        if decoder_cg is None:
            return None, None
        num_reqs = input_batch.num_reqs
        num_tokens = input_batch.num_tokens
        dp_dec_max = (
            num_tokens if dp_decoder_tokens is None else int(dp_decoder_tokens.max())
        )
        parallel_cfg = self.vllm_config.parallel_config
        use_local_pad = (
            envs.VLLM_DSV41_BOUNDARY_DECODER_LOCAL_PAD
            and parallel_cfg.tensor_parallel_size == 1
            and not getattr(self.model, "use_sequence_parallel", False)
            and getattr(parallel_cfg, "all2all_backend", None) == "flashinfer_rdma"
            and dp_dec_max <= decoder_cg.max_num_tokens
        )
        dp_dec_target = num_tokens if use_local_pad else dp_dec_max
        dec_desc = decoder_cg.dispatch(num_reqs, dp_dec_target, None, 0)
        if dec_desc.cg_mode != CUDAGraphMode.PIECEWISE:
            logger.warning_once(
                "DeepSeek-V4.1 boundary decoder L20..39 fell back to eager "
                "(target_tokens=%d, dp_dec_max=%d, max_capture=%d, local_pad=%s); "
                "ensure dsv41_boundary_decoder_cudagraph_sizes covers decode + replay.",
                dp_dec_target,
                dp_dec_max,
                decoder_cg.max_num_tokens,
                use_local_pad,
            )
            return None, None
        dec_padded = dec_desc.num_tokens
        if self._boundary_decoder_attn_groups is None:
            self._boundary_decoder_attn_groups = self._copy_attn_groups(
                attn_groups, kv_cache_config, self._decoder_boundary_metadata_prefixes
            )
        dec_slot_mappings = decoder_cg.set_slot_mappings(
            slot_mappings[:, :num_tokens], dec_padded
        )
        dec_positions = decoder_cg.set_positions(
            input_batch.positions[:num_tokens], dec_padded
        )
        dec_query_start_loc = decoder_cg.set_query_start_loc(
            input_batch.query_start_loc[: num_reqs + 1], dec_padded
        )
        dec_is_padding = decoder_cg.set_padding_mask(
            0 if is_dummy_batch else num_tokens, dec_padded
        )
        q_start_np = input_batch.query_start_loc_np[: num_reqs + 1]
        q_lens = np.diff(q_start_np)
        dec_max_q = max(int(q_lens.max()), input_batch.max_query_len or 0)
        seq_lens_cpu = input_batch.seq_lens_cpu_upper_bound[:num_reqs]
        mm_req_doc_ranges = (
            {
                i: self.mm_prefix_ranges.get(input_batch.req_ids[i], [])
                for i in range(num_reqs)
            }
            if self.mm_prefix_ranges is not None
            else None
        )
        dec_attn_metadata = build_attn_metadata(
            attn_groups=self._boundary_decoder_attn_groups,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            query_start_loc_gpu=dec_query_start_loc,
            query_start_loc_cpu=torch.from_numpy(q_start_np),
            max_query_len=dec_max_q,
            seq_lens=input_batch.seq_lens[:num_reqs],
            max_seq_len=int(seq_lens_cpu.max()),
            block_tables=tuple(t[:num_reqs] for t in block_tables),
            slot_mappings=dec_slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=seq_lens_cpu,
            positions=dec_positions,
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np[:num_reqs]),
            mm_req_doc_ranges=mm_req_doc_ranges,
            rswa_prefix_lens=input_batch.prompt_lens,
            req_idx=input_batch.idx_mapping_np[:num_reqs],
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=None
            if replay_start is None
            else ReplayAttnMetadata(replay_start),
        )
        if dp_decoder_tokens is not None:
            if use_local_pad:
                # Round every DP rank's token count deterministically against
                # the shared capture_sizes tuple so all DP ranks agree on
                # identical `num_tokens_across_dp_cpu` (e.g. for MoE chunking)
                # with zero extra collectives.
                cap_sizes = decoder_cg.capture_sizes
                padded_vals = []
                for tok_v in dp_decoder_tokens.tolist():
                    tv = int(tok_v)
                    pad_v = tv
                    for cs in cap_sizes:
                        if cs >= tv:
                            pad_v = int(cs)
                            break
                    padded_vals.append(pad_v)
                padded_vals[parallel_cfg.data_parallel_rank] = dec_padded
                per_rank_padded = torch.tensor(
                    padded_vals,
                    dtype=dp_decoder_tokens.dtype,
                    device=dp_decoder_tokens.device,
                )
            else:
                per_rank_padded = torch.full_like(dp_decoder_tokens, dec_padded)
            dec_dp_metadata = DPMetadata.make(
                parallel_cfg,
                dec_padded,
                per_rank_padded,
            )
        else:
            dec_dp_metadata = None
        dec_forward_context = create_forward_context(
            dec_attn_metadata,
            self.vllm_config,
            dp_metadata=dec_dp_metadata,
            is_padding=dec_is_padding,
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
            batch_descriptor=BatchDescriptor(num_tokens=dec_padded),
            slot_mapping=build_slot_mappings_by_layer(
                dec_slot_mappings, kv_cache_config
            ),
        )
        return dec_forward_context, decoder_cg.run

    def _is_target_attn_groups(self, attn_groups: list[list[AttentionGroup]]) -> bool:
        """Whether `attn_groups` targets the main model (not a draft-only pass)."""
        enc = self._encoder_prefix_metadata_prefixes
        dec = self._decoder_boundary_metadata_prefixes
        if (not enc and not dec) or not any(attn_groups):
            return True
        return any(
            not enc.isdisjoint(group.layer_names)
            or not dec.isdisjoint(group.layer_names)
            for groups in attn_groups
            for group in groups
        )

    def _prepare_boundary_skip_batch(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor | None,
        ubatch_idx: int = 0,
    ) -> BoundarySkipBatch | None:
        """Build `BoundarySkipBatch` on Decode when any request replays tokens
        whose `h_20` + L0..19 SWA KV were loaded from encoder-only P."""
        remaining = getattr(self, "_dp_boundary_skip_remaining", 0)
        if remaining > 0:
            pre_agreed = getattr(self, "_dp_boundary_skip_agreed", None)
            self._dp_boundary_skip_remaining = remaining - 1
            if self._dp_boundary_skip_remaining == 0:
                self._dp_boundary_skip_agreed = None
        else:
            pre_agreed = None
            self._dp_boundary_skip_agreed = None
        if self._boundary_cache is None or self._boundary_group_id is None:
            return None
        if cudagraph_mode != CUDAGraphMode.NONE:
            return None
        num_reqs = input_batch.num_reqs
        is_dummy_batch = bool(getattr(input_batch, "is_dummy", False))
        prefilling = input_batch.is_prefilling_np[:num_reqs]
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
        q_start = input_batch.query_start_loc_np[: num_reqs + 1]
        q_lens = np.diff(q_start)
        local_enc_uniform_q: int | None
        if is_dummy_batch:
            # Idle DP ranks execute `InputBatch.make_dummy(..., is_padding=True)`
            # to stay in lockstep with active peers; never treat their synthetic
            # rows as real full/decode work, or they would force unnecessary
            # L0..19 execution, poison `enc_uniform_q`, or unmask MoE padding.
            is_boundary_req = np.zeros(num_reqs, dtype=bool)
            full_req_idx_np = np.empty(0, dtype=np.intp)
            has_boundary = False
            has_full = False
            num_full_tokens = 0
            local_full_num_reqs = 0
            local_full_has_prefill = False
            local_full_max_q = 0
            local_enc_pure_decode = False
            local_enc_uniform_q = None
            local_full_has_mm = False
        else:
            b_end = self._boundary_replay_end_np[idx_mapping_np]
            start_pos = input_batch.num_computed_prefill_tokens_np[:num_reqs]
            num_drafts = input_batch.num_draft_tokens_per_req
            has_drafts = (
                num_drafts[:num_reqs] > 0
                if num_drafts is not None
                else np.zeros(num_reqs, dtype=bool)
            )
            scheduled_upper = (
                input_batch.num_scheduled_tokens[:num_reqs]
                if input_batch.num_scheduled_tokens is not None
                else q_lens
            )
            # Never mark spec-padded requests (e.g. `pad_spec_decode` 1-token
            # prefill tails) as boundary-skip rows: adaptive verification may
            # reallocate their draft rows on device, and draft tokens have no
            # boundary-cached `h_20`.
            is_boundary_req = (
                prefilling
                & ~has_drafts
                & (b_end > 0)
                & (start_pos + scheduled_upper <= b_end)
            )

            has_boundary = bool(is_boundary_req.any())
            full_req_idx_np = np.flatnonzero(~is_boundary_req)
            has_full = full_req_idx_np.size > 0
            num_full_tokens = int(q_lens[full_req_idx_np].sum()) if has_full else 0
            local_full_num_reqs = int(full_req_idx_np.size)
            local_full_has_prefill = (
                bool(prefilling[full_req_idx_np].any()) if has_full else False
            )
            local_full_max_q = (
                max(
                    int(q_lens[full_req_idx_np].max()),
                    int(scheduled_upper[full_req_idx_np].max()),
                )
                if has_full
                else 0
            )
            local_enc_pure_decode = has_full and not local_full_has_prefill
            local_enc_uniform_q = get_uniform_decode_token_count(
                local_full_num_reqs,
                num_full_tokens,
                local_full_max_q,
                local_enc_pure_decode,
            )
            # Boundary-skip L0..19 CUDA graphs take token ids only; if any
            # non-boundary prefill row overlaps multimodal embeddings, keep L0..19
            # eager with unpadded metadata so `dec_inputs_embeds` runs cleanly while
            # L20..39 still replays its PIECEWISE CUDA graph.
            local_full_has_mm = False
            encoder_cache = (
                getattr(self, "encoder_cache", None)
                if getattr(self, "supports_mm_inputs", False)
                else None
            )
            if has_full and local_full_has_prefill and encoder_cache is not None:
                for req_i in full_req_idx_np:
                    if not prefilling[req_i]:
                        continue
                    mm_features = encoder_cache.mm_features.get(
                        input_batch.req_ids[req_i]
                    )
                    if not mm_features:
                        continue
                    s = int(start_pos[req_i])
                    e = s + int(scheduled_upper[req_i])
                    if s < e:
                        lo, hi = get_mm_features_in_window(mm_features, start=s, end=e)
                        if lo < hi:
                            local_full_has_mm = True
                            break

        dp_full_tokens: torch.Tensor | None = None
        dp_decoder_tokens: torch.Tensor | None = None
        dp_size = self.vllm_config.parallel_config.data_parallel_size
        if dp_size > 1:
            if (
                pre_agreed is not None
                and pre_agreed.shape == (9, dp_size)
                and not should_skip_dp_coordination()
            ):
                (
                    any_boundary,
                    any_runs_encoder,
                    dp_full_tokens,
                    dp_decoder_tokens,
                    enc_pure_decode,
                    enc_dispatch_reqs,
                    enc_uniform_q,
                    enc_dispatch_max_q,
                    enc_has_mm,
                ) = self._parse_boundary_skip_agreement(pre_agreed)
            else:
                (
                    any_boundary,
                    any_runs_encoder,
                    dp_full_tokens,
                    dp_decoder_tokens,
                    enc_pure_decode,
                    enc_dispatch_reqs,
                    enc_uniform_q,
                    enc_dispatch_max_q,
                    enc_has_mm,
                ) = self._agree_boundary_skip_across_dp(
                    has_boundary,
                    has_full,
                    num_full_tokens,
                    input_batch.num_tokens,
                    local_full_has_prefill,
                    local_full_num_reqs,
                    local_enc_uniform_q or 0,
                    local_full_max_q,
                    local_full_has_mm,
                )
            if not any_boundary:
                return None
        else:
            if not has_boundary:
                return None
            any_runs_encoder = has_full
            enc_pure_decode = local_enc_pure_decode
            enc_dispatch_reqs = local_full_num_reqs
            enc_uniform_q = local_enc_uniform_q
            enc_dispatch_max_q = local_full_max_q if enc_pure_decode else None
            enc_has_mm = local_full_has_mm

        boundary_req_idx_np = np.flatnonzero(is_boundary_req)
        num_boundary_tokens = (
            int(q_lens[boundary_req_idx_np].sum())
            if boundary_req_idx_np.size > 0
            else 0
        )
        total_tokens = input_batch.num_tokens
        is_contiguous_full_prefix = (
            has_full and int(full_req_idx_np[-1]) == full_req_idx_np.size - 1
        )
        full_rows_gpu: torch.Tensor | None = None
        if boundary_req_idx_np.size > 0 and not has_full:
            boundary_rows = self._get_arange_tokens(num_boundary_tokens)
            boundary_slots = slot_mappings[
                self._boundary_group_id, :num_boundary_tokens
            ]
        elif boundary_req_idx_np.size > 0 and has_full:
            # Fast path: boundary requests sit contiguously after all full
            # requests, so even under adaptive verification (which preserves
            # the sum of full decode tokens) row spans are exact prefix/suffix.
            if is_contiguous_full_prefix:
                arange_rows = self._get_arange_tokens(
                    num_full_tokens + num_boundary_tokens
                )
                full_rows_gpu = arange_rows[:num_full_tokens]
                boundary_rows = arange_rows[num_full_tokens:]
                boundary_slots = slot_mappings[
                    self._boundary_group_id,
                    num_full_tokens : num_full_tokens + num_boundary_tokens,
                ]
            else:
                # General interleaved path (e.g. a chunked boundary replay in
                # `running` ahead of decode reqs under adaptive verification):
                # derive exact token-to-request ownership from device
                # `query_start_loc` with zero host sync (pinned staging).
                qsl_gpu = input_batch.query_start_loc[: num_reqs + 1]
                tok_arange = self._get_arange_tokens(total_tokens, dtype=qsl_gpu.dtype)
                tok_req = torch.searchsorted(qsl_gpu[1:], tok_arange, right=True)
                is_b_req_gpu = self._upload_boundary_staged(
                    "is_boundary_req", is_boundary_req, torch.bool
                )
                order = torch.argsort(
                    is_b_req_gpu.index_select(0, tok_req).to(torch.int8),
                    stable=True,
                )
                full_rows_gpu = order[:num_full_tokens]
                boundary_rows = order[
                    num_full_tokens : num_full_tokens + num_boundary_tokens
                ]
                boundary_slots = slot_mappings[self._boundary_group_id].index_select(
                    0, boundary_rows
                )
        else:
            boundary_rows = self._get_arange_tokens(0)
            boundary_slots = slot_mappings[self._boundary_group_id, :0]
            if has_full:
                full_rows_gpu = self._get_arange_tokens(num_full_tokens)

        decoder_forward_context, decoder_run_graph = (
            self._prepare_boundary_decoder_graph(
                input_batch,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
                dp_decoder_tokens,
                ubatch_idx,
                is_dummy_batch=is_dummy_batch,
            )
        )

        if not any_runs_encoder:
            batch = BoundarySkipBatch(
                boundary_rows=boundary_rows,
                boundary_slots=boundary_slots,
                decoder_forward_context=decoder_forward_context,
                decoder_run_graph=decoder_run_graph,
            )
            self.model.set_boundary_skip_batch(batch, ubatch_idx)
            return batch

        if self._encoder_prefix_attn_groups is None:
            self._encoder_prefix_attn_groups = self._copy_attn_groups(
                attn_groups, kv_cache_config, self._encoder_prefix_metadata_prefixes
            )

        if has_full:
            assert full_rows_gpu is not None
            full_lens = q_lens[full_req_idx_np]
            full_q_start_np = np.zeros(full_req_idx_np.size + 1, dtype=np.int32)
            np.cumsum(full_lens, out=full_q_start_np[1:])
            if is_contiguous_full_prefix:
                # Contiguous-prefix fast path (the common Decode layout where
                # decode/verify requests precede boundary-replay prefills):
                # zero pageable H2D upload, zero index_select, zero cumsum.
                k_full = local_full_num_reqs
                full_req_idx_gpu = self._get_arange_reqs(k_full)
                full_q_start_gpu = input_batch.query_start_loc[: k_full + 1]
                full_slot_mappings = slot_mappings[:, :num_full_tokens]
                full_replay_start = (
                    None if replay_start is None else replay_start[:k_full]
                )
                full_positions = input_batch.positions[:num_full_tokens]
                full_seq_lens = input_batch.seq_lens[:k_full]
                full_prompt_lens = (
                    None
                    if input_batch.prompt_lens is None
                    else input_batch.prompt_lens[:k_full]
                )
            else:
                full_req_idx_gpu = self._upload_boundary_staged(
                    "full_req_idx", full_req_idx_np, torch.int64
                )
                # Under adaptive verification, `input_batch.query_start_loc` holds
                # the real device-reallocated per-request boundaries while
                # `query_start_loc_np` holds the host even-split budget. Derive
                # `full_q_start_gpu` from the device tensor so L0..19 attention,
                # indexer, and Engram see exact request spans.
                gpu_q_lens = (
                    input_batch.query_start_loc[1 : num_reqs + 1]
                    - input_batch.query_start_loc[:num_reqs]
                )
                full_q_start_gpu = torch.zeros(
                    full_req_idx_np.size + 1, dtype=torch.int32, device=self.device
                )
                torch.cumsum(
                    gpu_q_lens.index_select(0, full_req_idx_gpu),
                    dim=0,
                    out=full_q_start_gpu[1:],
                )
                full_slot_mappings = slot_mappings.index_select(
                    1, full_rows_gpu
                ).contiguous()
                full_replay_start = (
                    None
                    if replay_start is None
                    else replay_start.index_select(0, full_req_idx_gpu)
                )
                full_positions = input_batch.positions.index_select(0, full_rows_gpu)
                full_seq_lens = input_batch.seq_lens.index_select(0, full_req_idx_gpu)
                full_prompt_lens = (
                    None
                    if input_batch.prompt_lens is None
                    else input_batch.prompt_lens.index_select(
                        0, full_req_idx_gpu.to(input_batch.prompt_lens.device)
                    )
                )
            full_seq_lens_cpu = input_batch.seq_lens_cpu_upper_bound[full_req_idx_np]
            full_is_prefilling = torch.from_numpy(
                input_batch.is_prefilling_np[full_req_idx_np]
            )
            mm_req_doc_ranges = (
                {
                    j: self.mm_prefix_ranges.get(input_batch.req_ids[i], [])
                    for j, i in enumerate(full_req_idx_np)
                }
                if self.mm_prefix_ranges is not None
                else None
            )
            full_num_reqs = local_full_num_reqs
            full_max_q = local_full_max_q
            full_max_seq = int(full_seq_lens_cpu.max())
            full_req_idx_arg = input_batch.idx_mapping_np[full_req_idx_np]
            full_is_padding = torch.zeros(
                num_full_tokens, dtype=torch.bool, device=self.device
            )
            full_is_dummy = False
        else:
            # DP > 1 rank with zero non-boundary rows: run 1 padded dummy token
            # through L0..19 to keep EP/DP collectives aligned.
            num_full_tokens = 1
            full_num_reqs = 1
            full_max_q = 1
            full_max_seq = 1
            full_q_start_np = np.array([0, 1], dtype=np.int32)
            full_q_start_gpu = self._get_dummy_qsl(1)
            full_req_idx_gpu = None
            full_rows_gpu = None
            full_slot_mappings = slot_mappings.new_full(
                (slot_mappings.shape[0], 1), PAD_SLOT_ID
            )
            full_replay_start = (
                None if replay_start is None else replay_start.new_zeros(1)
            )
            full_positions = input_batch.positions.new_zeros(1)
            full_seq_lens = input_batch.seq_lens.new_ones(1)
            full_seq_lens_cpu = torch.ones(1, dtype=torch.int32)
            full_is_prefilling = torch.zeros(1, dtype=torch.bool)
            full_prompt_lens = (
                None
                if input_batch.prompt_lens is None
                else input_batch.prompt_lens.new_ones(1)
            )
            mm_req_doc_ranges = None
            full_req_idx_arg = np.zeros(1, dtype=np.int32)
            full_is_padding = torch.ones(1, dtype=torch.bool, device=self.device)
            full_is_dummy = True

        enc_padded = num_full_tokens
        enc_padded_reqs = full_num_reqs
        enc_cg_mode = CUDAGraphMode.NONE
        enc_batch_descriptor = BatchDescriptor(num_tokens=enc_padded)
        enc_max_q = full_max_q
        encoder_run_graph: Any = None
        full_swa_query_start_loc = full_q_start_gpu
        full_block_tables: tuple[torch.Tensor, ...] | None = None
        encoder_cg = (
            self.boundary_encoder_cudagraphs[ubatch_idx]
            if self.boundary_encoder_cudagraphs and not enc_has_mm
            else None
        )
        if encoder_cg is not None:
            dp_enc_max = (
                num_full_tokens if dp_full_tokens is None else int(dp_full_tokens.max())
            )
            enc_desc = encoder_cg.dispatch(
                enc_dispatch_reqs,
                dp_enc_max,
                enc_uniform_q,
                0,
                max_query_len=enc_dispatch_max_q,
            )
            if (
                enc_desc.cg_mode == CUDAGraphMode.FULL
                and enc_pure_decode
                and not bool(full_is_prefilling.any())
            ):
                assert enc_desc.num_reqs is not None
                enc_padded = enc_desc.num_tokens
                enc_padded_reqs = enc_desc.num_reqs
                enc_cg_mode = CUDAGraphMode.FULL
                enc_max_q = (
                    enc_desc.max_query_len or enc_desc.uniform_token_count or full_max_q
                )
                enc_batch_descriptor = BatchDescriptor(
                    num_tokens=enc_padded,
                    num_reqs=enc_padded_reqs,
                    uniform=enc_desc.uniform_token_count is not None,
                )
                encoder_run_graph = partial(encoder_cg.run, desc=enc_desc)
                active_groups = self._active_attn_groups_mask(
                    self._encoder_prefix_attn_groups, len(block_tables)
                )
                if full_is_dummy:
                    dummy_q = enc_desc.uniform_token_count or 1
                    full_num_reqs = 1
                    full_max_seq = dummy_q
                    empty_rows = torch.empty(0, dtype=torch.int64, device=self.device)
                    empty_slots = slot_mappings.new_full(
                        (slot_mappings.shape[0], 0), PAD_SLOT_ID
                    )
                    dummy_qsl = self._get_dummy_qsl(dummy_q)
                    full_block_tables = encoder_cg.set_block_tables(
                        block_tables,
                        enc_padded_reqs,
                        row_indices=empty_rows,
                        active_groups=active_groups,
                    )
                    full_slot_mappings = encoder_cg.set_slot_mappings(
                        empty_slots, enc_padded
                    )
                    full_positions = encoder_cg.set_positions(
                        full_positions[:0], enc_padded
                    )
                    full_q_start_gpu = encoder_cg.set_query_start_loc(
                        dummy_qsl,
                        enc_padded,
                        num_reqs_padded=enc_padded_reqs,
                    )
                    full_swa_query_start_loc = full_q_start_gpu[:2]
                    full_seq_lens = encoder_cg.set_seq_lens(
                        input_batch.seq_lens.new_full((1,), dummy_q),
                        enc_padded_reqs,
                    )
                    if full_replay_start is not None:
                        full_replay_start = encoder_cg.set_replay_start(
                            full_replay_start, enc_padded_reqs
                        )
                    full_prompt_lens = encoder_cg.set_prompt_lens(
                        full_prompt_lens, enc_padded_reqs
                    )
                    full_is_padding = encoder_cg.set_padding_mask(0, enc_padded)
                    full_q_start_np = np.full(
                        enc_padded_reqs + 1, dummy_q, dtype=np.int32
                    )
                    full_q_start_np[0] = 0
                    full_seq_lens_cpu = torch.zeros(enc_padded_reqs, dtype=torch.int32)
                    full_seq_lens_cpu[0] = dummy_q
                    full_is_prefilling = torch.zeros(enc_padded_reqs, dtype=torch.bool)
                    full_req_idx_arg = np.zeros(enc_padded_reqs, dtype=np.int32)
                else:
                    if is_contiguous_full_prefix:
                        full_block_tables = encoder_cg.set_block_tables(
                            tuple(t[:full_num_reqs] for t in block_tables),
                            enc_padded_reqs,
                            row_indices=None,
                            active_groups=active_groups,
                        )
                    else:
                        full_block_tables = encoder_cg.set_block_tables(
                            block_tables,
                            enc_padded_reqs,
                            row_indices=full_req_idx_gpu,
                            active_groups=active_groups,
                        )
                    full_slot_mappings = encoder_cg.set_slot_mappings(
                        full_slot_mappings, enc_padded
                    )
                    full_positions = encoder_cg.set_positions(
                        full_positions, enc_padded
                    )
                    full_q_start_gpu = encoder_cg.set_query_start_loc(
                        full_q_start_gpu, enc_padded, num_reqs_padded=enc_padded_reqs
                    )
                    full_swa_query_start_loc = full_q_start_gpu[: full_num_reqs + 1]
                    full_seq_lens = encoder_cg.set_seq_lens(
                        full_seq_lens, enc_padded_reqs
                    )
                    if full_replay_start is not None:
                        full_replay_start = encoder_cg.set_replay_start(
                            full_replay_start, enc_padded_reqs
                        )
                    full_prompt_lens = encoder_cg.set_prompt_lens(
                        full_prompt_lens, enc_padded_reqs
                    )
                    full_is_padding = encoder_cg.set_padding_mask(
                        num_full_tokens, enc_padded
                    )
                    if enc_padded_reqs > full_num_reqs:
                        pad_reqs = enc_padded_reqs - full_num_reqs
                        full_q_start_np = np.pad(
                            full_q_start_np,
                            (0, pad_reqs),
                            constant_values=num_full_tokens,
                        )
                        full_seq_lens_cpu = torch.nn.functional.pad(
                            full_seq_lens_cpu, (0, pad_reqs)
                        )
                        full_is_prefilling = torch.zeros(
                            enc_padded_reqs, dtype=torch.bool
                        )
                        full_req_idx_arg = np.pad(full_req_idx_arg, (0, pad_reqs))
                if dp_full_tokens is not None:
                    dp_full_tokens = torch.full_like(dp_full_tokens, enc_padded)
            elif enc_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                enc_padded = enc_desc.num_tokens
                enc_cg_mode = CUDAGraphMode.PIECEWISE
                enc_batch_descriptor = BatchDescriptor(num_tokens=enc_padded)
                encoder_run_graph = encoder_cg.run
                full_slot_mappings = encoder_cg.set_slot_mappings(
                    full_slot_mappings, enc_padded
                )
                full_positions = encoder_cg.set_positions(full_positions, enc_padded)
                full_q_start_gpu = encoder_cg.set_query_start_loc(
                    full_q_start_gpu, enc_padded
                )
                full_swa_query_start_loc = full_q_start_gpu
                full_is_padding = encoder_cg.set_padding_mask(
                    0 if full_is_dummy else num_full_tokens, enc_padded
                )
                if dp_full_tokens is not None:
                    dp_full_tokens = torch.full_like(dp_full_tokens, enc_padded)

        if full_block_tables is None:
            if has_full:
                if is_contiguous_full_prefix:
                    full_block_tables = tuple(t[:full_num_reqs] for t in block_tables)
                else:
                    assert full_req_idx_gpu is not None
                    full_block_tables = tuple(
                        t.index_select(0, full_req_idx_gpu) for t in block_tables
                    )
            else:
                full_block_tables = tuple(
                    t.new_zeros((1, t.shape[1])) for t in block_tables
                )

        attn_num_reqs = (
            enc_padded_reqs if enc_cg_mode == CUDAGraphMode.FULL else full_num_reqs
        )
        attn_num_tokens = (
            enc_padded if enc_cg_mode == CUDAGraphMode.FULL else num_full_tokens
        )
        full_attn_metadata = build_attn_metadata(
            attn_groups=self._encoder_prefix_attn_groups,
            num_reqs=attn_num_reqs,
            num_tokens=attn_num_tokens,
            query_start_loc_gpu=full_q_start_gpu,
            query_start_loc_cpu=torch.from_numpy(full_q_start_np),
            max_query_len=enc_max_q,
            seq_lens=full_seq_lens,
            max_seq_len=full_max_seq,
            block_tables=full_block_tables,
            slot_mappings=full_slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=full_seq_lens_cpu,
            positions=full_positions,
            is_prefilling=full_is_prefilling,
            mm_req_doc_ranges=mm_req_doc_ranges,
            rswa_prefix_lens=full_prompt_lens,
            req_idx=full_req_idx_arg,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=None
            if full_replay_start is None
            else ReplayAttnMetadata(full_replay_start),
        )
        dp_metadata = (
            DPMetadata.make(
                self.vllm_config.parallel_config, enc_padded, dp_full_tokens
            )
            if dp_full_tokens is not None
            else None
        )
        full_forward_context = create_forward_context(
            full_attn_metadata,
            self.vllm_config,
            dp_metadata=dp_metadata,
            is_padding=full_is_padding,
            cudagraph_runtime_mode=enc_cg_mode,
            batch_descriptor=enc_batch_descriptor,
            slot_mapping=build_slot_mappings_by_layer(
                full_slot_mappings, kv_cache_config
            ),
        )
        batch = BoundarySkipBatch(
            boundary_rows=boundary_rows,
            boundary_slots=boundary_slots,
            full_rows=full_rows_gpu,
            full_req_indices=full_req_idx_gpu,
            full_forward_context=full_forward_context,
            full_swa_query_start_loc=full_swa_query_start_loc,
            full_is_dummy=full_is_dummy,
            encoder_run_graph=encoder_run_graph,
            decoder_forward_context=decoder_forward_context,
            decoder_run_graph=decoder_run_graph,
        )
        self.model.set_boundary_skip_batch(batch, ubatch_idx)
        return batch

    def _build_attn_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The step's attention-metadata build (`DefaultModelState.prepare_attn`)."""
        return super().prepare_attn(*args, **kwargs)

    def _init_replay(self, kv_cache_config: KVCacheConfig) -> tuple[int, torch.Tensor]:
        """The replay window and the prefix-cacheable groups of the KV cache
        config; allocates the replay batches' slot mappings."""
        groups = kv_cache_config.kv_cache_groups
        if self.decoder_replay_layers is not None:
            for buffers in self._replay_batch_buffers:
                buffers.slot_mappings = torch.zeros(
                    len(groups),
                    self.max_num_tokens,
                    dtype=torch.int64,
                    device=self.device,
                )
        return (
            max(group.prefix_replay_tokens for group in groups),
            torch.tensor(
                [i for i, group in enumerate(groups) if group.prefix_cacheable],
                dtype=torch.int32,
                device=self.device,
            ),
        )

    def _prepare_replay_batch(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor,
        capture_desc: BatchExecutionDescriptor | None = None,
        ubatch_idx: int = 0,
    ) -> None:
        """Set the replay layers' batch for this forward (microbatch), or none.
        Eager steps trim, or break out untrimmed when a replay graph fits;
        captures and PIECEWISE graphs at the trim threshold or above (every
        token-parallel one) break out to a replay batch, trimmed or not; FULL and
        smaller PIECEWISE graphs keep the whole batch. Under DP every rank
        replays if any does."""
        layers = self.decoder_replay_layers
        assert layers is not None
        layers.set_replay_batch(None, ubatch_idx)
        force_replay_batch = capture_desc is not None or (
            cudagraph_mode == CUDAGraphMode.PIECEWISE
            and layers.graph_uses_replay_batch(input_batch.num_tokens_after_padding)
        )
        if cudagraph_mode != CUDAGraphMode.NONE and not force_replay_batch:
            if capture_desc is None and ubatch_idx == 0:
                self._dp_replay_agreed = None
                self._dp_replay_remaining = 0
            self._sync_replay_ubatch_slices(
                ubatch_idx, input_batch.num_tokens_after_padding
            )
            return
        cudagraphs = (
            self.replay_cudagraphs[ubatch_idx] if self.replay_cudagraphs else None
        )

        num_reqs = input_batch.num_reqs
        prefilling = input_batch.is_prefilling_np[:num_reqs]
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
        query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        seq_lens = input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy()
        keeps_rows = self._keeps_rows_np[idx_mapping_np]
        pcp = input_batch.pcp
        num_padded: int | None = None
        is_dummy = False
        if pcp is not None:
            # Every trimmed request spans all ranks, so each rank can derive
            # the same global kept count from its local request segments.
            global_dropped_lens = np.where(
                keeps_rows, 0, np.maximum(pcp.global_query_lens_np - layers.window, 0)
            )
            kv_floor = np.where(
                global_dropped_lens > 0,
                pcp.global_seq_lens_cpu_upper_bound_np - layers.window,
                0,
            )
            kept_lens = np.clip(seq_lens - kv_floor, 0, query_lens)
            _, first_indices = np.unique(idx_mapping_np, return_index=True)
            num_dropped_tokens = int(global_dropped_lens[first_indices].sum())
            num_padded = pcp.global_num_tokens - num_dropped_tokens
            needs_replay_batch = (
                force_replay_batch or num_padded < input_batch.num_tokens_after_padding
            )
        else:
            kept_lens, kv_floor, _, is_dummy, needs_replay_batch = (
                _compute_replay_trim_plan(
                    query_lens=query_lens,
                    seq_lens=seq_lens,
                    prefilling=prefilling,
                    keeps_rows=keeps_rows,
                    prefill_len=input_batch.prefill_len_np[:num_reqs],
                    computed=input_batch.num_computed_prefill_tokens_np[:num_reqs],
                    window=layers.window,
                    skip_tail_min_remaining=self._skip_tail_min_remaining,
                    first_req_tokens_before=input_batch.first_req_tokens_before,
                    last_req_tokens_after=input_batch.last_req_tokens_after,
                    is_capture=capture_desc is not None,
                    force_replay_batch=force_replay_batch,
                )
            )
            if cudagraphs is not None and not is_dummy:
                # A real batch that trims nothing still runs the layers in a graph.
                needs_replay_batch |= int(kept_lens.sum()) <= cudagraphs.max_num_tokens
        num_tokens = int(kept_lens.sum())
        if num_padded is None:
            # A prefix-only or padding-only microbatch keeps 0 real rows; run 1
            # padded dummy token so EP/DP/DBO collectives stay in lockstep.
            num_padded = max(num_tokens, 1)
        dp_tokens = None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            pre_agreed = (
                getattr(self, "_dp_replay_agreed", None)
                if (
                    capture_desc is None
                    and ubatch_idx == 0
                    and pcp is None
                    and getattr(self, "_dp_replay_remaining", 0) > 0
                )
                else None
            )
            if pre_agreed is not None:
                self._dp_replay_agreed = None
                self._dp_replay_remaining = 0
                if force_replay_batch or bool(pre_agreed[0].any()):
                    needs_replay_batch = True
                    dp_tokens = pre_agreed[1].clone()
                else:
                    needs_replay_batch = False
                    dp_tokens = None
            else:
                needs_replay_batch, dp_tokens = self._agree_across_dp(
                    needs_replay_batch, num_padded
                )
        if not needs_replay_batch:
            self._sync_replay_ubatch_slices(
                ubatch_idx, input_batch.num_tokens_after_padding
            )
            return
        if capture_desc is None:
            trimmed_replay = getattr(self, "_trimmed_replay_np", None)
            if trimmed_replay is not None:
                trimmed_reqs = (
                    prefilling & (global_dropped_lens > 0)
                    if pcp is not None
                    else prefilling & (kept_lens < query_lens)
                )
                if trimmed_reqs.any():
                    trimmed_replay[idx_mapping_np[trimmed_reqs]] = True

        run_graph = None
        cg_mode = CUDAGraphMode.NONE
        dp_max_tokens = num_padded if dp_tokens is None else int(dp_tokens.max())
        if cudagraphs is not None:
            # Every rank runs the graph that fits the largest rank's batch.
            desc = capture_desc or cudagraphs.dispatch(
                max(num_reqs, 1), dp_max_tokens, None, 0
            )
            if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                num_padded, cg_mode = desc.num_tokens, desc.cg_mode
                dp_max_tokens = num_padded
                run_graph = cudagraphs.run
                if dp_tokens is not None:
                    dp_tokens.fill_(num_padded)
        dp_metadata = None
        if dp_tokens is not None:
            dp_metadata = DPMetadata.make(
                self.vllm_config.parallel_config, num_padded, dp_tokens
            )
        buffers = self._replay_batch_buffers[ubatch_idx]
        if pcp is None and num_tokens == 0:
            (
                kept_batch,
                kept_slot_mappings,
                replay_block_tables,
                kv_start_arg,
                replay_start_arg,
            ) = self._empty_replay_input_batch(
                input_batch,
                block_tables,
                replay_start,
                num_padded,
                buffers,
            )
        else:
            kept_batch, kept_slot_mappings = self._kept_input_batch(
                input_batch,
                slot_mappings,
                replay_start,
                kept_lens,
                kv_floor.astype(np.int32),
                num_padded,
                buffers,
            )
            replay_block_tables = block_tables
            kv_start_arg = buffers.kv_start[:num_reqs]
            replay_start_arg = replay_start
            if pcp is None and not bool((kept_lens > 0).all()):
                (
                    kept_batch,
                    replay_block_tables,
                    kv_start_arg,
                    replay_start_arg,
                ) = self._filter_active_replay_reqs(
                    kept_batch,
                    block_tables,
                    buffers,
                    replay_start,
                    kept_lens,
                )
        assert self._replay_attn_groups is not None
        replay_groups, first_swa_groups = self._replay_attn_groups
        attn_metadata = super().prepare_attn(
            kept_batch,
            CUDAGraphMode.NONE,
            replay_block_tables,
            kept_slot_mappings,
            replay_groups,
            kv_cache_config,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=ReplayAttnMetadata(kv_start_arg),
        )
        # The first replay layer wrote every row's window KV: its window starts
        # are the batch's. Skip the duplicate SWA metadata build when
        # `kv_start == replay_start` element-for-element (empty replay batch or
        # zero `kv_floor` across all requests).
        first_swa = layers.first_swa_prefix
        first_swa_identical = pcp is None and (
            num_tokens == 0 or not bool((kv_floor > 0).any())
        )
        if not (first_swa_identical and first_swa in attn_metadata):
            attn_metadata[first_swa] = super().prepare_attn(
                kept_batch,
                CUDAGraphMode.NONE,
                replay_block_tables,
                kept_slot_mappings,
                first_swa_groups,
                kv_cache_config,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=ReplayAttnMetadata(replay_start_arg),
            )[first_swa]
        if self.pcp_size > 1:
            is_padding = kept_batch.is_padding
        else:
            # Dummy batches, empty-kept microbatches, and graph-padding rows are
            # padding, as in the outer batch. Filled in place: replay graphs
            # read the captured buffer.
            num_real = 0 if is_dummy else num_tokens
            is_padding = buffers.is_padding[:num_padded]
            is_padding[:num_real].fill_(False)
            is_padding[num_real:].fill_(True)
        shard_row_sizes: tuple[int, ...] | None = None
        shard_size = 0
        spec = self.vllm_config.speculative_config
        has_adaptive_decode = (
            spec is not None
            and spec.enable_adaptive_verification
            and not bool(prefilling.all())
        )
        if pcp is None and not has_adaptive_decode and self._token_parallel_step:
            tp_size = get_token_parallel_group().world_size
            if tp_size > 1:
                sizes, candidate_shard = replay_shard_row_sizes(
                    input_batch.query_start_loc_np[: num_reqs + 1],
                    kept_lens,
                    input_batch.num_tokens_after_padding,
                    tp_size,
                )
                if sum(sizes) == num_tokens:
                    shard_row_sizes = sizes
                    shard_size = candidate_shard
        replay_batch = ReplayBatch(
            buffers.rows[:num_tokens],
            create_forward_context(
                attn_metadata,
                self.vllm_config,
                dp_metadata=dp_metadata,
                is_padding=is_padding,
                cudagraph_runtime_mode=cg_mode,
                batch_descriptor=BatchDescriptor(num_tokens=num_padded),
                slot_mapping=build_slot_mappings_by_layer(
                    kept_slot_mappings, kv_cache_config
                ),
            ),
            run_graph,
            num_padded if (self.pcp_size > 1 or num_tokens == 0) else None,
            shard_row_sizes=shard_row_sizes,
            shard_size=shard_size,
        )
        layers.set_replay_batch(replay_batch, ubatch_idx)
        self._sync_replay_ubatch_slices(ubatch_idx, dp_max_tokens)

    def has_inner_cudagraphs(self) -> bool:
        return bool(
            self.replay_cudagraphs
            or self.boundary_encoder_cudagraphs
            or self.boundary_decoder_cudagraphs
        )

    def inner_cudagraph_capture_sizes(self) -> tuple[int, ...]:
        sizes: set[int] = set()
        for cg in (
            *self.replay_cudagraphs,
            *self.boundary_encoder_cudagraphs,
            *self.boundary_decoder_cudagraphs,
        ):
            cg_sizes = (
                getattr(cg, "capture_sizes", None)
                or cg.compilation_config.cudagraph_capture_sizes
            )
            if cg_sizes:
                sizes.update(cg_sizes)
        return tuple(sorted(sizes))

    def release_inner_cudagraphs(self) -> None:
        for replay_cg in getattr(self, "replay_cudagraphs", ()):
            replay_cg.release_graphs()
        decoder_replay_layers = getattr(self, "decoder_replay_layers", None)
        if decoder_replay_layers is not None:
            decoder_replay_layers._break_outputs = None
            self._replay_attn_groups = None
        for enc_cg in getattr(self, "boundary_encoder_cudagraphs", ()):
            enc_cg.release_graphs()
        for dec_cg in getattr(self, "boundary_decoder_cudagraphs", ()):
            dec_cg.release_graphs()
        self._encoder_prefix_attn_groups = None
        self._boundary_decoder_attn_groups = None

    def _prepare_boundary_subgraph_capture(
        self,
        desc: BatchExecutionDescriptor,
        ubatch_idx: int,
        cg_manager: BoundarySubgraphCudaGraphManager,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        subgraph_attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> ForwardContext:
        is_full = desc.cg_mode == CUDAGraphMode.FULL
        num_tokens = desc.num_tokens
        num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
        max_query_len = (
            (desc.max_query_len or desc.uniform_token_count) if is_full else None
        )
        dummy_batch = InputBatch.make_dummy(
            num_reqs,
            num_tokens,
            input_buffers,
            max_query_len=max_query_len,
            uniform_token_count=desc.uniform_token_count if is_full else None,
        )
        dummy_sm = cg_manager.set_slot_mappings(
            block_tables.get_dummy_slot_mappings(num_tokens), num_tokens
        )
        if is_full:
            raw_bt = block_tables.get_dummy_block_tables(num_reqs)
            active_groups = self._active_attn_groups_mask(
                subgraph_attn_groups, len(raw_bt)
            )
            dummy_bt = cg_manager.set_block_tables(
                raw_bt, num_reqs, active_groups=active_groups
            )
            dummy_qsl = cg_manager.set_query_start_loc(
                dummy_batch.query_start_loc[: num_reqs + 1],
                num_tokens,
                num_reqs_padded=num_reqs,
            )
            dummy_seq_lens = cg_manager.set_seq_lens(
                dummy_batch.seq_lens[:num_reqs], num_reqs
            )
            dummy_positions = cg_manager.set_positions(
                dummy_batch.positions[:num_tokens], num_tokens
            )
            raw_prompt_lens = dummy_batch.prompt_lens
            if (
                raw_prompt_lens is None
                and getattr(self.vllm_config.model_config, "rswa_window", None)
                is not None
            ):
                raw_prompt_lens = torch.zeros(
                    num_reqs, dtype=torch.int32, device=self.device
                )
            dummy_prompt_lens = cg_manager.set_prompt_lens(raw_prompt_lens, num_reqs)
            replay_start = cg_manager.set_replay_start(
                self._replay_start[ubatch_idx][:num_reqs].zero_(), num_reqs
            )
            dummy_batch = replace(
                dummy_batch,
                query_start_loc=dummy_qsl,
                seq_lens=dummy_seq_lens,
                positions=dummy_positions,
                prompt_lens=dummy_prompt_lens,
            )
        else:
            dummy_bt = block_tables.get_dummy_block_tables(num_reqs)
            dummy_batch = replace(
                dummy_batch,
                query_start_loc=cg_manager.set_query_start_loc(
                    dummy_batch.query_start_loc[: num_reqs + 1], num_tokens
                ),
                positions=cg_manager.set_positions(
                    dummy_batch.positions[:num_tokens], num_tokens
                ),
            )
            replay_start = self._replay_start[ubatch_idx][:num_reqs].zero_()
        attn_metadata = super().prepare_attn(
            dummy_batch,
            CUDAGraphMode.FULL if is_full else CUDAGraphMode.NONE,
            dummy_bt,
            dummy_sm,
            subgraph_attn_groups,
            kv_cache_config,
            for_capture=is_full,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=ReplayAttnMetadata(replay_start),
        )
        dp_metadata = None
        dp_size = self.vllm_config.parallel_config.data_parallel_size
        if dp_size > 1:
            dp_metadata = DPMetadata.make(
                self.vllm_config.parallel_config,
                num_tokens,
                torch.full((dp_size,), num_tokens, dtype=torch.int32),
            )
        return create_forward_context(
            attn_metadata,
            self.vllm_config,
            dp_metadata=dp_metadata,
            is_padding=cg_manager.set_padding_mask(0, num_tokens),
            cudagraph_runtime_mode=desc.cg_mode,
            batch_descriptor=BatchDescriptor(
                num_tokens=num_tokens,
                num_reqs=num_reqs if is_full else None,
                uniform=desc.uniform_token_count is not None if is_full else False,
            ),
            slot_mapping=build_slot_mappings_by_layer(dummy_sm, kv_cache_config),
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        def prepare(desc: BatchExecutionDescriptor, ubatch_idx: int) -> None:
            # Capture reuses the runtime path on a dummy batch, so the graph reads
            # the buffers a real step of the microbatch fills.
            num_reqs = min(desc.num_tokens, self.max_num_reqs)
            self._prepare_replay_batch(
                InputBatch.make_dummy(num_reqs, desc.num_tokens, input_buffers),
                CUDAGraphMode.NONE,
                block_tables.get_dummy_block_tables(num_reqs),
                block_tables.get_dummy_slot_mappings(desc.num_tokens),
                attn_groups,
                kv_cache_config,
                self._replay_start[ubatch_idx][:num_reqs].zero_(),
                capture_desc=desc,
                ubatch_idx=ubatch_idx,
            )

        if self.decoder_replay_layers is not None:
            # profile_only captures use pre-KV-cache groups: rebuild the copies.
            self._init_replay_attn_groups(attn_groups, kv_cache_config)
        if self._replay is None:
            # An eager model captures these before its first step.
            self._replay = self._init_replay(kv_cache_config)
        for cudagraphs in self.replay_cudagraphs:
            cudagraphs.capture_replay_graphs(
                partial(prepare, ubatch_idx=cudagraphs.ubatch_idx), stream
            )
        if self.boundary_encoder_cudagraphs:
            self._encoder_prefix_attn_groups = self._copy_attn_groups(
                attn_groups, kv_cache_config, self._encoder_prefix_metadata_prefixes
            )
            for enc_cg in self.boundary_encoder_cudagraphs:
                enc_cg.capture_graphs(
                    partial(
                        self._prepare_boundary_subgraph_capture,
                        ubatch_idx=enc_cg.ubatch_idx,
                        cg_manager=enc_cg,
                        input_buffers=input_buffers,
                        block_tables=block_tables,
                        subgraph_attn_groups=self._encoder_prefix_attn_groups,
                        kv_cache_config=kv_cache_config,
                    ),
                    stream,
                )
        if self.boundary_decoder_cudagraphs:
            self._boundary_decoder_attn_groups = self._copy_attn_groups(
                attn_groups, kv_cache_config, self._decoder_boundary_metadata_prefixes
            )
            for dec_cg in self.boundary_decoder_cudagraphs:
                dec_cg.capture_graphs(
                    partial(
                        self._prepare_boundary_subgraph_capture,
                        ubatch_idx=dec_cg.ubatch_idx,
                        cg_manager=dec_cg,
                        input_buffers=input_buffers,
                        block_tables=block_tables,
                        subgraph_attn_groups=self._boundary_decoder_attn_groups,
                        kv_cache_config=kv_cache_config,
                    ),
                    stream,
                )

    def _kept_input_batch(
        self,
        input_batch: InputBatch,
        slot_mappings: torch.Tensor,
        replay_start: torch.Tensor,
        kept_lens: np.ndarray,
        kv_floor: np.ndarray,
        num_padded: int,
        buffers: _ReplayBatchBuffers,
    ) -> tuple[InputBatch, torch.Tensor]:
        """Build the sub-`InputBatch` of each request's last `kept_lens`
        rows, and its slot mappings.

        The kept rows follow the device boundaries minus the rows trimmed before
        them: adaptive verification resizes the decodes on the GPU alone, and
        decodes never trim. Like a microbatch's, the sub-batch describes the
        forward only; its sampling fields are carried over and must not be read.
        """
        num_reqs = input_batch.num_reqs
        num_tokens = int(kept_lens.sum())
        kept_query_start_loc_np = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(kept_lens, out=kept_query_start_loc_np[1:])
        dropped_before = buffers.dropped_before.copy_to_uva(
            input_batch.query_start_loc_np[: num_reqs + 1] - kept_query_start_loc_np
        )
        assert buffers.slot_mappings is not None
        if self.pcp_size > 1:
            slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                get_pcp_group().rank_in_group
            ]
        kept_slot_mappings = buffers.slot_mappings[:, :num_padded]
        kept_slot_mappings[:, num_tokens:].fill_(PAD_SLOT_ID)
        _gather_replay_batch_kernel[(num_reqs,)](
            input_batch.query_start_loc,
            dropped_before,
            buffers.kv_floor.copy_to_uva(kv_floor),
            replay_start,
            input_batch.positions,
            slot_mappings,
            slot_mappings.stride(0),
            buffers.rows,
            buffers.query_start_loc,
            buffers.positions,
            kept_slot_mappings,
            kept_slot_mappings.stride(0),
            buffers.kv_start,
            NUM_GROUPS=slot_mappings.shape[0],
            BLOCK=1024,
        )
        # Adaptive verification may lengthen the decodes on the device, up to
        # the batch's bound.
        max_query_len = max(int(kept_lens.max()), input_batch.max_query_len or 0)
        is_padding = input_batch.is_padding
        if self.pcp_size > 1:
            buffers.positions[num_tokens:num_padded].zero_()
            is_padding = torch.arange(num_padded, device=self.device) >= num_tokens
            kept_slot_mappings = get_pcp_group().all_gather(
                kept_slot_mappings.contiguous(), dim=1
            )
            if not self.vllm_config.parallel_config.enable_expert_parallel:
                is_padding = (
                    get_pcp_group().all_gather(is_padding.to(torch.uint8), dim=0).bool()
                )
        kept_batch = replace(
            input_batch,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_padded,
            query_start_loc=buffers.query_start_loc[: num_reqs + 1],
            query_start_loc_np=kept_query_start_loc_np,
            max_query_len=max_query_len,
            positions=buffers.positions[:num_padded],
            is_padding=is_padding,
            fast_prefill=None,
        )
        return kept_batch, kept_slot_mappings

    def _empty_replay_input_batch(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        replay_start: torch.Tensor,
        num_padded: int,
        buffers: _ReplayBatchBuffers,
    ) -> tuple[
        InputBatch,
        torch.Tensor,
        tuple[torch.Tensor, ...],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Build a 1-token padded dummy replay batch when all rows in this
        microbatch were trimmed (or the microbatch is padding-only)."""
        assert buffers.slot_mappings is not None
        kept_slot_mappings = buffers.slot_mappings[:, :num_padded]
        kept_slot_mappings.fill_(PAD_SLOT_ID)
        qsl = buffers.query_start_loc[:2]
        qsl[0] = 0
        qsl[1] = 1
        positions = buffers.positions[:num_padded]
        positions.zero_()
        kv_start = buffers.kv_start[:1]
        kv_start.zero_()
        dummy_replay_start = replay_start.new_zeros(1)
        dummy_bt = tuple(t.new_zeros((1, t.shape[1])) for t in block_tables)
        is_padding = buffers.is_padding[:num_padded]
        is_padding.fill_(True)
        kept_batch = replace(
            input_batch,
            req_ids=input_batch.req_ids[:1] or ["replay_dummy"],
            num_reqs=1,
            num_reqs_after_padding=1,
            idx_mapping=input_batch.idx_mapping.new_zeros(1),
            idx_mapping_np=np.zeros(1, dtype=input_batch.idx_mapping_np.dtype),
            num_scheduled_tokens=np.ones(1, dtype=np.int32),
            num_tokens=1,
            num_tokens_after_padding=num_padded,
            query_start_loc=qsl,
            query_start_loc_np=np.array([0, 1], dtype=np.int32),
            seq_lens=input_batch.seq_lens.new_ones(1),
            seq_lens_cpu_upper_bound=torch.ones(1, dtype=torch.int32),
            is_prefilling_np=np.zeros(1, dtype=np.bool_),
            has_prefill=False,
            max_query_len=1,
            positions=positions,
            is_padding=is_padding,
            prompt_lens=(
                None
                if input_batch.prompt_lens is None
                else input_batch.prompt_lens.new_ones(1)
            ),
            fast_prefill=None,
        )
        return (
            kept_batch,
            kept_slot_mappings,
            dummy_bt,
            kv_start,
            dummy_replay_start,
        )

    def _filter_active_replay_reqs(
        self,
        kept_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        buffers: _ReplayBatchBuffers,
        replay_start: torch.Tensor,
        kept_lens: np.ndarray,
    ) -> tuple[InputBatch, tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
        """Drop 0-kept-len requests (e.g. a trailing straddling prefill trimmed
        to 0 rows in u0) so attention builders never see empty queries."""
        active = np.flatnonzero(kept_lens > 0)
        k = int(active.size)
        kept_qsl_np = np.zeros(k + 1, dtype=np.int32)
        np.cumsum(kept_lens[active], out=kept_qsl_np[1:])
        is_contiguous_prefix = bool(active[-1] == k - 1)
        if is_contiguous_prefix:
            kept_qsl = buffers.query_start_loc[: k + 1]
            kv_start = buffers.kv_start[:k]
            replay_start_arg = replay_start[:k]
            replay_bt = tuple(t[:k] for t in block_tables)
            seq_lens_t = kept_batch.seq_lens[:k]
            idx_map_t = kept_batch.idx_mapping[:k]
            prompt_lens_t = (
                None if kept_batch.prompt_lens is None else kept_batch.prompt_lens[:k]
            )
        else:
            active_t = self._upload_boundary_staged(
                "active_replay_reqs", active, torch.int64
            )
            kept_qsl = buffers.query_start_loc[: k + 1]
            self._upload_boundary_staged(
                "active_replay_qsl", kept_qsl_np, torch.int32, out=kept_qsl
            )
            kv_start = buffers.kv_start.index_select(0, active_t)
            replay_start_arg = replay_start.index_select(0, active_t)
            replay_bt = tuple(t.index_select(0, active_t) for t in block_tables)
            seq_lens_t = kept_batch.seq_lens.index_select(0, active_t)
            idx_map_t = kept_batch.idx_mapping.index_select(0, active_t)
            prompt_lens_t = (
                None
                if kept_batch.prompt_lens is None
                else kept_batch.prompt_lens.index_select(0, active_t)
            )
        active_prefilling = kept_batch.is_prefilling_np[active]
        filtered_batch = replace(
            kept_batch,
            req_ids=[kept_batch.req_ids[int(i)] for i in active],
            num_reqs=k,
            num_reqs_after_padding=k,
            idx_mapping=idx_map_t,
            idx_mapping_np=kept_batch.idx_mapping_np[active],
            num_scheduled_tokens=kept_lens[active].astype(np.int32),
            query_start_loc=kept_qsl,
            query_start_loc_np=kept_qsl_np,
            seq_lens=seq_lens_t,
            seq_lens_cpu_upper_bound=kept_batch.seq_lens_cpu_upper_bound[active],
            is_prefilling_np=active_prefilling,
            has_prefill=bool(active_prefilling.any()),
            prompt_lens=prompt_lens_t,
        )
        return filtered_batch, replay_bt, kv_start, replay_start_arg

    def _sync_replay_ubatch_slices(self, ubatch_idx: int, dp_max_tokens: int) -> None:
        """Expose per-microbatch DP-max replay sizes on every active
        `ReplayBatch.forward_context.ubatch_slices` so chunked RDMA collectives
        stay in DBO yield lockstep across microbatches."""
        step_sizes = getattr(self, "_step_replay_max_tokens", None)
        if not step_sizes or ubatch_idx >= len(step_sizes):
            return
        step_sizes[ubatch_idx] = dp_max_tokens
        if len(step_sizes) <= 1 or ubatch_idx != len(step_sizes) - 1:
            return
        layers = self.decoder_replay_layers
        if layers is None:
            return
        slices = [UBatchSlice(slice(0, 0), slice(0, n)) for n in step_sizes]
        for idx in range(len(step_sizes)):
            rb = layers.get_replay_batch(idx)
            if rb is not None:
                rb.forward_context.ubatch_slices = slices

    def _agree_across_dp(
        self, needs_replay_batch: bool, num_tokens: int
    ) -> tuple[bool, torch.Tensor | None]:
        """Whether any rank needs a replay batch and, if so, each rank's token count."""
        parallel_config = self.vllm_config.parallel_config
        agreed = torch.zeros(2, parallel_config.data_parallel_size, dtype=torch.int32)
        agreed[:, parallel_config.data_parallel_rank] = torch.tensor(
            [needs_replay_batch, num_tokens]
        )
        if not should_skip_dp_coordination():
            self._dp_cpu_all_reduce_(agreed)
        if not agreed[0].any():
            return False, None
        return True, agreed[1]

    def _init_replay_attn_groups(
        self,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        layers = self.decoder_replay_layers
        assert layers is not None
        self._replay_attn_groups = (
            self._copy_attn_groups(
                attn_groups, kv_cache_config, layers.metadata_prefixes
            ),
            self._copy_attn_groups(
                attn_groups, kv_cache_config, {layers.first_swa_prefix}
            ),
        )

    def _copy_attn_groups(
        self,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        prefixes: set[str],
    ) -> list[list[AttentionGroup]]:
        """Copies of the groups holding any of `prefixes`, with builders of their
        own like a microbatch's: a builder keeps the metadata it built."""
        own_groups = []
        for groups, kv_cache_group in zip(attn_groups, kv_cache_config.kv_cache_groups):
            copies = []
            for group in groups:
                if prefixes.isdisjoint(group.layer_names):
                    continue
                copy = replace(group, metadata_builders=[])
                copy.create_metadata_builders(
                    self.vllm_config,
                    self.device,
                    group.kernel_block_size,
                    num_metadata_builders=get_num_ubatches(
                        self.vllm_config.parallel_config
                    ),
                    kv_cache_group=kv_cache_group,
                )
                copies.append(copy)
            own_groups.append(copies)
        return own_groups
