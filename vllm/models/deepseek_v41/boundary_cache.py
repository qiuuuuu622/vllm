# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 encoder-only boundary activation cache (`h_20`).

Stores the L20-entry mHC boundary state `(residual_20, pre_mix_19)` inside a
paged, NIXL-transferable `HiddenStateCacheSpec` sliding-window cache group
(zero extra weights on P, `prefix_cacheable=False` so Mooncake L2 is untouched):

- `residual_20`: `[hc_mult, hidden_size // tp_size]` in `model_dtype` (BF16),
  hidden-dim sharded across TP ranks using canonical head shards (`H =
  canonical_shards // tp_size`, e.g. `H = 2` on TP4 and `H = 1` on TP8 with
  `5,120 B/tok` per canonical shard).
- `pre_mix_19`: `[hc_mult]` in `float32` (`16 B/tok`, replicated into every
  canonical shard head so heterogeneous `P_TP <= D_TP` NIXL head slicing hands
  each Decode rank an independent `(residual_shard, pre_mix_19)` slice).

On Prefill, `DeepseekV4EncoderBoundaryLayer.write_global_cache` writes each
request's tail boundary rows into this cache (gathering only the `<= window`
tail rows under token-parallel execution). On Decode, `DeepseekV4Model.forward`
loads `h_20` from this cache, TP-all-gathers `residual_20`, and enters L20
directly — skipping `embed_tokens`, `engram`, and L0..19 for all
boundary-cached replay tokens (both pure replay and mixed decode + chunked
replay steps).
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.forward_context import ForwardContext
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.models.deepseek_v41.common.ops.packed_all_gather import (
    all_gather_coalesced_rows,
)
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    HiddenStateCacheSpec,
    KVCacheLayerConfig,
    KVCacheSpec,
)
from vllm.v1.worker.gpu.tail_window import tail_window_mask

# Page-size ceiling chosen below the smallest DeepSeek-V4.1 Global Group
# anchor page (`58,368 B` for `nvfp4_ds_mla` + MXFP4 indexer, `68,608 B` for
# FP8 indexer, `107,008 B` for `fp8_ds_mla`) so the boundary cache group
# never inflates the unified KV pool's `bytes_per_block`.
_BOUNDARY_PAGE_TARGET_BYTES = 57_344
_BOUNDARY_PAGE_ALIGNMENT = 512
_BOUNDARY_ROW_ALIGNMENT = 16
_BOUNDARY_CANONICAL_SHARDS = 8


@triton.jit(
    do_not_specialize=[
        "stride_kb",
        "stride_kh",
        "stride_kn",
        "stride_rt",
        "stride_rh",
        "stride_pt",
        "stride_sm",
    ]
)
def _store_boundary_cache_kernel(
    kv_ptr,
    res_ptr,
    pm_ptr,
    slot_ptr,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_rt,
    stride_rh,
    stride_pt,
    stride_sm,
    block_size: tl.constexpr,
    hc_mult: tl.constexpr,
    shard_hidden_bytes: tl.constexpr,
    shard_residual_bytes: tl.constexpr,
    pre_mix_offset: tl.constexpr,
    pre_mix_bytes: tl.constexpr,
    row_bytes: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    shard = tl.program_id(1).to(tl.int64)

    slot = tl.load(slot_ptr + tok * stride_sm).to(tl.int64)
    if slot < block_size:
        return

    block_idx = slot // block_size
    block_off = slot % block_size
    base_kv = block_idx * stride_kb + shard * stride_kh + block_off * stride_kn
    res_tok_base = tok * stride_rt + shard * shard_hidden_bytes

    for hc in tl.static_range(0, hc_mult):
        src_hc = res_tok_base + hc * stride_rh
        dst_hc = base_kv + hc * shard_hidden_bytes
        for off in range(0, shard_hidden_bytes, BLOCK_BYTES):
            offs = off + tl.arange(0, BLOCK_BYTES)
            mask = offs < shard_hidden_bytes
            vals = tl.load(res_ptr + src_hc + offs.to(tl.int64), mask=mask)
            tl.store(kv_ptr + dst_hc + offs.to(tl.int64), vals, mask=mask)

    zeros = tl.zeros((BLOCK_BYTES,), dtype=tl.uint8)
    for off in range(shard_residual_bytes, pre_mix_offset, BLOCK_BYTES):
        offs = off + tl.arange(0, BLOCK_BYTES)
        mask = offs < pre_mix_offset
        tl.store(kv_ptr + base_kv + offs.to(tl.int64), zeros, mask=mask)

    pm_base = tok * stride_pt
    for off in range(0, pre_mix_bytes, BLOCK_BYTES):
        offs = off + tl.arange(0, BLOCK_BYTES)
        mask = offs < pre_mix_bytes
        pvals = tl.load(pm_ptr + pm_base + offs.to(tl.int64), mask=mask)
        tl.store(
            kv_ptr + base_kv + pre_mix_offset + offs.to(tl.int64),
            pvals,
            mask=mask,
        )

    pad_start = pre_mix_offset + pre_mix_bytes
    for off in range(pad_start, row_bytes, BLOCK_BYTES):
        offs = off + tl.arange(0, BLOCK_BYTES)
        mask = offs < row_bytes
        tl.store(kv_ptr + base_kv + offs.to(tl.int64), zeros, mask=mask)


@triton.jit(
    do_not_specialize=[
        "stride_kb",
        "stride_kh",
        "stride_kn",
        "stride_rt",
        "stride_rh",
        "stride_pt",
        "stride_sm",
    ]
)
def _load_boundary_cache_kernel(
    kv_ptr,
    res_ptr,
    pm_ptr,
    slot_ptr,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_rt,
    stride_rh,
    stride_pt,
    stride_sm,
    block_size: tl.constexpr,
    hc_mult: tl.constexpr,
    shard_hidden_bytes: tl.constexpr,
    pre_mix_offset: tl.constexpr,
    pre_mix_bytes: tl.constexpr,
    BLOCK_BYTES: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    shard = tl.program_id(1).to(tl.int64)

    slot = tl.load(slot_ptr + tok * stride_sm).to(tl.int64)
    valid = slot >= block_size
    safe_slot = tl.where(valid, slot, 0)
    block_idx = safe_slot // block_size
    block_off = safe_slot % block_size
    base_kv = block_idx * stride_kb + shard * stride_kh + block_off * stride_kn
    res_tok_base = tok * stride_rt + shard * shard_hidden_bytes

    for hc in tl.static_range(0, hc_mult):
        src_hc = base_kv + hc * shard_hidden_bytes
        dst_hc = res_tok_base + hc * stride_rh
        for off in range(0, shard_hidden_bytes, BLOCK_BYTES):
            offs = off + tl.arange(0, BLOCK_BYTES)
            mask = offs < shard_hidden_bytes
            vals = tl.load(
                kv_ptr + src_hc + offs.to(tl.int64), mask=mask & valid, other=0
            )
            tl.store(res_ptr + dst_hc + offs.to(tl.int64), vals, mask=mask)

    if shard == 0:
        pm_base = tok * stride_pt
        for off in range(0, pre_mix_bytes, BLOCK_BYTES):
            offs = off + tl.arange(0, BLOCK_BYTES)
            mask = offs < pre_mix_bytes
            pvals = tl.load(
                kv_ptr + base_kv + pre_mix_offset + offs.to(tl.int64),
                mask=mask & valid,
                other=0,
            )
            tl.store(pm_ptr + pm_base + offs.to(tl.int64), pvals, mask=mask)


@triton.jit(
    do_not_specialize=[
        "stride_kb",
        "stride_kh",
        "stride_kn",
        "stride_rt",
        "stride_rh",
        "stride_pt",
        "stride_sm",
    ]
)
def _load_boundary_cache_split_kernel(
    kv_ptr,
    res_ptr,
    pm_ptr,
    slot_ptr,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_rt,
    stride_rh,
    stride_pt,
    stride_sm,
    block_size: tl.constexpr,
    hc_mult: tl.constexpr,
    k_splits: tl.constexpr,
    shard_hidden_elems: tl.constexpr,
    chunk_elems: tl.constexpr,
    pre_mix_offset_elems: tl.constexpr,
    pre_mix_elems: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    PM_BLOCK_ELEMS: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    shard = tl.program_id(1).to(tl.int64)
    hc_split_i32 = tl.program_id(2)

    slot = tl.load(slot_ptr + tok * stride_sm).to(tl.int64)
    valid = slot >= block_size
    safe_slot = tl.where(valid, slot, 0)
    block_idx = safe_slot // block_size
    block_off = safe_slot % block_size
    base_kv = block_idx * stride_kb + shard * stride_kh + block_off * stride_kn
    res_tok_base = tok * stride_rt + shard * shard_hidden_elems

    if k_splits == 1:
        hc = hc_split_i32.to(tl.int64)
        offs = tl.arange(0, BLOCK_ELEMS)
        mask = offs < shard_hidden_elems
        do_pre_mix = (shard == 0) & (hc == 0)
    else:
        hc = (hc_split_i32 // k_splits).to(tl.int64)
        split_idx = hc_split_i32 % k_splits
        chunk_start = split_idx * chunk_elems
        offs = chunk_start + tl.arange(0, BLOCK_ELEMS)
        chunk_limit = chunk_start + chunk_elems
        chunk_end = tl.where(
            chunk_limit < shard_hidden_elems, chunk_limit, shard_hidden_elems
        )
        mask = offs < chunk_end
        do_pre_mix = (shard == 0) & (hc == 0) & (split_idx == 0)

    src_hc = base_kv + hc * shard_hidden_elems
    dst_hc = res_tok_base + hc * stride_rh
    vals = tl.load(kv_ptr + src_hc + offs.to(tl.int64), mask=mask & valid, other=0)
    tl.store(res_ptr + dst_hc + offs.to(tl.int64), vals, mask=mask)

    if do_pre_mix:
        pm_offs = tl.arange(0, PM_BLOCK_ELEMS)
        pm_mask = pm_offs < pre_mix_elems
        pvals = tl.load(
            kv_ptr + base_kv + pre_mix_offset_elems + pm_offs.to(tl.int64),
            mask=pm_mask & valid,
            other=0,
        )
        tl.store(
            pm_ptr + tok * stride_pt + pm_offs.to(tl.int64),
            pvals,
            mask=pm_mask,
        )


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _plan_boundary_load_split(
    *,
    num_tokens: int,
    local_shards: int,
    hc_mult: int,
    shard_hidden_bytes: int,
    pre_mix_offset: int,
    pre_mix_bytes: int,
    can_u32: bool,
    split_mode: int,
) -> tuple[tuple[int, int, int], int, int, int, int, int, int]:
    """Compute grid, element geometry, and launch params for split boundary load.

    Returns ``(grid, elem_size, k_splits, chunk_elems, block_elems, pm_block_elems, num_warps)``.
    """
    elem_size = 4 if can_u32 else 1
    shard_hidden_elems = shard_hidden_bytes // elem_size
    pre_mix_elems = pre_mix_bytes // elem_size
    max_chunk_elems = 512 if can_u32 else 1024
    min_k_splits = max(1, (shard_hidden_elems + max_chunk_elems - 1) // max_chunk_elems)
    k_splits = max(min_k_splits, int(split_mode))
    # Keep each split chunk aligned to 4 int32 elements (16 B) when possible
    # so Triton emits 128-bit LDG.E.128 / STG.E.128 without unaligned peels.
    align_elems = 4 if can_u32 else 16
    raw_chunk = (shard_hidden_elems + k_splits - 1) // k_splits
    chunk_elems = ((raw_chunk + align_elems - 1) // align_elems) * align_elems
    chunk_elems = min(chunk_elems, shard_hidden_elems)
    k_splits = max(1, (shard_hidden_elems + chunk_elems - 1) // chunk_elems)
    block_elems = max(16, _next_pow2(chunk_elems))
    pm_block_elems = max(4, _next_pow2(pre_mix_elems))
    # Target 4 elements/thread for int32 (16B LDG.E.128) or 8 bytes/thread for uint8.
    target_elems_per_thread = 4 if can_u32 else 8
    warps = max(1, min(8, block_elems // (32 * target_elems_per_thread)))
    if block_elems >= 256 and can_u32:
        warps = max(2, min(4, block_elems // (32 * 4)))
    grid = (num_tokens, local_shards, hc_mult * k_splits)
    return grid, elem_size, k_splits, chunk_elems, block_elems, pm_block_elems, warps


def launch_boundary_cache_load(
    kv_cache: torch.Tensor,
    res_shard: torch.Tensor,
    pre_mix: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    block_size: int,
    local_shards: int,
    hc_mult: int,
    shard_hidden_bytes: int,
    pre_mix_offset: int,
    pre_mix_bytes: int,
    split_mode: int | None = None,
) -> None:
    """Launch either the D20 split vectorized loader or D19 single-CTA loader."""
    res_u8 = res_shard.view(torch.uint8)
    pm_u8 = pre_mix.view(torch.uint8)
    num_tokens = int(slot_mapping.shape[0])
    if split_mode is None:
        split_mode = int(getattr(envs, "VLLM_D20_BOUNDARY_LOAD_SPLIT", 0))
    if split_mode <= 0:
        _load_boundary_cache_kernel[(num_tokens, local_shards)](
            kv_cache,
            res_u8,
            pm_u8,
            slot_mapping,
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            res_u8.stride(0),
            res_u8.stride(1),
            pm_u8.stride(0),
            slot_mapping.stride(0),
            block_size=block_size,
            hc_mult=hc_mult,
            shard_hidden_bytes=shard_hidden_bytes,
            pre_mix_offset=pre_mix_offset,
            pre_mix_bytes=pre_mix_bytes,
            BLOCK_BYTES=256,
        )
        return

    can_u32 = (
        shard_hidden_bytes % 4 == 0
        and pre_mix_offset % 4 == 0
        and pre_mix_bytes % 4 == 0
        and kv_cache.stride(3) == 1
        and kv_cache.shape[3] % 4 == 0
        and kv_cache.stride(0) % 4 == 0
        and kv_cache.stride(1) % 4 == 0
        and kv_cache.stride(2) % 4 == 0
        and res_u8.stride(2) == 1
        and res_u8.shape[2] % 4 == 0
        and res_u8.stride(0) % 4 == 0
        and res_u8.stride(1) % 4 == 0
        and pm_u8.stride(1) == 1
        and pm_u8.shape[1] % 4 == 0
        and pm_u8.stride(0) % 4 == 0
        and kv_cache.data_ptr() % 4 == 0
        and res_u8.data_ptr() % 4 == 0
        and pm_u8.data_ptr() % 4 == 0
    )
    (
        grid,
        elem_size,
        k_splits,
        chunk_elems,
        block_elems,
        pm_block_elems,
        num_warps,
    ) = _plan_boundary_load_split(
        num_tokens=num_tokens,
        local_shards=local_shards,
        hc_mult=hc_mult,
        shard_hidden_bytes=shard_hidden_bytes,
        pre_mix_offset=pre_mix_offset,
        pre_mix_bytes=pre_mix_bytes,
        can_u32=can_u32,
        split_mode=split_mode,
    )
    if can_u32:
        kv_t = kv_cache.view(torch.int32)
        res_t = res_u8.view(torch.int32)
        pm_t = pm_u8.view(torch.int32)
    else:
        kv_t = kv_cache
        res_t = res_u8
        pm_t = pm_u8

    _load_boundary_cache_split_kernel[grid](
        kv_t,
        res_t,
        pm_t,
        slot_mapping,
        kv_t.stride(0),
        kv_t.stride(1),
        kv_t.stride(2),
        res_t.stride(0),
        res_t.stride(1),
        pm_t.stride(0),
        slot_mapping.stride(0),
        block_size=block_size,
        hc_mult=hc_mult,
        k_splits=k_splits,
        shard_hidden_elems=shard_hidden_bytes // elem_size,
        chunk_elems=chunk_elems,
        pre_mix_offset_elems=pre_mix_offset // elem_size,
        pre_mix_elems=pre_mix_bytes // elem_size,
        BLOCK_ELEMS=block_elems,
        PM_BLOCK_ELEMS=pm_block_elems,
        num_warps=num_warps,
    )


@dataclass(frozen=True, slots=True)
class BoundaryCacheLayout:
    """TP-canonical geometry for `DeepseekV4BoundaryCache`."""

    canonical_shards: int
    local_shards: int
    shard_hidden_size: int
    shard_residual_bytes: int
    pre_mix_offset: int
    pre_mix_bytes: int
    shard_row_bytes: int
    block_size: int


def _boundary_shard_row_alignment(block_size: int) -> int:
    """Per-token row alignment ensuring `block_size * shard_row_bytes` is a
    multiple of `_BOUNDARY_PAGE_ALIGNMENT` (zero inter-head page padding)."""
    return max(
        _BOUNDARY_ROW_ALIGNMENT,
        _BOUNDARY_PAGE_ALIGNMENT // math.gcd(_BOUNDARY_PAGE_ALIGNMENT, block_size),
    )


def boundary_cache_block_size(
    row_bytes: int,
    max_block_size: int = 32,
    *,
    num_shards: int = 1,
) -> int:
    """Largest power-of-2 block size <= `max_block_size` whose 512 B-aligned
    `num_shards`-shard page fits within the DeepSeek-V4.1 global-group anchor."""
    assert row_bytes > 0 and max_block_size > 0 and num_shards > 0
    block_size = 1
    while block_size * 2 <= max_block_size:
        block_size *= 2
    while block_size > 1:
        aligned_row_bytes = round_up(
            row_bytes, _boundary_shard_row_alignment(block_size)
        )
        if num_shards * block_size * aligned_row_bytes <= _BOUNDARY_PAGE_TARGET_BYTES:
            return block_size
        block_size //= 2
    return 1


def boundary_cache_layout(
    hidden_size: int,
    hc_mult: int,
    model_dtype: torch.dtype,
    tp_size: int,
    *,
    max_block_size: int = 32,
) -> BoundaryCacheLayout:
    """Compute TP-canonical boundary cache geometry so heterogeneous `P_TP <= D_TP`
    peers share an identical per-shard row stride and block size."""
    if tp_size <= 0 or hidden_size <= 0 or hc_mult <= 0:
        raise ValueError(
            "Invalid DeepseekV4BoundaryCache geometry: "
            f"hidden_size={hidden_size}, hc_mult={hc_mult}, tp_size={tp_size}."
        )
    if hidden_size % tp_size != 0:
        raise ValueError(
            f"DeepseekV4BoundaryCache requires hidden_size ({hidden_size}) "
            f"divisible by tp_size ({tp_size})."
        )
    canonical_shards = (
        _BOUNDARY_CANONICAL_SHARDS
        if (
            _BOUNDARY_CANONICAL_SHARDS % tp_size == 0
            and hidden_size % _BOUNDARY_CANONICAL_SHARDS == 0
        )
        else tp_size
    )
    local_shards = canonical_shards // tp_size
    shard_hidden_size = hidden_size // canonical_shards
    shard_residual_bytes = hc_mult * shard_hidden_size * get_dtype_size(model_dtype)
    pre_mix_offset = round_up(shard_residual_bytes, _BOUNDARY_ROW_ALIGNMENT)
    pre_mix_bytes = hc_mult * 4  # float32
    raw_shard_row_bytes = round_up(
        pre_mix_offset + pre_mix_bytes, _BOUNDARY_ROW_ALIGNMENT
    )
    # Budget at least 2 shards when canonical_shards >= 2 so TP4 and TP8 pick
    # the same block_size and shard_row_bytes (exact 2:1 page ratio).
    budget_shards = max(local_shards, min(canonical_shards, 2))
    block_size = boundary_cache_block_size(
        raw_shard_row_bytes,
        max_block_size=max_block_size,
        num_shards=budget_shards,
    )
    shard_row_bytes = round_up(
        raw_shard_row_bytes, _boundary_shard_row_alignment(block_size)
    )
    assert (block_size * shard_row_bytes) % _BOUNDARY_PAGE_ALIGNMENT == 0
    return BoundaryCacheLayout(
        canonical_shards=canonical_shards,
        local_shards=local_shards,
        shard_hidden_size=shard_hidden_size,
        shard_residual_bytes=shard_residual_bytes,
        pre_mix_offset=pre_mix_offset,
        pre_mix_bytes=pre_mix_bytes,
        shard_row_bytes=shard_row_bytes,
        block_size=block_size,
    )


def token_parallel_tail_rows(
    query_start_loc: np.ndarray,
    num_tokens: int,
    shard: int,
    tp_size: int,
    window: int,
) -> list[np.ndarray]:
    """Per TP rank, local shard indices of each request's trailing `window`
    rows (the only boundary rows Decode can ever rewind over)."""
    mask = np.zeros(tp_size * shard, dtype=bool)
    mask[:num_tokens] = tail_window_mask(query_start_loc, num_tokens, window)
    return [np.flatnonzero(mask[r * shard : (r + 1) * shard]) for r in range(tp_size)]


@dataclass(slots=True)
class DeepseekV4BoundaryCacheMetadata:
    """Minimal per-step metadata for `DeepseekV4BoundaryCache`."""

    slot_mapping: torch.Tensor
    # Token-parallel P only: `(export_rows [W], import_slots [tp * W])`.
    token_parallel_export: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass(slots=True)
class BoundarySkipBatch:
    """Per-step (per-microbatch) L0..boundary-1 skip plan on Decode.

    - Pure boundary replay (`full_rows is None`): every real token loads `h_20`
      from `boundary_cache` at `boundary_slots`; `embed_tokens`, `engram`, and
      L0..19 are skipped completely.
    - Mixed decode + boundary replay (`full_rows` non-empty): `embed_tokens`,
      `engram`, and L0..19 run ONLY on `full_rows` under `full_forward_context`;
      their collapsed L19 output is spliced with `boundary_rows`'s `h_20` from
      `boundary_cache` at `boundary_slots`, and L20..39 run jointly on the full
      batch.
    """

    boundary_rows: torch.Tensor
    boundary_slots: torch.Tensor
    full_rows: torch.Tensor | None = None
    full_req_indices: torch.Tensor | None = None
    full_forward_context: ForwardContext | None = None
    full_swa_query_start_loc: torch.Tensor | None = None
    # DP > 1 only: True when this rank has no non-boundary rows but runs one
    # padded dummy token through L0..boundary-1 to stay in lockstep with peer
    # DP ranks executing L0..boundary-1.
    full_is_dummy: bool = False
    # Optional PIECEWISE CUDA graph runners for L0..boundary-1 (`encoder`) and
    # L{boundary}..end (`decoder`) so boundary-skip steps incur zero eager
    # Python dispatch stall.
    encoder_run_graph: (
        Callable[[Sequence[torch.Tensor]], tuple[torch.Tensor, ...]] | None
    ) = None
    decoder_forward_context: ForwardContext | None = None
    decoder_run_graph: (
        Callable[[Sequence[torch.Tensor]], tuple[torch.Tensor, ...]] | None
    ) = None


class DeepseekV4BoundaryCacheMetadataBuilder(AttentionMetadataBuilder):
    """Zero-overhead metadata builder for `DeepseekV4BoundaryCache`.

    Launches no kernels and performs no host/device copies, so it is safe for
    FULL CUDA graph capture and `AttnMetadataCudaGraphs` recording on pure
    decode steps.
    """

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV4BoundaryCacheMetadata:
        return DeepseekV4BoundaryCacheMetadata(
            slot_mapping=common_attn_metadata.slot_mapping
        )


class DeepseekV4BoundaryCacheBackend(AttentionBackend):
    """Attention backend facade for the L20 boundary activation cache."""

    @classmethod
    def supports_pcp(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_V41_BOUNDARY_CACHE"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @staticmethod
    def get_builder_cls() -> type[DeepseekV4BoundaryCacheMetadataBuilder]:
        return DeepseekV4BoundaryCacheMetadataBuilder


class DeepseekV4BoundaryCache(nn.Module, AttentionLayerBase):
    """Paged, TP-sharded L20 boundary activation cache (`residual_20`, `pre_mix_19`).

    Contains zero model parameters so instantiating it on Prefill adds zero
    weight VRAM.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        hc_mult: int,
        window_size: int,
        model_dtype: torch.dtype,
        prefix: str,
        tp_size: int | None = None,
        tp_rank: int | None = None,
        max_block_size: int | None = None,
        register_context: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.window_size = window_size
        self.model_dtype = model_dtype
        self.prefix = prefix
        self.tp_size = (
            get_tensor_model_parallel_world_size() if tp_size is None else tp_size
        )
        self.tp_rank = get_tensor_model_parallel_rank() if tp_rank is None else tp_rank
        effective_max_block_size = max_block_size
        if effective_max_block_size is None and register_context:
            kv_transfer_config = get_current_vllm_config().kv_transfer_config
            if kv_transfer_config is not None:
                effective_max_block_size = (
                    kv_transfer_config.get_dsv41_boundary_block_size()
                )
        layout = boundary_cache_layout(
            hidden_size=self.hidden_size,
            hc_mult=self.hc_mult,
            model_dtype=self.model_dtype,
            tp_size=self.tp_size,
            max_block_size=(
                32 if effective_max_block_size is None else effective_max_block_size
            ),
        )
        self.local_hidden_size = self.hidden_size // self.tp_size
        self.hidden_start = self.tp_rank * self.local_hidden_size
        self.hidden_end = self.hidden_start + self.local_hidden_size
        # Flattened residual shard width for `load_full`'s TP all-gather.
        self.tp_all_gather_width: int | None = (
            self.hc_mult * self.local_hidden_size if self.tp_size > 1 else None
        )
        self.tp_all_gather_dtype: torch.dtype | None = (
            self.model_dtype if self.tp_size > 1 else None
        )

        self.layout = layout
        self.canonical_shards = layout.canonical_shards
        self.local_shards = layout.local_shards
        self.shard_hidden_size = layout.shard_hidden_size
        self.shard_residual_bytes = layout.shard_residual_bytes
        self.pre_mix_offset = layout.pre_mix_offset
        self.pre_mix_bytes = layout.pre_mix_bytes
        self.row_bytes = layout.shard_row_bytes
        self.block_size = layout.block_size
        self.kv_cache = torch.tensor([], dtype=torch.uint8)

        if register_context:
            compilation_config = get_current_vllm_config().compilation_config
            if prefix in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {prefix}")
            compilation_config.static_forward_context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # Keep 4D [B, H, N, C] where H = self.local_shards.
        self.kv_cache = kv_cache.unsqueeze(1) if kv_cache.ndim == 3 else kv_cache

    def get_attn_backend(self) -> type[AttentionBackend]:
        return DeepseekV4BoundaryCacheBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = HiddenStateCacheSpec(
            block_size=self.block_size,
            num_kv_heads=self.local_shards,
            max_tp_shards=self.canonical_shards,
            head_size=self.row_bytes,
            dtype=torch.uint8,
            alignment=_BOUNDARY_PAGE_ALIGNMENT,
            uses_input_block_table_flag=False,
        )
        return SlidingWindowManager.layer_config(
            spec,
            sliding_window=self.window_size,
            extra_retained_tokens=1,
            rebuilt_by_replay=True,
            transfer_partition="encoder_boundary",
            tail_only=True,
            max_in_flight_steps=getattr(vllm_config, "max_concurrent_batches", 1),
        )

    def _pack_rows(
        self, residual_local: torch.Tensor, pre_mix: torch.Tensor
    ) -> torch.Tensor:
        num_rows = residual_local.shape[0]
        packed = torch.zeros(
            (num_rows, self.local_shards, self.row_bytes),
            dtype=torch.uint8,
            device=residual_local.device,
        )
        res_shards = (
            residual_local.to(self.model_dtype)
            .reshape(num_rows, self.hc_mult, self.local_shards, self.shard_hidden_size)
            .permute(0, 2, 1, 3)
            .contiguous()
            .view(torch.uint8)
            .reshape(num_rows, self.local_shards, self.shard_residual_bytes)
        )
        packed[:, :, : self.shard_residual_bytes] = res_shards
        pm_bytes = (
            pre_mix.to(torch.float32)
            .contiguous()
            .view(torch.uint8)
            .reshape(num_rows, 1, self.pre_mix_bytes)
        )
        packed[:, :, self.pre_mix_offset : self.pre_mix_offset + self.pre_mix_bytes] = (
            pm_bytes
        )
        return packed

    def _unpack_rows(self, packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_rows = packed.shape[0]
        res_local = (
            packed[:, :, : self.shard_residual_bytes]
            .contiguous()
            .view(self.model_dtype)
            .reshape(num_rows, self.local_shards, self.hc_mult, self.shard_hidden_size)
            .permute(0, 2, 1, 3)
            .contiguous()
            .reshape(num_rows, self.hc_mult, self.local_hidden_size)
        )
        pre_mix = (
            packed[:, 0, self.pre_mix_offset : self.pre_mix_offset + self.pre_mix_bytes]
            .contiguous()
            .view(torch.float32)
            .reshape(num_rows, self.hc_mult)
        )
        return res_local, pre_mix

    def store(
        self,
        residual: torch.Tensor,
        pre_mix: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Write `(residual[:, :, local_slice], pre_mix)` at valid slots.

        Branch-free and CUDA-graph-capture safe: `PAD_SLOT_ID` (< 0) and
        null-block slots (< `self.block_size`) write zeros to slot 0 so null
        block 0 remains zero without any device-to-host synchronization.
        """
        if self.kv_cache.numel() == 0 or slot_mapping.numel() == 0:
            return
        num_tokens = min(residual.shape[0], pre_mix.shape[0], slot_mapping.shape[0])
        if num_tokens == 0:
            return
        if (
            HAS_TRITON
            and self.kv_cache.is_cuda
            and residual.is_cuda
            and pre_mix.is_cuda
            and slot_mapping.is_cuda
            and self.kv_cache.device
            == residual.device
            == pre_mix.device
            == slot_mapping.device
            and self.kv_cache.ndim == 4
            and self.kv_cache.dtype == torch.uint8
            and self.kv_cache.stride(3) == 1
            and residual.ndim == 3
            and residual.dtype == self.model_dtype
            and residual.stride(2) == 1
            and pre_mix.ndim == 2
            and pre_mix.dtype == torch.float32
            and pre_mix.stride(1) == 1
            and slot_mapping.ndim == 1
            and slot_mapping.dtype in (torch.int32, torch.int64)
            and not torch.cuda.is_current_stream_capturing()
        ):
            res_local = residual[:num_tokens, :, self.hidden_start : self.hidden_end]
            res_u8 = res_local.view(torch.uint8)
            pm_u8 = pre_mix[:num_tokens].view(torch.uint8)
            slots_1d = slot_mapping[:num_tokens]
            shard_hidden_bytes = self.shard_hidden_size * get_dtype_size(
                self.model_dtype
            )
            _store_boundary_cache_kernel[(num_tokens, self.local_shards)](
                self.kv_cache,
                res_u8,
                pm_u8,
                slots_1d,
                self.kv_cache.stride(0),
                self.kv_cache.stride(1),
                self.kv_cache.stride(2),
                res_u8.stride(0),
                res_u8.stride(1),
                pm_u8.stride(0),
                slots_1d.stride(0),
                block_size=self.block_size,
                hc_mult=self.hc_mult,
                shard_hidden_bytes=shard_hidden_bytes,
                shard_residual_bytes=self.shard_residual_bytes,
                pre_mix_offset=self.pre_mix_offset,
                pre_mix_bytes=self.pre_mix_bytes,
                row_bytes=self.row_bytes,
                BLOCK_BYTES=256,
            )
            return

        slots = slot_mapping[:num_tokens].to(torch.int64)
        valid = slots >= self.block_size
        safe_slots = torch.where(valid, slots, slots.new_zeros(()))
        res_local = residual[:num_tokens, :, self.hidden_start : self.hidden_end]
        pm = pre_mix[:num_tokens]
        packed = self._pack_rows(res_local, pm)
        masked_packed = torch.where(valid[:, None, None], packed, packed.new_zeros(()))
        block_idx = safe_slots // self.block_size
        block_off = safe_slots % self.block_size
        self.kv_cache.transpose(1, 2)[block_idx, block_off] = masked_packed

    def store_token_parallel(
        self,
        residual: torch.Tensor,
        pre_mix: torch.Tensor,
        export_rows: torch.Tensor,
        import_slots: torch.Tensor,
        group: GroupCoordinator | Any,
    ) -> None:
        """Gather only each request's tail rows across TP ranks and store this
        rank's hidden-dim shard."""
        if self.kv_cache.numel() == 0 or export_rows.numel() == 0:
            return
        local_res = residual.index_select(0, export_rows).contiguous()
        local_pm = pre_mix.index_select(0, export_rows).contiguous()
        gathered_res, gathered_pm = all_gather_coalesced_rows(
            group, (local_res, local_pm)
        )
        self.store(gathered_res, gathered_pm, import_slots)

    def load_full(
        self,
        slot_mapping: torch.Tensor,
        all_gather_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load boundary states for `slot_mapping` and reconstruct full
        `[N, hc_mult, hidden_size]` `residual_20` + `[N, hc_mult]` `pre_mix_19`."""
        if slot_mapping.numel() == 0:
            return (
                torch.empty(
                    (0, self.hc_mult, self.hidden_size),
                    dtype=self.model_dtype,
                    device=slot_mapping.device,
                ),
                torch.empty(
                    (0, self.hc_mult),
                    dtype=torch.float32,
                    device=slot_mapping.device,
                ),
            )
        assert self.kv_cache.numel() > 0, "DeepseekV4BoundaryCache is not bound."
        num_tokens = int(slot_mapping.shape[0])
        use_fused = envs.VLLM_D19_BOUNDARY_LOAD_FUSED
        if (
            use_fused
            and HAS_TRITON
            and self.kv_cache.is_cuda
            and slot_mapping.is_cuda
            and self.kv_cache.device == slot_mapping.device
            and self.kv_cache.ndim == 4
            and self.kv_cache.dtype == torch.uint8
            and self.kv_cache.stride(3) == 1
            and slot_mapping.ndim == 1
            and slot_mapping.dtype in (torch.int32, torch.int64)
        ):
            res_shard = torch.empty(
                (num_tokens, self.hc_mult, self.local_hidden_size),
                dtype=self.model_dtype,
                device=slot_mapping.device,
            )
            pre_mix = torch.empty(
                (num_tokens, self.hc_mult),
                dtype=torch.float32,
                device=slot_mapping.device,
            )
            shard_hidden_bytes = self.shard_hidden_size * get_dtype_size(
                self.model_dtype
            )
            launch_boundary_cache_load(
                self.kv_cache,
                res_shard,
                pre_mix,
                slot_mapping,
                block_size=self.block_size,
                local_shards=self.local_shards,
                hc_mult=self.hc_mult,
                shard_hidden_bytes=shard_hidden_bytes,
                pre_mix_offset=self.pre_mix_offset,
                pre_mix_bytes=self.pre_mix_bytes,
            )
        else:
            slots = slot_mapping.to(torch.int64)
            if not slots.is_cuda:
                assert bool((slots >= self.block_size).all()), (
                    "Attempted to read boundary cache from null or padded slot."
                )
            block_idx = slots // self.block_size
            block_off = slots % self.block_size
            packed = self.kv_cache.transpose(1, 2)[block_idx, block_off].contiguous()
            res_shard, pre_mix = self._unpack_rows(packed)
        if self.tp_size > 1:
            if use_fused and all_gather_fn is None:
                from vllm.models.common.ops.sequence_parallel import tp_all_gather

                gathered = tp_all_gather(
                    res_shard.reshape(
                        num_tokens, self.hc_mult * self.local_hidden_size
                    )
                )
                residual = (
                    gathered.view(
                        self.tp_size,
                        num_tokens,
                        self.hc_mult,
                        self.local_hidden_size,
                    )
                    .permute(1, 2, 0, 3)
                    .contiguous()
                    .reshape(num_tokens, self.hc_mult, self.hidden_size)
                )
            else:
                gather = (
                    tensor_model_parallel_all_gather
                    if all_gather_fn is None
                    else all_gather_fn
                )
                residual = gather(res_shard, -1)
        else:
            residual = res_shard
        return residual, pre_mix

    def warmup_load(self) -> int:
        """Compile the fused boundary-cache load Triton kernel(s) at startup
        without reading or mutating any live KV-cache block."""
        if (
            self.kv_cache.numel() == 0
            or not envs.VLLM_D19_BOUNDARY_LOAD_FUSED
            or not HAS_TRITON
            or not self.kv_cache.is_cuda
            or self.kv_cache.ndim != 4
            or self.kv_cache.dtype != torch.uint8
            or self.kv_cache.stride(3) != 1
        ):
            return 0
        dev = self.kv_cache.device
        res_shard = torch.empty(
            (1, self.hc_mult, self.local_hidden_size),
            dtype=self.model_dtype,
            device=dev,
        )
        pre_mix = torch.empty(
            (1, self.hc_mult),
            dtype=torch.float32,
            device=dev,
        )
        shard_hidden_bytes = self.shard_hidden_size * get_dtype_size(self.model_dtype)
        compiled = 0
        for slot_dtype in (torch.int64, torch.int32):
            dummy_slots = torch.full((1,), -1, dtype=slot_dtype, device=dev)
            launch_boundary_cache_load(
                self.kv_cache,
                res_shard,
                pre_mix,
                dummy_slots,
                block_size=self.block_size,
                local_shards=self.local_shards,
                hc_mult=self.hc_mult,
                shard_hidden_bytes=shard_hidden_bytes,
                pre_mix_offset=self.pre_mix_offset,
                pre_mix_bytes=self.pre_mix_bytes,
            )
            compiled += 1
        return compiled

    def forward(self, *args: Any, **kwargs: Any) -> None:
        return None
