# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-topology direct-read descriptors and scatter-gather planning for
MooncakeStoreConnector.

Allows Decode workers to read full-attention prefix KV blocks written to
Mooncake Store by a Prefill cluster with a different pipeline parallelism,
tensor parallelism, or KV block size (for example, `PP2xTP2 -> PP1xTP4`
MLA/Indexer or `AttentionStoreLayout`), while rejecting incompatible formats
before issuing any RDMA GET.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    ATTENTION_STORE_LAYOUTS,
    AttentionStoreLayout,
    DcpBlockOwnedStoreLayout,
    HeadMajorStoreLayout,
    KeyMetadata,
    LayerRangeStoreLayout,
    PoolKey,
    RankLocalStoreLayout,
    TokenMajorStoreLayout,
    TPShardedStoreLayout,
    _schema_fingerprint,
    group_compact_kernel_blocks,
)
from vllm.utils.torch_utils import is_non_overlapping_and_dense
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    group_kernel_blocks,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

DIRECT_READ_DESCRIPTOR_VERSION = 2
_ATTENTION_STORE_FORMAT_BY_NAME: dict[str, type[AttentionStoreLayout]] = {
    HeadMajorStoreLayout.store_format: HeadMajorStoreLayout,
    TokenMajorStoreLayout.store_format: TokenMajorStoreLayout,
}


def parse_exact_int(raw: Any) -> int | None:
    """Parse an integer that may have survived JSON/protobuf Struct encoding."""
    if type(raw) is int:
        return raw
    if isinstance(raw, float) and math.isfinite(raw) and raw.is_integer():
        return int(raw)
    return None


def parse_layer_range(raw: Any) -> tuple[int, int] | None:
    """Parse a `[start, end)` global layer range from a descriptor."""
    if not isinstance(raw, list) or len(raw) != 2:
        return None
    start, end = (parse_exact_int(value) for value in raw)
    if start is None or end is None or not 0 <= start < end:
        return None
    return start, end


@dataclass(frozen=True, slots=True)
class LocalLayerRegion:
    """Per-layer physical KV cache addressing on a local Decode/Prefill worker."""

    layer_name: str
    store_group_id: int
    block_size: int
    base_addr: int
    block_stride: int
    block_bytes: int
    fingerprint: str
    token_splittable: bool


@dataclass(frozen=True, slots=True)
class WorkerDirectStoreGroupMeta:
    """Full-attention store layout metadata for one store group on one worker."""

    store_group_id: int
    kv_cache_group_id: int
    store_format: str
    local_block_size: int
    chunk_size: int
    hash_block_size: int
    model_name: str
    cache_prefix: str
    store_namespace: str
    layer_range: tuple[int, int]
    tp_replicated: bool
    logical_tp_size: int
    store_shard_count: int
    token_splittable: bool
    rank_local_contiguous: bool
    schema_fingerprint: str
    layer_names: tuple[str, ...]
    layer_fingerprints: tuple[str, ...]
    layer_block_bytes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MooncakeStoreHandshakeMetadata(KVConnectorHandshakeMetadata):
    """Per-worker MooncakeStore metadata collected by the scheduler at init."""

    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    pcp_size: int
    dcp_size: int
    hash_block_size: int
    kv_cache_layout_name: str
    store_groups: tuple[WorkerDirectStoreGroupMeta, ...]
    # Every DCP rank stores whole blocks, so the Store entries are those of the
    # same engine without DCP.
    dcp_block_owned: bool = False


@dataclass(frozen=True, slots=True)
class RemoteStageReadPlan:
    """Validated plan for one remote Prefill PP stage read by one local PP rank."""

    pp_rank: int
    local_pp_rank: int
    remote_group_id: int
    local_store_group_id: int | None
    store_format: str
    chunk_size: int
    model_name: str
    cache_prefix: str
    store_namespace: str
    layer_range: tuple[int, int]
    tp_replicated: bool
    logical_tp_size: int
    store_shard_count: int
    schema_fingerprint: str
    layer_names: tuple[str, ...]
    layer_chunk_bytes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RemoteDirectReadSpec:
    """Worker-executable cross-topology direct read plan attached to LoadSpec."""

    hash_block_size: int
    stage_plans: tuple[RemoteStageReadPlan, ...]


@dataclass(frozen=True, slots=True)
class DirectProbeGroup:
    """Keys and chunk granularity to verify on rank 0 before direct read."""

    chunk_size: int
    key_prefixes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ResolvedDirectReadPlan:
    """Scheduler-side validated direct read plan plus existence probe spec."""

    remote_spec: RemoteDirectReadSpec
    align_tokens: int
    start_align_tokens: int
    probe_groups: tuple[DirectProbeGroup, ...]


def _compute_layer_layout_info(
    spec: AttentionSpec,
    cache: torch.Tensor,
    num_blocks: int,
) -> tuple[int, int, int, str, bool] | None:
    """Inspect a layer tensor view and return
    `(base_addr, block_stride, block_bytes, fingerprint, token_splittable)`.
    """
    grouped, block_compact = group_compact_kernel_blocks(cache, num_blocks)
    if not block_compact:
        return None
    block = grouped[0]
    elem = grouped.element_size()
    block_bytes = (
        sum((n - 1) * s for n, s in zip(block.shape, block.stride())) + 1
    ) * elem
    block_stride = grouped.stride(0) * elem
    if block_bytes <= 0 or block_bytes > block_stride:
        return None

    # Normalize to 4D per-block shape (k_per_m, H, N, C) when possible.
    if grouped.ndim == 4:
        block_4d = block.unsqueeze(0)
    elif grouped.ndim == 5:
        block_4d = block
    else:
        return None
    k_per_m, num_heads, num_states, content = block_4d.shape
    s_k, s_h, s_n, s_c = (s * elem for s in block_4d.stride())
    state_bytes = num_heads * content * elem
    kernel_bytes = num_states * state_bytes
    dense = is_non_overlapping_and_dense(block_4d)
    token_splittable = (
        dense
        and block_bytes == block_4d.numel() * elem
        and (content == 1 or s_c == elem)
        and (num_heads == 1 or s_h == content * elem)
        and (num_states == 1 or s_n == state_bytes)
        and (k_per_m == 1 or s_k == kernel_bytes)
    )
    if token_splittable:
        axis_order = "state_major"
    elif (
        dense
        and block_bytes == block_4d.numel() * elem
        and (content == 1 or s_c == elem)
        and (num_states == 1 or s_n == content * elem)
        and (num_heads == 1 or s_h == num_states * content * elem)
        and (k_per_m == 1 or s_k == num_heads * num_states * content * elem)
    ):
        axis_order = "head_major"
    else:
        axis_order = f"stride:{block_4d.shape}:{block_4d.stride()}"

    total_states = k_per_m * num_states
    if total_states <= 0 or block_bytes % total_states != 0:
        return None
    bytes_per_state = block_bytes // total_states
    fingerprint = _schema_fingerprint(
        (
            type(spec).__name__,
            spec.num_heads,
            spec.head_size,
            spec.head_size_v,
            spec.state_content_size_bytes,
            str(spec.dtype),
            str(spec.kv_quant_mode),
            str(getattr(spec, "cache_dtype_str", None)),
            str(spec.tokens_per_state),
            str(getattr(spec, "cache_role", None)),
            axis_order,
            bytes_per_state,
        )
    )
    return grouped.data_ptr(), block_stride, block_bytes, fingerprint, token_splittable


def build_worker_direct_read_state(
    *,
    kv_cache_config: KVCacheConfig,
    kv_cache_groups: Sequence[KVCacheGroup],
    token_dbs: Sequence[Any],
    group_tp_replication_factors: Sequence[int],
    cache_by_layer: Mapping[str, list[torch.Tensor]],
    num_blocks: int,
    tp_rank: int,
    tp_size: int,
    pp_rank: int,
    pp_size: int,
    pcp_size: int,
    dcp_size: int,
    hash_block_size: int,
    kv_cache_layout_name: str,
    dcp_block_owned: bool = False,
) -> tuple[
    MooncakeStoreHandshakeMetadata | None,
    dict[str, LocalLayerRegion],
    dict[str, torch.Tensor],
    dict[str, AttentionSpec],
]:
    """Build local layer regions and scheduler handshake metadata on a worker.

    Under block-owned DCP, `kv_cache_groups` carry one rank's block size.
    """
    local_regions: dict[str, LocalLayerRegion] = {}
    local_attn_tensors: dict[str, torch.Tensor] = {}
    local_attn_specs: dict[str, AttentionSpec] = {}
    if pcp_size != 1 or (dcp_size != 1 and not dcp_block_owned):
        return None, local_regions, local_attn_tensors, local_attn_specs

    prefix_cacheable_gids = kv_cache_config.prefix_cacheable_group_ids
    store_group_metas: list[WorkerDirectStoreGroupMeta] = []

    for store_gid, (group, db, repl_factor) in enumerate(
        zip(kv_cache_groups, token_dbs, group_tp_replication_factors, strict=True)
    ):
        if (
            not group.prefix_cacheable
            or group.host_resident
            or not issubclass(group.manager_cls, FullAttentionManager)
            or store_gid >= len(prefix_cacheable_gids)
        ):
            continue
        kv_gid = prefix_cacheable_gids[store_gid]
        layout = db.store_layout
        if isinstance(layout, DcpBlockOwnedStoreLayout):
            layout = layout.inner
        range_objects = (
            layout.range_objects
            if isinstance(layout, LayerRangeStoreLayout | TPShardedStoreLayout)
            else None
        )
        if range_objects is not None and len(range_objects.metadata) != 1:
            # Direct reads address one Store object per stage and group.
            continue
        key_meta = db.metadata if range_objects is None else range_objects.metadata[0]
        store_format = layout.store_format
        logical_tp_size = tp_size // repl_factor
        tp_replicated = repl_factor == tp_size

        layer_entries: list[tuple[int, LocalLayerRegion, torch.Tensor, bool, int]] = []
        all_layers_ok = True
        for layer_name in group.layer_names:
            views = cache_by_layer.get(layer_name)
            spec = group.kv_cache_specs.get(layer_name)
            if (
                not views
                or len(views) != 1
                or not isinstance(spec, AttentionSpec)
                or spec.block_size != group.block_size
            ):
                all_layers_ok = False
                break
            cache = views[0]
            info = _compute_layer_layout_info(spec, cache, num_blocks)
            if info is None:
                all_layers_ok = False
                break
            base_addr, block_stride, block_bytes, fingerprint, splittable = info
            region = LocalLayerRegion(
                layer_name=layer_name,
                store_group_id=store_gid,
                block_size=group.block_size,
                base_addr=base_addr,
                block_stride=block_stride,
                block_bytes=block_bytes,
                fingerprint=fingerprint,
                token_splittable=splittable,
            )
            local_regions[layer_name] = region
            local_attn_tensors[layer_name] = group_kernel_blocks(cache, num_blocks)
            local_attn_specs[layer_name] = spec

            storage = cache.untyped_storage()
            is_block_outermost = (
                cache.stride(0) * cache.element_size() * num_blocks == storage.nbytes()
            )
            rel_off = cache.data_ptr() - storage.data_ptr()
            layer_entries.append(
                (rel_off, region, cache, is_block_outermost, storage.data_ptr())
            )

        if not all_layers_ok or not layer_entries:
            continue

        rank_local_contiguous = False
        ordered_regions = [entry[1] for entry in layer_entries]
        if isinstance(layout, RankLocalStoreLayout):
            # Mirror RankLocalStoreLayout.register_kv_caches region grouping:
            # preserve first-appearance order of each region address, and verify
            # gapless packing within every region matching layout.block_len.
            region_buckets: dict[int, list[tuple[int, LocalLayerRegion]]] = {}
            for rel_off, region, _, is_block_outermost, storage_ptr in layer_entries:
                if is_block_outermost:
                    reg_addr = storage_ptr
                    reg_off = rel_off
                else:
                    reg_addr = region.base_addr
                    reg_off = 0
                region_buckets.setdefault(reg_addr, []).append((reg_off, region))

            if len(region_buckets) == len(layout.kv_caches_base_addr) and list(
                region_buckets
            ) == list(layout.kv_caches_base_addr):
                flattened: list[LocalLayerRegion] = []
                all_regions_gapless = True
                for reg_addr, expected_len in zip(
                    layout.kv_caches_base_addr, layout.block_len, strict=True
                ):
                    bucket = sorted(region_buckets[reg_addr], key=lambda item: item[0])
                    cursor = 0
                    for off, region in bucket:
                        if off != cursor:
                            all_regions_gapless = False
                            break
                        cursor += region.block_bytes
                        flattened.append(region)
                    if not all_regions_gapless or cursor != expected_len:
                        all_regions_gapless = False
                        break
                if all_regions_gapless and len(flattened) == len(layer_entries):
                    ordered_regions = flattened
                    rank_local_contiguous = True

        schema_fp = ""
        store_shard_count = logical_tp_size
        if isinstance(layout, AttentionStoreLayout):
            store_shard_count = layout.store_tp_size
            schema_fp = AttentionStoreLayout.schema_fingerprint(
                layout.layer_specs,
                logical_tp_size,
                store_shard_count,
                layout.store_chunk_size,
            )

        store_group_metas.append(
            WorkerDirectStoreGroupMeta(
                store_group_id=store_gid,
                kv_cache_group_id=kv_gid,
                store_format=store_format,
                local_block_size=group.block_size,
                chunk_size=db.chunk_size,
                hash_block_size=db.hash_block_size,
                model_name=key_meta.model_name,
                cache_prefix=key_meta.cache_prefix,
                store_namespace=key_meta.store_namespace,
                layer_range=key_meta.layer_range,
                tp_replicated=tp_replicated,
                logical_tp_size=logical_tp_size,
                store_shard_count=store_shard_count,
                token_splittable=all(r.token_splittable for r in ordered_regions),
                rank_local_contiguous=rank_local_contiguous,
                schema_fingerprint=schema_fp,
                layer_names=tuple(r.layer_name for r in ordered_regions),
                layer_fingerprints=tuple(r.fingerprint for r in ordered_regions),
                layer_block_bytes=tuple(r.block_bytes for r in ordered_regions),
            )
        )

    if not store_group_metas:
        return None, local_regions, local_attn_tensors, local_attn_specs

    meta = MooncakeStoreHandshakeMetadata(
        tp_rank=tp_rank,
        tp_size=tp_size,
        pp_rank=pp_rank,
        pp_size=pp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        hash_block_size=hash_block_size,
        kv_cache_layout_name=kv_cache_layout_name,
        store_groups=tuple(store_group_metas),
        dcp_block_owned=dcp_block_owned,
    )
    return meta, local_regions, local_attn_tensors, local_attn_specs


def compile_direct_read_descriptor(
    stages_by_pp: Mapping[int, MooncakeStoreHandshakeMetadata],
    expected_pp_size: int,
) -> dict[str, Any] | None:
    """Compile a JSON-safe direct-read descriptor once all PP stages reported."""
    if expected_pp_size <= 0 or len(stages_by_pp) < expected_pp_size:
        return None
    if any(pp not in stages_by_pp for pp in range(expected_pp_size)):
        return None

    stage0 = stages_by_pp[0]
    stages_payload: list[dict[str, Any]] = []
    for pp_rank in range(expected_pp_size):
        meta = stages_by_pp[pp_rank]
        if meta.pcp_size != 1 or (meta.dcp_size != 1 and not meta.dcp_block_owned):
            return None
        for g in meta.store_groups:
            stages_payload.append(
                {
                    "pp_rank": pp_rank,
                    "group_id": g.store_group_id,
                    "store_format": g.store_format,
                    "chunk_size": g.chunk_size,
                    "hash_block_size": g.hash_block_size,
                    "model_name": g.model_name,
                    "cache_prefix": g.cache_prefix,
                    "store_namespace": g.store_namespace,
                    "layer_range": list(g.layer_range),
                    "tp_replicated": g.tp_replicated,
                    "logical_tp_size": g.logical_tp_size,
                    "store_shard_count": g.store_shard_count,
                    "token_splittable": g.token_splittable,
                    "rank_local_contiguous": g.rank_local_contiguous,
                    "schema_fingerprint": g.schema_fingerprint,
                    "layer_names": list(g.layer_names),
                    "layer_fingerprints": list(g.layer_fingerprints),
                    "layer_block_bytes": list(g.layer_block_bytes),
                }
            )
    if not stages_payload:
        return None
    return {
        "v": DIRECT_READ_DESCRIPTOR_VERSION,
        "pp_size": stage0.pp_size,
        "tp_size": stage0.tp_size,
        "pcp_size": stage0.pcp_size,
        # DCP of the Store entries, which block ownership makes DCP-free.
        "dcp_size": 1,
        "hash_block_size": stage0.hash_block_size,
        "stages": stages_payload,
    }


def descriptor_cache_key(descriptor: Mapping[str, Any]) -> str:
    raw = json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_local_probe_groups(
    local_stages_by_pp: Mapping[int, MooncakeStoreHandshakeMetadata],
    target_store_group_ids: tuple[int, ...] | None,
) -> tuple[tuple[DirectProbeGroup, ...], int, int]:
    """Build probe groups for local same-topology keys."""
    groups: list[DirectProbeGroup] = []
    align = 1
    start_align = 1
    for pp_rank in sorted(local_stages_by_pp):
        meta = local_stages_by_pp[pp_rank]
        for g in meta.store_groups:
            if (
                target_store_group_ids is not None
                and g.store_group_id not in target_store_group_ids
            ):
                continue
            key_meta = KeyMetadata(
                model_name=g.model_name,
                tp_rank=0,
                pcp_rank=0,
                dcp_rank=0,
                layer_range=g.layer_range,
                group_id=g.store_group_id,
                cache_prefix=g.cache_prefix,
                store_namespace=g.store_namespace,
            )
            num_shards = (
                g.store_shard_count
                if g.store_format in _ATTENTION_STORE_FORMAT_BY_NAME
                else (1 if g.tp_replicated else g.logical_tp_size)
            )
            prefixes = tuple(
                PoolKey.build_prefix(key_meta, tp_rank=shard)
                for shard in range(num_shards)
            )
            groups.append(
                DirectProbeGroup(chunk_size=g.chunk_size, key_prefixes=prefixes)
            )
            align = math.lcm(align, g.local_block_size, g.chunk_size)
            start_align = math.lcm(start_align, g.chunk_size)
    return tuple(groups), align, start_align


def resolve_remote_direct_read(
    local_stages_by_pp: Mapping[int, MooncakeStoreHandshakeMetadata],
    local_kv_cache_config: KVCacheConfig,
    remote_descriptor: Mapping[str, Any],
    target_store_group_ids: tuple[int, ...] | None,
) -> ResolvedDirectReadPlan | None:
    """Validate a remote Prefill descriptor against local Decode layout."""
    if parse_exact_int(remote_descriptor.get("v")) != DIRECT_READ_DESCRIPTOR_VERSION:
        return None
    if (
        parse_exact_int(remote_descriptor.get("pcp_size")) != 1
        or parse_exact_int(remote_descriptor.get("dcp_size")) != 1
    ):
        return None
    raw_stages = remote_descriptor.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return None
    if not local_stages_by_pp:
        return None
    local0 = local_stages_by_pp.get(0)
    if local0 is None or len(local_stages_by_pp) < local0.pp_size:
        return None
    if local0.pcp_size != 1 or local0.dcp_size != 1:
        return None
    remote_hash_bs = parse_exact_int(remote_descriptor.get("hash_block_size"))
    if remote_hash_bs != local0.hash_block_size:
        return None

    # Index all required local FA layers across every local PP stage.
    # layer_name -> (local_pp_rank, group_meta, layer_idx)
    local_layers: dict[str, tuple[int, WorkerDirectStoreGroupMeta, int]] = {}
    local_specs_by_layer: dict[str, AttentionSpec] = {}
    for group in local_kv_cache_config.prefix_cacheable_groups:
        for name, spec in group.kv_cache_specs.items():
            if isinstance(spec, AttentionSpec):
                local_specs_by_layer[name] = spec

    local_fa_block_sizes: list[int] = []
    for local_pp, meta in local_stages_by_pp.items():
        for g in meta.store_groups:
            if (
                target_store_group_ids is not None
                and g.store_group_id not in target_store_group_ids
            ):
                continue
            local_fa_block_sizes.append(g.local_block_size)
            for idx, name in enumerate(g.layer_names):
                if name in local_layers:
                    return None
                local_layers[name] = (local_pp, g, idx)

    if not local_layers:
        return None

    stage_plans: list[RemoteStageReadPlan] = []
    probe_groups: list[DirectProbeGroup] = []
    covered_layers: set[str] = set()
    remote_chunk_sizes: list[int] = []

    for raw_stage in raw_stages:
        if not isinstance(raw_stage, Mapping):
            return None
        pp_rank = parse_exact_int(raw_stage.get("pp_rank"))
        remote_gid = parse_exact_int(raw_stage.get("group_id"))
        chunk_size = parse_exact_int(raw_stage.get("chunk_size"))
        stage_hash_bs = parse_exact_int(raw_stage.get("hash_block_size"))
        logical_tp = parse_exact_int(raw_stage.get("logical_tp_size"))
        shard_count = parse_exact_int(raw_stage.get("store_shard_count"))
        store_format = raw_stage.get("store_format")
        model_name = raw_stage.get("model_name")
        cache_prefix = raw_stage.get("cache_prefix")
        store_namespace = raw_stage.get("store_namespace")
        layer_range = parse_layer_range(raw_stage.get("layer_range"))
        schema_fp = raw_stage.get("schema_fingerprint")
        tp_replicated = raw_stage.get("tp_replicated")
        token_splittable = raw_stage.get("token_splittable")
        rank_local_contiguous = raw_stage.get("rank_local_contiguous")
        layer_names_raw = raw_stage.get("layer_names")
        layer_fps_raw = raw_stage.get("layer_fingerprints")
        layer_bytes_raw = raw_stage.get("layer_block_bytes")

        if (
            pp_rank is None
            or pp_rank < 0
            or remote_gid is None
            or remote_gid < 0
            or chunk_size is None
            or chunk_size <= 0
            or stage_hash_bs != local0.hash_block_size
            or chunk_size % local0.hash_block_size != 0
            or logical_tp is None
            or logical_tp <= 0
            or shard_count is None
            or shard_count <= 0
            or not isinstance(store_format, str)
            or not isinstance(model_name, str)
            or not isinstance(cache_prefix, str)
            or not isinstance(store_namespace, str)
            or layer_range is None
            or not isinstance(schema_fp, str)
            or not isinstance(tp_replicated, bool)
            or not isinstance(token_splittable, bool)
            or not isinstance(rank_local_contiguous, bool)
            or not isinstance(layer_names_raw, list)
            or not layer_names_raw
            or not isinstance(layer_fps_raw, list)
            or not isinstance(layer_bytes_raw, list)
            or len(layer_names_raw) != len(layer_fps_raw)
            or len(layer_names_raw) != len(layer_bytes_raw)
        ):
            return None

        layer_names: list[str] = []
        layer_fps: list[str] = []
        layer_bytes: list[int] = []
        matched_local_pps: set[int] = set()
        matched_local_gids: set[int] = set()
        matched_local_groups: list[tuple[WorkerDirectStoreGroupMeta, int]] = []
        for name, fp, nbytes_raw in zip(
            layer_names_raw, layer_fps_raw, layer_bytes_raw, strict=True
        ):
            nbytes = parse_exact_int(nbytes_raw)
            if (
                not isinstance(name, str)
                or not isinstance(fp, str)
                or nbytes is None
                or nbytes <= 0
                or name in covered_layers
                or name not in local_layers
            ):
                return None
            local_pp, local_g, local_idx = local_layers[name]
            matched_local_pps.add(local_pp)
            matched_local_gids.add(local_g.store_group_id)
            matched_local_groups.append((local_g, local_idx))
            layer_names.append(name)
            layer_fps.append(fp)
            layer_bytes.append(nbytes)

        # One Mooncake object must map to a single local PP stage.
        if len(matched_local_pps) != 1:
            return None
        local_pp = next(iter(matched_local_pps))
        local_meta = local_stages_by_pp[local_pp]
        local_store_gid = (
            next(iter(matched_local_gids)) if len(matched_local_gids) == 1 else None
        )

        if store_format == "rank_local":
            if not rank_local_contiguous:
                return None
            for (local_g, local_idx), remote_fp, remote_bytes in zip(
                matched_local_groups, layer_fps, layer_bytes, strict=True
            ):
                if not tp_replicated and logical_tp != local_g.logical_tp_size:
                    return None
                if remote_fp != local_g.layer_fingerprints[local_idx]:
                    return None
                local_bs = local_g.local_block_size
                local_bytes = local_g.layer_block_bytes[local_idx]
                if chunk_size == local_bs:
                    if remote_bytes != local_bytes:
                        return None
                else:
                    if not token_splittable or not local_g.token_splittable:
                        return None
                    if chunk_size % local_bs != 0 and local_bs % chunk_size != 0:
                        return None
                    if remote_bytes * local_bs != local_bytes * chunk_size:
                        return None
            key_meta = KeyMetadata(
                model_name=model_name,
                tp_rank=0,
                pcp_rank=0,
                dcp_rank=0,
                layer_range=layer_range,
                group_id=remote_gid,
                cache_prefix=cache_prefix,
                store_namespace=store_namespace,
            )
            num_shards = 1 if tp_replicated else logical_tp
            prefixes = tuple(
                PoolKey.build_prefix(key_meta, tp_rank=shard)
                for shard in range(num_shards)
            )
        elif store_format in _ATTENTION_STORE_FORMAT_BY_NAME:
            if local_store_gid is None:
                return None
            try:
                local_layout = KVCacheLayout[local_meta.kv_cache_layout_name]
            except KeyError:
                return None
            layout_cls = ATTENTION_STORE_LAYOUTS.get(local_layout)
            if layout_cls is None or layout_cls.store_format != store_format:
                return None
            local_g = matched_local_groups[0][0]
            if (
                local_g.local_block_size % chunk_size != 0
                or shard_count < local_g.logical_tp_size
                or shard_count % local_g.logical_tp_size != 0
            ):
                return None
            stage_specs = [local_specs_by_layer.get(name) for name in layer_names]
            if any(spec is None for spec in stage_specs):
                return None
            typed_specs = tuple(spec for spec in stage_specs if spec is not None)
            global_head_slots = {
                spec.num_heads * local_g.logical_tp_size for spec in typed_specs
            }
            if len(global_head_slots) != 1 or global_head_slots.pop() % shard_count:
                return None
            expected_fp = AttentionStoreLayout.schema_fingerprint(
                typed_specs,
                local_g.logical_tp_size,
                shard_count,
                chunk_size,
            )
            if expected_fp != schema_fp:
                return None
            key_meta = KeyMetadata(
                model_name=model_name,
                tp_rank=0,
                pcp_rank=0,
                dcp_rank=0,
                layer_range=layer_range,
                group_id=remote_gid,
                cache_prefix=cache_prefix,
                store_namespace=store_namespace,
            )
            prefixes = tuple(
                PoolKey.build_prefix(key_meta, tp_rank=shard)
                for shard in range(shard_count)
            )
        else:
            return None

        covered_layers.update(layer_names)
        remote_chunk_sizes.append(chunk_size)
        probe_groups.append(
            DirectProbeGroup(chunk_size=chunk_size, key_prefixes=prefixes)
        )
        stage_plans.append(
            RemoteStageReadPlan(
                pp_rank=pp_rank,
                local_pp_rank=local_pp,
                remote_group_id=remote_gid,
                local_store_group_id=local_store_gid,
                store_format=store_format,
                chunk_size=chunk_size,
                model_name=model_name,
                cache_prefix=cache_prefix,
                store_namespace=store_namespace,
                layer_range=layer_range,
                tp_replicated=tp_replicated,
                logical_tp_size=logical_tp,
                store_shard_count=shard_count,
                schema_fingerprint=schema_fp,
                layer_names=tuple(layer_names),
                layer_chunk_bytes=tuple(layer_bytes),
            )
        )

    if covered_layers != set(local_layers):
        return None

    align_tokens = math.lcm(*local_fa_block_sizes, *remote_chunk_sizes)
    start_align_tokens = math.lcm(*remote_chunk_sizes)
    return ResolvedDirectReadPlan(
        remote_spec=RemoteDirectReadSpec(
            hash_block_size=local0.hash_block_size,
            stage_plans=tuple(stage_plans),
        ),
        align_tokens=align_tokens,
        start_align_tokens=start_align_tokens,
        probe_groups=tuple(probe_groups),
    )


def build_remote_direct_read_batch(
    *,
    remote_spec: RemoteDirectReadSpec,
    start_tokens: int,
    token_len: int,
    block_hashes: Sequence[BlockHash],
    block_ids: tuple[list[int], ...],
    pp_rank: int,
    tp_rank: int,
    tp_size: int,
    num_blocks: int,
    group_tp_replication_factors: Sequence[int],
    local_layer_regions: Mapping[str, LocalLayerRegion],
    local_attention_tensors: Mapping[str, torch.Tensor],
    local_attention_specs: Mapping[str, AttentionSpec],
    stage_layout_cache: dict[tuple[Any, ...], AttentionStoreLayout],
) -> tuple[list[str], list[list[int]], list[list[int]], list[int], set[int]]:
    """Build `(keys, addrs, sizes, block_ids, touched_blocks)` for direct read."""
    key_list: list[str] = []
    addr_list: list[list[int]] = []
    size_list: list[list[int]] = []
    block_id_list: list[int] = []
    touched_blocks: set[int] = set()
    hash_bs = remote_spec.hash_block_size

    for plan in remote_spec.stage_plans:
        if plan.local_pp_rank != pp_rank:
            continue
        if token_len <= start_tokens:
            continue
        if start_tokens % plan.chunk_size != 0 or token_len % plan.chunk_size != 0:
            raise ValueError(
                f"Direct read range [{start_tokens}, {token_len}) is not aligned "
                f"to remote chunk_size={plan.chunk_size}"
            )

        if plan.store_format == "rank_local":
            first_reg = local_layer_regions[plan.layer_names[0]]
            local_repl = group_tp_replication_factors[first_reg.store_group_id]
            remote_tp_rank = 0 if plan.tp_replicated else (tp_rank // local_repl)
            key_prefix = PoolKey.build_prefix(
                KeyMetadata(
                    model_name=plan.model_name,
                    tp_rank=remote_tp_rank,
                    pcp_rank=0,
                    dcp_rank=0,
                    layer_range=plan.layer_range,
                    group_id=plan.remote_group_id,
                    cache_prefix=plan.cache_prefix,
                    store_namespace=plan.store_namespace,
                )
            )
            layer_regs = [local_layer_regions[name] for name in plan.layer_names]
            for chunk_start in range(start_tokens, token_len, plan.chunk_size):
                chunk_end = chunk_start + plan.chunk_size
                block_hash = block_hashes[chunk_end // hash_bs - 1]
                key_addrs: list[int] = []
                key_sizes: list[int] = []
                first_bid = -1
                for reg, expected_bytes in zip(
                    layer_regs, plan.layer_chunk_bytes, strict=True
                ):
                    group_blocks = block_ids[reg.store_group_id]
                    if plan.chunk_size >= reg.block_size:
                        ratio = plan.chunk_size // reg.block_size
                        base_idx = chunk_start // reg.block_size
                        for offset in range(ratio):
                            bid = group_blocks[base_idx + offset]
                            if first_bid < 0:
                                first_bid = bid
                            touched_blocks.add(bid)
                            key_addrs.append(reg.base_addr + bid * reg.block_stride)
                            key_sizes.append(reg.block_bytes)
                    else:
                        bid_idx, sub_tok = divmod(chunk_start, reg.block_size)
                        sub_idx = sub_tok // plan.chunk_size
                        bid = group_blocks[bid_idx]
                        if first_bid < 0:
                            first_bid = bid
                        touched_blocks.add(bid)
                        key_addrs.append(
                            reg.base_addr
                            + bid * reg.block_stride
                            + sub_idx * expected_bytes
                        )
                        key_sizes.append(expected_bytes)
                key_list.append(PoolKey.build_key_string(key_prefix, block_hash.hex()))
                addr_list.append(key_addrs)
                size_list.append(key_sizes)
                block_id_list.append(first_bid)
        else:
            assert plan.local_store_group_id is not None
            local_gid = plan.local_store_group_id
            local_repl = group_tp_replication_factors[local_gid]
            local_logical_tp = tp_size // local_repl
            local_logical_tp_rank = tp_rank // local_repl
            cache_key = (
                plan.store_format,
                plan.pp_rank,
                plan.remote_group_id,
                plan.store_namespace,
                plan.chunk_size,
                plan.store_shard_count,
                plan.layer_names,
                local_logical_tp_rank,
            )
            stage_layout = stage_layout_cache.get(cache_key)
            if stage_layout is None:
                layout_cls = _ATTENTION_STORE_FORMAT_BY_NAME[plan.store_format]
                first_reg = local_layer_regions[plan.layer_names[0]]
                stage_meta = KeyMetadata(
                    model_name=plan.model_name,
                    tp_rank=local_logical_tp_rank,
                    pcp_rank=0,
                    dcp_rank=0,
                    layer_range=plan.layer_range,
                    group_id=plan.remote_group_id,
                    cache_prefix=plan.cache_prefix,
                    store_namespace=plan.store_namespace,
                )
                stage_specs = tuple(
                    local_attention_specs[name] for name in plan.layer_names
                )
                stage_tensors = [
                    local_attention_tensors[name] for name in plan.layer_names
                ]
                stage_layout = layout_cls(
                    stage_meta,
                    first_reg.block_size,
                    hash_bs,
                    local_tp_size=local_logical_tp,
                    store_tp_size=plan.store_shard_count,
                    tp_rank=local_logical_tp_rank,
                    layer_specs=stage_specs,
                    store_chunk_size=plan.chunk_size,
                )
                stage_layout.register_kv_caches(stage_tensors, num_blocks)
                stage_layout_cache[cache_key] = stage_layout

            chunks: list[tuple[int, int]] = []
            shard_ids: list[int] = []
            for chunk_start in range(start_tokens, token_len, plan.chunk_size):
                chunk_end = chunk_start + plan.chunk_size
                block_hash = block_hashes[chunk_end // hash_bs - 1]
                for shard_id in stage_layout.local_shard_ids:
                    key_list.append(stage_layout.key_for(shard_id, block_hash))
                    chunks.append((chunk_start, chunk_end))
                    shard_ids.append(shard_id)
            g_addrs, g_sizes, g_block_ids = stage_layout.prepare_values(
                chunks, block_ids[local_gid], shard_ids
            )
            addr_list.extend(g_addrs)
            size_list.extend(g_sizes)
            block_id_list.extend(g_block_ids)
            touched_blocks.update(g_block_ids)

    return key_list, addr_list, size_list, block_id_list, touched_blocks
