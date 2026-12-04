# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct Mooncake-to-Decode KV block bypass coordination for MultiConnector.

When enabled (`mooncake_direct_decode_load: true` in MultiConnector's
`kv_connector_extra_config`), prefix blocks already cached in Mooncake Store
bypass the Prefill -> Decode NIXL transfer:
- Prefill attaches the aligned Mooncake-covered prefix length to
  `kv_transfer_params` and trims those leading full-attention blocks from its
  NIXL transfer set while preserving delta suffix blocks and SSM/SWA state.
- Decode splits the load: MooncakeStoreConnector reads the full-attention
  prefix directly from Mooncake DRAM while NixlConnector transfers only the
  newly computed delta suffix and boundary states.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig

MOONCAKE_DIRECT_DECODE_CONFIG_KEY = "mooncake_direct_decode_load"
MOONCAKE_DIRECT_DECODE_TOKENS_KEY = "mooncake_direct_decode_tokens"
MOONCAKE_DIRECT_DECODE_SKIP_BLOCKS_KEY = "mooncake_direct_decode_skip_blocks"
MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY = "mooncake_direct_decode_remote_complete"
MOONCAKE_DIRECT_DECODE_DESCRIPTOR_KEY = "mooncake_direct_decode_descriptor"


@dataclass(slots=True)
class DirectDecodeSplitPlan:
    """Per-request split-load plan on Decode across Mooncake and NIXL."""

    vllm_cached_tokens: int
    mooncake_prefix_end_tokens: int
    mooncake_external_tokens: int
    nixl_external_tokens: int
    mooncake_async: bool
    nixl_async: bool
    full_attn_group_ids: tuple[int, ...]
    full_attn_store_group_ids: tuple[int, ...]
    skip_blocks_per_group: dict[int, int]


def find_direct_bypass_connector_indices(
    connectors: Sequence["KVConnectorBase_V1"],
) -> tuple[int | None, int | None]:
    """Return `(nixl_idx, mooncake_idx)` among MultiConnector's children."""
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
        MooncakeStoreConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
        NixlBaseConnector,
    )

    nixl_idx: int | None = None
    mooncake_idx: int | None = None
    for i, connector in enumerate(connectors):
        if nixl_idx is None and (
            isinstance(connector, NixlBaseConnector)
            or getattr(connector, "_is_nixl_pd_connector", False)
        ):
            nixl_idx = i
        elif mooncake_idx is None and (
            isinstance(connector, MooncakeStoreConnector)
            or getattr(connector, "_is_mooncake_store_connector", False)
        ):
            mooncake_idx = i
    return nixl_idx, mooncake_idx


def get_full_attention_bypass_groups(
    kv_cache_config: "KVCacheConfig",
    dcp_world_size: int = 1,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]]:
    """Return full-attention groups eligible for Mooncake direct bypass.

    Only prefix-cacheable full-attention transfer groups are eligible. SSM /
    Mamba / sliding-window groups always travel on NIXL so final and boundary
    recurrent states remain exact.

    Returns:
        (fa_group_ids, fa_store_group_ids, group_block_sizes), where a group's
        block spans the tokens of one block-table entry across DCP ranks.

    """
    transfer_ids = set(kv_cache_config.transfer_group_ids)
    store_group_id_by_gid = {
        gid: store_idx
        for store_idx, gid in enumerate(kv_cache_config.prefix_cacheable_group_ids)
    }
    fa_group_ids: list[int] = []
    fa_store_group_ids: list[int] = []
    group_block_sizes: dict[int, int] = {}
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        if (
            gid in transfer_ids
            and gid in store_group_id_by_gid
            and issubclass(group.manager_cls, FullAttentionManager)
        ):
            fa_group_ids.append(gid)
            fa_store_group_ids.append(store_group_id_by_gid[gid])
            group_block_sizes[gid] = resolve_dcp_kv_block_size(group, dcp_world_size)
    return tuple(fa_group_ids), tuple(fa_store_group_ids), group_block_sizes


def align_direct_decode_tokens(
    hit_tokens: int,
    max_sequence_tokens: int,
    kv_cache_config: "KVCacheConfig",
    fallback_block_size: int,
    dcp_world_size: int = 1,
) -> int:
    """Align `hit_tokens` down to full-attention block LCM, keeping at least
    the trailing delta token on NIXL."""
    if hit_tokens <= 0 or max_sequence_tokens <= 1:
        return 0
    _, _, group_block_sizes = get_full_attention_bypass_groups(
        kv_cache_config, dcp_world_size
    )
    if group_block_sizes:
        align = math.lcm(*group_block_sizes.values())
    elif kv_cache_config.kv_cache_groups:
        # Configured groups exist, none are bypass-eligible full-attention.
        return 0
    else:
        align = max(1, fallback_block_size)
    capped = min(hit_tokens, max_sequence_tokens - 1)
    return (capped // align) * align


def slice_prefill_blocks_for_nixl(
    block_ids: tuple[list[int], ...],
    hit_tokens: int,
    num_computed_tokens: int,
    kv_cache_config: "KVCacheConfig",
    fallback_block_size: int,
    dcp_world_size: int = 1,
) -> tuple[tuple[list[int], ...], int, list[int]]:
    """Trim Mooncake-covered leading full-attention blocks before NIXL handoff.

    Non-full-attention groups (SSM / KDA / Mamba / sliding window) are returned
    unmodified so running and boundary states stay on the NIXL path.

    Returns:
        (sliced_block_ids, effective_direct_tokens, skip_blocks_per_transfer_group)

    """
    direct_tokens = align_direct_decode_tokens(
        hit_tokens,
        num_computed_tokens,
        kv_cache_config,
        fallback_block_size,
        dcp_world_size,
    )
    if direct_tokens <= 0:
        return block_ids, 0, []

    fa_group_ids, _, group_block_sizes = get_full_attention_bypass_groups(
        kv_cache_config, dcp_world_size
    )
    fa_group_set = set(fa_group_ids)

    if not kv_cache_config.kv_cache_groups:
        # Single-group fallback when KVCacheConfig has no explicit groups.
        block_size = max(1, fallback_block_size)
        skip = min(direct_tokens // block_size, max(0, len(block_ids[0]) - 1))
        if skip <= 0:
            return block_ids, 0, []
        sliced = (list(block_ids[0][skip:]), *block_ids[1:])
        return sliced, skip * block_size, [skip]

    # Cap direct_tokens so every eligible full-attention group retains at least
    # its trailing delta block.
    effective_tokens = direct_tokens
    for gid in fa_group_ids:
        if gid >= len(block_ids):
            return block_ids, 0, []
        max_skip = max(0, len(block_ids[gid]) - 1)
        effective_tokens = min(effective_tokens, max_skip * group_block_sizes[gid])
    fa_lcm = math.lcm(*group_block_sizes.values())
    effective_tokens = (effective_tokens // fa_lcm) * fa_lcm
    if effective_tokens <= 0:
        return block_ids, 0, []

    sliced_groups: list[list[int]] = []
    for gid, group_blocks in enumerate(block_ids):
        if gid in fa_group_set:
            skip = effective_tokens // group_block_sizes[gid]
            sliced_groups.append(list(group_blocks[skip:]))
        else:
            sliced_groups.append(group_blocks)

    skip_per_transfer_group = [
        effective_tokens // group_block_sizes[gid] if gid in fa_group_set else 0
        for gid in kv_cache_config.transfer_group_ids
    ]
    return tuple(sliced_groups), effective_tokens, skip_per_transfer_group


def parse_optional_positive_int(raw: Any) -> int | None:
    """Parse a positive integer, tolerating exact whole-number floats from
    JSON/protobuf Struct round-trips."""
    if type(raw) is int and raw > 0:
        return raw
    if isinstance(raw, float) and math.isfinite(raw) and raw.is_integer() and raw > 0:
        return int(raw)
    return None


def parse_direct_decode_tokens(kv_transfer_params: dict[str, Any] | None) -> int:
    """Parse positive `mooncake_direct_decode_tokens` from kv_transfer_params."""
    if not kv_transfer_params:
        return 0
    return (
        parse_optional_positive_int(
            kv_transfer_params.get(MOONCAKE_DIRECT_DECODE_TOKENS_KEY)
        )
        or 0
    )


def is_remote_blocks_complete(kv_transfer_params: dict[str, Any] | None) -> bool:
    """Return True when Prefill retained full remote_block_ids for NIXL fallback."""
    if not kv_transfer_params:
        return False
    return bool(kv_transfer_params.get(MOONCAKE_DIRECT_DECODE_REMOTE_COMPLETE_KEY))


def parse_direct_decode_descriptor(
    kv_transfer_params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Parse optional Mooncake direct-read layout descriptor from params."""
    if not kv_transfer_params:
        return None
    raw = kv_transfer_params.get(MOONCAKE_DIRECT_DECODE_DESCRIPTOR_KEY)
    return raw if isinstance(raw, dict) else None


def build_decode_skip_blocks(
    prefix_tokens: int,
    kv_cache_config: "KVCacheConfig",
    fallback_block_size: int,
    dcp_world_size: int = 1,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]]:
    """Compute per-group leading block skip counts on Decode for NIXL."""
    fa_group_ids, fa_store_group_ids, group_block_sizes = (
        get_full_attention_bypass_groups(kv_cache_config, dcp_world_size)
    )
    if not kv_cache_config.kv_cache_groups:
        block_size = max(1, fallback_block_size)
        return (0,), (0,), {0: prefix_tokens // block_size}
    skip_by_group = {
        gid: prefix_tokens // group_block_sizes[gid] for gid in fa_group_ids
    }
    return fa_group_ids, fa_store_group_ids, skip_by_group


def slice_decode_blocks_for_nixl(
    blocks: KVCacheBlocks,
    skip_blocks_per_group: dict[int, int],
) -> KVCacheBlocks:
    """Return a `KVCacheBlocks` view for NIXL with Mooncake-loaded prefix blocks
    removed from full-attention groups while preserving SSM/SWA groups intact."""
    sliced = tuple(
        group[min(skip_blocks_per_group[gid], len(group)) :]
        if gid in skip_blocks_per_group
        else group
        for gid, group in enumerate(blocks.blocks)
    )
    return KVCacheBlocks(sliced)
