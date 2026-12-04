# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-sharded warmup ordering to eliminate multi-rank compile-lock convoys."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

__all__ = ["order_warmup_items_for_rank"]

_T = TypeVar("_T")


def _get_local_rank_and_world_size() -> tuple[int, int]:
    """Return `(local_rank, local_world_size)` for ranks sharing this node.

    Falls back to `(0, 1)` when distributed state is not initialized.
    """
    try:
        import vllm.distributed.parallel_state as parallel_state

        try:
            world = parallel_state.get_world_group()
        except AssertionError:
            world = None

        if world is None:
            import torch

            if not torch.distributed.is_initialized():
                return 0, 1
            world_size = torch.distributed.get_world_size()
            if world_size <= 1:
                return 0, 1
            rank = torch.distributed.get_rank()
            return rank % world_size, world_size

        local_world_size = getattr(world, "local_world_size", None)
        if local_world_size is None:
            world_size = getattr(world, "world_size", 1)
            try:
                node_count = parallel_state.get_node_count()
            except AssertionError:
                node_count = 1
            local_world_size = max(int(world_size) // max(int(node_count), 1), 1)
        else:
            local_world_size = int(local_world_size)

        if local_world_size <= 1:
            return 0, 1

        local_rank = getattr(world, "local_rank", None)
        if local_rank is None:
            local_rank = getattr(world, "rank_in_group", 0)
        resolved_rank = 0 if local_rank is None else int(local_rank)
        return resolved_rank % local_world_size, local_world_size
    except Exception:
        return 0, 1


def order_warmup_items_for_rank(items: Sequence[_T]) -> list[_T]:
    """Order warmup items so local ranks compile disjoint subsets first.

    Each rank compiles its strided slice `items[rank::world]` first, then
    walks peer slices in rotated order so every rank finishes with all items
    loaded into its process-local cache while peer entries hit the shared
    on-disk cache without lock contention.
    """
    item_list = list(items)
    if len(item_list) <= 1:
        return item_list

    local_rank, local_world_size = _get_local_rank_and_world_size()
    if local_world_size <= 1:
        return item_list

    stride = min(local_world_size, len(item_list))
    start_rank = local_rank % stride
    ordered: list[_T] = []
    for offset in range(stride):
        start = (start_rank + offset) % stride
        ordered.extend(item_list[start::stride])
    return ordered
