# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous physical KV block and scatter-gather span coalescing for
MooncakeStoreConnector."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_COALESCE_MIN_BYTES = 256 * 1024  # 256 KiB
DEFAULT_COALESCE_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB


def _parse_positive_int(extra_config: Mapping[str, Any], key: str, default: int) -> int:
    raw = extra_config.get(key, default)
    if type(raw) is not int or raw <= 0:
        raise ValueError(f"{key} must be a positive integer, got {raw!r}")
    return raw


@dataclass(frozen=True, slots=True)
class CoalesceConfig:
    """Configuration for contiguous physical block and buffer coalescing."""

    enabled: bool = False
    min_coalesce_bytes: int = DEFAULT_COALESCE_MIN_BYTES
    max_coalesce_bytes: int = DEFAULT_COALESCE_MAX_BYTES
    max_batch_bytes: int | None = None
    sort_by_address: bool = True

    def __post_init__(self) -> None:
        if self.min_coalesce_bytes <= 0:
            raise ValueError(
                f"min_coalesce_bytes must be positive, got {self.min_coalesce_bytes}"
            )
        if self.max_coalesce_bytes < self.min_coalesce_bytes:
            raise ValueError(
                f"max_coalesce_bytes ({self.max_coalesce_bytes}) must be >= "
                f"min_coalesce_bytes ({self.min_coalesce_bytes})"
            )
        if (
            self.max_batch_bytes is not None
            and self.max_batch_bytes < self.min_coalesce_bytes
        ):
            raise ValueError(
                f"max_batch_bytes ({self.max_batch_bytes}) must be >= "
                f"min_coalesce_bytes ({self.min_coalesce_bytes})"
            )

    @classmethod
    def from_extra_config(cls, extra_config: Mapping[str, Any]) -> "CoalesceConfig":
        enabled = bool(extra_config.get("enable_block_coalescing", False))
        min_bytes = _parse_positive_int(
            extra_config, "coalesce_min_bytes", DEFAULT_COALESCE_MIN_BYTES
        )
        max_bytes = _parse_positive_int(
            extra_config, "coalesce_max_bytes", DEFAULT_COALESCE_MAX_BYTES
        )
        raw_max_batch = extra_config.get("coalesce_max_batch_bytes")
        max_batch_bytes: int | None = None
        if raw_max_batch is not None:
            if type(raw_max_batch) is not int or raw_max_batch <= 0:
                raise ValueError(
                    "coalesce_max_batch_bytes must be a positive integer, "
                    f"got {raw_max_batch!r}"
                )
            max_batch_bytes = raw_max_batch
        sort_by_address = bool(extra_config.get("coalesce_sort_by_address", True))
        return cls(
            enabled=enabled,
            min_coalesce_bytes=min_bytes,
            max_coalesce_bytes=max_bytes,
            max_batch_bytes=max_batch_bytes,
            sort_by_address=sort_by_address,
        )


def coalesce_buffer_segments(
    addrs: Sequence[int],
    sizes: Sequence[int],
    max_coalesce_bytes: int = DEFAULT_COALESCE_MAX_BYTES,
) -> tuple[list[int], list[int]]:
    """Merge byte-adjacent `(addr, size)` segments up to `max_coalesce_bytes`."""
    if len(addrs) != len(sizes):
        raise ValueError(
            f"addrs ({len(addrs)}) and sizes ({len(sizes)}) length mismatch"
        )
    if max_coalesce_bytes <= 0:
        raise ValueError(
            f"max_coalesce_bytes must be positive, got {max_coalesce_bytes}"
        )
    if not addrs:
        return [], []

    merged_addrs: list[int] = [addrs[0]]
    merged_sizes: list[int] = [sizes[0]]
    for addr, size in zip(addrs[1:], sizes[1:], strict=True):
        prev_addr = merged_addrs[-1]
        prev_size = merged_sizes[-1]
        if prev_addr + prev_size == addr and prev_size + size <= max_coalesce_bytes:
            merged_sizes[-1] = prev_size + size
        else:
            merged_addrs.append(addr)
            merged_sizes.append(size)
    return merged_addrs, merged_sizes


@dataclass(slots=True)
class ContiguousBlockSpan:
    """One contiguous run of physical KV blocks sharing aligned region layouts.

    `entry_addrs` and `entry_sizes` carry intra-entry coalesced scatter-gather
    buffers for each Mooncake key, while `merged_addrs` and `merged_sizes`
    represent the aggregated per-region contiguous device memory spans.
    """

    keys: list[str]
    entry_addrs: list[list[int]]
    entry_sizes: list[list[int]]
    original_indices: list[int]
    block_ids: list[int]
    merged_addrs: list[int]
    merged_sizes: list[int]

    @property
    def total_bytes(self) -> int:
        return sum(self.merged_sizes)

    @property
    def max_region_bytes(self) -> int:
        return max(self.merged_sizes, default=0)


def _can_merge_into_span(
    span: ContiguousBlockSpan,
    entry_addrs: list[int],
    entry_sizes: list[int],
    max_coalesce_bytes: int,
) -> bool:
    num_regions = len(span.merged_addrs)
    if num_regions == 0 or len(entry_addrs) != num_regions:
        return False
    for r in range(num_regions):
        if span.merged_addrs[r] + span.merged_sizes[r] != entry_addrs[r]:
            return False
        if span.merged_sizes[r] + entry_sizes[r] > max_coalesce_bytes:
            return False
    return True


def coalesce_block_spans(
    keys: Sequence[str],
    addrs: Sequence[Sequence[int]],
    sizes: Sequence[Sequence[int]],
    *,
    block_ids: Sequence[int] | None = None,
    max_coalesce_bytes: int = DEFAULT_COALESCE_MAX_BYTES,
    sort_by_address: bool = True,
) -> list[ContiguousBlockSpan]:
    """Coalesce adjacent physical KV block offsets into contiguous spans.

    Each entry's internal scatter-gather buffers are first merged via
    `coalesce_buffer_segments`. Entries whose per-region buffers abut exactly in
    device memory (`prev_addr[r] + prev_size[r] == next_addr[r]`) are grouped
    into a single `ContiguousBlockSpan` while keeping every per-region span
    within `max_coalesce_bytes`.
    """
    n = len(keys)
    if n != len(addrs) or n != len(sizes):
        raise ValueError(
            f"Mismatched transfer entry lengths: keys={n}, "
            f"addrs={len(addrs)}, sizes={len(sizes)}"
        )
    if block_ids is not None and len(block_ids) != n:
        raise ValueError(
            f"Mismatched block_ids length: expected {n}, got {len(block_ids)}"
        )
    if max_coalesce_bytes <= 0:
        raise ValueError(
            f"max_coalesce_bytes must be positive, got {max_coalesce_bytes}"
        )
    if n == 0:
        return []

    entries: list[tuple[int, str, list[int], list[int], int]] = []
    for idx in range(n):
        c_addrs, c_sizes = coalesce_buffer_segments(
            addrs[idx], sizes[idx], max_coalesce_bytes
        )
        bid = block_ids[idx] if block_ids is not None else -1
        entries.append((idx, keys[idx], c_addrs, c_sizes, bid))

    if sort_by_address and n > 1:
        entries.sort(
            key=lambda item: (
                len(item[2]),
                item[2][0] if item[2] else 0,
                item[0],
            )
        )

    spans: list[ContiguousBlockSpan] = []
    for orig_idx, key, c_addrs, c_sizes, bid in entries:
        if spans and _can_merge_into_span(
            spans[-1], c_addrs, c_sizes, max_coalesce_bytes
        ):
            span = spans[-1]
            span.keys.append(key)
            span.entry_addrs.append(c_addrs)
            span.entry_sizes.append(c_sizes)
            span.original_indices.append(orig_idx)
            span.block_ids.append(bid)
            for r, seg_size in enumerate(c_sizes):
                span.merged_sizes[r] += seg_size
        else:
            spans.append(
                ContiguousBlockSpan(
                    keys=[key],
                    entry_addrs=[c_addrs],
                    entry_sizes=[c_sizes],
                    original_indices=[orig_idx],
                    block_ids=[bid],
                    merged_addrs=list(c_addrs),
                    merged_sizes=list(c_sizes),
                )
            )
    return spans


@dataclass(slots=True)
class CoalescedTransferBatch:
    """Flattened Mooncake store batch composed of intact contiguous spans."""

    keys: list[str]
    addrs: list[list[int]]
    sizes: list[list[int]]
    block_ids: list[int]
    original_indices: list[int]
    spans: list[ContiguousBlockSpan]
    total_bytes: int


def _flush_batch(spans: list[ContiguousBlockSpan]) -> CoalescedTransferBatch:
    keys: list[str] = []
    addrs: list[list[int]] = []
    sizes: list[list[int]] = []
    block_ids: list[int] = []
    original_indices: list[int] = []
    total_bytes = 0
    for span in spans:
        keys.extend(span.keys)
        addrs.extend(span.entry_addrs)
        sizes.extend(span.entry_sizes)
        block_ids.extend(span.block_ids)
        original_indices.extend(span.original_indices)
        total_bytes += span.total_bytes
    return CoalescedTransferBatch(
        keys=keys,
        addrs=addrs,
        sizes=sizes,
        block_ids=block_ids,
        original_indices=original_indices,
        spans=spans,
        total_bytes=total_bytes,
    )


def pack_coalesced_batches(
    spans: Sequence[ContiguousBlockSpan],
    *,
    min_coalesce_bytes: int = DEFAULT_COALESCE_MIN_BYTES,
    max_batch_bytes: int | None = None,
) -> list[CoalescedTransferBatch]:
    """Pack contiguous spans into transfer batches bounded by `max_batch_bytes`.

    Small spans accumulate at least up to `min_coalesce_bytes` when possible,
    preserving each contiguous span intact inside its batch.
    """
    if not spans:
        return []
    if max_batch_bytes is None:
        return [_flush_batch(list(spans))]

    batches: list[CoalescedTransferBatch] = []
    current_spans: list[ContiguousBlockSpan] = []
    current_bytes = 0
    for span in spans:
        span_bytes = span.total_bytes
        if current_spans and current_bytes + span_bytes > max_batch_bytes:
            batches.append(_flush_batch(current_spans))
            current_spans = []
            current_bytes = 0
        current_spans.append(span)
        current_bytes += span_bytes
    if current_spans:
        batches.append(_flush_batch(current_spans))
    return batches
