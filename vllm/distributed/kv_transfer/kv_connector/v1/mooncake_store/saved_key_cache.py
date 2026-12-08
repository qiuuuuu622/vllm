# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded per-rank LRU + TTL cache of keys confirmed saved in Mooncake Store."""

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence

import vllm.envs as envs


class ConfirmedSavedKeyCache:
    """Thread-safe bounded LRU + TTL cache of confirmed Mooncake Store keys.

    Each worker rank owns one instance keyed by exact canonical Store object
    keys (encoding cache prefix, model, layout/schema, shard/rank, layer range,
    group, and prefix hash).

    TTL is fixed per Store confirmation (`save_put` success or `save_exists`
    returning 1) and is not extended by local hits, so hot prefixes periodically
    re-verify against Mooncake Master even if evicted without a local load miss.
    LRU recency is updated on hits so hot keys stay resident under capacity
    pressure.
    """

    def __init__(
        self,
        max_entries: int,
        ttl_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._enabled = max_entries > 0 and not math.isnan(ttl_s) and ttl_s > 0.0
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, float] = OrderedDict()

    @classmethod
    def from_envs(cls) -> "ConfirmedSavedKeyCache | None":
        """Create from environment variables, or return `None` when disabled."""
        max_entries = envs.VLLM_MOONCAKE_SAVED_KEY_CACHE_MAX_ENTRIES
        ttl_s = envs.VLLM_MOONCAKE_SAVED_KEY_CACHE_TTL_S
        if max_entries <= 0 or math.isnan(ttl_s) or ttl_s <= 0.0:
            return None
        return cls(max_entries=max_entries, ttl_s=ttl_s)

    def filter_unconfirmed(self, keys: Sequence[str]) -> list[int]:
        """Return indices of keys not currently confirmed and unexpired.

        Preserves exact input index order. Expired entries encountered during
        lookup are evicted; valid hits refresh LRU recency without extending
        their TTL.
        """
        if not self._enabled or not keys:
            return list(range(len(keys)))
        unconfirmed: list[int] = []
        with self._lock:
            entries = self._entries
            if not entries:
                return list(range(len(keys)))
            now = self._clock()
            for idx, key in enumerate(keys):
                expires_at = entries.get(key)
                if expires_at is None:
                    unconfirmed.append(idx)
                elif expires_at <= now:
                    del entries[key]
                    unconfirmed.append(idx)
                else:
                    entries.move_to_end(key)
        return unconfirmed

    def mark_confirmed(self, keys: Iterable[str]) -> None:
        """Record keys as confirmed in Mooncake Store with a fresh TTL."""
        if not self._enabled:
            return
        max_entries = self.max_entries
        with self._lock:
            entries = self._entries
            expires_at = self._clock() + self.ttl_s
            for key in keys:
                entries[key] = expires_at
                entries.move_to_end(key)
                if len(entries) > max_entries:
                    entries.popitem(last=False)

    def invalidate(self, keys: Iterable[str]) -> int:
        """Remove affected keys from the cache, returning the number removed."""
        if not self._enabled:
            return 0
        removed = 0
        with self._lock:
            entries = self._entries
            if not entries:
                return 0
            for key in keys:
                if entries.pop(key, None) is not None:
                    removed += 1
        return removed

    def clear(self) -> None:
        """Drop all cached entries."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
