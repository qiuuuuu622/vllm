# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graham LPT multi-rank warmup scheduler to eliminate compile-lock convoys."""

from __future__ import annotations

import dataclasses
import heapq
import json
import math
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, TypeVar

__all__ = [
    "WarmupCostTracker",
    "estimate_shape_compile_weight",
    "get_local_rank_and_world_size",
    "lpt_partition_by_rank",
    "schedule_warmup_items_for_rank",
    "split_two_pass_warmup_for_rank",
]

_T = TypeVar("_T")
_MIN_WEIGHT = 1e-6
_MAX_WEIGHT_DEPTH = 4


def _env_local_rank_and_world_size() -> tuple[int, int] | None:
    lws_raw = os.environ.get("LOCAL_WORLD_SIZE", "").strip()
    if lws_raw.isdigit() and (lws := int(lws_raw)) > 1:
        lr_raw = os.environ.get("LOCAL_RANK", "0").strip()
        lr = int(lr_raw) if lr_raw.lstrip("-").isdigit() else 0
        return lr % lws, lws
    return None


def _apply_local_dp_multiplier(lr: int, lws: int) -> tuple[int, int]:
    with suppress(Exception):
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        pc = getattr(cfg, "parallel_config", None) if cfg is not None else None
        dp_local = int(getattr(pc, "data_parallel_size_local", 1) or 1)
        if dp_local > 1:
            dp_rank = int(getattr(pc, "data_parallel_rank_local", 0) or 0)
            total = lws * dp_local
            return (dp_rank * lws + lr) % total, total
    return lr, lws


def get_local_rank_and_world_size() -> tuple[int, int]:
    """Return `(local_rank, local_world_size)` for ranks on this node, or `(0, 1)`."""
    try:
        import vllm.distributed.parallel_state as parallel_state

        try:
            world = parallel_state.get_world_group()
        except AssertionError:
            world = None

        if world is None:
            import torch

            if torch.distributed.is_initialized():
                ws = torch.distributed.get_world_size()
                if ws > 1:
                    return _apply_local_dp_multiplier(
                        torch.distributed.get_rank() % ws, ws
                    )
            if (env_pair := _env_local_rank_and_world_size()) is not None:
                return env_pair
            return _apply_local_dp_multiplier(0, 1)

        lws = getattr(world, "local_world_size", None)
        if lws is None:
            exact = parallel_state.get_local_node_rank_and_size(world)
            if exact is not None:
                return _apply_local_dp_multiplier(*exact)
            ws = int(getattr(world, "world_size", 1))
            try:
                nodes = max(int(parallel_state.get_node_count()), 1)
            except AssertionError:
                nodes = 1
            lws = max(ws // nodes, 1)
        else:
            lws = int(lws)
        lr = getattr(world, "local_rank", None)
        if lr is None:
            lr = getattr(world, "rank_in_group", 0)
        base_lr = (0 if lr is None else int(lr)) % max(lws, 1)
        merged_lr, merged_lws = _apply_local_dp_multiplier(base_lr, max(lws, 1))
        if merged_lws <= 1:
            if (env_pair := _env_local_rank_and_world_size()) is not None:
                return env_pair
            return 0, 1
        return merged_lr % merged_lws, merged_lws
    except Exception:
        return _env_local_rank_and_world_size() or (0, 1)


def _accumulate_numeric_weight(value: Any, depth: int) -> float:
    if depth <= 0 or value is None or isinstance(value, (bool, str, bytes, type)):
        return 0.0
    if isinstance(value, (int, float)):
        fval = float(value)
        return math.log2(1.0 + fval) if math.isfinite(fval) and fval > 0.0 else 0.0
    if isinstance(value, (tuple, list)):
        return sum(_accumulate_numeric_weight(e, depth - 1) for e in value)
    if isinstance(value, Mapping):
        return sum(
            _accumulate_numeric_weight(value[k], depth - 1)
            for k in sorted(value, key=str)
        )
    if dataclasses.is_dataclass(value):
        return sum(
            _accumulate_numeric_weight(getattr(value, f.name), depth - 1)
            for f in dataclasses.fields(value)
        )
    shape = getattr(value, "shape", None)
    return (
        _accumulate_numeric_weight(shape, depth - 1)
        if isinstance(shape, tuple)
        else 0.0
    )


def estimate_shape_compile_weight(item: Any) -> float:
    """Estimate deterministic relative compile cost from numeric shape metadata."""
    return 1.0 + _accumulate_numeric_weight(item, _MAX_WEIGHT_DEPTH)


def lpt_partition_by_rank(
    items: Sequence[_T],
    local_world_size: int,
    weight_fn: Callable[[_T], float] | None = None,
) -> list[list[_T]]:
    """Partition `items` into `local_world_size` bins via Graham LPT."""
    if local_world_size < 1:
        raise ValueError(f"local_world_size must be >= 1, got {local_world_size}")
    item_list = list(items)
    if local_world_size == 1:
        return [item_list]
    if not item_list:
        return [[] for _ in range(local_world_size)]
    if weight_fn is None:
        return [item_list[r::local_world_size] for r in range(local_world_size)]

    def _w(item: _T) -> float:
        val = weight_fn(item)
        return float(val) if _is_valid_cost(val) else _MIN_WEIGHT

    weighted = sorted(
        ((_w(x), i, x) for i, x in enumerate(item_list)), key=lambda e: (-e[0], e[1])
    )
    bins: list[list[_T]] = [[] for _ in range(local_world_size)]
    heap: list[tuple[float, int]] = [(0.0, r) for r in range(local_world_size)]
    for weight, _idx, item in weighted:
        load, bin_idx = heapq.heappop(heap)
        bins[bin_idx].append(item)
        heapq.heappush(heap, (load + weight, bin_idx))
    return bins


def split_two_pass_warmup_for_rank(
    items: Sequence[_T],
    *,
    weight_fn: Callable[[_T], float] | None = None,
    local_rank: int | None = None,
    local_world_size: int | None = None,
) -> tuple[list[_T], list[_T]]:
    """Split `items` into `(pass1_my_shard, pass2_rotated_peer_shards)`.

    - Pass 1 (`my_shard`): 100% disjoint across local ranks (`idx % world == rank`
      when unweighted, or Graham LPT bin `rank` when `weight_fn` is given) so all
      local ranks compile distinct kernels in parallel with zero lock collisions.
    - Pass 2 (`peer_shards`): remaining bins rotated starting at `(rank + 1) % bins`
      so each rank loads peers' already-exported disk artifacts into memory.
    """
    item_list = list(items)
    if len(item_list) <= 1:
        return item_list, []
    if local_rank is None or local_world_size is None:
        det_rank, det_world = get_local_rank_and_world_size()
        local_rank = det_rank if local_rank is None else local_rank
        local_world_size = det_world if local_world_size is None else local_world_size
    rank, world = int(local_rank), int(local_world_size)
    if world <= 1:
        return item_list, []

    num_bins = min(world, len(item_list))
    bins = lpt_partition_by_rank(item_list, num_bins, weight_fn=weight_fn)
    start = rank % num_bins
    my_shard = list(bins[start])
    peer_shards = [
        x for off in range(1, num_bins) for x in bins[(start + off) % num_bins]
    ]
    return my_shard, peer_shards


def schedule_warmup_items_for_rank(
    items: Sequence[_T],
    *,
    weight_fn: Callable[[_T], float] | None = None,
    local_rank: int | None = None,
    local_world_size: int | None = None,
) -> list[_T]:
    """Emit this rank's disjoint Pass-1 bin first, then rotated Pass-2 peer bins."""
    my_shard, peer_shards = split_two_pass_warmup_for_rank(
        items,
        weight_fn=weight_fn,
        local_rank=local_rank,
        local_world_size=local_world_size,
    )
    return my_shard + peer_shards


def _is_valid_cost(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return math.isfinite(fval) and fval > 0.0


def _read_cost_table(path: Path) -> dict[str, float]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        k: float(v) for k, v in raw.items() if isinstance(k, str) and _is_valid_cost(v)
    }


class WarmupCostTracker:
    """Lightweight compile-duration tracker with atomic JSON persistence."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            import vllm.envs as envs

            path = Path(envs.VLLM_CACHE_ROOT) / "warmup_costs.json"
        self.path = Path(path)
        self._costs: dict[str, float] = {}
        self._dirty = False

    def load(self) -> dict[str, float]:
        self._costs.update(_read_cost_table(self.path))
        return self._costs

    def record(self, key: str, duration_s: float) -> None:
        if not _is_valid_cost(duration_s):
            return
        fval = float(duration_s)
        prev = self._costs.get(key)
        self._costs[key] = fval if prev is None else 0.5 * prev + 0.5 * fval
        self._dirty = True

    @contextmanager
    def measure(self, key: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(key, time.perf_counter() - start)

    def weight_for(
        self,
        item: Any,
        *,
        key_fn: Callable[[Any], str] = repr,
        fallback: Callable[[Any], float] = estimate_shape_compile_weight,
    ) -> float:
        recorded = self._costs.get(key_fn(item))
        return recorded if recorded is not None else fallback(item)

    def weight_fn(
        self,
        *,
        key_fn: Callable[[Any], str] = repr,
        fallback: Callable[[Any], float] = estimate_shape_compile_weight,
    ) -> Callable[[Any], float]:
        return lambda item: self.weight_for(item, key_fn=key_fn, fallback=fallback)

    def save(self) -> bool:
        """Atomically merge and persist recorded durations via `mkstemp` + `replace`."""
        if not self._dirty:
            return False
        tmp_path: str | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            merged = _read_cost_table(self.path) | self._costs
            fd, tmp_path = tempfile.mkstemp(
                dir=self.path.parent, prefix=".warmup_costs.", suffix=".tmp"
            )
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(merged, fh, sort_keys=True)
            os.replace(tmp_path, self.path)
            self._dirty = False
            return True
        except OSError:
            if tmp_path is not None:
                with suppress(OSError):
                    os.unlink(tmp_path)
            return False
