# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

DynamicSDSchedule = list[tuple[int, int, int]]
MAX_DEFAULT_CUDAGRAPH_BUCKETS = 6
DP_DYNAMIC_SD_ROW_SIZE = 1


def build_candidate_depths(
    min_k: int,
    max_k: int,
    *,
    max_buckets: int = MAX_DEFAULT_CUDAGRAPH_BUCKETS,
) -> tuple[int, ...]:
    """Build discrete CUDA-Graph-friendly depths spanning `[min_k, max_k]`."""
    if min_k < 1 or max_k < min_k or max_buckets < 2:
        raise ValueError(
            f"Expected 1 <= min_k ({min_k}) <= max_k ({max_k}) and "
            f"max_buckets ({max_buckets}) >= 2."
        )
    if max_k - min_k + 1 <= max_buckets:
        return tuple(range(min_k, max_k + 1))
    depths = {min_k, max_k}
    for i in range(1, max_buckets - 1):
        depths.add(min_k + round(i * (max_k - min_k) / (max_buckets - 1)))
    return tuple(sorted(depths))


def validate_and_normalize_batch_thresholds(
    batch_thresholds: object, *, min_k: int = 1, max_k: int | None = None
) -> tuple[tuple[int, int], ...]:
    """Validate and sort `(batch_size_threshold, max_k)` concurrency caps."""
    if not isinstance(batch_thresholds, list | tuple) or not batch_thresholds:
        raise ValueError(
            "dynamic_spec_batch_thresholds must be a non-empty sequence of "
            "(batch_size_threshold, max_k) pairs."
        )
    parsed: list[tuple[int, int]] = []
    seen: set[int] = set()
    for entry in batch_thresholds:
        if not isinstance(entry, list | tuple) or len(entry) != 2:
            raise ValueError(
                "Each dynamic_spec_batch_thresholds entry must be a "
                "(batch_size_threshold, max_k) pair."
            )
        raw_bs, raw_k = entry
        if isinstance(raw_bs, bool) or isinstance(raw_k, bool):
            raise ValueError("dynamic_spec_batch_thresholds entries must be ints.")
        bs, cap_k = int(raw_bs), int(raw_k)
        if bs < 1 or cap_k < 1 or bs in seen:
            raise ValueError(
                f"Invalid or duplicate batch threshold ({bs}, {cap_k}); "
                "require unique batch_size >= 1 and max_k >= 1."
            )
        seen.add(bs)
        parsed.append((bs, cap_k))

    parsed.sort(key=lambda pair: pair[0])
    normalized: list[tuple[int, int]] = []
    running_cap = max_k
    for bs, cap_k in parsed:
        bounded = max(min_k, cap_k)
        if running_cap is not None:
            bounded = min(running_cap, bounded)
        running_cap = bounded
        normalized.append((bs, bounded))
    return tuple(normalized)


def build_default_batch_thresholds(
    min_k: int, max_k: int
) -> tuple[tuple[int, int], ...]:
    """Construct default concurrency caps stepping down from `max_k` to `min_k`."""
    if max_k <= min_k:
        return ()
    span = max_k - min_k
    k_32 = max(min_k, max_k - max(1, round(span * 0.25)))
    k_64 = max(min_k, min(k_32, max_k - max(1, round(span * 0.6))))
    return ((32, k_32), (64, k_64), (128, min_k))


def validate_and_normalize_dynamic_sd_schedule(
    num_speculative_tokens_per_batch_size: object,
) -> DynamicSDSchedule:
    """Validate and normalize a Dynamic SD batch-size schedule.

    The schedule is expressed as a list of inclusive ranges:

    `[(range_start, range_end, num_speculative_tokens), ...]`
    """
    if num_speculative_tokens_per_batch_size is None:
        raise ValueError(
            "num_speculative_tokens_per_batch_size is required for "
            "dynamic speculative decoding."
        )
    if not isinstance(num_speculative_tokens_per_batch_size, list):
        raise ValueError(
            "num_speculative_tokens_per_batch_size must be a non-empty list of "
            "(range_start, range_end, num_speculative_tokens) entries."
        )
    if not num_speculative_tokens_per_batch_size:
        raise ValueError("num_speculative_tokens_per_batch_size must not be empty.")

    parsed_schedule: DynamicSDSchedule = []
    for entry in num_speculative_tokens_per_batch_size:
        if not isinstance(entry, list | tuple) or len(entry) != 3:
            raise ValueError(
                "Each num_speculative_tokens_per_batch_size entry must be a "
                "3-item sequence: (range_start, range_end, num_speculative_tokens)."
            )

        range_start, range_end, num_speculative_tokens = (
            int(entry[0]),
            int(entry[1]),
            int(entry[2]),
        )

        if range_start <= 0 or range_end <= 0:
            raise ValueError(
                f"Batch-size range ({range_start}, {range_end}) must be positive."
            )
        if range_start > range_end:
            raise ValueError(
                "Batch-size range start must be <= end for "
                f"({range_start}, {range_end}, {num_speculative_tokens})."
            )
        if num_speculative_tokens < 0:
            raise ValueError(
                "num_speculative_tokens_per_batch_size values must be >= 0."
            )

        parsed_schedule.append((range_start, range_end, num_speculative_tokens))

    parsed_schedule.sort(key=lambda entry: entry[0])

    previous_end = 0
    for range_start, range_end, _ in parsed_schedule:
        if range_start <= previous_end:
            raise ValueError("Batch-size ranges must be non-overlapping and sorted.")
        previous_end = range_end

    first_range_start = parsed_schedule[0][0]
    if first_range_start != 1:
        raise ValueError(
            "The first batch-size range must start at 1 so every runtime "
            "batch size has a defined schedule."
        )

    return parsed_schedule


def build_dynamic_sd_schedule_lookup(
    num_speculative_tokens_per_batch_size: object,
    vllm_max_batch_size: int,
    vllm_num_speculative_tokens: int,
) -> list[int]:
    """Expand the configured schedule into a dense batch_size -> K lookup.

    "dense_schedule" means a 1-indexed lookup table where index `batch_size`
    stores the exact K to use for that runtime batch size. This lets the
    scheduler do a simple array lookup instead of searching the configured
    ranges on every scheduling step.
    """
    if vllm_max_batch_size <= 0:
        raise ValueError("vllm_max_batch_size must be > 0.")
    if vllm_num_speculative_tokens <= 0:
        raise ValueError("vllm_num_speculative_tokens must be > 0.")

    parsed_schedule = validate_and_normalize_dynamic_sd_schedule(
        num_speculative_tokens_per_batch_size
    )

    # Index 0 is intentionally unused so that valid runtime batch sizes can be
    # looked up directly as dense_schedule[batch_size].
    dense_schedule = [0] * (vllm_max_batch_size + 1)
    next_batch_size = 1
    last_num_speculative_tokens: int | None = None

    for range_start, range_end, num_speculative_tokens in parsed_schedule:
        if range_start > next_batch_size and last_num_speculative_tokens is not None:
            # Fill any gap before the next configured range by carrying forward
            # the previous K. For example, [(1, 16, 3), (32, 128, 2)] should map
            # batch sizes 17-31 to K=3.
            for batch_size in range(
                next_batch_size,
                min(range_start, vllm_max_batch_size + 1),
            ):
                dense_schedule[batch_size] = min(
                    vllm_num_speculative_tokens,
                    last_num_speculative_tokens,
                )

        # Fill the current configured inclusive range with its K value.
        for batch_size in range(
            max(range_start, next_batch_size),
            min(range_end, vllm_max_batch_size) + 1,
        ):
            dense_schedule[batch_size] = min(
                vllm_num_speculative_tokens,
                num_speculative_tokens,
            )

        next_batch_size = max(next_batch_size, range_end + 1)
        last_num_speculative_tokens = num_speculative_tokens

        if next_batch_size > vllm_max_batch_size:
            break

    if last_num_speculative_tokens is None:
        raise ValueError(
            "num_speculative_tokens_per_batch_size must contain at least "
            "one valid batch-size range."
        )

    # Fill the tail after the final configured range by carrying forward the
    # last K through vllm_max_batch_size.
    for batch_size in range(next_batch_size, vllm_max_batch_size + 1):
        dense_schedule[batch_size] = min(
            vllm_num_speculative_tokens,
            last_num_speculative_tokens,
        )

    return dense_schedule


def get_dynamic_sd_cudagraph_query_lens(
    speculative_config: "SpeculativeConfig",
    *,
    max_batch_size: int,
    max_k: int,
    num_new_sampled_tokens: int = 1,
) -> dict[int, int]:
    """Return `{decode_query_len: max_reqs}` for dynamic speculative decoding."""
    if getattr(speculative_config, "dynamic_speculative_tokens", False) is True:
        from vllm.v1.spec_decode.dynamic.controller import (
            DynamicSpeculationController,
        )

        controller = DynamicSpeculationController.from_speculative_config(
            speculative_config,
            max_batch_size=max_batch_size,
            max_k=max_k,
        )
        return controller.cudagraph_query_lens(
            max_batch_size=max_batch_size,
            num_new_sampled_tokens=num_new_sampled_tokens,
        )

    dense_schedule = build_dynamic_sd_schedule_lookup(
        speculative_config.num_speculative_tokens_per_batch_size,
        vllm_max_batch_size=max_batch_size,
        vllm_num_speculative_tokens=max_k,
    )
    # By ascending batch size, so each query length keeps its widest batch.
    return {
        k + num_new_sampled_tokens: batch_size
        for batch_size, k in enumerate(dense_schedule)
        if batch_size > 0
    }


def get_dynamic_sd_candidate_depths(
    speculative_config: "SpeculativeConfig",
    *,
    max_batch_size: int,
    max_k: int,
) -> list[int]:
    """Return sorted distinct positive K values reachable under dynamic SD."""
    query_lens = get_dynamic_sd_cudagraph_query_lens(
        speculative_config,
        max_batch_size=max_batch_size,
        max_k=max_k,
        num_new_sampled_tokens=0,
    )
    return sorted(k for k in query_lens if k > 0)


def resolve_dp_synced_dynamic_sd_tokens(
    dynamic_sd_lookup: Sequence[int],
    running_counts: Sequence[float],
) -> int | None:
    """Resolve one DP-uniform speculative depth from per-rank running counts.

    Uses the global maximum running batch size so every DP rank selects the
    same `K` and stays within the captured uniform decode graph request cap
    for `q = 1 + K`. Returns `None` when no rank has running requests or the
    gathered values are malformed (fail-open).
    """
    if not dynamic_sd_lookup or not running_counts:
        return None
    if any(not math.isfinite(v) or v < 0.0 for v in running_counts):
        return None
    max_running = int(max(running_counts))
    if max_running <= 0:
        return None
    idx = min(max_running, len(dynamic_sd_lookup) - 1)
    return int(dynamic_sd_lookup[idx])
