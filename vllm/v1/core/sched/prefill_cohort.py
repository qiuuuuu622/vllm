# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Equal-completion cohort prefill scheduling and cross-DP finish pacing.

Under mixed prefill+decode serving (especially lockstep DP+EP MoE domains),
fixed per-request prefill chunk caps (`long_prefill_token_threshold`) create
two severe latency pathologies at high concurrency:

1. **Wave-2 overflow**: when active long prefills per rank exceed
   `max_num_batched_tokens // long_prefill_token_threshold` (e.g. >12 at
   3072/256), overflow requests starve for an entire wave and then crawl at
   `threshold` tokens/step, lockstep-stalling all decoding ranks for ~20+ extra
   mixed steps.
2. **Early-bird TPOT destruction**: short/prefix-cached requests in a burst
   finish prefill on step 1 and enter decode immediately, then absorb seconds
   of mixed prefill steps from peer long prefills, blowing up their TPOT while
   their TTFT has seconds of unused headroom.

This module implements opt-in (`VLLM_PREFILL_COHORT_SYNC=1`) top-down
water-filling equalization for bounded warm-cohort prefills (`rem <=
max_cohort_tokens`) with an express age deadline (`max_hold_ms`) so no request
ever starves, cold-prompt isolation (`rem > max_cohort_tokens`), a KV-pressure
safety valve, and optional zero-RPC cross-DP equal-finish pacing (via
`sync_dp_state`) that paces only lighter ranks to finish on the same step as
the busiest rank without ever slowing down the bottleneck rank.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

COHORT_ROW_SIZE = 1
_MAX_QUEUE_SCAN = 64
_LOG_INTERVAL_S = 30.0

_INT_KEYS = frozenset({"max_cohort_tokens", "dp_min_tokens", "cold_decode_cap"})
_FLOAT_KEYS = frozenset({"max_hold_ms", "max_kv_usage"})
_BOOL_KEYS = frozenset({"dp_equalize"})
_ALL_CONFIG_KEYS = _INT_KEYS | _FLOAT_KEYS | _BOOL_KEYS


class CohortCandidate(NamedTuple):
    """Read-only prefill candidate descriptor for cohort equalization."""

    req_id: str
    rem_tokens: int
    age_ms: float
    is_running: bool


@dataclass(frozen=True)
class PrefillCohortConfig:
    """Hyperparameters for equal-completion cohort prefill scheduling."""

    # Maximum remaining uncached tokens to participate in warm-cohort
    # equalization; larger (cold) prompts never block warm peers.
    max_cohort_tokens: int = 16384
    # Age threshold (ms) after which a warm-cohort request enters the express
    # lane and cannot be deferred behind taller peers.
    max_hold_ms: float = 3000.0
    # Pace lighter DP ranks via `sync_dp_state` to finish their warm cohort on
    # the same step as the busiest rank (never slows down the busiest rank).
    dp_equalize: bool = True
    # Minimum per-step prefill budget when cross-DP equalizing (block-aligned).
    dp_min_tokens: int = 64
    # Disable cohort deferral above this KV cache utilization fraction.
    max_kv_usage: float = 0.85
    # Optional per-step cap on cold (>max_cohort_tokens) requests when decodes
    # are active (0 = fall back to scheduler's long_prefill_token_threshold).
    cold_decode_cap: int = 0

    def __post_init__(self) -> None:
        if self.max_cohort_tokens <= 0:
            raise ValueError(
                f"max_cohort_tokens must be > 0, got {self.max_cohort_tokens}."
            )
        if self.max_hold_ms < 0.0 or not math.isfinite(self.max_hold_ms):
            raise ValueError(
                f"max_hold_ms must be finite and >= 0, got {self.max_hold_ms}."
            )
        if self.dp_min_tokens <= 0:
            raise ValueError(f"dp_min_tokens must be > 0, got {self.dp_min_tokens}.")
        if not (0.0 < self.max_kv_usage <= 1.0) or not math.isfinite(self.max_kv_usage):
            raise ValueError(
                f"max_kv_usage must be in (0, 1], got {self.max_kv_usage}."
            )
        if self.cold_decode_cap < 0:
            raise ValueError(
                f"cold_decode_cap must be >= 0, got {self.cold_decode_cap}."
            )


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    text = str(val).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value {val!r} in VLLM_PREFILL_COHORT_CONFIG.")


def parse_prefill_cohort_config(raw: str) -> PrefillCohortConfig:
    """Parse ``VLLM_PREFILL_COHORT_CONFIG`` from ``key=val,...`` or JSON."""
    text = raw.strip()
    if not text:
        return PrefillCohortConfig()

    if text.startswith(("{", "[")):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("VLLM_PREFILL_COHORT_CONFIG JSON must be an object.")
        items: dict[str, Any] = parsed
    else:
        items = {}
        for part in text.split(","):
            entry = part.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(
                    f"Invalid VLLM_PREFILL_COHORT_CONFIG entry {entry!r}; "
                    "expected key=value."
                )
            key, val = entry.split("=", 1)
            items[key.strip()] = val.strip()

    unknown = sorted(set(items) - _ALL_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown VLLM_PREFILL_COHORT_CONFIG keys: {unknown}. "
            f"Supported keys: {sorted(_ALL_CONFIG_KEYS)}."
        )

    kwargs: dict[str, Any] = {}
    for key, val in items.items():
        if key in _BOOL_KEYS:
            kwargs[key] = _parse_bool(val)
        elif key in _FLOAT_KEYS:
            kwargs[key] = float(val)
        else:
            kwargs[key] = int(val)
    return PrefillCohortConfig(**kwargs)


def _align_down(tokens: int, block_size: int) -> int:
    if block_size <= 1 or tokens < block_size:
        return tokens
    return (tokens // block_size) * block_size


def _water_fill_top_down(
    cohort: list[CohortCandidate],
    budget: int,
    block_size: int,
) -> dict[str, int]:
    """Allocate `budget` across `cohort` by shaving tallest columns first.

    Guarantees `sum(alloc.values()) <= budget`, `sum(alloc.values()) > 0`
    whenever `budget > 0` and `cohort` is non-empty, KV block alignment for
    non-finishing chunks when feasible, and exact synchronized final-step
    completion (whenever `total_rem > budget`, every column retains >= 1 token
    so no request enters decode prematurely on the penultimate step).
    """
    if budget <= 0 or not cohort:
        return {c.req_id: 0 for c in cohort}

    total_rem = sum(c.rem_tokens for c in cohort)
    if total_rem <= budget:
        return {c.req_id: c.rem_tokens for c in cohort}

    ordered = sorted(
        cohort,
        key=lambda c: (-c.rem_tokens, not c.is_running, -c.age_ms, c.req_id),
    )

    # Non-finishing cohort step: reserve >= 1 token per request so no column
    # finishes early on the penultimate step and absorbs peer prefill stalls.
    caps = {c.req_id: max(0, c.rem_tokens - 1) for c in cohort}
    max_nonfin = sum(caps.values())
    eff_budget = min(budget, max_nonfin)
    if eff_budget <= 0:
        # Degenerate tiny-budget case (all rem==1 and budget < len(cohort)):
        # guarantee strict forward progress without livelock.
        alloc: dict[str, int] = {c.req_id: 0 for c in cohort}
        used = 0
        for c in ordered:
            if used >= budget:
                break
            take = min(c.rem_tokens, budget - used)
            if take > 0:
                alloc[c.req_id] = take
                used += take
        return alloc

    rems = [c.rem_tokens for c in cohort]
    lo, hi = 1, max(rems)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(r - mid for r in rems if r > mid) >= eff_budget:
            lo = mid
        else:
            hi = mid - 1
    level = lo

    alloc = {c.req_id: 0 for c in cohort}
    used = 0

    for c in ordered:
        want = min(c.rem_tokens - level, caps[c.req_id])
        if want <= 0:
            continue
        if want >= block_size:
            want = _align_down(want, block_size)
        take = min(want, eff_budget - used, caps[c.req_id])
        if take > 0:
            alloc[c.req_id] = take
            used += take
            if used >= eff_budget:
                break

    # Distribute block-alignment slack fairly (one `block_size` per tallest
    # active column per pass) while never completing any column prematurely.
    while used < eff_budget:
        tallest_after = max(c.rem_tokens - alloc[c.req_id] for c in ordered)
        progressed = False
        for c in ordered:
            if used >= eff_budget:
                break
            cur = alloc[c.req_id]
            cap_left = caps[c.req_id] - cur
            if cap_left <= 0:
                continue
            rem_b = eff_budget - used
            if cur == 0 and tallest_after > block_size and c.rem_tokens <= rem_b:
                continue
            step_chunk = block_size if block_size > 1 and rem_b >= block_size else rem_b
            add = min(cap_left, step_chunk)
            if cap_left > add and add >= block_size:
                add = _align_down(add, block_size)
            if add > 0:
                alloc[c.req_id] = cur + add
                used += add
                progressed = True
        if not progressed:
            # Top up remaining sub-block slack without crossing any column's cap.
            for c in ordered:
                if used >= eff_budget:
                    break
                cap_left = caps[c.req_id] - alloc[c.req_id]
                if cap_left <= 0:
                    continue
                add = min(cap_left, eff_budget - used)
                if add > 0:
                    alloc[c.req_id] += add
                    used += add
                    progressed = True
            if not progressed:
                break

    return alloc


def plan_cohort_prefill_limits(
    candidates: Sequence[CohortCandidate],
    *,
    prefill_budget: int,
    free_slots: int,
    block_size: int,
    has_decodes: bool,
    long_prefill_threshold: int,
    kv_usage: float,
    config: PrefillCohortConfig,
    dp_cap: int | None = None,
) -> dict[str, int]:
    """Compute per-request prefill token limits for the current step.

    Returns an empty dict when cohort pacing should stay completely transparent
    (<= 1 active prefill candidate or under KV pressure with no deferral).
    Otherwise returns a mapping `req_id -> token_limit` (0 = defer this step).
    """
    active = [c for c in candidates if c.rem_tokens > 0]
    if prefill_budget <= 0 or not active:
        return {}

    warm = [c for c in active if c.rem_tokens <= config.max_cohort_tokens]
    cold = [c for c in active if c.rem_tokens > config.max_cohort_tokens]

    # Single candidate with no cross-DP cap: completely transparent fast path.
    if len(active) == 1 and dp_cap is None:
        return {}

    # Under KV pressure, bypass deferral so resident prefixes are not held.
    if kv_usage >= config.max_kv_usage:
        return {}

    # Select express (aged) warm requests; bypass DP cap if any request is aged.
    express = [c for c in warm if c.age_ms >= config.max_hold_ms]
    cohort = [c for c in warm if c.age_ms < config.max_hold_ms]

    eff_budget = prefill_budget
    if dp_cap is not None and not express:
        eff_budget = min(eff_budget, dp_cap)
    if eff_budget <= 0:
        return {}

    # Enforce `free_slots` on waiting admissions so we never assign budget to
    # waiting requests that cannot enter `running` on this step.
    def _cap_waiting(
        items: list[CohortCandidate], slots: int
    ) -> tuple[list[CohortCandidate], list[CohortCandidate], int]:
        kept: list[CohortCandidate] = []
        deferred: list[CohortCandidate] = []
        rem_slots = max(0, slots)
        for c in items:
            if c.is_running:
                kept.append(c)
            elif rem_slots > 0:
                kept.append(c)
                rem_slots -= 1
            else:
                deferred.append(c)
        return kept, deferred, rem_slots

    express_ordered = sorted(
        express, key=lambda c: (not c.is_running, c.rem_tokens, -c.age_ms, c.req_id)
    )
    express_kept, express_def, rem_slots = _cap_waiting(express_ordered, free_slots)

    cohort_ordered = sorted(
        cohort, key=lambda c: (-c.rem_tokens, not c.is_running, -c.age_ms, c.req_id)
    )
    cohort_kept, cohort_def, rem_slots = _cap_waiting(cohort_ordered, rem_slots)

    cold_ordered = sorted(cold, key=lambda c: (not c.is_running, -c.age_ms, c.req_id))
    cold_kept, cold_def, _ = _cap_waiting(cold_ordered, rem_slots)

    limits: dict[str, int] = {
        c.req_id: 0 for c in itertools.chain(express_def, cohort_def, cold_def)
    }
    used = 0

    # Lane 1: Express aged warm requests (anti-starvation).
    for c in express_kept:
        rem_b = eff_budget - used
        take = min(c.rem_tokens, rem_b) if rem_b > 0 else 0
        limits[c.req_id] = take
        used += take

    # Lane 2: Warm-cohort top-down water-filling equalization.
    if cohort_kept:
        cohort_alloc = _water_fill_top_down(
            cohort_kept, max(0, eff_budget - used), block_size
        )
        for req_id, take in cohort_alloc.items():
            limits[req_id] = take
            used += take

    # Lane 3: Cold prompts (> max_cohort_tokens). Protect active decodes via
    # `cold_decode_cap` (or `long_prefill_threshold`), while running uncapped
    # on pure cold prefill steps (`has_decodes == False`).
    cold_cap = (config.cold_decode_cap or long_prefill_threshold) if has_decodes else 0
    for c in cold_kept:
        rem_b = prefill_budget - used
        if rem_b <= 0:
            limits[c.req_id] = 0
            continue
        take = min(c.rem_tokens, rem_b)
        if cold_cap > 0:
            take = min(take, cold_cap)
        limits[c.req_id] = take
        used += take

    return limits


class PrefillCohortCoordinator:
    """Scheduler adapter for equal-completion cohort prefill + DP finish sync."""

    def __init__(
        self,
        scheduler: Scheduler,
        *,
        config: PrefillCohortConfig | None = None,
    ) -> None:
        self._scheduler = scheduler
        self.config = config if config is not None else PrefillCohortConfig()
        self.max_budget = max(1, scheduler.max_num_scheduled_tokens)
        self.block_size = max(1, scheduler.block_size)
        self.dp_min_tokens = max(1, min(self.config.dp_min_tokens, self.max_budget))
        self.dp_step_token_cap: int | None = None
        self._bypass_next_step = False
        self._logged_at = time.monotonic()
        self._dp_capped_steps = 0
        self._cohort_steps = 0

    @property
    def uses_dp_sync(self) -> bool:
        return (
            self.config.dp_equalize
            and self._scheduler.parallel_config.data_parallel_size > 1
        )

    def _collect_candidates(
        self,
        *,
        include_waiting: bool,
        now: float,
    ) -> tuple[list[CohortCandidate], int]:
        from vllm.v1.core.sched.interface import PauseState
        from vllm.v1.request import RequestStatus

        sched = self._scheduler
        if sched._pause_state == PauseState.PAUSED_ALL:
            return [], 0

        candidates: list[CohortCandidate] = []
        for req in sched.running:
            if not req.is_prefill_chunk or sched._needs_no_more_steps(req):
                continue
            rem = req.num_tokens - req.num_computed_tokens
            if rem > 0:
                age_ms = max(0.0, (now - req.arrival_time) * 1000.0)
                candidates.append(CohortCandidate(req.request_id, rem, age_ms, True))

        free_slots = max(
            0,
            sched.max_num_active_reqs
            - len(sched.running)
            - sched.num_waiting_for_streaming_input,
        )
        if include_waiting and free_slots > 0:
            if sched._pause_state == PauseState.UNPAUSED:
                queues: Iterable[Request] = itertools.chain(
                    sched.kv_holding_waiting, sched.waiting
                )
            else:
                queues = sched.kv_holding_waiting
            scan_limit = min(max(free_slots * 2, 32), _MAX_QUEUE_SCAN)
            for req in itertools.islice(queues, scan_limit):
                if (
                    req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                    and req.request_id not in sched.finished_recving_kv_req_ids
                ):
                    continue
                if sched._blocked_on_input(req):
                    continue
                if req.num_stale_output_tokens and not req.drop_stale_output:
                    continue
                if sched._will_start_async_kv_load(req):
                    continue
                rem = max(1, sched._get_residual_sjf_tokens(req))
                age_ms = max(0.0, (now - req.arrival_time) * 1000.0)
                candidates.append(CohortCandidate(req.request_id, rem, age_ms, False))

        return candidates, free_slots

    def local_row(self) -> tuple[float]:
        """Single-float read-only warm-cohort backlog for `sync_dp_state`."""
        now = time.time()
        candidates, free_slots = self._collect_candidates(include_waiting=True, now=now)
        max_rem = self.config.max_cohort_tokens
        warm_running = sum(
            c.rem_tokens for c in candidates if c.is_running and c.rem_tokens <= max_rem
        )
        warm_waiting = sorted(
            (
                c.rem_tokens
                for c in candidates
                if not c.is_running and c.rem_tokens <= max_rem
            ),
            reverse=True,
        )[:free_slots]
        return (float(warm_running + sum(warm_waiting)),)

    def on_dp_sync(
        self,
        rows: Sequence[Sequence[float]],
        *,
        idle: bool,
    ) -> None:
        """Compute cross-DP equal-finish step cap (never slows busiest rank)."""
        if idle or not rows:
            self.dp_step_token_cap = None
            self._bypass_next_step = False
            return
        dp_rank = self._scheduler.parallel_config.data_parallel_rank
        num_ranks = len(rows)
        if (
            num_ranks < 2
            or dp_rank < 0
            or dp_rank >= num_ranks
            or any(len(r) != COHORT_ROW_SIZE or not math.isfinite(r[0]) for r in rows)
        ):
            self.dp_step_token_cap = None
            return

        rems = [max(0.0, float(r[0])) for r in rows]
        my_rem = rems[dp_rank]
        max_rem = max(rems)
        if my_rem <= 0.0 or my_rem >= max_rem or max_rem <= float(self.max_budget):
            self.dp_step_token_cap = None
            return

        steps_left = max_rem / float(self.max_budget)
        ideal = my_rem / steps_left
        aligned = _align_down(int(ideal), self.block_size)
        my_rem_int = int(my_rem)
        cap = max(self.dp_min_tokens, aligned)
        if my_rem_int > 1 and cap >= my_rem_int:
            cap = min(cap, my_rem_int - 1)
        if cap >= self.max_budget or cap >= my_rem_int:
            self.dp_step_token_cap = None
            return
        self.dp_step_token_cap = cap
        self._dp_capped_steps += 1

    def plan_step(
        self,
        *,
        prefill_budget: int,
        has_decodes: bool,
        include_waiting: bool,
        long_prefill_threshold: int,
    ) -> tuple[dict[str, int], bool]:
        """Plan per-request cohort token limits for the current scheduler step."""
        dp_cap = None if self._bypass_next_step else self.dp_step_token_cap
        self._bypass_next_step = False

        now = time.time()
        candidates, free_slots = self._collect_candidates(
            include_waiting=include_waiting, now=now
        )
        kv_usage = float(self._scheduler.kv_cache_manager.usage)
        limits = plan_cohort_prefill_limits(
            candidates,
            prefill_budget=prefill_budget,
            free_slots=free_slots,
            block_size=self.block_size,
            has_decodes=has_decodes,
            long_prefill_threshold=long_prefill_threshold,
            kv_usage=kv_usage,
            config=self.config,
            dp_cap=dp_cap,
        )
        was_dp_capped = dp_cap is not None and bool(limits)
        if limits:
            self._cohort_steps += 1
            if self._scheduler.parallel_config.data_parallel_rank == 0:
                self._maybe_log()
        return limits, was_dp_capped

    def on_scheduled(
        self,
        total_num_scheduled_tokens: int,
        *,
        was_dp_capped: bool,
        has_compute_work: bool,
    ) -> None:
        """Livelock guard: bypass DP cap next step if 0 tokens were scheduled."""
        if was_dp_capped and total_num_scheduled_tokens == 0 and has_compute_work:
            self._bypass_next_step = True

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._logged_at < _LOG_INTERVAL_S:
            return
        self._logged_at = now
        from vllm.logger import init_logger

        init_logger(__name__).info(
            "Prefill cohort sync: cohort_steps=%d dp_capped_steps=%d "
            "(max_cohort=%d max_hold=%.0fms dp_eq=%s)",
            self._cohort_steps,
            self._dp_capped_steps,
            self.config.max_cohort_tokens,
            self.config.max_hold_ms,
            self.config.dp_equalize,
        )
        self._cohort_steps = 0
        self._dp_capped_steps = 0
