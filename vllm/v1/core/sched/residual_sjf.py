# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import json
import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from vllm.v1.request import Request, RequestStatus

_ADAPTIVE_AGED_KEYS = frozenset({"max_fraction", "ramp_mult", "starvation_mult"})
_ADAPTIVE_AGED_WAIT_SCAN = 16


@dataclass(frozen=True)
class AdaptiveAgedConfig:
    """Wait-escalating aged-lane budget controls for `residual_sjf`."""

    # Maximum aged-lane budget share at full escalation (leaves 1 - max_fraction
    # for the express lane so short warm turns never hard-stall).
    max_fraction: float = 0.80
    # Wait multiple of `max_wait_ms` at which aged share reaches `max_fraction`.
    ramp_mult: float = 2.0
    # Wait multiple of `max_wait_ms` at which aged lane switches from SRPT to
    # oldest-first FIFO starvation protection (upstream default is 4.0).
    starvation_mult: float = 2.0

    def __post_init__(self) -> None:
        if not (0.0 < self.max_fraction <= 1.0) or not math.isfinite(self.max_fraction):
            raise ValueError(
                f"max_fraction must be in (0, 1], got {self.max_fraction}."
            )
        if self.ramp_mult < 1.0 or not math.isfinite(self.ramp_mult):
            raise ValueError(f"ramp_mult must be >= 1.0, got {self.ramp_mult}.")
        if self.starvation_mult < 1.0 or not math.isfinite(self.starvation_mult):
            raise ValueError(
                f"starvation_mult must be >= 1.0, got {self.starvation_mult}."
            )

    def effective_fraction(
        self,
        base_fraction: float,
        max_aged_wait_s: float,
        max_wait_s: float,
    ) -> float:
        """Linearly ramp aged budget share from `base_fraction` to `max_fraction`."""
        target_max = max(base_fraction, self.max_fraction)
        if target_max <= base_fraction:
            return base_fraction
        if max_wait_s <= 0.0:
            return target_max
        ramp_end = max_wait_s * self.ramp_mult
        if ramp_end <= max_wait_s:
            return target_max if max_aged_wait_s >= max_wait_s else base_fraction
        progress = min(
            1.0,
            max(0.0, (max_aged_wait_s - max_wait_s) / (ramp_end - max_wait_s)),
        )
        return base_fraction + progress * (target_max - base_fraction)


def parse_adaptive_aged_config(raw: str) -> AdaptiveAgedConfig:
    """Parse ``VLLM_D24_SJF_ADAPTIVE_AGED_CONFIG`` from ``key=val,...`` or JSON."""
    text = raw.strip()
    if not text:
        return AdaptiveAgedConfig()

    if text.startswith(("{", "[")):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("VLLM_D24_SJF_ADAPTIVE_AGED_CONFIG JSON must be an object.")
        items: dict[str, Any] = parsed
    else:
        items = {}
        for part in text.split(","):
            entry = part.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(
                    f"Invalid VLLM_D24_SJF_ADAPTIVE_AGED_CONFIG entry {entry!r}; "
                    "expected key=value."
                )
            key, val = entry.split("=", 1)
            items[key.strip()] = val.strip()

    unknown = sorted(set(items) - _ADAPTIVE_AGED_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown VLLM_D24_SJF_ADAPTIVE_AGED_CONFIG keys: {unknown}. "
            f"Supported keys: {sorted(_ADAPTIVE_AGED_KEYS)}."
        )

    return AdaptiveAgedConfig(**{key: float(val) for key, val in items.items()})


def _is_recovering(request: Request) -> bool:
    return request.status != RequestStatus.RUNNING and (
        request.num_preemptions > 0 or request.num_computed_tokens > 0
    )


def residual_sjf_key(
    request: Request,
    cost_fn: Callable[[Request], int],
    now: float,
    max_wait_seconds: float,
) -> tuple[int, int, float, str]:
    """Order requests by recovery, max-wait aging, then residual prefill cost."""
    tier = 0 if _is_recovering(request) else 2
    if now - request.arrival_time >= max_wait_seconds:
        return tier, cost_fn(request), request.arrival_time, request.request_id
    return tier + 1, cost_fn(request), request.arrival_time, request.request_id


def get_prefill_token_limits(
    running: list[Request],
    waiting: Iterable[Request],
    residual_tokens_fn: Callable[[Request], int],
    max_wait_ms: int,
    token_budget: int,
    input_budget: int,
    chunk_limit: int,
    free_slots: int,
    draft_slots: int,
    aged_budget_fraction: float = 0.25,
    is_async_load_fn: Callable[[Request], bool] | None = None,
    max_concurrent_multi_chunk_prefills: int = 2,
    adaptive_aged_config: AdaptiveAgedConfig | None = None,
) -> tuple[dict[str, int], bool, bool]:
    """Share prefill budget across an aged progress lane and an SJF express lane.

    Called after eligible running decodes have claimed their budgets. Recovering
    waiting requests precede ordinary work. When aged prefills exist, a reserved
    fraction of the remaining budget guarantees steady SRPT progress for aged
    requests (upgrading to oldest-first FIFO beyond ``4 * max_wait_ms`` as a
    starvation floor) while the rest serves the SJF express lane (fresh short
    turns and single-chunk finishable resident tails). Waiting requests that
    only start an async external KV load this step do not consume compute
    budget and are flagged via the returned ``has_async_load`` boolean so the
    waiting loop can start their H2D transfers in parallel with full running
    prefills. Unused budget flows between lanes so the step stays
    work-conserving.
    """
    prefills = [r for r in running if r.is_prefill_chunk]
    now = time.time()
    max_wait_seconds = max_wait_ms / 1000
    starvation_mult = (
        adaptive_aged_config.starvation_mult
        if adaptive_aged_config is not None
        else 4.0
    )
    starvation_wait_seconds = starvation_mult * max_wait_seconds
    # Preserve admission phases: KV holders precede ordinary waiting requests.
    # Compare only the head of that stream with resident prefills.
    pending = deque(waiting if free_slots > 0 else ())

    def is_aged(request: Request) -> bool:
        return now - request.arrival_time >= max_wait_seconds

    has_async_load = False
    async_loads_scanned = 0
    max_async_scan = 8

    def skip_leading_async_loads() -> None:
        nonlocal has_async_load, async_loads_scanned
        if is_async_load_fn is None:
            return
        while (
            pending
            and async_loads_scanned < max_async_scan
            and not _is_recovering(pending[0])
            and is_async_load_fn(pending[0])
        ):
            pending.popleft()
            has_async_load = True
            async_loads_scanned += 1

    skip_leading_async_loads()
    if not prefills and not (
        pending and not _is_recovering(pending[0]) and is_aged(pending[0])
    ):
        return {}, False, has_async_load

    limits: dict[str, int] = {r.request_id: 0 for r in prefills}
    aged_waiting_partial: list[Request] = []
    reserved_waiting = False

    def remaining_running_demand(request: Request) -> int:
        granted = limits[request.request_id]
        demand = request.num_tokens - request.num_computed_tokens - granted
        if chunk_limit > 0:
            demand = min(demand, chunk_limit - granted)
        return max(0, demand)

    def waiting_demand(request: Request) -> int:
        demand = max(1, residual_tokens_fn(request))
        return min(demand, chunk_limit) if chunk_limit > 0 else demand

    def remaining_waiting_partial_demand(request: Request) -> int:
        return max(0, waiting_demand(request) - limits.get(request.request_id, 0))

    def grant_running(request: Request, cap: int) -> int:
        nonlocal token_budget, input_budget
        demand = remaining_running_demand(request)
        if demand <= 0 or cap <= 0 or token_budget <= 0:
            return 0
        first_grant = limits[request.request_id] == 0
        eff_input = input_budget - (draft_slots if first_grant else 0)
        allotted = max(0, min(demand, cap, token_budget, eff_input))
        if allotted:
            limits[request.request_id] += allotted
            token_budget -= allotted
            input_budget -= allotted + (draft_slots if first_grant else 0)
        return allotted

    def grant_waiting_partial(request: Request, cap: int) -> int:
        nonlocal token_budget, input_budget
        demand = remaining_waiting_partial_demand(request)
        if demand <= 0 or cap <= 0 or token_budget <= 0 or input_budget <= 0:
            return 0
        allotted = max(0, min(demand, cap, token_budget, input_budget))
        if allotted:
            limits[request.request_id] += allotted
            token_budget -= allotted
            input_budget -= allotted
        return allotted

    def grant_waiting_head(cap: int) -> int:
        nonlocal token_budget, input_budget, free_slots, reserved_waiting
        if not pending or free_slots <= 0 or cap <= 0 or token_budget <= 0:
            return 0
        req = pending[0]
        demand = waiting_demand(req)
        allotted = max(0, min(demand, cap, token_budget, input_budget - draft_slots))
        if allotted:
            pending.popleft()
            free_slots -= 1
            reserved_waiting = True
            limits[req.request_id] = allotted
            token_budget -= allotted
            input_budget -= allotted + draft_slots
            if is_aged(req) and allotted < demand:
                aged_waiting_partial.append(req)
        return allotted

    def sjf_key(request: Request) -> tuple[int, float, str]:
        return residual_tokens_fn(request), request.arrival_time, request.request_id

    def aged_lane_key(request: Request) -> tuple[int, float, float, str]:
        if now - request.arrival_time >= starvation_wait_seconds:
            return (
                0,
                request.arrival_time,
                float(residual_tokens_fn(request)),
                request.request_id,
            )
        return (
            1,
            float(residual_tokens_fn(request)),
            request.arrival_time,
            request.request_id,
        )

    def serve_aged_lane(aged_reqs: list[Request], lane_cap: int) -> None:
        idx = 0
        pidx = 0
        aged_partial = sorted(
            (
                r
                for r in aged_waiting_partial
                if remaining_waiting_partial_demand(r) > 0
            ),
            key=aged_lane_key,
        )
        while lane_cap > 0 and token_budget > 0 and input_budget > 0:
            skip_leading_async_loads()
            while (
                idx < len(aged_reqs) and remaining_running_demand(aged_reqs[idx]) <= 0
            ):
                idx += 1
            while (
                pidx < len(aged_partial)
                and remaining_waiting_partial_demand(aged_partial[pidx]) <= 0
            ):
                pidx += 1
            has_run = idx < len(aged_reqs) and (
                limits[aged_reqs[idx].request_id] > 0 or input_budget > draft_slots
            )
            has_partial = pidx < len(aged_partial)
            has_wait = (
                bool(pending)
                and free_slots > 0
                and input_budget > draft_slots
                and not _is_recovering(pending[0])
                and is_aged(pending[0])
            )
            candidates_aged: list[tuple[tuple[int, float, float, str], str]] = []
            if has_run:
                candidates_aged.append((aged_lane_key(aged_reqs[idx]), "run"))
            if has_partial:
                candidates_aged.append((aged_lane_key(aged_partial[pidx]), "partial"))
            if has_wait:
                candidates_aged.append((aged_lane_key(pending[0]), "wait"))
            if not candidates_aged:
                break
            _, kind = min(candidates_aged, key=lambda item: item[0])
            if kind == "wait":
                allotted = grant_waiting_head(lane_cap)
            elif kind == "partial":
                allotted = grant_waiting_partial(aged_partial[pidx], lane_cap)
                if remaining_waiting_partial_demand(aged_partial[pidx]) <= 0:
                    pidx += 1
            else:
                allotted = grant_running(aged_reqs[idx], lane_cap)
                if remaining_running_demand(aged_reqs[idx]) <= 0:
                    idx += 1
            if not allotted:
                break
            lane_cap -= allotted

    # Phase 0: recovering waiting requests (KV holders / preempted) go first.
    while (
        pending
        and free_slots > 0
        and token_budget > 0
        and input_budget > draft_slots
        and _is_recovering(pending[0])
    ):
        if not grant_waiting_head(token_budget):
            break

    avail = max(0, min(token_budget, input_budget - draft_slots))
    if avail <= 0:
        return limits, reserved_waiting, has_async_load

    single_step_cap = chunk_limit if chunk_limit > 0 else avail
    aged_running = sorted(
        (r for r in prefills if is_aged(r)),
        key=aged_lane_key,
    )

    # Phase 1: aged progress lane guarantees bounded steady progress for old
    # prefills without letting them starve the SJF express lane.
    skip_leading_async_loads()
    has_aged_waiting = (
        bool(pending)
        and free_slots > 0
        and not _is_recovering(pending[0])
        and is_aged(pending[0])
    )
    if aged_running or has_aged_waiting:
        eff_aged_fraction = aged_budget_fraction
        if adaptive_aged_config is not None:
            max_aged_wait = 0.0
            for r in aged_running:
                wait_s = now - r.arrival_time
                if wait_s > max_aged_wait:
                    max_aged_wait = wait_s
            if has_aged_waiting:
                for r in itertools.islice(pending, _ADAPTIVE_AGED_WAIT_SCAN):
                    if _is_recovering(r) or not is_aged(r):
                        continue
                    wait_s = now - r.arrival_time
                    if wait_s > max_aged_wait:
                        max_aged_wait = wait_s
            eff_aged_fraction = adaptive_aged_config.effective_fraction(
                aged_budget_fraction,
                max_aged_wait,
                max_wait_seconds,
            )
        aged_cap = max(1, min(avail, int(avail * eff_aged_fraction)))
        serve_aged_lane(aged_running, aged_cap)

    # Phase 2: SJF express lane serves fresh short prefills and resident tails
    # that can finish within a single chunk/step. Cap concurrent multi-chunk
    # resident prefills so incoming giant cold prompts do not bloat KV/SSM,
    # while single-chunk express requests always pass through immediately.
    # Also scan past aged multi-chunk requests at the head of `pending` (marking
    # their step limit 0 so the waiting loop skips them cleanly) so an unserved
    # aged waiting request cannot HOL-block fresh express turns behind it.
    active_multi_chunk = sum(
        1 for r in prefills if (r.num_tokens - r.num_computed_tokens) > avail
    )
    skipped_aged_waiting: list[Request] = []
    express_running = deque(
        sorted(
            (
                r
                for r in prefills
                if remaining_running_demand(r) > 0
                and (
                    not is_aged(r)
                    or (r.num_tokens - r.num_computed_tokens) <= single_step_cap
                )
            ),
            key=sjf_key,
        )
    )
    while token_budget > 0 and input_budget > draft_slots:
        skip_leading_async_loads()
        while (
            pending
            and not _is_recovering(pending[0])
            and is_aged(pending[0])
            and residual_tokens_fn(pending[0]) > single_step_cap
        ):
            aged_req = pending.popleft()
            skipped_aged_waiting.append(aged_req)
            limits.setdefault(aged_req.request_id, 0)
            skip_leading_async_loads()
        while express_running and remaining_running_demand(express_running[0]) <= 0:
            express_running.popleft()
        has_run = bool(express_running)
        step_avail = min(token_budget, input_budget - draft_slots)
        multi_chunk_cutoff = (
            min(avail, single_step_cap)
            if adaptive_aged_config is not None
            else step_avail
        )
        wait_is_multi_chunk = (
            bool(pending) and residual_tokens_fn(pending[0]) > multi_chunk_cutoff
        )
        has_wait = (
            bool(pending)
            and free_slots > 0
            and not (
                wait_is_multi_chunk
                and max_concurrent_multi_chunk_prefills > 0
                and active_multi_chunk >= max_concurrent_multi_chunk_prefills
            )
        )
        if not has_run and not has_wait:
            break
        if has_wait and (
            not has_run or sjf_key(pending[0]) < sjf_key(express_running[0])
        ):
            if not grant_waiting_head(token_budget):
                break
            if wait_is_multi_chunk:
                active_multi_chunk += 1
        else:
            req = express_running.popleft()
            if not grant_running(req, token_budget):
                break

    # Restore skipped aged waiting requests in original order for Phase 3 overflow.
    for aged_req in reversed(skipped_aged_waiting):
        pending.appendleft(aged_req)

    # Phase 3: work-conserving overflow returns unused express budget to
    # remaining aged prefills, then any remaining waiting requests.
    if token_budget > 0 and input_budget > 0:
        serve_aged_lane(aged_running, token_budget)
        while token_budget > 0 and input_budget > draft_slots and free_slots > 0:
            skip_leading_async_loads()
            if not pending:
                break
            if not grant_waiting_head(token_budget):
                break

    # Drop zero-limit placeholders for waiting requests unless a later waiting
    # request was actually reserved (otherwise the waiting loop does not need
    # to skip past them).
    if not reserved_waiting:
        for aged_req in skipped_aged_waiting:
            if limits.get(aged_req.request_id) == 0:
                del limits[aged_req.request_id]

    return limits, reserved_waiting, has_async_load
