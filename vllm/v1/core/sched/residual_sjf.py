# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections import deque
from collections.abc import Callable, Iterable

from vllm.v1.request import Request, RequestStatus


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
) -> tuple[dict[str, int], bool]:
    """Share prefill budget across an aged progress lane and an SJF express lane.

    Called after eligible running decodes have claimed their budgets. Recovering
    waiting requests precede ordinary work. When aged prefills exist, a reserved
    fraction of the remaining budget guarantees steady SRPT progress for aged
    requests while the rest serves the SJF express lane (fresh short turns
    and single-chunk finishable resident tails). Unused budget flows between
    lanes so the step stays work-conserving.
    """
    prefills = [r for r in running if r.is_prefill_chunk]
    now = time.time()
    max_wait_seconds = max_wait_ms / 1000
    # Preserve admission phases: KV holders precede ordinary waiting requests.
    # Compare only the head of that stream with resident prefills.
    pending = deque(waiting if free_slots > 0 else ())

    def is_aged(request: Request) -> bool:
        return now - request.arrival_time >= max_wait_seconds

    if not prefills and not (
        pending and not _is_recovering(pending[0]) and is_aged(pending[0])
    ):
        return {}, False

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

    def serve_aged_lane(aged_reqs: list[Request], lane_cap: int) -> None:
        idx = 0
        pidx = 0
        aged_partial = sorted(
            (
                r
                for r in aged_waiting_partial
                if remaining_waiting_partial_demand(r) > 0
            ),
            key=sjf_key,
        )
        while lane_cap > 0 and token_budget > 0 and input_budget > 0:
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
            candidates_aged: list[tuple[tuple[int, float, str], str]] = []
            if has_run:
                candidates_aged.append((sjf_key(aged_reqs[idx]), "run"))
            if has_partial:
                candidates_aged.append((sjf_key(aged_partial[pidx]), "partial"))
            if has_wait:
                candidates_aged.append((sjf_key(pending[0]), "wait"))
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
        return limits, reserved_waiting

    single_step_cap = chunk_limit if chunk_limit > 0 else avail
    aged_running = sorted(
        (r for r in prefills if is_aged(r)),
        key=sjf_key,
    )

    # Phase 1: aged progress lane guarantees bounded steady progress for old
    # prefills without letting them starve the SJF express lane.
    has_aged_waiting = (
        bool(pending)
        and free_slots > 0
        and not _is_recovering(pending[0])
        and is_aged(pending[0])
    )
    if aged_running or has_aged_waiting:
        aged_cap = max(1, min(avail, int(avail * aged_budget_fraction)))
        serve_aged_lane(aged_running, aged_cap)

    # Phase 2: SJF express lane serves fresh short prefills and resident tails
    # that can finish within a single chunk/step.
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
        while express_running and remaining_running_demand(express_running[0]) <= 0:
            express_running.popleft()
        has_run = bool(express_running)
        has_wait = (
            bool(pending)
            and free_slots > 0
            and (
                not is_aged(pending[0])
                or residual_tokens_fn(pending[0]) <= single_step_cap
            )
        )
        if not has_run and not has_wait:
            break
        if has_wait and (
            not has_run or sjf_key(pending[0]) < sjf_key(express_running[0])
        ):
            if not grant_waiting_head(token_budget):
                break
        else:
            req = express_running.popleft()
            if not grant_running(req, token_budget):
                break

    # Phase 3: work-conserving overflow returns unused express budget to
    # remaining aged prefills, then any remaining waiting requests.
    if token_budget > 0 and input_budget > 0:
        serve_aged_lane(aged_running, token_budget)
        while (
            pending
            and free_slots > 0
            and token_budget > 0
            and input_budget > draft_slots
        ):
            if not grant_waiting_head(token_budget):
                break

    return limits, reserved_waiting
