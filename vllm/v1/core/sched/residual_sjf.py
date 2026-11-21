# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections import deque
from collections.abc import Callable, Iterable

from vllm.v1.request import Request, RequestStatus


def residual_sjf_key(
    request: Request,
    cost_fn: Callable[[Request], int],
    now: float,
    max_wait_seconds: float,
) -> tuple[int, int, float, str]:
    """Order requests by recovery, max-wait aging, then residual prefill cost."""
    if request.status != RequestStatus.RUNNING and (
        request.num_preemptions > 0 or request.num_computed_tokens > 0
    ):
        return 0, 0, request.arrival_time, request.request_id
    if now - request.arrival_time >= max_wait_seconds:
        return 1, 0, request.arrival_time, request.request_id
    return 2, cost_fn(request), request.arrival_time, request.request_id


def get_prefill_token_limits(
    running: list[Request],
    waiting: Iterable[Request],
    cost_fn: Callable[[Request], int],
    residual_tokens_fn: Callable[[Request], int],
    max_wait_ms: int,
    token_budget: int,
    input_budget: int,
    chunk_limit: int,
    free_slots: int,
    draft_slots: int,
) -> tuple[dict[str, int], bool]:
    """Share prefill budget at chunk boundaries while keeping resident KV.

    Called after eligible running decodes have claimed their budgets. Requests
    are ranked by residual blocks, and a waiting request reserves its residual
    tokens: rounding the reservation up to a block would hold back up to a block
    of budget per request with large blocks. Normal admission still checks KV
    availability. The boolean signals that budget was reserved for waiting
    requests so a failed admission triggers a resident-only retry on the next
    step.
    """
    prefills = [r for r in running if r.is_prefill_chunk]
    if not prefills:
        return {}, False

    now = time.time()
    max_wait_seconds = max_wait_ms / 1000

    def key(request: Request) -> tuple[int, int, float, str]:
        return residual_sjf_key(request, cost_fn, now, max_wait_seconds)

    prefills.sort(key=key)
    running_prefills = deque(prefills)
    # Preserve admission phases: KV holders precede ordinary waiting requests.
    # Compare only the head of that stream with the next resident prefill.
    pending = deque(waiting if free_slots > 0 else ())
    limits: dict[str, int] = {}
    reserved_waiting = False
    while running_prefills or pending:
        if pending and (
            not running_prefills or key(pending[0]) < key(running_prefills[0])
        ):
            request = pending.popleft()
        else:
            request = running_prefills.popleft()
        is_running = request.status == RequestStatus.RUNNING
        if not is_running and free_slots <= 0:
            continue
        demand = (
            request.num_tokens - request.num_computed_tokens
            if is_running
            else max(1, residual_tokens_fn(request))
        )
        if chunk_limit > 0:
            demand = min(demand, chunk_limit)
        allotted = max(0, min(demand, token_budget, input_budget - draft_slots))
        if is_running:
            limits[request.request_id] = allotted
        elif allotted:
            free_slots -= 1
            reserved_waiting = True
        token_budget -= allotted
        input_budget -= allotted + (draft_slots if allotted else 0)
    return limits, reserved_waiting
