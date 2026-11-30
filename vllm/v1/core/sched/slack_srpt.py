# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import time
from collections.abc import Callable, Iterable

from vllm.v1.core.sched.residual_sjf import _is_recovering
from vllm.v1.request import Request

SlackSRPTKey = tuple[int, float, float, float, str]

_MIN_PREFILL_TOKENS = 256
_MIN_STEP_DT_S = 1e-3
_DEFAULT_EWMA_ALPHA = 0.2


class PrefillRateEstimator:
    """Online EWMA estimator of saturated prefill token throughput."""

    def __init__(self, alpha: float = _DEFAULT_EWMA_ALPHA) -> None:
        self._alpha = alpha
        self.peak_rate: float | None = None
        self._max_observed_rate: float | None = None

    def record_step(
        self,
        scheduled_prefill_tokens: int,
        step_dt_s: float,
        *,
        token_budget: int = 0,
    ) -> None:
        """Update saturated throughput from a completed prefill step."""
        if (
            scheduled_prefill_tokens < _MIN_PREFILL_TOKENS
            or step_dt_s <= _MIN_STEP_DT_S
        ):
            return
        rate = scheduled_prefill_tokens / step_dt_s
        if scheduled_prefill_tokens >= max(_MIN_PREFILL_TOKENS, token_budget // 2):
            if self.peak_rate is None:
                self.peak_rate = rate
            else:
                clamped = min(5.0 * self.peak_rate, max(0.2 * self.peak_rate, rate))
                self.peak_rate = (
                    1.0 - self._alpha
                ) * self.peak_rate + self._alpha * clamped
        if self._max_observed_rate is None or rate > self._max_observed_rate:
            self._max_observed_rate = rate

    @property
    def total_rate(self) -> float | None:
        return self.peak_rate if self.peak_rate is not None else self._max_observed_rate

    @property
    def initialized(self) -> bool:
        return self.total_rate is not None


def partition_moore_hodgson(
    candidates: Iterable[tuple[Request, int]],
    now: float,
    ttft_slo_s: float,
    rate: float | None,
) -> tuple[
    list[tuple[Request, int]],
    list[tuple[Request, int]],
    list[tuple[Request, int]],
]:
    """Exact O(n log n) Moore-Hodgson partition minimizing tardy prefill count.

    Separates recovering KV-holders first (counting their compute upfront),
    then partitions ordinary requests into maximum-cardinality on-time set A
    and tardy set T against deadline `arrival_time + ttft_slo_s`.
    """
    recovering: list[tuple[Request, int]] = []
    ordinary: list[tuple[Request, int]] = []
    for req, residual in candidates:
        res = max(1, residual)
        if _is_recovering(req):
            recovering.append((req, res))
        else:
            ordinary.append((req, res))

    if rate is None or rate <= 0.0:
        return recovering, ordinary, []

    cum = sum(res / rate for _, res in recovering)
    ordinary.sort(
        key=lambda item: (
            item[0].arrival_time + ttft_slo_s,
            item[1],
            item[0].request_id,
        )
    )
    heap: list[tuple[float, int, Request, int]] = []
    tardy: list[tuple[Request, int]] = []
    for seq, (req, res) in enumerate(ordinary):
        p = res / rate
        heapq.heappush(heap, (-p, seq, req, res))
        cum += p
        if now + cum > req.arrival_time + ttft_slo_s:
            neg_p, _, dropped_req, dropped_res = heapq.heappop(heap)
            cum += neg_p
            tardy.append((dropped_req, dropped_res))

    on_time = [(req, res) for _, _, req, res in heap]
    return recovering, on_time, tardy


def smith_laxity_key(
    request: Request,
    residual: int,
    now: float,
    ttft_slo_s: float,
    rate: float | None,
    *,
    is_tardy: bool = False,
) -> SlackSRPTKey:
    """Continuous WSPT key: recovering (-1) -> Smith-Laxity p*slack (0) -> SRPT (1)."""
    res = float(max(1, residual))
    if _is_recovering(request):
        kv_tier = 0.0 if request.num_computed_tokens > 0 else 1.0
        return (-1, kv_tier, res, request.arrival_time, request.request_id)
    if is_tardy:
        return (1, res, res, request.arrival_time, request.request_id)
    if rate is None or rate <= 0.0:
        return (0, res, res, request.arrival_time, request.request_id)
    p = res / rate
    slack = max(0.0, (request.arrival_time + ttft_slo_s) - now - p)
    return (0, p * slack, p, request.arrival_time, request.request_id)


def rank_requests_moore_hodgson(
    requests: Iterable[Request],
    cost_fn: Callable[[Request], int],
    now: float,
    ttft_slo_s: float,
    rate: float | None,
) -> list[tuple[Request, int, SlackSRPTKey]]:
    """Partition requests via Moore-Hodgson and order by Smith-Laxity / SRPT."""
    candidates = [(req, max(1, cost_fn(req))) for req in requests]
    recovering, on_time, tardy = partition_moore_hodgson(
        candidates, now, ttft_slo_s, rate
    )
    ranked: list[tuple[Request, int, SlackSRPTKey]] = [
        (req, res, smith_laxity_key(req, res, now, ttft_slo_s, rate))
        for req, res in recovering
    ]
    ranked.sort(key=lambda item: item[2])
    on_time_ranked = [
        (req, res, smith_laxity_key(req, res, now, ttft_slo_s, rate))
        for req, res in on_time
    ]
    on_time_ranked.sort(key=lambda item: item[2])
    tardy_ranked = [
        (req, res, smith_laxity_key(req, res, now, ttft_slo_s, rate, is_tardy=True))
        for req, res in tardy
    ]
    tardy_ranked.sort(key=lambda item: item[2])
    ranked.extend(on_time_ranked)
    ranked.extend(tardy_ranked)
    return ranked


def get_slack_srpt_prefill_limits(
    running: list[Request],
    waiting: Iterable[Request],
    residual_tokens_fn: Callable[[Request], int],
    ttft_slo_s: float,
    rate_estimator: PrefillRateEstimator,
    token_budget: int,
    input_budget: int,
    chunk_limit: int,
    free_slots: int,
    draft_slots: int,
    now: float | None = None,
) -> tuple[dict[str, int], bool, dict[str, int]]:
    """Plan work-conserving prefill budgets via joint Moore-Hodgson + Smith-Laxity.

    Returns `(limits, reserved_waiting, step_ranks)` where `step_ranks` aligns
    `SlackSRPTRequestQueue` admission order with the joint partition.
    """
    prefills = [r for r in running if r.is_prefill_chunk]
    waiting_list = list(waiting) if free_slots > 0 else []
    if not prefills and not waiting_list:
        return {}, False, {}

    now = time.time() if now is None else now
    running_ids = {r.request_id for r in prefills}
    ranked = rank_requests_moore_hodgson(
        [*prefills, *waiting_list],
        residual_tokens_fn,
        now,
        ttft_slo_s,
        rate_estimator.total_rate,
    )
    step_ranks = {
        req.request_id: idx
        for idx, (req, _, _) in enumerate(ranked)
        if req.request_id not in running_ids
    }
    limits: dict[str, int] = {r.request_id: 0 for r in prefills}
    reserved_waiting = False

    for req, residual, _ in ranked:
        if token_budget <= 0 or input_budget <= draft_slots:
            break
        is_run = req.request_id in running_ids
        if not is_run and free_slots <= 0:
            continue
        demand = min(residual, chunk_limit) if chunk_limit > 0 else residual
        allotted = max(0, min(demand, token_budget, input_budget - draft_slots))
        if allotted <= 0:
            break
        limits[req.request_id] = allotted
        token_budget -= allotted
        input_budget -= allotted + draft_slots
        if not is_run:
            free_slots -= 1
            reserved_waiting = True

    return limits, reserved_waiting, step_ranks
