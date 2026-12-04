# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from enum import Enum
from typing import Generic, TypeVar

from vllm.v1.core.sched.residual_sjf import residual_sjf_key
from vllm.v1.core.sched.slack_srpt import (
    PrefillRateEstimator,
    SlackSRPTKey,
    rank_requests_moore_hodgson,
)
from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request

_KeyT = TypeVar("_KeyT", tuple[int, int, float, str], SlackSRPTKey)


class SchedulingPolicy(Enum):
    """Enum for scheduling policies."""

    FCFS = "fcfs"
    PRIORITY = "priority"
    RESIDUAL_SJF = "residual_sjf"
    SLACK_SRPT = "slack_srpt"


class RequestQueue(ABC):
    """Abstract base class for request queues."""

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to the policy."""
        pass

    @abstractmethod
    def pop_request(self) -> Request:
        """Pop a request from the queue according to the policy."""
        pass

    @abstractmethod
    def peek_request(self) -> Request:
        """Peek at the request at the front of the queue without removing it."""
        pass

    @abstractmethod
    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        pass

    @abstractmethod
    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue."""
        pass

    @abstractmethod
    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        pass

    @abstractmethod
    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        pass

    @abstractmethod
    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Get number of requests in queue."""
        pass

    @abstractmethod
    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to the policy."""
        pass


class FCFSRequestQueue(deque[Request], RequestQueue):
    """A first-come-first-served queue that supports deque operations."""

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to FCFS policy."""
        self.append(request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to FCFS policy."""
        return self.popleft()

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self:
            raise IndexError("peek from an empty queue")
        return self[0]

    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        self.appendleft(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue.

        Note: The requests will be prepended in reverse order of their
        appearance in the `requests` queue.
        """
        self.extendleft(requests)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self.remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = set(requests)
        filtered_requests = [req for req in self if req not in requests_to_remove]
        # deque does not support in-place filtering, so we need to clear
        # and extend
        self.clear()
        self.extend(filtered_requests)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return len(self) > 0

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return super().__len__()

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to FCFS policy."""
        return super().__iter__()


class PriorityRequestQueue(RequestQueue):
    """A priority queue that supports heap operations.

    Respects the ordering defined in the Request class, where
    requests with a smaller value of `priority` are processed first.
    If multiple requests have the same priority, the one with the earlier
    `arrival_time` is processed first.
    """

    def __init__(self) -> None:
        self._heap: list[Request] = []

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy."""
        heapq.heappush(self._heap, request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to priority policy."""
        if not self._heap:
            raise IndexError("pop from empty heap")
        return heapq.heappop(self._heap)

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0]

    def prepend_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by (priority, arrival_time)."""
        self.add_request(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Add all requests from another queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by (priority, arrival_time)."""
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self._heap.remove(request)
        heapq.heapify(self._heap)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = requests if isinstance(requests, set) else set(requests)
        self._heap = [r for r in self._heap if r not in requests_to_remove]
        heapq.heapify(self._heap)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return bool(self._heap)

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to priority policy."""
        heap_copy = self._heap[:]
        while heap_copy:
            yield heapq.heappop(heap_copy)


class _DynamicKeyRequestQueue(RequestQueue, Generic[_KeyT]):
    """Request queue that re-ranks entries dynamically on every peek/iteration."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._requests: list[Request] = []
        self._clock = time.time if clock is None else clock
        self._selected_request: Request | None = None

    @abstractmethod
    def _rank_requests(self, now: float) -> list[tuple[Request, _KeyT]]:
        pass

    def get_best_request(self, now: float | None = None) -> tuple[Request, _KeyT]:
        """Return the best current request without changing queue state."""
        if not self._requests:
            raise IndexError("peek from an empty queue")
        now = self._clock() if now is None else now
        return min(self._rank_requests(now), key=lambda item: item[1])

    def _clear_selection(self) -> None:
        self._selected_request = None

    def add_request(self, request: Request) -> None:
        self._clear_selection()
        self._requests.append(request)

    def pop_request(self) -> Request:
        if not self._requests:
            raise IndexError("pop from an empty queue")
        request = self._selected_request
        if request is None:
            request, _ = self.get_best_request()
        self._requests.remove(request)
        self._clear_selection()
        return request

    def peek_request(self) -> Request:
        # Re-rank on every peek, since aging, slack, and cache hits change
        # between steps; the next pop returns the request peeked last.
        self._selected_request, _ = self.get_best_request()
        return self._selected_request

    def prepend_request(self, request: Request) -> None:
        self._clear_selection()
        self._requests.insert(0, request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        self._clear_selection()
        for request in requests:
            self._requests.insert(0, request)

    def remove_request(self, request: Request) -> None:
        self._requests.remove(request)
        if self._selected_request is request:
            self._clear_selection()

    def remove_requests(self, requests: Iterable[Request]) -> None:
        requests_to_remove = requests if isinstance(requests, set) else set(requests)
        self._requests = [
            request for request in self._requests if request not in requests_to_remove
        ]
        if self._selected_request in requests_to_remove:
            self._clear_selection()

    def __bool__(self) -> bool:
        return bool(self._requests)

    def __len__(self) -> int:
        return len(self._requests)

    def __iter__(self) -> Iterator[Request]:
        now = self._clock()
        return iter(
            request
            for request, _ in sorted(self._rank_requests(now), key=lambda item: item[1])
        )


class ResidualSJFRequestQueue(_DynamicKeyRequestQueue[tuple[int, int, float, str]]):
    """A dynamic queue ordered by local prefill work and bounded aging."""

    def __init__(
        self,
        residual_cost_fn: Callable[[Request], int],
        max_wait_ms: int,
        clock: Callable[[], float] | None = None,
    ) -> None:
        super().__init__(clock=clock)
        self._residual_cost_fn = residual_cost_fn
        self._max_wait_seconds = max_wait_ms / 1000

    def _rank_requests(
        self, now: float
    ) -> list[tuple[Request, tuple[int, int, float, str]]]:
        return [
            (
                request,
                residual_sjf_key(
                    request, self._residual_cost_fn, now, self._max_wait_seconds
                ),
            )
            for request in self._requests
        ]


class SlackSRPTRequestQueue(_DynamicKeyRequestQueue[SlackSRPTKey]):
    """A dynamic queue ordered by Moore-Hodgson + Smith-Laxity."""

    def __init__(
        self,
        residual_cost_fn: Callable[[Request], int],
        ttft_slo_s: float,
        rate_estimator: PrefillRateEstimator,
        step_ranks: dict[str, int] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        super().__init__(clock=clock)
        self._residual_cost_fn = residual_cost_fn
        self._ttft_slo_s = ttft_slo_s
        self._rate_estimator = rate_estimator
        self._step_ranks = step_ranks

    def _rank_requests(self, now: float) -> list[tuple[Request, SlackSRPTKey]]:
        if self._step_ranks:
            step_ranks = self._step_ranks
            return [
                (
                    req,
                    (
                        0,
                        float(rank),
                        0.0,
                        req.arrival_time,
                        req.request_id,
                    )
                    if (rank := step_ranks.get(req.request_id)) is not None
                    else (
                        1,
                        0.0,
                        float(max(1, self._residual_cost_fn(req))),
                        req.arrival_time,
                        req.request_id,
                    ),
                )
                for req in self._requests
            ]
        return [
            (req, key)
            for req, _, key in rank_requests_moore_hodgson(
                self._requests,
                self._residual_cost_fn,
                now,
                self._ttft_slo_s,
                self._rate_estimator.total_rate,
            )
        ]


class TalliedRequestQueue(RequestQueue):
    """A queue that reports the requests entering and leaving it to a tally."""

    def __init__(self, queue: RequestQueue, tally: QueuedWorkloadTally) -> None:
        self._queue = queue
        self._tally = tally

    def add_request(self, request: Request) -> None:
        self._queue.add_request(request)
        self._tally.add(self, request)

    def pop_request(self) -> Request:
        request = self._queue.pop_request()
        self._tally.discard(self, request)
        return request

    def peek_request(self) -> Request:
        return self._queue.peek_request()

    def prepend_request(self, request: Request) -> None:
        self._queue.prepend_request(request)
        self._tally.add(self, request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        requests = list(requests)
        self._queue.prepend_requests(requests)
        for request in requests:
            self._tally.add(self, request)

    def remove_request(self, request: Request) -> None:
        self._queue.remove_request(request)
        self._tally.discard(self, request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        requests = set(requests)
        self._queue.remove_requests(requests)
        for request in requests:
            self._tally.discard(self, request)

    def __bool__(self) -> bool:
        return bool(self._queue)

    def __len__(self) -> int:
        return len(self._queue)

    def __iter__(self) -> Iterator[Request]:
        return iter(self._queue)


def create_request_queue(
    policy: SchedulingPolicy,
    tally: QueuedWorkloadTally | None = None,
    *,
    residual_cost_fn: Callable[[Request], int] | None = None,
    residual_sjf_max_wait_ms: int = 10_000,
    ttft_slo_s: float = 30.0,
    rate_estimator: PrefillRateEstimator | None = None,
    step_ranks: dict[str, int] | None = None,
) -> RequestQueue:
    """Create request queue based on scheduling policy.

    With a tally, the queue reports the requests entering and leaving it.
    """
    queue: RequestQueue
    if policy == SchedulingPolicy.PRIORITY:
        queue = PriorityRequestQueue()
    elif policy == SchedulingPolicy.FCFS:
        queue = FCFSRequestQueue()
    elif policy == SchedulingPolicy.RESIDUAL_SJF:
        if residual_cost_fn is None:
            raise ValueError("residual_sjf requires residual_cost_fn.")
        queue = ResidualSJFRequestQueue(
            residual_cost_fn=residual_cost_fn,
            max_wait_ms=residual_sjf_max_wait_ms,
        )
    elif policy == SchedulingPolicy.SLACK_SRPT:
        if residual_cost_fn is None or rate_estimator is None:
            raise ValueError("slack_srpt requires residual_cost_fn and rate_estimator.")
        queue = SlackSRPTRequestQueue(
            residual_cost_fn=residual_cost_fn,
            ttft_slo_s=ttft_slo_s,
            rate_estimator=rate_estimator,
            step_ranks=step_ranks,
        )
    else:
        raise ValueError(f"Unknown scheduling policy: {policy}")
    return queue if tally is None else TalliedRequestQueue(queue, tally)
