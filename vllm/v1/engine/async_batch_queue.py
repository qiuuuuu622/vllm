# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FIFO completion ordering and admission budgets for asynchronous steps."""

from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Flag, auto
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput


class BatchWakeup(Flag):
    NONE = 0
    REQUEST = auto()
    KV_READY = auto()


@dataclass(frozen=True, slots=True)
class QueuedBatch:
    output_future: Future["ModelRunnerOutput"]
    scheduler_output: "SchedulerOutput"
    execution_future: Future[Any]
    uses_compute: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "uses_compute", self.scheduler_output.total_num_scheduled_tokens > 0
        )


class AsyncBatchQueue:
    """Bound compute concurrency while retaining zero-token steps in FIFO order.

    Admission slots let KV-control steps coexist with compute batches. The
    total pending-step bound also applies to empty steps, providing backpressure
    when a worker's control operations have not finished yet.
    """

    def __init__(
        self,
        compute_capacity: int,
        *,
        admission_slots: int = 0,
        wake_on: BatchWakeup = BatchWakeup.NONE,
    ) -> None:
        if compute_capacity < 1 or admission_slots < 0:
            raise ValueError("Batch capacities must be positive/nonnegative")
        self.compute_capacity = compute_capacity
        self.pending_capacity = compute_capacity + admission_slots
        self.wake_on = wake_on
        self._batches: deque[QueuedBatch] = deque()
        self._compute_batches = 0

    def __len__(self) -> int:
        return len(self._batches)

    def __iter__(self) -> Iterator[QueuedBatch]:
        return iter(self._batches)

    @property
    def has_capacity(self) -> bool:
        return (
            self._compute_batches < self.compute_capacity
            and len(self) < self.pending_capacity
        )

    @property
    def oldest(self) -> QueuedBatch:
        return self._batches[0]

    def append(self, batch: QueuedBatch) -> None:
        if not self.has_capacity:
            raise RuntimeError("Asynchronous batch queue is full")
        self._batches.append(batch)
        self._compute_batches += batch.uses_compute

    def pop(self) -> QueuedBatch:
        batch = self._batches.popleft()
        self._compute_batches -= batch.uses_compute
        return batch

    def clear(self) -> None:
        self._batches.clear()
        self._compute_batches = 0
