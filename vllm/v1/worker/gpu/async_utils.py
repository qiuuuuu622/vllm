# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import threading
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.utils import raise_if_nan_logits

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.worker import PendingAuxOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch

# Upper bound for polling `event.query()` inside `get_output()` before falling
# back to a blocking `event.synchronize()` (e.g., very long cold prefills).
_ASYNC_OUTPUT_POLL_FALLBACK_S = 1.0


def _yield_cpu() -> None:
    if hasattr(os, "sched_yield"):
        os.sched_yield()
    else:
        time.sleep(0)


def _wait_event(event: torch.Event, poll_sleep_us: int) -> None:
    """Wait for `event` to complete via blocking sync or query-poll loop."""
    if poll_sleep_us < 0:
        event.synchronize()
        return
    if event.query():
        return
    sleep_s = poll_sleep_us * 1e-6 if poll_sleep_us > 0 else 0.0
    monotonic = time.monotonic
    deadline = monotonic() + _ASYNC_OUTPUT_POLL_FALLBACK_S
    while monotonic() < deadline:
        if sleep_s > 0.0:
            remaining = deadline - monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(sleep_s, remaining))
        else:
            _yield_cpu()
        if event.query():
            return
    event.synchronize()


class _PinnedD2HBuffer:
    """Flat contiguous pinned CPU buffer for zero-alloc async D2H copies.

    Always slices a 1D prefix and views it to `src.shape` so even narrowed 2D
    shapes (e.g., adaptive speculative depth K=5 -> K=2) remain C-contiguous
    with zero stride gaps and never trigger CUDA's implicit synchronous staging.
    """

    __slots__ = ("_min_capacity", "_pin_memory", "_cpu", "_np")

    def __init__(self, min_capacity: int = 0, pin_memory: bool = True) -> None:
        self._min_capacity = max(0, int(min_capacity))
        self._pin_memory = pin_memory
        self._cpu: torch.Tensor | None = None
        self._np: np.ndarray | None = None

    def _ensure(
        self, numel: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, np.ndarray]:
        cpu = self._cpu
        if cpu is None or cpu.dtype != dtype or cpu.shape[0] < numel:
            target = max(numel, self._min_capacity, 1)
            capacity = 1 << (target - 1).bit_length()
            cpu = torch.empty(
                capacity,
                dtype=dtype,
                device="cpu",
                pin_memory=self._pin_memory,
            )
            self._cpu = cpu
            self._np = cpu.numpy()
        assert self._np is not None
        return cpu, self._np

    def copy_to_np(self, x: torch.Tensor) -> np.ndarray:
        numel = x.numel()
        if numel == 0:
            empty_dtype = torch.empty(0, dtype=x.dtype, device="cpu").numpy().dtype
            return np.empty(x.shape, dtype=empty_dtype)
        cpu, arr = self._ensure(numel, x.dtype)
        src = x if x.is_contiguous() else x.contiguous()
        dst = cpu[:numel].view(src.shape)
        dst.copy_(src, non_blocking=True)
        return arr[:numel].reshape(src.shape)


class _D2HPoolSlot:
    """One in-flight step's pinned D2H buffers and reusable completion event."""

    __slots__ = (
        "copy_event",
        "sampled_token_ids",
        "num_sampled_tokens",
        "num_drafted_tokens",
        "num_verified_tokens",
        "in_use",
    )

    def __init__(
        self,
        *,
        blocking_event: bool,
        pin_memory: bool,
        max_num_reqs: int,
        max_sampled_cols: int,
    ) -> None:
        self.copy_event = torch.Event(blocking=blocking_event)
        self.sampled_token_ids = _PinnedD2HBuffer(
            min_capacity=max_num_reqs * max(1, max_sampled_cols),
            pin_memory=pin_memory,
        )
        self.num_sampled_tokens = _PinnedD2HBuffer(
            min_capacity=max_num_reqs,
            pin_memory=pin_memory,
        )
        self.num_drafted_tokens = _PinnedD2HBuffer(
            min_capacity=max_num_reqs,
            pin_memory=pin_memory,
        )
        self.num_verified_tokens = _PinnedD2HBuffer(
            min_capacity=max_num_reqs,
            pin_memory=pin_memory,
        )
        self.in_use = False


class AsyncOutputD2HPool:
    """Thread-safe ring pool of pinned D2H staging slots and CUDA events.

    Eliminates per-step `CachingHostAllocator` / `cudaHostAlloc` stalls and
    `cudaEventCreateWithFlags`/`cudaEventDestroy` driver churn in `AsyncOutput`.
    """

    def __init__(
        self,
        ring_size: int = 4,
        *,
        max_num_reqs: int = 0,
        max_sampled_cols: int = 1,
    ) -> None:
        self._lock = threading.Lock()
        self._pin_memory = is_pin_memory_available()
        blocking_event = not envs.VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT
        # Reused across steps on the main worker thread to replace
        # `copy_stream.wait_stream(main_stream)`'s transient event allocation.
        self.handoff_event = torch.Event(enable_timing=False)
        n_slots = max(2, int(ring_size))
        self._slots = [
            _D2HPoolSlot(
                blocking_event=blocking_event,
                pin_memory=self._pin_memory,
                max_num_reqs=max(0, int(max_num_reqs)),
                max_sampled_cols=max(1, int(max_sampled_cols)),
            )
            for _ in range(n_slots)
        ]
        self._cursor = 0

    def acquire(self) -> _D2HPoolSlot | None:
        with self._lock:
            n = len(self._slots)
            for offset in range(n):
                idx = (self._cursor + offset) % n
                slot = self._slots[idx]
                if not slot.in_use:
                    slot.in_use = True
                    self._cursor = (idx + 1) % n
                    return slot
            return None

    def release(self, slot: _D2HPoolSlot) -> None:
        with self._lock:
            slot.in_use = False


@dataclass(frozen=True, slots=True)
class StepTimingSample:
    forward_ms: float
    drafter_ms: float
    num_target_tokens: int
    num_reqs: int
    full_cudagraph: bool
    # Query length of the uniform decode graph the step replayed, if any.
    uniform_token_count: int | None = None


def _timing_event() -> torch.Event:
    return torch.Event(enable_timing=True)


@dataclass(slots=True)
class StepTimingEvents:
    forward_start: torch.Event = field(default_factory=_timing_event)
    forward_end: torch.Event = field(default_factory=_timing_event)
    drafter_start: torch.Event = field(default_factory=_timing_event)
    drafter_end: torch.Event = field(default_factory=_timing_event)


class StepTimingCollector:
    """Times the steps run inside `collect`; record calls no-op outside it.

    Every step gets its own events, so the steps queue back-to-back and the
    block resolves them all behind one sync on the way out.
    """

    def __init__(self):
        self._collecting = False
        self._step: StepTimingEvents | None = None
        self._batch: tuple[bool, int, int, int | None] = (False, 0, 0, None)
        self._timed: list[
            tuple[StepTimingEvents, tuple[bool, int, int, int | None]]
        ] = []

    @contextlib.contextmanager
    def collect(self) -> Generator[list[StepTimingSample]]:
        """Time every step run in this block.

        The yielded list holds one sample per timed step once the block exits;
        it stays empty inside the block, where the timings are still on device.
        """
        samples: list[StepTimingSample] = []
        self._collecting = True
        try:
            yield samples
        finally:
            self._collecting = False
            timed, self._timed, self._step = self._timed, [], None
        if not timed:
            return
        # Same stream, issue order: once the last step is done, so are the rest.
        timed[-1][0].drafter_end.synchronize()
        samples.extend(
            StepTimingSample(
                events.forward_start.elapsed_time(events.forward_end),
                events.drafter_start.elapsed_time(events.drafter_end),
                num_target_tokens,
                num_reqs,
                full_cudagraph,
                uniform_token_count,
            )
            for events, (
                full_cudagraph,
                num_target_tokens,
                num_reqs,
                uniform_token_count,
            ) in timed
        )

    def record_batch(
        self,
        input_batch: "InputBatch",
        full_cudagraph: bool,
        uniform_token_count: int | None = None,
    ) -> None:
        """Costs from different execution modes must not share a cost curve."""
        self._batch = (
            full_cudagraph,
            input_batch.num_tokens,
            input_batch.num_reqs,
            uniform_token_count,
        )

    def forward_start(self) -> None:
        if self._collecting:
            self._step = StepTimingEvents()
            self._step.forward_start.record()

    def forward_end(self) -> None:
        if self._step is not None:
            self._step.forward_end.record()

    def drafter_start(self) -> None:
        if self._step is not None:
            self._step.drafter_start.record()

    def drafter_end(self) -> None:
        """Ends the step: only steps that reach here have a draft cost."""
        if self._step is not None:
            self._step.drafter_end.record()
            self._timed.append((self._step, self._batch))
            self._step = None


class AsyncCacheOnlyOutput(AsyncModelRunnerOutput):
    """Publish a zero-token result only after this rank's KV writes finish."""

    _ready_synced: bool = False

    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        main_stream: torch.Stream,
        take_kv_transfer_results: Callable[[ModelRunnerOutput], None] | None = None,
    ) -> None:
        self.model_runner_output = model_runner_output
        self.take_kv_transfer_results = take_kv_transfer_results
        self._ready_synced = False
        self.ready_event = torch.Event(blocking=True)
        self.ready_event.record(main_stream)

    def is_ready(self) -> bool:
        if self._ready_synced:
            return True
        if self.ready_event.query():
            self._ready_synced = True
            return True
        return False

    def get_output(self) -> ModelRunnerOutput:
        try:
            if not self._ready_synced:
                _wait_event(self.ready_event, envs.VLLM_ASYNC_OUTPUT_POLL_SLEEP_US)
                self._ready_synced = True
        finally:
            if self.take_kv_transfer_results is not None:
                self.take_kv_transfer_results(self.model_runner_output)
        return self.model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


class AsyncOutput(AsyncModelRunnerOutput):
    _copy_synced: bool = False
    _d2h_pool: AsyncOutputD2HPool | None = None
    _d2h_slot: _D2HPoolSlot | None = None

    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampler_output: SamplerOutput,
        num_sampled_tokens: torch.Tensor,
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
        check_ep_fault: bool,
        pending_aux_output: "PendingAuxOutput | None",
        num_drafted_tokens_per_req: torch.Tensor | None = None,
        num_verified_tokens_per_req: torch.Tensor | None = None,
        take_kv_transfer_results: Callable[[ModelRunnerOutput], None] | None = None,
        d2h_pool: AsyncOutputD2HPool | None = None,
    ):
        self.take_kv_transfer_results = take_kv_transfer_results
        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.copy_stream = copy_stream
        self.num_sampled_tokens = num_sampled_tokens
        self.pending_aux_output = pending_aux_output
        self.num_drafted_tokens_per_req = num_drafted_tokens_per_req
        self.num_verified_tokens_per_req = num_verified_tokens_per_req
        self._copy_synced = False
        slot = d2h_pool.acquire() if d2h_pool is not None else None
        self._d2h_pool = d2h_pool if slot is not None else None
        self._d2h_slot = slot
        if slot is not None:
            self.copy_event = slot.copy_event
        else:
            # Blocking (sleep) event by default to avoid busy-polling the driver
            # lock; opt-in non-blocking event removes multi-rank futex wakeup jitter.
            self.copy_event = torch.Event(
                blocking=not envs.VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT
            )
        self._has_fault: torch.Tensor | None = None
        self._has_fault_gpu: torch.Tensor | None = None
        if check_ep_fault:
            # Computed on the main stream: the copy stream only carries copies.
            self._has_fault_gpu = get_ep_all2all_manager().query_fault()

        with stream(copy_stream, main_stream):
            if self._d2h_pool is not None:
                self._d2h_pool.handoff_event.record(main_stream)
                copy_stream.wait_event(self._d2h_pool.handoff_event)
            else:
                copy_stream.wait_stream(main_stream)

            if slot is not None:
                self.sampled_token_ids = slot.sampled_token_ids.copy_to_np(
                    sampler_output.sampled_token_ids
                )
            else:
                self.sampled_token_ids = async_copy_to_np(
                    sampler_output.sampled_token_ids
                )
            self.logprobs_tensors: LogprobsTensors | None = None
            if sampler_output.logprobs_tensors is not None:
                self.logprobs_tensors = (
                    sampler_output.logprobs_tensors.to_cpu_nonblocking()
                )
            self.num_nans: np.ndarray | None = None
            if sampler_output.num_nans is not None:
                self.num_nans = async_copy_to_np(sampler_output.num_nans)
            if slot is not None and self.pending_aux_output is None:
                self.num_sampled_tokens_np = slot.num_sampled_tokens.copy_to_np(
                    num_sampled_tokens
                )
            else:
                self.num_sampled_tokens_np = async_copy_to_np(num_sampled_tokens)
            self.num_drafted_tokens_per_req_np = (
                (
                    slot.num_drafted_tokens.copy_to_np(num_drafted_tokens_per_req)
                    if slot is not None
                    else async_copy_to_np(num_drafted_tokens_per_req)
                )
                if num_drafted_tokens_per_req is not None
                else None
            )
            self.num_verified_tokens_per_req_np = (
                (
                    slot.num_verified_tokens.copy_to_np(num_verified_tokens_per_req)
                    if slot is not None
                    else async_copy_to_np(num_verified_tokens_per_req)
                )
                if num_verified_tokens_per_req is not None
                else None
            )
            self.sampling_mask_tensors: SamplingMaskTensors | None = None
            if sampler_output.sampling_mask_tensors is not None:
                self.sampling_mask_tensors = (
                    sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
                )
            self.prompt_logprobs_dict = {
                k: v.to_cpu_nonblocking() if v is not None else None
                for k, v in self.model_runner_output.prompt_logprobs_dict.items()
            }
            token_id_logprobs = self.model_runner_output.prompt_token_id_logprobs_dict
            self.prompt_token_id_logprobs_dict = {
                k: v.to("cpu", non_blocking=True) for k, v in token_id_logprobs.items()
            }
            if self.pending_aux_output is not None:
                self.pending_aux_output.enqueue_cpu_copy(
                    num_sampled=self.num_sampled_tokens_np,
                    num_rejected=async_copy_to_np(sampler_output.num_rejected),
                )
            if self._has_fault_gpu is not None:
                self._has_fault = self._has_fault_gpu.to("cpu", non_blocking=True)
            self.copy_event.record(copy_stream)

    def wait_for_stream(self, main_stream: torch.Stream) -> None:
        """Delay output readiness until work queued on main_stream completes."""
        self._copy_synced = False
        if self._d2h_pool is not None:
            self._d2h_pool.handoff_event.record(main_stream)
            self.copy_stream.wait_event(self._d2h_pool.handoff_event)
        else:
            self.copy_stream.wait_stream(main_stream)
        self.copy_event.record(self.copy_stream)

    def is_ready(self) -> bool:
        if self._copy_synced:
            return True
        if self.copy_event.query():
            self._copy_synced = True
            return True
        return False

    def _release_d2h_slot(self) -> None:
        # Only return the slot to the ring after the D2H copy event completed,
        # preventing a subsequent step from overwriting memory still targeted
        # by an in-flight GPU DMA if waiting raised an exception.
        if (
            self._copy_synced
            and self._d2h_pool is not None
            and self._d2h_slot is not None
        ):
            self._d2h_pool.release(self._d2h_slot)
            self._d2h_slot = None
            self._d2h_pool = None

    def get_output(self) -> ModelRunnerOutput:
        try:
            try:
                if not self._copy_synced:
                    _wait_event(self.copy_event, envs.VLLM_ASYNC_OUTPUT_POLL_SLEEP_US)
                    self._copy_synced = True
            finally:
                if self.take_kv_transfer_results is not None:
                    # Include transfers that finished while the GPU ran this step.
                    # On failure, they are reported with the step's KV output.
                    self.take_kv_transfer_results(self.model_runner_output)

            # NOTE(woosuk): The following code is to ensure compatibility with
            # the existing model runner.
            # Going forward, we should keep the data structures as NumPy arrays
            # rather than Python lists.
            sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
            num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
            for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
                del token_ids[num_tokens:]
            self.model_runner_output.sampled_token_ids = sampled_token_ids
            if self.num_drafted_tokens_per_req_np is not None:
                assert self.num_verified_tokens_per_req_np is not None
                num_drafted = self.num_drafted_tokens_per_req_np.tolist()
                num_verified = self.num_verified_tokens_per_req_np.tolist()
                self.model_runner_output.num_drafted_tokens_per_req = num_drafted
                self.model_runner_output.num_verified_tokens_per_req = num_verified

            if self.sampling_mask_tensors is not None:
                self.model_runner_output.sampling_masks = (
                    self.sampling_mask_tensors.tolists(self.num_sampled_tokens_np)
                )

            if self.num_nans is not None:
                self.model_runner_output.num_nans_in_logits = dict(
                    zip(self.model_runner_output.req_ids, self.num_nans.tolist())
                )
                if envs.VLLM_RAISE_ON_LOGIT_NANS:
                    raise_if_nan_logits(self.model_runner_output.num_nans_in_logits)

            if self.logprobs_tensors is not None:
                self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
            self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
            self.model_runner_output.prompt_token_id_logprobs_dict = (
                self.prompt_token_id_logprobs_dict
            )
            if self.pending_aux_output is not None:
                self.model_runner_output.aux_output_connector_output = (
                    self.pending_aux_output.process_output()
                )
                self.model_runner_output.aux_dropped_objects = (
                    self.pending_aux_output.take_dropped_objects()
                )

            if self._has_fault is not None and self._has_fault.item():
                mask = get_ep_all2all_manager().query_active_mask()
                raise RuntimeError(
                    "Fault detected in EP all2all communication: "
                    "one or more ranks timed out during dispatch/combine. "
                    f"Mask: {mask.cpu().tolist()}"
                )

            return self.model_runner_output
        finally:
            self._release_d2h_slot()

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


class AsyncPoolingOutput(AsyncModelRunnerOutput):
    _copy_synced: bool = False

    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        pooler_output: PoolerOutput,
        finished_mask: list[bool],
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
    ):
        self.model_runner_output = model_runner_output
        self.pooler_output = pooler_output
        self._copy_synced = False
        # Blocking (sleep) event by default to avoid busy-polling the driver
        # lock; opt-in non-blocking event removes multi-rank futex wakeup jitter.
        self.copy_event = torch.Event(
            blocking=not envs.VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT
        )

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            if isinstance(self.pooler_output, torch.Tensor) and all(finished_mask):
                self.pooler_output_cpu: PoolerOutput = self.pooler_output.to(
                    "cpu", non_blocking=True
                )
            else:
                outputs = (
                    self.pooler_output.unbind()
                    if isinstance(self.pooler_output, torch.Tensor)
                    else self.pooler_output
                )
                self.pooler_output_cpu = [
                    None
                    if output is None or not is_finished
                    else output.to("cpu", non_blocking=True)
                    for output, is_finished in zip(outputs, finished_mask, strict=True)
                ]
            self.copy_event.record(copy_stream)

    def is_ready(self) -> bool:
        if self._copy_synced:
            return True
        if self.copy_event.query():
            self._copy_synced = True
            return True
        return False

    def get_output(self) -> ModelRunnerOutput:
        if isinstance(self.pooler_output_cpu, torch.Tensor):
            pooler_output = list(self.pooler_output_cpu.unbind(dim=0))
        else:
            pooler_output = self.pooler_output_cpu
        if not self._copy_synced:
            _wait_event(self.copy_event, envs.VLLM_ASYNC_OUTPUT_POLL_SLEEP_US)
            self._copy_synced = True
        self.model_runner_output.pooler_output = pooler_output
        return self.model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


def async_copy_to_np(x: torch.Tensor) -> np.ndarray:
    return x.to("cpu", non_blocking=True, copy=True).numpy()


def new_d2h_stream(device: torch.device | int | None = None) -> torch.Stream:
    """Create a stream for non_blocking D2H copies.

    It must only carry copies: compute anything it copies on the producer stream
    first (see `conf_compute_utils.new_external_d2h_stream()`).
    """
    if not current_platform.is_confidential_compute():
        return torch.Stream(device)
    from vllm.v1.conf_compute_utils import new_external_d2h_stream

    return new_external_d2h_stream(device)


@contextlib.contextmanager
def stream(to_stream: torch.Stream, from_stream: torch.Stream):
    """Lightweight accelerator stream context manager which
    avoids current_stream and device lookups.
    """
    try:
        torch.accelerator.set_stream(to_stream)
        yield
    finally:
        torch.accelerator.set_stream(from_stream)
