# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from contextlib import contextmanager
from typing import Any

import torch

from vllm import forward_context
from vllm.forward_context import ForwardContext
from vllm.utils.torch_utils import current_stream

_TORCH_IS_CAPTURING = torch.cuda.is_current_stream_capturing


def _is_current_stream_capturing() -> bool:
    fn = torch.cuda.is_current_stream_capturing
    # Capture needs an initialized device; probing without one raises on hosts
    # without a driver.
    if torch.cuda.is_initialized() or fn is not _TORCH_IS_CAPTURING:
        return bool(fn())
    return False


def _record_stream_on_tensors(obj: Any, stream: Any) -> None:
    """Inform the caching allocator that `stream` reads comm-stream outputs."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda and isinstance(stream, torch.cuda.Stream):
            obj.record_stream(stream)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _record_stream_on_tensors(item, stream)


_THREAD_ID_TO_CONTEXT: dict = {}
# Here we hardcode the number of microbatches to 2 for default.
_NUM_UBATCHES: int = 2
_SCHEDULE: str | None = None
_CURRENT_CONTEXTS: list["UBatchContext | None"] = []


class UBatchContext:
    """Context manager for micro-batching synchronization using threading events."""

    def __init__(
        self,
        id: int,
        comm_stream: torch.cuda.Stream,
        compute_stream: torch.cuda.Stream,
        forward_context: ForwardContext,
        ready_barrier: threading.Barrier,
        cpu_wait_event: threading.Event,
        cpu_signal_event: threading.Event,
        gpu_comm_done_event: torch.Event,
        gpu_compute_done_event: torch.Event,
        schedule: str | None = "default",
        token_offset: int = 0,
        serialize_comm: bool = False,
        green_ctx_active: bool = False,
    ):
        self.id = id
        self.comm_stream = comm_stream
        self.compute_stream = compute_stream
        self.forward_context: ForwardContext | None = forward_context
        self.ready_barrier = ready_barrier
        self.cpu_wait_event = cpu_wait_event
        self.cpu_signal_event = cpu_signal_event
        self.current_stream = compute_stream
        self.gpu_comm_done_event = gpu_comm_done_event
        self.gpu_compute_done_event = gpu_compute_done_event
        self.gpu_inline_comm_in_event = torch.Event()
        self.gpu_inline_comm_out_event = torch.Event()
        self.schedule = schedule
        self.token_offset = token_offset
        self.serialize_comm = serialize_comm
        self.green_ctx_active = green_ctx_active
        self.recv_hook = None
        # `dbo_handoff_slot` state: None outside a slot, else whether the
        # slot's hand-off was taken.
        self.handoff_taken: bool | None = None
        # Times this microbatch has yielded to its peer (`dbo_yield_count`).
        self.num_yields = 0
        # Whether this microbatch has queued work onto `comm_stream`.
        self.comm_stream_used = False

    def __enter__(self):
        global _CURRENT_CONTEXTS, _THREAD_ID_TO_CONTEXT
        _THREAD_ID_TO_CONTEXT[threading.get_ident()] = self.id
        _CURRENT_CONTEXTS[self.id] = self
        # _NUM_UBATCHES is set in make_ubatch_contexts
        self.ready_barrier.wait()

        self.cpu_wait_event.wait()
        self.cpu_wait_event.clear()
        self._restore_context()
        # Assume we want to start on the compute stream
        self.update_stream(self.compute_stream)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _CURRENT_CONTEXTS, _THREAD_ID_TO_CONTEXT
        _CURRENT_CONTEXTS[self.id] = None
        del _THREAD_ID_TO_CONTEXT[threading.get_ident()]
        self.maybe_run_recv_hook()
        self.cpu_signal_event.set()
        self.cpu_wait_event.clear()
        return False

    def _restore_context(self):
        forward_context._forward_context = self.forward_context

    def update_stream(self, stream):
        self.current_stream = stream
        if current_stream() != self.current_stream:
            torch.cuda.set_stream(self.current_stream)

    def _signal_comm_done(self):
        self.gpu_comm_done_event.record(self.comm_stream)

    def _signal_compute_done(self):
        self.gpu_compute_done_event.record(self.compute_stream)

    def _wait_compute_done(self):
        self.comm_stream.wait_event(self.gpu_compute_done_event)

    def _wait_comm_done(self):
        self.compute_stream.wait_event(self.gpu_comm_done_event)

    def _cpu_yield(self):
        # It is critical for correctness that only one thread is running
        # at a time. These asserts just make sure that this is the only
        # thread running before waking the other one up and going to sleep
        assert current_stream() == self.current_stream
        assert not self.cpu_wait_event.is_set()
        # Resume under the context this microbatch has installed: part of its
        # forward may run under one of its own (a sub-batch's, see
        # override_forward_context).
        self.forward_context = forward_context._forward_context
        self.num_yields += 1

        self.cpu_signal_event.set()
        self.cpu_wait_event.wait()
        self.cpu_wait_event.clear()
        self._restore_context()

    def switch_to_comm(self):
        self.comm_stream_used = True
        self.update_stream(self.comm_stream)

    def switch_to_compute(self):
        self.update_stream(self.compute_stream)

    def switch_to_comm_sync(self, schedule: str | None = None):
        """With `schedule`, a no-op unless that schedule is running."""
        if schedule is not None and schedule != self.schedule:
            return
        self.comm_stream_used = True
        self._signal_compute_done()
        self.update_stream(self.comm_stream)
        self._wait_compute_done()

    def switch_to_compute_sync(self):
        self._signal_comm_done()
        self.update_stream(self.compute_stream)
        self._wait_comm_done()

    def maybe_run_recv_hook(self):
        if self.recv_hook is not None:
            self.recv_hook()
            self.recv_hook = None

    def yield_(self):
        self.current_stream = current_stream()
        self._cpu_yield()
        self.update_stream(self.current_stream)

    def yield_and_switch_from_compute_to_comm(self):
        assert current_stream() == self.compute_stream
        self.comm_stream_used = True
        self._signal_compute_done()
        self._cpu_yield()
        assert self.current_stream == self.compute_stream
        self.update_stream(self.comm_stream)
        self._wait_compute_done()

    def yield_and_switch_from_comm_to_compute(self, schedule: str | None = None):
        """With `schedule`, a no-op unless that schedule is running."""
        if schedule is not None and schedule != self.schedule:
            return
        assert current_stream() == self.comm_stream
        self._signal_comm_done()
        self._cpu_yield()
        assert self.current_stream == self.comm_stream
        self.update_stream(self.compute_stream)
        self._wait_comm_done()


def _current_ubatch_context_or_none() -> UBatchContext | None:
    ctx_idx = _THREAD_ID_TO_CONTEXT.get(threading.get_ident())
    if ctx_idx is None:
        return None
    return _CURRENT_CONTEXTS[ctx_idx]


def dbo_enabled(schedule: str | None = None) -> bool:
    """With `schedule`, whether that schedule is running on this thread."""
    return _current_ubatch_context_or_none() is not None and schedule in (
        None,
        _SCHEDULE,
    )


def dbo_current_ubatch_id() -> int:
    return _THREAD_ID_TO_CONTEXT.get(threading.get_ident(), 0)


def dbo_current_ubatch_token_offset() -> int:
    """Row offset of the calling ubatch inside the parent batch.

    Returns 0 when no DBO context is active on this thread.
    """
    ctx = _current_ubatch_context_or_none()
    return 0 if ctx is None else ctx.token_offset


def dbo_token_rows(tensor: torch.Tensor) -> torch.Tensor:
    """The calling microbatch's rows of a step-sized buffer indexed by token.

    A buffer one layer writes and later layers read outlives the all-reduces
    where microbatches hand off, so each microbatch keeps its rows at its
    tokens' offset in the step's batch. The whole buffer without DBO.
    """
    return tensor[dbo_current_ubatch_token_offset() :]


def _register_ubatch_function(func):
    def wrapper(*args, **kwargs):
        ctx = _current_ubatch_context_or_none()
        if ctx is not None:
            func(ctx, *args, **kwargs)

    return wrapper


dbo_maybe_run_recv_hook = _register_ubatch_function(UBatchContext.maybe_run_recv_hook)
dbo_yield = _register_ubatch_function(UBatchContext.yield_)
dbo_yield_and_switch_from_compute_to_comm = _register_ubatch_function(
    UBatchContext.yield_and_switch_from_compute_to_comm
)
dbo_yield_and_switch_from_comm_to_compute = _register_ubatch_function(
    UBatchContext.yield_and_switch_from_comm_to_compute
)
dbo_switch_to_comm = _register_ubatch_function(UBatchContext.switch_to_comm)
dbo_switch_to_compute = _register_ubatch_function(UBatchContext.switch_to_compute)
dbo_switch_to_comm_sync = _register_ubatch_function(UBatchContext.switch_to_comm_sync)
dbo_switch_to_compute_sync = _register_ubatch_function(
    UBatchContext.switch_to_compute_sync
)


def dbo_yield_count() -> int:
    """Times the calling microbatch has yielded to its peer; 0 without DBO.

    Data a microbatch writes to a buffer both microbatches share (the
    workspace under all-reduce-overlap) stays valid only until its next
    yield: the peer may overwrite it meanwhile.
    """
    ctx = _current_ubatch_context_or_none()
    return 0 if ctx is None else ctx.num_yields


def _current_ubatch_context() -> UBatchContext:
    return _CURRENT_CONTEXTS[_THREAD_ID_TO_CONTEXT[threading.get_ident()]]


def dbo_wait_comm_stream() -> None:
    """Make the calling microbatch's compute stream wait for every collective
    queued on the comm stream so far, its peer's included; no-op without DBO
    or when no microbatch has used the comm stream (e.g. NIC-driven RDMA)."""
    ctx = _current_ubatch_context_or_none()
    if ctx is None:
        return
    if not any(
        c is not None and getattr(c, "comm_stream_used", True)
        for c in _CURRENT_CONTEXTS
    ):
        return
    ctx.compute_stream.wait_stream(ctx.comm_stream)


def dbo_should_serialize_comm(schedule: str = "all-reduce-overlap") -> bool:
    """Whether all collectives under `schedule` must execute on the shared DBO
    comm stream to keep a shared-bus interconnect mutually exclusive across
    peer microbatches (`I(u_0) ∩ I(u_1) = ∅`)."""
    if not dbo_enabled(schedule):
        return False
    ctx = _current_ubatch_context_or_none()
    return ctx is not None and bool(getattr(ctx, "serialize_comm", False))


def dbo_in_handoff_slot(schedule: str = "all-reduce-overlap") -> bool:
    """Whether the calling microbatch is currently inside a `dbo_handoff_slot`."""
    if not dbo_enabled(schedule):
        return False
    ctx = _current_ubatch_context_or_none()
    return ctx is not None and ctx.handoff_taken is not None


def dbo_serialize_on_comm_stream(
    collective,
    *args,
    schedule: str = "all-reduce-overlap",
    allow_slot_handoff: bool = False,
    **kwargs,
):
    """Run `collective` on the shared DBO comm stream without breaking lockstep.

    Enforces interconnect mutual exclusion across peer microbatches on
    shared-bus topologies (e.g. PCIe without NVLink):
    - Runs inline outside `schedule`, during graph capture, or when already on
      `comm_stream` (re-entrant).
    - Inside an active `dbo_handoff_slot` on `compute_stream` (when
      `allow_slot_handoff=True`), delegates to `dbo_comm_handoff` so the first
      collective in the slot yields to the peer microbatch.
    - Otherwise brackets `collective` on `comm_stream` with monotonic
      caller->comm and comm->caller events without CPU yielding.
    """
    if _is_current_stream_capturing() or not dbo_enabled(schedule):
        return collective(*args, **kwargs)
    ctx = _current_ubatch_context()
    caller_stream = current_stream()
    if caller_stream == ctx.comm_stream:
        return collective(*args, **kwargs)
    if (
        allow_slot_handoff
        and ctx.handoff_taken is not None
        and caller_stream == ctx.compute_stream
    ):
        return dbo_comm_handoff(collective, *args, schedule=schedule, **kwargs)
    ctx.comm_stream_used = True
    ctx.gpu_inline_comm_in_event.record(caller_stream)
    ctx.comm_stream.wait_event(ctx.gpu_inline_comm_in_event)
    torch.cuda.set_stream(ctx.comm_stream)
    try:
        output = collective(*args, **kwargs)
    finally:
        torch.cuda.set_stream(caller_stream)
    ctx.gpu_inline_comm_out_event.record(ctx.comm_stream)
    caller_stream.wait_event(ctx.gpu_inline_comm_out_event)
    _record_stream_on_tensors(output, caller_stream)
    return output


def dbo_comm_handoff(collective, *args, schedule: str = "all-reduce-overlap", **kwargs):
    """Run `collective` on the DBO comm stream while the other microbatch computes.

    The comm stream first waits on the compute stream, so the collective sees
    every earlier write of its inputs and runs after every earlier read of the
    blocks its output reuses; the compute stream waits for it before this
    microbatch resumes. Inputs must stay referenced until this returns. Runs
    inline outside `schedule` and during graph capture. Inside a
    `dbo_handoff_slot` whose hand-off was taken, it runs on the comm stream
    without yielding.
    """
    if _is_current_stream_capturing() or not dbo_enabled(schedule):
        return collective(*args, **kwargs)
    ctx = _current_ubatch_context()
    ctx.switch_to_comm_sync(schedule)
    output = collective(*args, **kwargs)
    _resume_compute(ctx, schedule)
    return output


def _resume_compute(ctx: UBatchContext, schedule: str) -> None:
    """End a hand-off begun on the comm stream: yield to the peer, or just
    wait for the comm stream inside a `dbo_handoff_slot` whose hand-off was
    taken."""
    if ctx.handoff_taken:
        ctx.switch_to_compute_sync()
        return
    ctx.yield_and_switch_from_comm_to_compute(schedule)
    if ctx.handoff_taken is False:
        ctx.handoff_taken = True


dbo_resume_compute = _register_ubatch_function(_resume_compute)


@contextmanager
def dbo_handoff_slot(enabled: bool = True, schedule: str = "all-reduce-overlap"):
    """Make each microbatch take exactly one `dbo_comm_handoff` inside the block.

    Microbatches yield to each other in lockstep, so they must take the same
    hand-offs; a microbatch with one more ends waiting for a peer that has
    finished. Code whose collectives depend on the microbatch's data (planned
    chunks, optional paths) runs inside a slot: its first collective is handed
    off, later ones stay on the comm stream without yielding, and a microbatch
    that ran none takes an empty hand-off when the block ends.
    """
    if not enabled or _is_current_stream_capturing() or not dbo_enabled(schedule):
        yield
        return
    ctx = _current_ubatch_context()
    assert ctx.handoff_taken is None, "DBO hand-off slots do not nest"
    ctx.handoff_taken = False
    try:
        yield
    finally:
        taken, ctx.handoff_taken = ctx.handoff_taken, None
    if not taken:
        dbo_comm_handoff(_no_collective, schedule=schedule)


def _no_collective() -> None:
    return None


def dbo_register_recv_hook(recv_hook):
    ctx = _current_ubatch_context_or_none()
    if ctx is not None:
        next_ctx = _CURRENT_CONTEXTS[(ctx.id + 1) % _NUM_UBATCHES]
        if next_ctx is not None:
            next_ctx.recv_hook = recv_hook


def dbo_get_previous_event(func, *args, **kwargs):
    ctx = _current_ubatch_context_or_none()
    if ctx is not None:
        # execute callable on the ubatch compute stream to record/wait events there
        with torch.cuda.stream(ctx.compute_stream):
            return func(*args, **kwargs)


def make_ubatch_contexts(
    num_micro_batches: int,
    compute_stream: torch.cuda.Stream,
    comm_stream: torch.cuda.Stream,
    forward_contexts: list[ForwardContext],
    ready_barrier: threading.Barrier,
    schedule: str | None = "default",
    token_offsets: list[int] | None = None,
    serialize_comm: bool = False,
    green_ctx_active: bool = False,
) -> list[UBatchContext]:
    global _NUM_UBATCHES, _CURRENT_CONTEXTS, _SCHEDULE
    assert num_micro_batches > 1, "num_micro_batches must be greater than 1"

    _NUM_UBATCHES = num_micro_batches
    _SCHEDULE = schedule
    # Ensure the global context list is large enough
    if len(_CURRENT_CONTEXTS) < num_micro_batches:
        _CURRENT_CONTEXTS.extend([None] * (num_micro_batches - len(_CURRENT_CONTEXTS)))

    """
    Create a context manager for micro-batching synchronization.
    """
    cpu_events = [threading.Event() for _ in range(num_micro_batches)]
    gpu_comm_done_events = [torch.Event() for _ in range(num_micro_batches)]
    gpu_compute_done_events = [torch.Event() for _ in range(num_micro_batches)]

    ctxs = []
    for i in range(num_micro_batches):
        ctx = UBatchContext(
            id=i,
            compute_stream=compute_stream,
            comm_stream=comm_stream,
            forward_context=forward_contexts[i],
            ready_barrier=ready_barrier,
            cpu_wait_event=cpu_events[i],
            cpu_signal_event=cpu_events[(i + 1) % num_micro_batches],
            gpu_comm_done_event=gpu_comm_done_events[i],
            gpu_compute_done_event=gpu_compute_done_events[i],
            schedule=schedule,
            token_offset=token_offsets[i] if token_offsets else 0,
            serialize_comm=serialize_comm,
            green_ctx_active=green_ctx_active,
        )
        ctxs.append(ctx)

    return ctxs


def dbo_comm_stream_priority() -> int:
    """Above compute: comm kernels then take SMs as compute CTAs retire, and on
    ROCm comm and compute stay off one serializing hardware queue."""
    return -1


def dbo_has_comm_stream() -> bool:
    """Whether the active DBO microbatch owns a distinct comm CUDA stream."""
    ctx = _current_ubatch_context_or_none()
    return (
        ctx is not None
        and ctx.comm_stream is not None
        and ctx.comm_stream != ctx.compute_stream
    )


def dbo_green_ctx_active() -> bool:
    """Whether the calling microbatch is actively executing on a hardware-
    partitioned Green Context ``(comm_stream, compute_stream)`` pair."""
    ctx = _current_ubatch_context_or_none()
    return ctx is not None and ctx.green_ctx_active


def dbo_green_ctx_streams(
    device: torch.device | int | None = None,
) -> tuple[torch.cuda.Stream, torch.cuda.Stream] | None:
    """Return hardware-partitioned ``(comm_stream, compute_stream)`` if active.

    Exposes the cached CUDA Green Context stream pair created for DBO so
    single-batch overlapped pipelines (e.g. 2-wave expert-partitioned decode)
    can reuse the same SM partition without duplicating contexts. Returns
    ``None`` inside a DBO step whose execution window intentionally stays on
    full-SM streams (e.g. non-overlapping CUDA graph capture).
    """
    ctx = _current_ubatch_context_or_none()
    if ctx is not None and not ctx.green_ctx_active:
        return None
    from vllm.utils.cuda_green_ctx import get_comm_compute_green_ctx

    green_ctx = get_comm_compute_green_ctx(device)
    return green_ctx.stream_pair if green_ctx is not None else None
