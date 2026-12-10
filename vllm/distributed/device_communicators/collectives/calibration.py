# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup calibration of the all-reduce cost model, cached on disk.

Every tensor-parallel all-reduce backend is timed on hidden-width messages at
about six log-spaced sizes, at least three per protocol segment: replaying
CUDA graphs over the capture sizes and eagerly up to the token budget. Rank 0's
timings are broadcast so every rank fits, and then routes by, the same model.
The cache key covers whatever changes the timings: the GPU, the group's
ordered PCI placement, NCCL's version and settings, the library versions, the
backends and the probed sizes.
"""

import importlib.metadata
import math
import os
import socket
import statistics
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators.pcie_ipc_envelope import (
    TimerFn,
    broadcast_from_group_rank0,
    load_json_cache,
    make_cache_entry_id,
    make_calibration_input,
    save_json_cache,
    time_cuda_op,
)
from vllm.distributed.parallel_state import (
    GraphCaptureContext,
    GroupCoordinator,
    get_tp_group,
)
from vllm.logger import init_logger

from ..cuda_communicator import CudaCommunicator
from .backend import CollectiveBackend, CollectiveOp, Regime
from .cost_model import MIN_SAMPLES_PER_SEGMENT, AlphaBeta, Sample, fit

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

CACHE_SCHEMA_VERSION = 1
# Largest relative residual a fit may leave at any probe (eps of the bound in
# `cost_model`); a worse fit keeps the tables for its regime.
MAX_FIT_ERROR = 0.1
PROBES = 6
_GRAPH_BURST = 8
_GRAPH_ITERS = 15
_VERSIONED_PACKAGES = ("torch", "flashinfer-python", "b12x", "amd-aiter", "aiter")


def plan_probes(
    candidates: Sequence[int], breakpoints: Sequence[int], count: int = PROBES
) -> list[int]:
    """About `count` log-spaced picks from the sorted `candidates`, at least
    `MIN_SAMPLES_PER_SEGMENT` on each side of every breakpoint they span."""
    if not candidates:
        return []
    lo, hi = candidates[0], candidates[-1]
    edges = [lo, *(b for b in sorted(breakpoints) if lo < b <= hi), hi + 1]
    span = math.log(hi + 1) - math.log(lo)
    picks: set[int] = set()
    for start, end in zip(edges, edges[1:]):
        segment = [c for c in candidates if start <= c < end]
        if len(segment) <= MIN_SAMPLES_PER_SEGMENT:
            picks.update(segment)
            continue
        share = (math.log(end) - math.log(start)) / span
        n = min(len(segment), max(MIN_SAMPLES_PER_SEGMENT, round(count * share)))
        first, last = math.log(segment[0]), math.log(segment[-1])
        for i in range(n):
            target = math.exp(first + (last - first) * i / (n - 1))
            picks.add(min(segment, key=lambda c: abs(math.log(c) - math.log(target))))
    return sorted(picks)


def graph_timer(group: GroupCoordinator) -> TimerFn:
    """Mean per-call CUDA graph replay time in microseconds. The graph is
    captured on a side stream inside `group`'s capture context, as the model
    runner captures, so IPC registration completes before the first replay."""

    def timer(fn: Callable[[], Any], device: torch.device) -> float:
        stream = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(_GRAPH_ITERS)
        ]
        try:
            with group.graph_capture(GraphCaptureContext(stream)):
                for _ in range(3):
                    fn()
                torch.accelerator.synchronize(device)
                with torch.cuda.graph(graph, stream=stream):
                    for _ in range(_GRAPH_BURST):
                        fn()
            with torch.cuda.stream(stream):
                for _ in range(2):
                    graph.replay()
                torch.accelerator.synchronize(device)
                for start, end in events:
                    start.record(stream)
                    graph.replay()
                    end.record(stream)
                torch.accelerator.synchronize(device)
            return statistics.fmean(
                start.elapsed_time(end) * 1000.0 / _GRAPH_BURST for start, end in events
            )
        finally:
            graph.reset()

    return timer


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def fingerprint(comm: CudaCommunicator) -> dict[str, Any]:
    """What the timings depend on besides the probes; collective."""
    # torch's stubs lack the PCI fields both CUDA and ROCm report.
    props: Any = torch.cuda.get_device_properties(comm.device)
    pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
    placements: list[Any] = [None] * comm.world_size
    dist.all_gather_object(placements, (socket.gethostname(), pci), comm.cpu_group)
    nodes: dict[str, int] = {}
    pynccl = comm.pynccl_comm
    return {
        "gpu": props.name,
        "capability": f"{props.major}.{props.minor}",
        "runtime": torch.version.cuda or torch.version.hip,
        "world_size": comm.world_size,
        # Node index and PCI address per rank, in rank order.
        "topology": [f"{nodes.setdefault(h, len(nodes))}/{p}" for h, p in placements],
        "nccl_version": None if pynccl is None else pynccl.nccl_version,
        # Algorithm, protocol, channel, NVLS, cuMem, P2P and network settings.
        "nccl_env": {
            name: value
            for name, value in sorted(os.environ.items())
            if name.startswith(("NCCL_", "RCCL_")) and "DEBUG" not in name
        },
        "packages": {name: _version(name) for name in _VERSIONED_PACKAGES},
    }


def _probe(backend: CollectiveBackend, op: CollectiveOp, inp: torch.Tensor) -> None:
    # A backend that falls back at run time ran nothing worth timing.
    if backend.run(op, inp) is None:
        raise RuntimeError(
            f"All-reduce backend {backend.name} failed a calibration probe of "
            f"{inp.nbytes} bytes"
        )


def measure(
    backends: Sequence[CollectiveBackend],
    op: CollectiveOp,
    plans: dict[str, list[int]],
    width: int,
    buffer: torch.Tensor,
    timer: TimerFn,
) -> dict[str, list[Sample]]:
    """Time each backend at its planned row counts; every rank must call this
    in lockstep."""
    row_bytes = width * buffer.element_size()
    samples: dict[str, list[Sample]] = {}
    for backend in backends:
        timed: list[Sample] = []
        for r in plans.get(backend.name, ()):
            inp = buffer[: r * width].view(r, width)
            elapsed = timer(partial(_probe, backend, op, inp), buffer.device)
            timed.append((r * row_bytes, elapsed))
        if timed:
            samples[backend.name] = timed
    return samples


def plan(
    backends: Sequence[CollectiveBackend],
    op: CollectiveOp,
    regime: Regime,
    rows: Sequence[int],
    width: int,
    buffer: torch.Tensor,
) -> dict[str, list[int]]:
    """Each backend's probe row counts among the `rows` it accepts. Collective:
    `prepare` and some feasibility checks set up workspaces."""
    row_bytes = width * buffer.element_size()
    plans: dict[str, list[int]] = {}
    for backend in backends:
        accepted = []
        for r in rows:
            inp = buffer[: r * width].view(r, width)
            backend.prepare(op, inp)
            if backend.feasible(op, inp, regime):
                accepted.append(r)
        breakpoints = [math.ceil(b / row_bytes) for b in backend.breakpoints(op)]
        if picks := plan_probes(accepted, breakpoints):
            plans[backend.name] = picks
    return plans


def fit_models(
    samples: dict[str, list[Sample]], breakpoints: dict[str, tuple[int, ...]]
) -> tuple[dict[str, AlphaBeta], list[str]]:
    """The fits within `MAX_FIT_ERROR`, and the backends without one."""
    models: dict[str, AlphaBeta] = {}
    failed: list[str] = []
    for name, points in samples.items():
        model = fit(points, breakpoints[name], MAX_FIT_ERROR)
        if model is None:
            failed.append(name)
        else:
            models[name] = model
    return models, failed


def calibrate_all_reduce(worker: "Worker") -> None:
    """Route the tensor-parallel all-reduces by the cost model when
    `CommConfig.all_reduce_selection` asks for it."""
    config = worker.vllm_config
    group = get_tp_group()
    comm = group.device_communicator
    if (
        config.comm_config.all_reduce_selection != "cost_model"
        or group.world_size == 1
        or not isinstance(comm, CudaCommunicator)
    ):
        return
    op = CollectiveOp.ALL_REDUCE
    width = config.model_config.get_hidden_size()
    dtype = config.model_config.dtype
    assert isinstance(dtype, torch.dtype)
    max_rows = config.scheduler_config.max_num_batched_tokens
    eager_rows = sorted({1 << i for i in range(max_rows.bit_length())} | {max_rows})
    capture_rows = sorted(config.compilation_config.cudagraph_capture_sizes or ())
    selector = comm.collectives
    backends = selector.candidates
    rank = group.rank_in_group
    key_base = {
        "schema": CACHE_SCHEMA_VERSION,
        "op": op.value,
        **fingerprint(comm),
        "width": width,
        "dtype": str(dtype),
    }
    ranks = "-".join(str(r) for r in group.ranks)
    cache_file = Path(envs.VLLM_CACHE_ROOT) / "collectives" / f"all_reduce_{ranks}.json"
    share = partial(
        broadcast_from_group_rank0,
        group=group.cpu_group,
        rank=rank,
        world_size=group.world_size,
    )
    buffer = make_calibration_input(max_rows * width, dtype, comm.device, rank=rank)
    eager_timer: TimerFn = time_cuda_op
    for regime, rows, timer in (
        (Regime(graph=True, sm_contended=False), capture_rows, None),
        (Regime(graph=False, sm_contended=False), eager_rows, eager_timer),
    ):
        if not rows:
            continue
        # Rank 0's plan keeps every rank's collectives in lockstep.
        plans = share(plan(backends, op, regime, rows, width, buffer))
        key = {**key_base, "regime": str(regime), "plans": plans}
        entry_id = make_cache_entry_id("all_reduce", key)
        cache = load_json_cache(cache_file) if rank == 0 else {}
        samples = share(cache.get(entry_id, {}).get("samples"))
        if samples is None:
            timing = timer or graph_timer(group)
            samples = share(measure(backends, op, plans, width, buffer, timing))
            if rank == 0:
                cache[entry_id] = {"key": key, "samples": samples}
                save_json_cache(cache_file, cache)
        models, failed = fit_models(
            samples, {b.name: b.breakpoints(op) for b in backends}
        )
        if failed:
            logger.warning(
                "All-reduce cost model for group '%s' (%s) not used: the fits "
                "of %s miss by more than %.0f%%; the tables keep routing.",
                comm.unique_name,
                regime,
                failed,
                MAX_FIT_ERROR * 100,
            )
            continue
        summary = selector.use_cost_model(op, regime, models)
        logger.info(
            "All-reduce cost model of '%s' (%s): %s.", comm.unique_name, regime, summary
        )
