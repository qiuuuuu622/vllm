# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the Triton specializations live batches reach from warmup launches.

Triton keys a compiled kernel on the 16-byte alignment of each pointer argument
and on the class of each integer argument (1, a multiple of 16, other). Live
batches pass views at offsets that the batch composition decides: a
microbatch's or token shard's rows, the prefill rows behind the decode rows.
A kernel that the warmup steps launched therefore compiles again on the first
live batch that moves such a view onto another alignment.

`TritonLaunchRecorder` records the launches of the warmup steps. `compile()`
then compiles, without launching, every combination of those classes over the
arguments that vary: pointers seen misaligned or as views at an offset into
their storage, and integers seen with more than one value. Ranks that run the
same steps on their own token shards share what varies: the first shard starts
at offset 0, so its rank alone never sees those views move.
"""

import itertools
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
    compile_triton_warmup,
    triton_ptr_range,
)
from vllm.model_executor.warmup.scheduler import (
    estimate_shape_compile_weight,
    get_local_rank_and_world_size,
    schedule_warmup_items_for_rank,
)
from vllm.platforms import current_platform
from vllm.utils.b12x import retain_b12x_triton_kernels

logger = init_logger(__name__)

# Combinations compiled per recorded launch. Beyond it, the varying arguments
# move from their first class one at a time, then all together.
_MAX_COMBINATIONS = 256
_I32_REPS = (1, 16, 2)
_I64_REPS = (1 << 31, (1 << 31) + 1)
_PER_RANK_CACHE_SEGMENT_RE = re.compile(
    r"(?:^|[._-])(?:local_?rank|rank|rk|gpu|tp|dp|ep|pp|worker)[._-]?\d+(?:$|[._-])",
    re.IGNORECASE,
)


class _FloatSentinel:
    def __repr__(self) -> str:
        return "<float>"


_FLOAT = _FloatSentinel()

Launch = tuple[tuple[str, Any], ...]
Varying = dict[str, tuple[Any, ...]]


@dataclass(frozen=True, slots=True)
class _Pointer:
    dtype: torch.dtype
    aligned: bool
    # A view at an offset into its storage, e.g. a microbatch's or shard's rows.
    view: bool = False
    ptr_range: int = 0


def _is_i32(value: int) -> bool:
    return -(1 << 31) <= value < (1 << 31)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _metadata(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        ptr_range = triton_ptr_range(value) if current_platform.is_rocm() else 0
        return _Pointer(
            value.dtype,
            value.data_ptr() % 16 == 0,
            value.storage_offset() != 0,
            ptr_range,
        )
    if isinstance(value, (tuple, list)):
        return tuple(_metadata(item) for item in value)
    return value


def _warmup_value(value: Any) -> Any:
    if isinstance(value, _Pointer):
        return TritonWarmupTensor(
            value.dtype, aligned=value.aligned, ptr_range_bytes=value.ptr_range
        )
    if isinstance(value, tuple):
        return tuple(_warmup_value(item) for item in value)
    return value


def _varying_args(fn: Any, launches: set[Launch]) -> Varying:
    """The specialized arguments the batch composition moves, with the values
    to compile them at: both alignments of a pointer seen misaligned or as a
    view at an offset, every class of an integer seen with more than one value
    (in its observed widths).
    """
    params = {param.name: param for param in fn.params}
    alignments: dict[str, set[bool]] = {}
    ints: dict[str, set[int]] = {}
    for launch in launches:
        for name, value in launch:
            param = params.get(name)
            if param is None or param.is_constexpr or param.do_not_specialize:
                continue
            if isinstance(value, _Pointer):
                if not param.do_not_specialize_on_alignment:
                    seen = alignments.setdefault(name, set())
                    seen.add(value.aligned and not value.view)
            elif _is_int(value):
                ints.setdefault(name, set()).add(value)
    varying: Varying = {
        name: (True, False) for name in sorted(alignments) if False in alignments[name]
    }
    for name in sorted(ints):
        values = ints[name]
        if len(values) > 1:
            widths = {_is_i32(value) for value in values}
            varying[name] = tuple(
                rep
                for is_i32, reps in ((True, _I32_REPS), (False, _I64_REPS))
                if is_i32 in widths
                for rep in reps
            )
    return varying


def _base(launch: Launch, varying: Varying) -> Launch:
    """The launch with its varying arguments and unspecialized floats masked."""

    def mask(name: str, value: Any) -> Any:
        if type(value) is float:
            return _FLOAT
        if name not in varying:
            return value
        if isinstance(value, _Pointer):
            return value.dtype, value.ptr_range
        return int if _is_int(value) else value

    return tuple((name, mask(name, value)) for name, value in launch)


def _combinations(varying: Varying) -> Iterator[dict[str, Any]]:
    names = list(varying)
    if not names:
        return
    total = 1
    for choices in varying.values():
        total *= len(choices)
    if total <= _MAX_COMBINATIONS:
        for values in itertools.product(*(varying[name] for name in names)):
            yield dict(zip(names, values))
        return
    first = {name: choices[0] for name, choices in varying.items()}
    yield first
    for name in names:
        for value in varying[name][1:]:
            yield first | {name: value}
    yield {name: choices[-1] for name, choices in varying.items()}


def _apply(launch: Launch, combination: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for name, value in launch:
        if name in combination:
            if isinstance(value, _Pointer):
                value = _Pointer(
                    value.dtype, combination[name], value.view, value.ptr_range
                )
            elif _is_int(value):
                value = combination[name]
        kwargs[name] = _warmup_value(value)
    return kwargs


def _settle(fns: list[Any], device: Any) -> list[BaseException]:
    """Finish the compiles a parallel pool left pending and drop the failed
    ones, so that no specialization finishes, or fails, at its first launch."""
    from triton.runtime._async_compile import FutureKernel

    failures: list[BaseException] = []
    for fn in fns:
        cache = fn.device_caches[device][0]
        for key, kernel in list(cache.items()):
            if isinstance(kernel, FutureKernel) and kernel.result(True) is None:
                failures.append(kernel.future.exception())
                del cache[key]
    return failures


def _kernel_name(fn: Any) -> str:
    return f"{fn.__module__}.{fn.__qualname__}"


def merge_varying(per_rank: list[dict[str, Varying]]) -> dict[str, Varying]:
    """The union of the varying arguments, and their classes, of each kernel."""
    merged: dict[str, Varying] = {}
    for kernels in per_rank:
        for name, varying in kernels.items():
            args = merged.setdefault(name, {})
            for arg, choices in varying.items():
                args[arg] = tuple(dict.fromkeys(args.get(arg, ()) + choices))
    return merged


def specialization_jobs(
    launches_by_fn: dict[Any, set[Launch]],
    varying_by_name: dict[str, Varying] | None = None,
) -> list[tuple[Any, dict[str, Any]]]:
    """The `(kernel, warmup kwargs)` of every class combination of the varying
    arguments, once per launch that differs elsewhere. `varying_by_name`
    replaces what the launches show vary, per kernel name."""
    jobs: list[tuple[Any, dict[str, Any]]] = []
    for fn, launches in sorted(
        launches_by_fn.items(), key=lambda item: _kernel_name(item[0])
    ):
        varying = (varying_by_name or {}).get(_kernel_name(fn)) or _varying_args(
            fn, launches
        )
        if varying:
            bases = {_base(launch, varying): launch for launch in launches}
            # Canonicalize set-derived base order so rank-sharded compilation
            # partitions identical job lists across processes.
            ordered_launches = [
                launch
                for _, launch in sorted(bases.items(), key=lambda item: repr(item[0]))
            ]
            jobs.extend(
                (fn, _apply(launch, combination))
                for launch in ordered_launches
                for combination in _combinations(varying)
            )
    return jobs


def _resolve_triton_cache_dir() -> str:
    raw = os.environ.get("TRITON_CACHE_DIR")
    if not raw:
        try:
            from triton import knobs

            raw = getattr(getattr(knobs, "cache", None), "dir", None)
        except Exception:
            raw = None
    return raw or "~/.triton/cache"


def _is_shared_triton_cache_dir(cache_dir: str | None = None) -> bool:
    """True when `TRITON_CACHE_DIR` points to a host-shared path rather than a
    per-rank isolated directory."""
    raw = (_resolve_triton_cache_dir() if cache_dir is None else str(cache_dir)).strip()
    if not raw or "{rank}" in raw or "%d" in raw:
        return False
    normalized = os.path.normpath(os.path.expanduser(raw))
    return not any(
        _PER_RANK_CACHE_SEGMENT_RE.search(part)
        for part in normalized.split(os.sep)
        if part
    )


def _job_specialization_key(
    fn: Any, kwargs: dict[str, Any]
) -> tuple[str, tuple[tuple[Any, ...], ...]]:
    """Deterministic cross-process specialization key for deduplicating and
    canonically ordering Triton warmup compile jobs."""
    params = {p.name: p for p in getattr(fn, "params", ())}
    arg_keys: list[tuple[Any, ...]] = []
    for name, val in kwargs.items():
        param = params.get(name)
        if param is not None and not param.is_constexpr:
            if param.do_not_specialize:
                if _is_int(val):
                    arg_keys.append((name, "dns_int", _is_i32(val)))
                elif type(val) is float:
                    arg_keys.append((name, "dns_float"))
                elif isinstance(val, TritonWarmupTensor):
                    arg_keys.append(
                        (name, "dns_ptr", str(val.dtype), val.ptr_range_bytes)
                    )
                else:
                    arg_keys.append((name, "dns_val", repr(val)))
            elif _is_int(val):
                int_cls = 1 if val == 1 else (16 if val % 16 == 0 else 2)
                arg_keys.append((name, "int", _is_i32(val), int_cls))
            elif type(val) is float:
                arg_keys.append((name, "float"))
            elif isinstance(val, TritonWarmupTensor):
                aligned = True if param.do_not_specialize_on_alignment else val.aligned
                arg_keys.append(
                    (name, "ptr", str(val.dtype), aligned, val.ptr_range_bytes)
                )
            else:
                arg_keys.append((name, "val", repr(val)))
        else:
            arg_keys.append((name, "opt", repr(val)))
    return (_kernel_name(fn), tuple(arg_keys))


def _dedupe_and_sort_jobs(
    jobs: list[tuple[Any, dict[str, Any]]],
) -> list[tuple[Any, dict[str, Any]]]:
    """Deduplicate identical Triton specialization classes and sort by a
    deterministic cross-process key."""
    by_key: dict[
        tuple[str, tuple[tuple[Any, ...], ...]], tuple[Any, dict[str, Any]]
    ] = {}
    for fn, kwargs in jobs:
        key = _job_specialization_key(fn, kwargs)
        if key not in by_key:
            by_key[key] = (fn, kwargs)
    return [by_key[k] for k in sorted(by_key)]


def _group_barrier_fn(group: Any) -> Callable[[], None] | None:
    if group is None:
        return None
    cpu_group = getattr(group, "cpu_group", None)
    if cpu_group is not None:
        return lambda: torch.distributed.barrier(group=cpu_group)
    barrier = getattr(group, "barrier", None)
    if callable(barrier):
        return barrier
    return None


def _resolve_local_shard_plan() -> tuple[int, int, Callable[[], None] | None]:
    """Return `(shard_rank, shard_size, barrier_fn)` for co-located ranks that
    share `TRITON_CACHE_DIR` and run identical warmup stages, or `(0, 1, None)`."""
    if not _is_shared_triton_cache_dir():
        return 0, 1, None
    try:
        from vllm.distributed import parallel_state

        try:
            world = parallel_state.get_world_group()
        except AssertionError:
            world = None
        try:
            tp_group = parallel_state.get_tp_group()
        except AssertionError:
            tp_group = None
        try:
            pp_size = parallel_state.get_pp_group().world_size
        except AssertionError:
            pp_size = 1

        group: Any = None
        if tp_group is not None and int(getattr(tp_group, "world_size", 1)) > 1:
            group = tp_group
        elif (
            world is not None
            and pp_size <= 1
            and int(getattr(world, "world_size", 1)) > 1
        ):
            group = world
        if group is None:
            return 0, 1, None

        barrier_fn = _group_barrier_fn(group)
        if barrier_fn is None:
            return 0, 1, None

        node_ranks = parallel_state.get_node_ranks()
        group_ranks = getattr(group, "ranks", None)
        global_rank = getattr(world, "rank", None)
        if node_ranks is not None and group_ranks and global_rank is not None:
            my_node = next((nr for nr in node_ranks if global_rank in nr), None)
            if my_node is None:
                return 0, 1, None
            co_located = sorted(r for r in group_ranks if r in my_node)
            if len(co_located) <= 1 or global_rank not in co_located:
                return 0, 1, None
            return co_located.index(global_rank), len(co_located), barrier_fn

        local_rank, local_world_size = get_local_rank_and_world_size()
        if local_world_size <= 1:
            return 0, 1, None

        group_ws = int(getattr(group, "world_size", 1))
        if group_ranks:
            rig = getattr(group, "rank_in_group", None)
            if rig is None:
                if global_rank is None or global_rank not in group_ranks:
                    return 0, 1, None
                my_global = int(global_rank)
            else:
                my_global = int(group_ranks[int(rig)])
            my_node_id = my_global // local_world_size
            co_located = sorted(
                r for r in group_ranks if (int(r) // local_world_size) == my_node_id
            )
            if len(co_located) <= 1 or my_global not in co_located:
                return 0, 1, None
            return co_located.index(my_global), len(co_located), barrier_fn

        shard_size = min(group_ws, local_world_size)
        if shard_size <= 1:
            return 0, 1, None
        rig = getattr(group, "rank_in_group", None)
        eff_rank = local_rank if rig is None else int(rig)
        return eff_rank % shard_size, shard_size, barrier_fn
    except Exception:
        return 0, 1, None


class TritonLaunchRecorder:
    """Records the Triton JIT launches made inside its context, if enabled."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._launches: dict[Any, set[Launch]] = {}

    def __enter__(self) -> "TritonLaunchRecorder":
        if not self.enabled:
            return self
        from triton.runtime.jit import JITFunction

        self._jit_function = JITFunction
        self._original_run = original_run = JITFunction.run
        recorder = self

        def run(fn, *args, grid, warmup, **kwargs):
            if not warmup:
                recorder._record(fn, args, kwargs)
            return original_run(fn, *args, grid=grid, warmup=warmup, **kwargs)

        JITFunction.run = run
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self.enabled:
            self._jit_function.run = self._original_run

    def _record(self, fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        named = dict(zip(fn.arg_names, args))
        named.update(kwargs)
        try:
            # In call order: Triton keys a compiled kernel on the order of the
            # launch options too (`num_warps`, `launch_pdl`, ...).
            launch = tuple((name, _metadata(value)) for name, value in named.items())
            hash(launch)
        except Exception:
            # Arguments without a hashable or pointer form, e.g. storage-less
            # tensors, leave the launch unrecorded.
            return
        self._launches.setdefault(fn, set()).add(launch)

    def varying(self) -> dict[str, Varying]:
        """The varying arguments of each recorded kernel, by kernel name."""
        return merge_varying(
            [
                {_kernel_name(fn): _varying_args(fn, launches)}
                for fn, launches in self._launches.items()
            ]
        )

    def compile(self, all_gather: Callable[[Any], list[Any]] | None = None) -> int:
        """Compile every class combination of the varying arguments; returns
        the number of specializations compiled. `all_gather` collects an
        object from every rank that ran the same steps."""
        if not self.enabled:
            return 0
        local_varying = self.varying()
        per_rank_varying: list[dict[str, Varying]] | None = None
        if all_gather is not None:
            per_rank_varying = all_gather(local_varying)
            varying = merge_varying(per_rank_varying)
        else:
            varying = local_varying

        shard_rank, shard_size, barrier_fn = _resolve_local_shard_plan()
        raw_jobs = specialization_jobs(self._launches, varying)
        unique_jobs = _dedupe_and_sort_jobs(raw_jobs)
        total_unique = len(unique_jobs)
        if not unique_jobs:
            if shard_size > 1 and barrier_fn is not None:
                barrier_fn()
            return 0

        if shard_size > 1 and barrier_fn is not None:
            # Any kernel recorded by every peer rank is sharded 1/N across
            # local ranks into the shared TRITON_CACHE_DIR; asymmetric rank-only
            # kernels (if any) stay local so nothing is ever skipped.
            universal_kernels = (
                {
                    name
                    for name in varying
                    if all(name in rank_map for rank_map in per_rank_varying)
                }
                if per_rank_varying
                else {_kernel_name(fn) for fn, _ in unique_jobs}
            )
            sharded_pool = [
                job for job in unique_jobs if _kernel_name(job[0]) in universal_kernels
            ]
            local_only = [
                job
                for job in unique_jobs
                if _kernel_name(job[0]) not in universal_kernels
            ]
            jobs = [
                job
                for idx, job in enumerate(sharded_pool)
                if idx % shard_size == shard_rank
            ] + local_only
        else:
            jobs = schedule_warmup_items_for_rank(
                unique_jobs,
                weight_fn=lambda job: estimate_shape_compile_weight(job[1]),
            )

        from triton.runtime.driver import driver

        device = driver.active.get_current_device()
        fns = list(dict.fromkeys(fn for fn, _ in jobs))

        def compiled() -> list[int]:
            return [len(fn.device_caches[device][0]) for fn in fns]

        failures: list[BaseException] = []

        def compile_all() -> None:
            for fn, kwargs in jobs:
                try:
                    fn.run(grid=(1,), warmup=True, **kwargs)
                except Exception as e:
                    failures.append(e)

        start, before = time.perf_counter(), compiled()
        if jobs:
            try:
                compile_triton_warmup(compile_all, len(jobs))
            except Exception as e:
                failures.append(e)
            failures.extend(_settle(fns, device))
            retain_b12x_triton_kernels(fns, device)
        if shard_size > 1 and barrier_fn is not None:
            barrier_fn()
        if failures:
            # E.g. a stride specialized to 1 that the kernel casts: no launch
            # takes such a specialization.
            logger.debug("Rejected Triton specialization: %r", failures[0])
        added = sorted(
            (
                (after - prior, fn.__qualname__)
                for fn, prior, after in zip(fns, before, compiled())
                if after > prior
            ),
            reverse=True,
        )
        num_added = sum(count for count, _ in added)
        shard_desc = (
            f"{len(jobs)}/{total_unique} shard checked on local_rank "
            f"{shard_rank}/{shard_size}"
            if shard_size > 1 and barrier_fn is not None
            else f"{len(jobs)} checked"
        )
        logger.info(
            "Compiled %d Triton specializations of %d warmup-launched kernels "
            "(%s, %d rejected by the kernels) in %.2f s; most: %s",
            num_added,
            len(self._launches),
            shard_desc,
            len(failures),
            time.perf_counter() - start,
            ", ".join(f"{name}={count}" for count, name in added[:8]),
        )
        return num_added
