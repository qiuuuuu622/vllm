# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One host mapping backing a rank's CPU KV caches."""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.host_memory import exclude_from_core_dump, huge_page_bytes
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    _MADV_POPULATE_WRITE,
    _get_populate_write_fn,
    _libc_madvise,
    _madvise_populate_write,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

HUGEPAGE_SIZES = {"2MB": 2 << 20, "1GB": 1 << 30}
DEFAULT_CPU_CAPACITY_BYTES = 8 * (1024**3)

_MAP_HUGETLB = 0x40000
_MAP_HUGE_SHIFT = 26

# Thresholds for automatic THP advise, multi-threaded page pre-faulting,
# and early background worker pre-allocation.
THP_AUTO_MIN_BYTES = 64 << 20
PARALLEL_POPULATE_MIN_BYTES = 64 << 20
PREALLOC_MIN_BYTES = 64 << 20
MAX_HOST_OFFLOAD_THREADS = 16


def resolve_host_offload_threads(local_world_size: int = 1) -> int:
    """Compute bounded per-worker thread count for host page-faulting and pinning."""
    cores = 0
    if hasattr(os, "sched_getaffinity"):
        try:
            cores = len(os.sched_getaffinity(0))
        except OSError:
            cores = 0
    if cores <= 0:
        cores = os.cpu_count() or 4
    workers = max(1, int(local_world_size))
    return min(MAX_HOST_OFFLOAD_THREADS, max(2, cores // workers))


def parse_hugepage_size(value: object) -> int | None:
    """Parse `cpu_hugepage_block_size`; `None` or `"none"` disables it."""
    key = str(value or "none").upper()
    if key == "NONE":
        return None
    if key not in HUGEPAGE_SIZES:
        raise ValueError(
            f"Unsupported cpu_hugepage_block_size {value!r}; "
            f"expected one of {sorted(HUGEPAGE_SIZES)} or none"
        )
    return HUGEPAGE_SIZES[key]


def _should_advise_thp(nbytes: int, hugepage_size: int | None) -> bool:
    if hugepage_size is not None:
        return False
    thp_env = os.environ.get("THP_MEM_ALLOC_ENABLE")
    if thp_env == "1":
        return True
    if thp_env == "0":
        return False
    return sys.platform == "linux" and nbytes >= THP_AUTO_MIN_BYTES


def _populate_shards(
    nbytes: int,
    num_threads: int,
    shard_align: int,
) -> list[tuple[int, int]]:
    chunk = max(shard_align, round_up(cdiv(nbytes, num_threads), shard_align))
    return [(offset, min(chunk, nbytes - offset)) for offset in range(0, nbytes, chunk)]


def _populate_host_buffer(
    buf: mmap.mmap,
    base_addr: int,
    nbytes: int,
    hugepage_size: int | None,
    num_threads: int,
) -> None:
    """Pre-fault `[0, nbytes)` across `num_threads` workers when above threshold."""
    page_size = hugepage_size or mmap.PAGESIZE
    if num_threads <= 1 or nbytes < PARALLEL_POPULATE_MIN_BYTES:
        populate = (
            _madvise_populate_write if hugepage_size else _get_populate_write_fn(buf)
        )
        populate(buf, 0, nbytes)
        return

    shard_align = hugepage_size or max(page_size, huge_page_bytes())
    shards = _populate_shards(nbytes, num_threads, shard_align)
    if len(shards) <= 1:
        populate = (
            _madvise_populate_write if hugepage_size else _get_populate_write_fn(buf)
        )
        populate(buf, 0, nbytes)
        return

    madvise_fn = _libc_madvise()
    # Probe the first page to distinguish kernel support from EFAULT/ENOMEM.
    if madvise_fn(base_addr, page_size, _MADV_POPULATE_WRITE) != 0:
        err = ctypes.get_errno()
        if err == errno.EINVAL and not hugepage_size:
            logger.warning(
                "MADV_POPULATE_WRITE is not supported; falling back to parallel "
                "per-page writes for mmap pre-population."
            )
            arr = np.frombuffer(buf, dtype=np.uint8)

            def _touch_shard(span: tuple[int, int]) -> None:
                offset, length = span
                arr[offset : offset + length : mmap.PAGESIZE] |= 0

            with ThreadPoolExecutor(
                max_workers=min(num_threads, len(shards)),
                thread_name_prefix="kv-offload-touch",
            ) as pool:
                for fut in [pool.submit(_touch_shard, s) for s in shards]:
                    fut.result()
            return
        # Delegate through _madvise_populate_write for consistent EFAULT diagnostics.
        _madvise_populate_write(buf, 0, page_size)
        return

    def _fault_shard(span: tuple[int, int]) -> int:
        offset, length = span
        if madvise_fn(base_addr + offset, length, _MADV_POPULATE_WRITE) == 0:
            return 0
        return ctypes.get_errno() or errno.EFAULT

    with ThreadPoolExecutor(
        max_workers=min(num_threads, len(shards)),
        thread_name_prefix="kv-offload-populate",
    ) as pool:
        futures = [pool.submit(_fault_shard, s) for s in shards]
        wait(futures)
        for fut in futures:
            err = fut.result()
            if err != 0:
                if err == errno.EFAULT:
                    # Trigger the enriched SHM/memory diagnostic.
                    _madvise_populate_write(buf, 0, nbytes)
                raise OSError(err, os.strerror(err))


def alloc_host_buffer(
    nbytes: int,
    hugepage_size: int | None = None,
    *,
    num_threads: int | None = None,
) -> torch.Tensor:
    """Map and populate an int8 CPU tensor of whole backing pages.

    HugeTLB pages never fall back to ordinary pages.
    """
    page_size = hugepage_size or mmap.PAGESIZE
    nbytes = round_up(max(nbytes, 1), page_size)
    kind = f"{page_size >> 20} MiB HugeTLB" if hugepage_size else "ordinary"
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    if hugepage_size:
        flags |= _MAP_HUGETLB | (hugepage_size.bit_length() - 1) << _MAP_HUGE_SHIFT
    try:
        buf = mmap.mmap(-1, nbytes, flags=flags)
    except OSError as e:
        raise RuntimeError(
            f"Cannot map {nbytes / 2**30:.2f} GiB of {kind} pages: {e}. "
            "Reserve the pages on the host and request them for the container."
        ) from e
    # Keep pinned pages out of fork() children.
    buf.madvise(mmap.MADV_DONTFORK)
    exclude_from_core_dump(buf)
    if _should_advise_thp(nbytes, hugepage_size):
        madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", None)
        if madv_hugepage is not None:
            try:
                buf.madvise(madv_hugepage)
            except OSError as e:
                logger.warning("MADV_HUGEPAGE failed: %s", e)

    tensor = torch.frombuffer(buf, dtype=torch.int8)
    threads = (
        resolve_host_offload_threads() if num_threads is None else max(1, num_threads)
    )
    try:
        # A pool or cgroup shortfall fails here instead of as SIGBUS or an
        # OOM kill while serving.
        _populate_host_buffer(
            buf,
            tensor.data_ptr(),
            nbytes,
            hugepage_size,
            threads,
        )
    except OSError as e:
        raise RuntimeError(
            f"Cannot populate {nbytes / 2**30:.2f} GiB of {kind} pages: "
            f"{e}. The container's memory or hugetlb limit is too small."
        ) from e
    return tensor


@dataclass(frozen=True, slots=True)
class HostBufferPreallocSpec:
    capacity_bytes: int
    num_threads: int


def extract_simple_cpu_offload_prealloc_spec(
    vllm_config: VllmConfig | None,
    *,
    min_prealloc_bytes: int = PREALLOC_MIN_BYTES,
) -> HostBufferPreallocSpec | None:
    """Resolve background CPU offload buffer pre-allocation spec from `vllm_config`."""
    if vllm_config is None:
        return None
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None or not getattr(
        cache_config, "enable_prefix_caching", False
    ):
        return None
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    if ktc is None:
        return None

    connector_name = getattr(ktc, "kv_connector", None)
    raw_extra = getattr(ktc, "kv_connector_extra_config", None) or {}
    candidates: list[dict] = []
    if connector_name == "SimpleCPUOffloadConnector":
        candidates.append(raw_extra)
    elif connector_name == "MultiConnector":
        for child in raw_extra.get("connectors", []) or []:
            if (
                isinstance(child, dict)
                and child.get("kv_connector") == "SimpleCPUOffloadConnector"
            ):
                candidates.append(child.get("kv_connector_extra_config") or {})

    if len(candidates) != 1:
        return None
    extra_config = candidates[0]

    if str(extra_config.get("kv_offload_backend", "cpu")) != "cpu":
        return None
    # Explicit num_cpu_blocks sizing depends on post-KV-layout bytes_per_block.
    if extra_config.get("num_cpu_blocks") is not None:
        return None
    try:
        hugepage_size = parse_hugepage_size(extra_config.get("cpu_hugepage_block_size"))
    except ValueError:
        return None
    # HugeTLB pools reserve exact page counts; wait until exact layer bytes exist.
    if hugepage_size is not None:
        return None

    parallel_config = getattr(vllm_config, "parallel_config", None)
    world_size = max(1, int(getattr(parallel_config, "world_size", 1)))
    local_world_size = max(
        1, int(getattr(parallel_config, "local_world_size", world_size))
    )
    try:
        cpu_capacity_bytes = int(
            extra_config.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES)
        )
        cpu_capacity_per_rank = (
            int(extra_config["cpu_bytes_to_use_per_rank"])
            if "cpu_bytes_to_use_per_rank" in extra_config
            else cpu_capacity_bytes // world_size
        )
    except (TypeError, ValueError):
        return None

    if cpu_capacity_per_rank < max(1, min_prealloc_bytes):
        return None
    return HostBufferPreallocSpec(
        capacity_bytes=round_up(cpu_capacity_per_rank, mmap.PAGESIZE),
        num_threads=resolve_host_offload_threads(local_world_size),
    )


class HostBufferPreallocator:
    """Background anonymous mmap + page pre-fault arena overlapping GPU startup."""

    def __init__(self, spec: HostBufferPreallocSpec) -> None:
        self.spec = spec
        self._future: Future[torch.Tensor] = Future()
        self._cursor = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name="vllm-cpu-offload-prealloc",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            buf = alloc_host_buffer(
                self.spec.capacity_bytes,
                None,
                num_threads=self.spec.num_threads,
            )
        except BaseException as exc:
            self._future.set_exception(exc)
            return
        self._future.set_result(buf)

    @property
    def future(self) -> Future[torch.Tensor]:
        return self._future

    def take_slice(self, nbytes: int) -> tuple[torch.Tensor | None, bool]:
        """Carve a page-aligned slice of `nbytes` from the preallocated arena.

        Returns `(slice_or_none, exhausted)`. Re-raises background allocation errors.
        """
        aligned = round_up(max(nbytes, 1), mmap.PAGESIZE)
        buf = self._future.result()
        with self._lock:
            if self._cursor + aligned > buf.nbytes:
                return None, self._cursor == 0
            start = self._cursor
            self._cursor += aligned
            exhausted = (buf.nbytes - self._cursor) < mmap.PAGESIZE
            return buf[start : start + aligned], exhausted


_prealloc_lock = threading.Lock()
_active_preallocator: HostBufferPreallocator | None = None


def maybe_start_host_buffer_prealloc(
    vllm_config: VllmConfig | None,
    *,
    min_prealloc_bytes: int = PREALLOC_MIN_BYTES,
) -> HostBufferPreallocator | None:
    """Kick off background host buffer pre-allocation if SimpleCPUOffload is enabled."""
    global _active_preallocator
    spec = extract_simple_cpu_offload_prealloc_spec(
        vllm_config, min_prealloc_bytes=min_prealloc_bytes
    )
    with _prealloc_lock:
        _active_preallocator = None
        if spec is None:
            return None
        logger.info(
            "Starting background SimpleCPUOffload host buffer pre-allocation "
            "(%.2f GiB, %d threads)",
            spec.capacity_bytes / (1 << 30),
            spec.num_threads,
        )
        _active_preallocator = HostBufferPreallocator(spec)
        return _active_preallocator


def consume_preallocated_host_buffer(
    nbytes: int,
    hugepage_size: int | None = None,
) -> torch.Tensor | None:
    """Consume a page-aligned slice from the background pre-allocated host arena."""
    global _active_preallocator
    if hugepage_size is not None:
        return None
    with _prealloc_lock:
        prealloc = _active_preallocator
    if prealloc is None:
        return None
    try:
        sliced, exhausted = prealloc.take_slice(nbytes)
    except BaseException:
        with _prealloc_lock:
            if _active_preallocator is prealloc:
                _active_preallocator = None
        raise
    if exhausted or sliced is None:
        with _prealloc_lock:
            if _active_preallocator is prealloc:
                _active_preallocator = None
    return sliced


def discard_preallocated_host_buffer() -> None:
    """Release any unconsumed background pre-allocated host buffer reference."""
    global _active_preallocator
    with _prealloc_lock:
        _active_preallocator = None
