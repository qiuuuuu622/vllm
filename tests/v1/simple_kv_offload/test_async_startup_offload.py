# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for async background pre-allocation and parallel host buffer pinning."""

from __future__ import annotations

import contextlib
import errno
import mmap
import threading
import time
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.simple_kv_offload.host_buffer as host_buffer_mod
import vllm.v1.simple_kv_offload.worker as offload_worker_mod
from vllm.v1.simple_kv_offload.host_buffer import (
    HostBufferPreallocSpec,
    consume_preallocated_host_buffer,
    discard_preallocated_host_buffer,
    extract_simple_cpu_offload_prealloc_spec,
    maybe_start_host_buffer_prealloc,
    resolve_host_offload_threads,
)
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker


@pytest.fixture(autouse=True)
def _cleanup_prealloc():
    discard_preallocated_host_buffer()
    yield
    discard_preallocated_host_buffer()


def _fake_vllm_config(
    *,
    connector: str = "SimpleCPUOffloadConnector",
    extra_config: dict | None = None,
    enable_prefix_caching: bool = True,
    world_size: int = 8,
    local_world_size: int = 8,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
        parallel_config=SimpleNamespace(
            world_size=world_size,
            local_world_size=local_world_size,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector=connector,
            kv_connector_extra_config=extra_config or {},
        ),
    )


def test_resolve_host_offload_threads_respects_affinity_and_bounds(monkeypatch):
    monkeypatch.setattr(
        host_buffer_mod.os,
        "sched_getaffinity",
        lambda pid: set(range(192)),
        raising=False,
    )
    # 192 cores / 8 workers = 24 -> capped at 16
    assert resolve_host_offload_threads(8) == 16
    # 32 cores / 8 workers = 4
    monkeypatch.setattr(
        host_buffer_mod.os,
        "sched_getaffinity",
        lambda pid: set(range(32)),
        raising=False,
    )
    assert resolve_host_offload_threads(8) == 4
    # 8 cores / 8 workers = 1 -> floored at 2
    monkeypatch.setattr(
        host_buffer_mod.os,
        "sched_getaffinity",
        lambda pid: set(range(8)),
        raising=False,
    )
    assert resolve_host_offload_threads(8) == 2


def test_extract_prealloc_spec_direct_and_multi_connector():
    per_rank = 128 << 20
    direct_cfg = _fake_vllm_config(
        extra_config={"cpu_bytes_to_use": per_rank * 8},
        world_size=8,
    )
    spec = extract_simple_cpu_offload_prealloc_spec(direct_cfg)
    assert isinstance(spec, HostBufferPreallocSpec)
    assert spec.capacity_bytes == per_rank

    multi_cfg = _fake_vllm_config(
        connector="MultiConnector",
        extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "SimpleCPUOffloadConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "cpu_bytes_to_use_per_rank": 96 << 20,
                    },
                },
            ]
        },
        world_size=8,
    )
    multi_spec = extract_simple_cpu_offload_prealloc_spec(multi_cfg)
    assert multi_spec is not None
    assert multi_spec.capacity_bytes == 96 << 20

    # Disabled cases: prefix caching off, disk mode, explicit num_cpu_blocks, HugeTLB.
    assert (
        extract_simple_cpu_offload_prealloc_spec(
            _fake_vllm_config(
                extra_config={"cpu_bytes_to_use_per_rank": per_rank},
                enable_prefix_caching=False,
            )
        )
        is None
    )
    assert (
        extract_simple_cpu_offload_prealloc_spec(
            _fake_vllm_config(
                extra_config={
                    "cpu_bytes_to_use_per_rank": per_rank,
                    "kv_offload_backend": "disk",
                }
            )
        )
        is None
    )
    assert (
        extract_simple_cpu_offload_prealloc_spec(
            _fake_vllm_config(
                extra_config={
                    "cpu_bytes_to_use_per_rank": per_rank,
                    "num_cpu_blocks": 64,
                }
            )
        )
        is None
    )
    assert (
        extract_simple_cpu_offload_prealloc_spec(
            _fake_vllm_config(
                extra_config={
                    "cpu_bytes_to_use_per_rank": per_rank,
                    "cpu_hugepage_block_size": "2MB",
                }
            )
        )
        is None
    )


def test_background_preallocator_overlaps_and_carves_decoupled_slices(monkeypatch):
    started = threading.Event()
    proceed = threading.Event()
    total_bytes = 16 * mmap.PAGESIZE

    def _fake_alloc(nbytes: int, hugepage_size=None, *, num_threads=None):
        started.set()
        assert proceed.wait(timeout=5.0)
        return torch.zeros(nbytes, dtype=torch.int8)

    monkeypatch.setattr(host_buffer_mod, "alloc_host_buffer", _fake_alloc)
    cfg = _fake_vllm_config(
        extra_config={"cpu_bytes_to_use_per_rank": total_bytes},
        world_size=1,
    )
    prealloc = maybe_start_host_buffer_prealloc(cfg, min_prealloc_bytes=mmap.PAGESIZE)
    assert prealloc is not None
    assert started.wait(timeout=5.0)
    assert not prealloc.future.done()
    proceed.set()

    # Carve primary KV cache slice + decoupled SSM slice from the same arena.
    primary = consume_preallocated_host_buffer(10 * mmap.PAGESIZE)
    ssm = consume_preallocated_host_buffer(6 * mmap.PAGESIZE)
    assert primary is not None and primary.nbytes == 10 * mmap.PAGESIZE
    assert ssm is not None and ssm.nbytes == 6 * mmap.PAGESIZE
    assert ssm.data_ptr() == primary.data_ptr() + 10 * mmap.PAGESIZE
    primary.fill_(7)
    ssm.fill_(19)
    assert int(primary[-1].item()) == 7
    assert int(ssm[0].item()) == 19
    # Arena is now exhausted.
    assert consume_preallocated_host_buffer(mmap.PAGESIZE) is None


def test_background_preallocator_propagates_errors_and_cleans_up(monkeypatch):
    def _failing_alloc(nbytes: int, hugepage_size=None, *, num_threads=None):
        raise RuntimeError("Cannot populate 96.00 GiB of ordinary pages")

    monkeypatch.setattr(host_buffer_mod, "alloc_host_buffer", _failing_alloc)
    cfg = _fake_vllm_config(
        extra_config={"cpu_bytes_to_use_per_rank": 4 * mmap.PAGESIZE},
        world_size=1,
    )
    maybe_start_host_buffer_prealloc(cfg, min_prealloc_bytes=mmap.PAGESIZE)
    with pytest.raises(RuntimeError, match="Cannot populate 96.00 GiB"):
        consume_preallocated_host_buffer(2 * mmap.PAGESIZE)
    # Subsequent call sees clean state instead of re-raising stale exception.
    assert consume_preallocated_host_buffer(2 * mmap.PAGESIZE) is None


def test_parallel_populate_host_buffer_shards_and_fallback(monkeypatch):
    monkeypatch.setattr(
        host_buffer_mod, "PARALLEL_POPULATE_MIN_BYTES", 4 * mmap.PAGESIZE
    )
    monkeypatch.setattr(host_buffer_mod, "huge_page_bytes", lambda: 2 * mmap.PAGESIZE)

    total = 16 * mmap.PAGESIZE
    raw_buf = bytearray(total)
    calls: list[tuple[int, int, int]] = []
    calls_lock = threading.Lock()

    def _fake_madvise(addr: int, length: int, advice: int) -> int:
        with calls_lock:
            calls.append((addr, length, advice))
        return 0

    monkeypatch.setattr(host_buffer_mod, "_libc_madvise", lambda: _fake_madvise)
    host_buffer_mod._populate_host_buffer(
        memoryview(raw_buf),  # type: ignore[arg-type]
        0x100000,
        total,
        None,
        num_threads=4,
    )
    # 1 probe call + 4 shard calls covering [0, total) cleanly.
    shard_calls = [c for c in calls if c[1] > mmap.PAGESIZE]
    assert len(shard_calls) == 4
    covered = sorted((addr - 0x100000, length) for addr, length, _ in shard_calls)
    cursor = 0
    for start, length in covered:
        assert start == cursor
        cursor += length
    assert cursor == total

    # Fallback path when kernel returns EINVAL for MADV_POPULATE_WRITE.
    def _einval_madvise(addr: int, length: int, advice: int) -> int:
        ctypes.set_errno(errno.EINVAL)
        return -1

    import ctypes

    ctypes_mod = host_buffer_mod.ctypes
    monkeypatch.setattr(ctypes_mod, "get_errno", lambda: errno.EINVAL)
    monkeypatch.setattr(host_buffer_mod, "_libc_madvise", lambda: lambda a, ln, adv: -1)
    raw_buf2 = bytearray(total)
    raw_buf2[0] = 42
    raw_buf2[5 * mmap.PAGESIZE] = 99
    host_buffer_mod._populate_host_buffer(
        memoryview(raw_buf2),  # type: ignore[arg-type]
        0x200000,
        total,
        None,
        num_threads=4,
    )
    # Non-destructive read-modify-write preserves existing bytes.
    assert raw_buf2[0] == 42
    assert raw_buf2[5 * mmap.PAGESIZE] == 99


def test_parallel_host_pin_binds_device_per_thread_and_rolls_back_on_error(monkeypatch):
    num_blocks = 16
    block_bytes = mmap.PAGESIZE
    total_bytes = num_blocks * block_bytes * 2  # 2 layers

    monkeypatch.setattr(
        offload_worker_mod, "PARALLEL_HOST_PIN_MIN_BYTES", mmap.PAGESIZE
    )
    monkeypatch.setattr(
        offload_worker_mod, "huge_page_bytes", lambda: 4 * mmap.PAGESIZE
    )

    cfg = _fake_vllm_config(world_size=2, local_world_size=2)
    worker = SimpleCPUOffloadWorker(
        cfg, kv_cache_config=None, cpu_capacity_bytes=total_bytes
    )
    worker.device = torch.device("cuda", 3)
    monkeypatch.setattr(worker, "_host_offload_threads", lambda: 4)

    # Pre-seed preallocated host buffer so _alloc_cpu_caches consumes it directly.
    backing = torch.zeros(total_bytes, dtype=torch.int8)
    monkeypatch.setattr(
        offload_worker_mod,
        "consume_preallocated_host_buffer",
        lambda nbytes, hugepage_size=None: backing[:nbytes],
    )

    thread_Bound_devices: dict[int, torch.device] = {}
    pinned_ptrs: list[int] = []
    unpinned_ptrs: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def _fake_set_device(dev: torch.device) -> None:
        with lock:
            thread_Bound_devices[threading.get_ident()] = dev

    def _fake_pin_tensor(tensor: torch.Tensor) -> None:
        tid = threading.get_ident()
        with lock:
            # Device MUST be bound on this worker thread BEFORE pin_tensor runs.
            assert thread_Bound_devices.get(tid) == torch.device("cuda", 3)
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(timeout=0.2)
        with lock:
            pinned_ptrs.append(tensor.data_ptr())

    def _fake_unpin_tensor(tensor: torch.Tensor) -> None:
        with lock:
            unpinned_ptrs.append(tensor.data_ptr())

    monkeypatch.setattr(
        offload_worker_mod.current_platform, "set_device", _fake_set_device
    )
    monkeypatch.setattr(offload_worker_mod, "pin_tensor", _fake_pin_tensor)
    monkeypatch.setattr(offload_worker_mod, "unpin_tensor", _fake_unpin_tensor)

    gpu_caches = {
        "layer0": torch.zeros((num_blocks, block_bytes), dtype=torch.int8),
        "layer1": torch.zeros((num_blocks, block_bytes), dtype=torch.int8),
    }
    cpu_caches = worker._alloc_cpu_caches(gpu_caches, num_blocks, pin_memory=True)
    assert set(cpu_caches) == {"layer0", "layer1"}
    assert len(worker._pinned_host_ranges) == 4
    assert len(thread_Bound_devices) >= 2
    # Deterministic ascending address order in _pinned_host_ranges.
    ptrs = [t.data_ptr() for t in worker._pinned_host_ranges]
    assert ptrs == sorted(ptrs)
    assert sum(t.nbytes for t in worker._pinned_host_ranges) == total_bytes

    # Now verify rollback on partial pin failure: every succeeded chunk is unpinned!
    worker._pinned_host_ranges.clear()
    pinned_ptrs.clear()
    unpinned_ptrs.clear()
    call_count = 0

    def _flaky_pin_tensor(tensor: torch.Tensor) -> None:
        nonlocal call_count
        with lock:
            assert thread_Bound_devices.get(threading.get_ident()) == torch.device(
                "cuda", 3
            )
            call_count += 1
            idx = call_count
        time.sleep(0.02)
        if idx == 3:
            raise RuntimeError("cudaHostRegister failed: simulated IOMMU limit")
        with lock:
            pinned_ptrs.append(tensor.data_ptr())

    monkeypatch.setattr(offload_worker_mod, "pin_tensor", _flaky_pin_tensor)
    with pytest.raises(RuntimeError, match="simulated IOMMU limit"):
        worker._alloc_cpu_caches(gpu_caches, num_blocks, pin_memory=True)

    assert worker._pinned_host_ranges == []
    assert sorted(unpinned_ptrs) == sorted(pinned_ptrs)
    assert len(unpinned_ptrs) == 3
