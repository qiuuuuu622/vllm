# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for CuMemAllocator cached-memory trimming and pool rotation."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.device_allocator as device_allocator_mod
from vllm.device_allocator import cumem


class _FakeMemPool:
    """In-memory stand-in for torch.cuda.memory.MemPool that asserts retired or
    trimmed pools are never allocated from again."""

    def __init__(self, pool_id: int) -> None:
        self.id = (0, pool_id)
        self.closed = False
        self.trimmed_addrs: set[int] = set()
        self.segments: dict[int, dict[str, Any]] = {}

    def add_segment(self, addr: int, size: int) -> None:
        assert not self.closed, f"allocated from retired pool {self.id}"
        assert addr not in self.trimmed_addrs, f"reused trimmed addr {addr}"
        self.segments[addr] = {
            "address": addr,
            "total_size": size,
            "allocated_size": size,
            "blocks": [{"address": addr, "state": "active_allocated"}],
        }

    def free_segment(self, addr: int) -> None:
        seg = self.segments[addr]
        seg["allocated_size"] = 0
        seg["blocks"] = [{"address": addr, "state": "inactive"}]

    def snapshot(self, include_traces: bool = True) -> list[dict[str, Any]]:
        del include_traces
        return [dict(seg) for seg in self.segments.values()]


class _FakeCuMemHarness:
    """Drives CuMemAllocator on CPU with strict retired-pool safety checks."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.allocator = cumem.CuMemAllocator()
        self.next_pool_id = 1
        self.next_addr = 0x1000_0000
        self.active_pool_stack: list[_FakeMemPool] = []
        self.unmapped: list[tuple[int, int]] = []
        self.remapped: list[tuple[int, int]] = []
        self.backed_up_bytes: int = 0
        self.capturing = False

        monkeypatch.setattr(cumem, "current_alloc_conf", lambda: "")
        monkeypatch.setattr(torch.accelerator, "synchronize", lambda _dev=None: None)
        monkeypatch.setattr(
            self.allocator,
            "_use_memory_pool_with_allocator",
            self._use_pool,
        )
        monkeypatch.setattr(self.allocator, "_unmap_and_release", self._unmap)
        monkeypatch.setattr(self.allocator, "_create_and_map", self._remap)
        monkeypatch.setattr(self.allocator, "_create_cpu_backup", self._create_backup)
        monkeypatch.setattr(self.allocator, "_release_cpu_backup", lambda _b: None)
        monkeypatch.setattr(self.allocator, "_copy", lambda _s, _d, _n: None)
        monkeypatch.setattr(self.allocator, "_is_capturing", lambda: self.capturing)

    @contextmanager
    def _use_pool(self):
        pool = _FakeMemPool(self.next_pool_id)
        self.next_pool_id += 1
        self.active_pool_stack.append(pool)
        try:
            yield pool, SimpleNamespace(pool_id=pool.id)
        finally:
            assert self.active_pool_stack[-1] is pool, "MemPool exit out of LIFO order"
            self.active_pool_stack.pop()
            pool.closed = True

    def _unmap(self, handle) -> None:
        _, size, addr, _ = handle
        # Verify the pool owning this segment is actually closed (retired),
        # or this is a sleep() unmap (where pointer_to_data still holds addr).
        if addr not in self.allocator.pointer_to_data:
            for entries in self.allocator.allocator_and_pools.values():
                for pool, _ in entries:
                    if addr in pool.segments:
                        assert pool.closed, (
                            f"BUG: trimmed addr {addr:#x} in STILL-ACTIVE pool "
                            f"{pool.id}!"
                        )
                        pool.trimmed_addrs.add(addr)
        self.unmapped.append((addr, size))

    def _remap(self, handle) -> None:
        _, size, addr, _ = handle
        self.remapped.append((addr, size))

    def _create_backup(self, size: int) -> torch.Tensor:
        self.backed_up_bytes += size
        return torch.empty(size, dtype=torch.uint8)

    def alloc(self, size: int) -> tuple[_FakeMemPool, int]:
        assert self.active_pool_stack, "no active MemPool"
        pool = self.active_pool_stack[-1]
        addr = self.next_addr
        self.next_addr += max(size, 4096)
        pool.add_segment(addr, size)
        self.allocator._python_malloc_callback((0, size, addr, addr))
        return pool, addr

    def mapped_bytes(self) -> int:
        return sum(
            d.handle[1]
            for d in self.allocator.pointer_to_data.values()
            if not d.is_asleep
        )


@pytest.mark.cpu_test
def test_cumem_layerwise_padding_rotates_and_trims_without_pool_explosion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulates `--enable-cumem-allocator` during target weight loading ->
    40-layer 288->384 padding -> DSpark draft loading inside ONE outer
    `use_memory_pool("weights")` context, then verifies sleep/wake."""
    h = _FakeCuMemHarness(monkeypatch)
    alloc = h.allocator

    with alloc.use_memory_pool("weights"):
        # Phase 1: initialize + load_weights allocates dense + 4 unpadded MoE
        # layers in pool_0.
        dense_pool, _dense_addr = h.alloc(50)
        unpadded = [h.alloc(100) for _ in range(4)]
        assert h.mapped_bytes() == 450

        # End of load_weights (base_loader.py): rotate pool_0 -> pool_1.
        released = alloc.release_cached_memory(rotate_active=True)
        assert released == 0
        assert dense_pool.closed is True
        assert len(alloc.allocator_and_pools["weights"]) == 2

        # Phase 2: process_weights_after_loading pads each layer into pool_1
        # and drops old unpadded weights in retired pool_0.
        peak_mapped = h.mapped_bytes()
        temp_scale_addrs: list[tuple[_FakeMemPool, int]] = []
        for old_pool, old_addr in unpadded:
            # Allocate padded weights + a transient unswizzled scale in pool_1.
            p_w, _ = h.alloc(133)
            p_tmp, tmp_addr = h.alloc(20)
            p_tmp.free_segment(tmp_addr)
            temp_scale_addrs.append((p_tmp, tmp_addr))
            # Replace parameter -> old unpadded weight in pool_0 becomes free.
            old_pool.free_segment(old_addr)

            # Per-layer release trims retired pool_0 WITHOUT rotating pool_1.
            freed = alloc.release_cached_memory()
            assert freed == 100
            assert not p_w.closed
            assert len(alloc.allocator_and_pools["weights"]) == 2
            peak_mapped = max(peak_mapped, h.mapped_bytes())

        # Peak mapped never accumulated all 4 unpadded + all 4 padded layers.
        assert peak_mapped < 450 + 4 * 133

        # End of process_weights_after_loading (base_loader.py): rotate
        # pool_1 -> pool_2 before DSpark instanttensor load.
        freed_end = alloc.release_cached_memory(rotate_active=True)
        assert freed_end == 4 * 20
        assert h.mapped_bytes() == 50 + 4 * 133
        assert len(alloc.allocator_and_pools["weights"]) == 3

        # Phase 3: DSpark draft loads into pool_2.
        h.alloc(30)

    # Outer use_memory_pool exited cleanly; only live target + draft weights remain.
    expected_live = 50 + 4 * 133 + 30
    assert h.mapped_bytes() == expected_live

    # Sleep/wake must only offload live weights (zero dead unpadded weights).
    alloc.sleep(offload_tags=("weights",))
    assert h.mapped_bytes() == 0
    assert h.backed_up_bytes == expected_live
    alloc.wake_up(tags=["weights"])
    assert h.mapped_bytes() == expected_live

    alloc.release_pools()
    assert not alloc.allocator_and_pools


@pytest.mark.cpu_test
def test_cumem_release_cached_memory_fallback_rotates_once_without_phase_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even without an upfront `rotate_active=True`, per-layer
    `release_cached_memory()` rotates the active pool once on layer 0 and trims
    the retired pool in-place for layers 1..N without spawning extra pools."""
    h = _FakeCuMemHarness(monkeypatch)
    alloc = h.allocator

    with alloc.use_memory_pool("weights"):
        unpadded = [h.alloc(100) for _ in range(4)]
        assert len(alloc.allocator_and_pools["weights"]) == 1

        for idx, (old_pool, old_addr) in enumerate(unpadded):
            h.alloc(133)
            old_pool.free_segment(old_addr)
            freed = alloc.release_cached_memory()
            assert freed == 100
            # Layer 0 rotates pool_0 -> pool_1; layers 1..3 keep pool_1 active.
            assert len(alloc.allocator_and_pools["weights"]) == 2, f"layer {idx}"

    assert h.mapped_bytes() == 4 * 133


@pytest.mark.cpu_test
def test_cumem_nested_pools_never_trim_outer_active_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outer active pool must never be trimmed while still on the active
    stack (even across `runtime -> kv_cache -> runtime` re-entry), preventing
    use-after-unmap when control returns to the outer pool."""
    h = _FakeCuMemHarness(monkeypatch)
    alloc = h.allocator

    with alloc.use_memory_pool("runtime"):
        outer_pool, outer_addr = h.alloc(64)
        outer_pool.free_segment(outer_addr)

        with alloc.use_memory_pool("kv_cache"):
            kv_pool, kv_addr = h.alloc(32)
            kv_pool.free_segment(kv_addr)
            # Re-entering "runtime" while outer "runtime" is STILL active must
            # not trim outer_pool.
            with alloc.use_memory_pool("runtime"):
                h.alloc(16)
            assert outer_addr in alloc.pointer_to_data
            assert not outer_pool.closed

            # Rotating inner kv_cache trims kv_pool but leaves outer_pool open.
            freed = alloc.release_cached_memory(rotate_active=True)
            assert freed == 32
            assert kv_pool.closed
            assert not outer_pool.closed
            assert outer_addr in alloc.pointer_to_data

        # Back in outer_pool: allocating again is still valid.
        h.alloc(8)

    # Exiting outer "runtime" retires and trims outer_pool safely.
    assert outer_pool.closed
    assert outer_addr not in alloc.pointer_to_data
    assert h.mapped_bytes() == 16 + 8


@pytest.mark.cpu_test
def test_cumem_skips_rotation_when_empty_capturing_or_tag_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = _FakeCuMemHarness(monkeypatch)
    alloc = h.allocator

    with alloc.use_memory_pool("weights"):
        # Empty active pool does not rotate.
        assert alloc.release_cached_memory(rotate_active=True) == 0
        assert len(alloc.allocator_and_pools["weights"]) == 1

        pool, addr = h.alloc(64)
        pool.free_segment(addr)

        # Active CUDA graph capture suppresses rotation.
        h.capturing = True
        assert alloc.release_cached_memory(rotate_active=True) == 0
        assert not pool.closed
        assert len(alloc.allocator_and_pools["weights"]) == 1
        h.capturing = False

        # Tag mismatch (e.g. inside cudagraph_pool) suppresses rotation.
        alloc.current_tag = "cudagraph"
        assert alloc.release_cached_memory(rotate_active=True) == 0
        assert not pool.closed
        alloc.current_tag = "weights"

        # Normal rotation now trims the freed segment cleanly.
        assert alloc.release_cached_memory(rotate_active=True) == 64
        assert pool.closed
        assert len(alloc.allocator_and_pools["weights"]) == 2


@pytest.mark.cpu_test
def test_release_mem_allocator_cached_memory_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cumem.CuMemAllocator, "instance", None)
    monkeypatch.setattr(
        device_allocator_mod.current_platform, "is_cuda_alike", lambda: True
    )
    assert device_allocator_mod.release_mem_allocator_cached_memory() == 0

    calls: list[bool] = []

    def _fake_release(*, rotate_active: bool = False) -> int:
        calls.append(rotate_active)
        return 128

    fake = SimpleNamespace(release_cached_memory=_fake_release)
    monkeypatch.setattr(cumem.CuMemAllocator, "instance", fake)
    assert (
        device_allocator_mod.release_mem_allocator_cached_memory(rotate_active=True)
        == 128
    )
    assert calls == [True]
