# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SM120 PCIe host-NUMA cuMem POSIX_FD Engram table sharing."""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import tempfile
import threading
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41.common import engram as engram_mod
from vllm.models.deepseek_v41.nvidia.ops import engram_fabric_table as eft

pytestmark = pytest.mark.cpu_test


def _make_backing_fd(size: int) -> int:
    """Create a real sharable anonymous FD on Linux (memfd) or macOS (temp file)."""
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("fake_cumem")
        os.ftruncate(fd, size)
        return fd
    tmp = tempfile.TemporaryFile()
    try:
        tmp.truncate(size)
        return os.dup(tmp.fileno())
    finally:
        tmp.close()


class _FakeCUresult:
    CUDA_SUCCESS = SimpleNamespace(name="CUDA_SUCCESS")
    CUDA_ERROR_INVALID_VALUE = SimpleNamespace(name="CUDA_ERROR_INVALID_VALUE")
    CUDA_ERROR_NOT_SUPPORTED = SimpleNamespace(name="CUDA_ERROR_NOT_SUPPORTED")


class _FakeDriver:
    """Thread-safe in-memory multi-rank CUDA VMM simulator backed by real FDs."""

    def __init__(
        self, *, support_fabric: bool = False, fail_import_rank: int | None = None
    ):
        self.CUresult = _FakeCUresult
        self.CUdevice_attribute = SimpleNamespace(CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID=1)
        self.CUmemAllocationType = SimpleNamespace(CU_MEM_ALLOCATION_TYPE_PINNED=1)
        self.CUmemLocationType = SimpleNamespace(
            CU_MEM_LOCATION_TYPE_DEVICE=1,
            CU_MEM_LOCATION_TYPE_HOST_NUMA=3,
        )
        self.CUmemAccess_flags = SimpleNamespace(CU_MEM_ACCESS_FLAGS_PROT_READWRITE=3)
        self.CUmemAllocationHandleType = SimpleNamespace(
            CU_MEM_HANDLE_TYPE_FABRIC=0x8,
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR=0x1,
        )
        self.support_fabric = support_fabric
        self.fail_import_rank = fail_import_rank
        self._tls = threading.local()
        self.granularity = 4096
        self._lock = threading.Lock()
        self._next_handle = 100
        self._handles: dict[int, tuple[int, int]] = {}  # handle -> (fd, size)
        self._reserved: dict[int, tuple[int, ctypes.Array]] = {}
        self.created_numa_nodes: list[int] = []
        self.set_access_calls: list[tuple[int, int, list]] = []
        self.unmapped_addrs: list[int] = []
        self.rank_to_numa: dict[int, int] = {}

    @property
    def current_rank(self) -> int:
        return getattr(self._tls, "rank", 0)

    @current_rank.setter
    def current_rank(self, value: int) -> None:
        self._tls.rank = value

    class CUmemAllocationProp:
        def __init__(self) -> None:
            self.type = 0
            self.location = SimpleNamespace(type=0, id=0)
            self.requestedHandleTypes = 0

    class CUmemAccessDesc:
        def __init__(self) -> None:
            self.location = SimpleNamespace(type=0, id=0)
            self.flags = 0

    def cuDeviceGetAttribute(self, attr, dev):
        return (self.CUresult.CUDA_SUCCESS, self.rank_to_numa.get(dev, 0))

    def cuMemGetAllocationGranularity(self, prop, opt):
        return (self.CUresult.CUDA_SUCCESS, self.granularity)

    def cuMemCreate(self, size, prop, flags):
        if (
            prop.requestedHandleTypes
            == self.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
            and not self.support_fabric
        ):
            return (self.CUresult.CUDA_ERROR_INVALID_VALUE, None)
        fd = _make_backing_fd(size)
        with self._lock:
            self.created_numa_nodes.append(prop.location.id)
            h = self._next_handle
            self._next_handle += 1
            self._handles[h] = (fd, size)
        return (self.CUresult.CUDA_SUCCESS, h)

    def cuMemExportToShareableHandle(self, handle, htype, flags):
        with self._lock:
            fd, _ = self._handles[handle]
        if htype == self.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC:
            return (
                self.CUresult.CUDA_SUCCESS,
                SimpleNamespace(data=handle.to_bytes(8, "little")),
            )
        return (self.CUresult.CUDA_SUCCESS, os.dup(fd))

    def cuMemImportFromShareableHandle(self, exported, htype):
        if (
            self.fail_import_rank is not None
            and self.current_rank == self.fail_import_rank
        ):
            return (self.CUresult.CUDA_ERROR_INVALID_VALUE, None)
        with self._lock:
            if htype == self.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC:
                orig = int.from_bytes(exported, "little")
                fd, size = self._handles[orig]
                new_fd = os.dup(fd)
            else:
                new_fd = os.dup(int(exported))
                size = os.fstat(new_fd).st_size
            h = self._next_handle
            self._next_handle += 1
            self._handles[h] = (new_fd, size)
        return (self.CUresult.CUDA_SUCCESS, h)

    def cuMemRelease(self, handle):
        with self._lock:
            entry = self._handles.pop(handle, None)
        if entry is not None:
            try:
                os.close(entry[0])
            except OSError:
                pass
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemAddressReserve(self, size, alignment, addr, flags):
        assert alignment == self.granularity
        buf = (ctypes.c_uint8 * size)()
        base = ctypes.addressof(buf)
        with self._lock:
            self._reserved[base] = (size, buf)
        return (self.CUresult.CUDA_SUCCESS, base)

    def cuMemMap(self, ptr, size, offset, handle, flags):
        with self._lock:
            fd, _ = self._handles[handle]
        with mmap.mmap(fd, size, access=mmap.ACCESS_READ) as mm:
            ctypes.memmove(
                ptr, (ctypes.c_uint8 * size).from_buffer_copy(mm.read(size)), size
            )
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemSetAccess(self, ptr, size, access, count):
        with self._lock:
            self.set_access_calls.append((ptr, size, list(access)))
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemUnmap(self, ptr, size):
        with self._lock:
            self.unmapped_addrs.append(ptr)
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemAddressFree(self, ptr, size):
        with self._lock:
            self._reserved.pop(ptr, None)
        return (self.CUresult.CUDA_SUCCESS,)


class _FakeGroup:
    """In-process multi-thread stand-in for GroupCoordinator."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._bcast_val = None
        self._bcast_bar = threading.Barrier(world_size)
        self._gather_bar = threading.Barrier(world_size)
        self._gathered: list = [None] * world_size

    def make_rank(self, rank: int):
        parent = self

        class _RankGroup:
            rank_in_group = rank
            world_size = parent.world_size

            @property
            def cpu_group(self):
                return self

            def broadcast_object(self, obj):
                if rank == 0:
                    parent._bcast_val = obj
                parent._bcast_bar.wait()
                val = parent._bcast_val
                parent._bcast_bar.wait()
                return val

            def all_gather_object(self, obj):
                parent._gathered[rank] = obj
                parent._gather_bar.wait()
                res = list(parent._gathered)
                parent._gather_bar.wait()
                return res

        return _RankGroup()


def _patch_env(
    monkeypatch: pytest.MonkeyPatch,
    drv: _FakeDriver,
    tmp_path,
    *,
    chunk_bytes: int = 8192,
) -> None:
    eft._probe_handle_type.cache_clear()
    monkeypatch.setattr(eft, "cu", drv)
    monkeypatch.setattr(
        eft, "FABRIC_HANDLE", drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    )
    monkeypatch.setattr(
        eft,
        "POSIX_FD_HANDLE",
        drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
    )
    monkeypatch.setattr(eft, "CHUNK_BYTES", chunk_bytes)
    monkeypatch.setattr(eft, "SHM_PATH", str(tmp_path))
    monkeypatch.setattr(
        eft,
        "get_memory_node_info",
        lambda numa: SimpleNamespace(total_memory=1 << 30, available_memory=1 << 29),
    )
    monkeypatch.setattr(
        eft,
        "_gpu_view",
        lambda address, num_bytes, owner=None: torch.empty(
            num_bytes, dtype=torch.uint8
        ),
    )
    monkeypatch.setattr(
        torch.accelerator, "current_device_index", lambda: drv.current_rank
    )
    def _fake_all_gather(out_list, obj, group=None):
        gathered = group.all_gather_object(obj)
        for i, val in enumerate(gathered):
            out_list[i] = val

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather)
    monkeypatch.setattr(
        eft,
        "gather_errors",
        lambda group, err: "; ".join(
            f"EDP rank {r}: {e}"
            for r, e in enumerate(group.all_gather_object(err))
            if e
        ),
    )


def test_posix_fd_fallback_selected_when_fabric_unsupported(monkeypatch, tmp_path):
    drv = _FakeDriver(support_fabric=False)
    _patch_env(monkeypatch, drv, tmp_path)
    assert (
        eft.host_memory_handle_type()
        == drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    )
    assert eft.fabric_host_memory_supported() is True

    monkeypatch.setenv("VLLM_ENGRAM_CUMEM_POSIX_FD", "0")
    assert eft.host_memory_handle_type() is None
    assert eft.fabric_host_memory_supported() is False


def test_share_host_table_posix_fd_multi_rank_and_batched_fds(monkeypatch, tmp_path):
    """Test batched SCM_RIGHTS (> FD_BATCH_SIZE), multi-NUMA striping, and teardown."""
    drv = _FakeDriver(support_fabric=False)
    drv.rank_to_numa = {0: 0, 1: 0, 2: 1, 3: 1}
    _patch_env(monkeypatch, drv, tmp_path, chunk_bytes=4096)
    monkeypatch.setattr(eft, "FD_BATCH_SIZE", 4)
    # 10 chunks -> 3 SCM_RIGHTS batches (4 + 4 + 2), striped 5 on NUMA 0 & 5 on NUMA 1.
    num_bytes = 10 * 4096 - 123
    world = 4
    grp = _FakeGroup(world)
    results: list = [None] * world

    def worker(rank: int):
        drv.current_rank = rank
        results[rank] = eft.share_host_table(num_bytes, grp.make_rank(rank))

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert all(r is not None for r in results)
    for host, gpu in results:
        assert host.shape == (num_bytes,)
        assert gpu.shape == (num_bytes,)
    assert list(tmp_path.iterdir()) == []
    assert drv._handles == {}
    assert len(drv.set_access_calls) == world
    # Last 10 created chunks (excluding probe) must alternate NUMA 0 and NUMA 1.
    chunk_numas = drv.created_numa_nodes[-10:]
    assert chunk_numas == [0, 1] * 5
    # Every rank grants access to its device + both host NUMA nodes.
    for _, _, access in drv.set_access_calls:
        host_numas = sorted(
            a.location.id
            for a in access
            if a.location.type == drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        )
        assert host_numas == [0, 1]


def test_share_host_table_posix_fd_peer_failure_falls_back_cleanly(
    monkeypatch, tmp_path
):
    drv = _FakeDriver(support_fabric=False, fail_import_rank=1)
    _patch_env(monkeypatch, drv, tmp_path)
    world = 2
    grp = _FakeGroup(world)
    results: list = ["sentinel"] * world

    def worker(rank: int):
        drv.current_rank = rank
        results[rank] = eft.share_host_table(20000, grp.make_rank(rank))

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert results == [None, None]
    assert list(tmp_path.iterdir()) == []
    assert drv._handles == {}
    assert len(drv.unmapped_addrs) > 0


def test_share_host_table_posix_fd_per_numa_local_replicas(monkeypatch, tmp_path):
    """per_numa=True creates one 100%-local 2 MiB cuMem replica per NUMA node."""
    drv = _FakeDriver(support_fabric=False)
    drv.rank_to_numa = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1, 7: 1}
    _patch_env(monkeypatch, drv, tmp_path, chunk_bytes=4096)
    monkeypatch.setattr(eft, "FD_BATCH_SIZE", 2)
    num_bytes = 5 * 4096 - 17
    world = 8
    grp = _FakeGroup(world)
    results: list = [None] * world

    def worker(rank: int):
        drv.current_rank = rank
        results[rank] = eft.share_host_table(
            num_bytes,
            grp.make_rank(rank),
            per_numa=True,
            local_numa=drv.rank_to_numa[rank],
        )

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert all(r is not None for r in results)
    for host, gpu in results:
        assert host.shape == (num_bytes,)
        assert gpu.shape == (num_bytes,)
    assert list(tmp_path.iterdir()) == []
    assert drv._handles == {}
    assert len(drv.set_access_calls) == world
    # 5 chunks created on NUMA 0 (by rank 0) + 5 chunks on NUMA 1 (by rank 4).
    chunk_numas = drv.created_numa_nodes[-10:]
    assert chunk_numas.count(0) == 5
    assert chunk_numas.count(1) == 5
    # Every rank grants host access ONLY to its own local NUMA node (0% cross-NUMA).
    per_rank_host_numas: dict[int, list[int]] = {}
    for _, _, access in drv.set_access_calls:
        dev_ids = [
            a.location.id
            for a in access
            if a.location.type == drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        ]
        host_numas = sorted(
            a.location.id
            for a in access
            if a.location.type == drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        )
        assert len(dev_ids) == 1
        per_rank_host_numas[dev_ids[0]] = host_numas
    for r in range(world):
        assert per_rank_host_numas[r] == [drv.rank_to_numa[r]]


def test_share_host_table_posix_fd_per_numa_failure_cleans_up(monkeypatch, tmp_path):
    """If one NUMA leader fails cuMem alloc, all ranks clean up without deadlock."""
    drv = _FakeDriver(support_fabric=False)
    drv.rank_to_numa = {0: 0, 1: 0, 2: 1, 3: 1}
    _patch_env(monkeypatch, drv, tmp_path, chunk_bytes=4096)
    orig_create = eft._create_table

    def _fail_numa1(num_bytes, handle_type, *, numa_nodes, need_peer_export):
        if numa_nodes == (1,):
            raise MemoryError("simulated NUMA 1 reserve shortfall")
        return orig_create(
            num_bytes,
            handle_type,
            numa_nodes=numa_nodes,
            need_peer_export=need_peer_export,
        )

    monkeypatch.setattr(eft, "_create_table", _fail_numa1)
    world = 4
    grp = _FakeGroup(world)
    results: list = ["sentinel"] * world

    def worker(rank: int):
        drv.current_rank = rank
        results[rank] = eft.share_host_table(
            8192, grp.make_rank(rank), per_numa=True, local_numa=drv.rank_to_numa[rank]
        )

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert results == [None, None, None, None]
    assert list(tmp_path.iterdir()) == []
    assert drv._handles == {}


def test_numa_maps_parsing_and_shared_thp_warning_threshold(
    monkeypatch, tmp_path, caplog
):
    fake_maps = tmp_path / "numa_maps"
    fake_maps.write_text(
        "00007f0000200000 default file=/dev/shm/engram dirty=100 N0=80 N1=20\n"
    )
    nodes = engram_mod._parse_numa_maps_nodes(0x7F0000200000, str(fake_maps))
    assert nodes == {0: 80, 1: 20}
    assert (
        engram_mod._format_numa_distribution(nodes, local_numa=0)
        == "N0=80.0% N1=20.0%, local=N0, cross-NUMA=20.0%"
    )

    buf = bytearray(4096)
    mv = memoryview(buf)
    monkeypatch.setattr(
        engram_mod, "_parse_numa_maps_nodes", lambda _addr: {0: 80, 1: 20}
    )
    monkeypatch.setattr(engram_mod, "_current_device_numa_node", lambda: 0)

    # 95% coverage (< 99%) must emit WARNING with per-NUMA cross-NUMA telemetry.
    monkeypatch.setattr(engram_mod, "huge_page_mapped_bytes", lambda _m: 3891)
    with caplog.at_level(logging.INFO, logger=engram_mod.__name__):
        engram_mod._log_shared_huge_pages(mv, 4096)
    warn_recs = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warn_recs) == 1
    assert "huge pages back 95%" in warn_recs[0].getMessage()
    assert "cross-NUMA=20.0%" in warn_recs[0].getMessage()

    # 100% coverage (>= 99%) must emit INFO.
    caplog.clear()
    monkeypatch.setattr(engram_mod, "huge_page_mapped_bytes", lambda _m: 4096)
    with caplog.at_level(logging.INFO, logger=engram_mod.__name__):
        engram_mod._log_shared_huge_pages(mv, 4096)
    info_recs = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(info_recs) == 1
    assert "huge pages back 100%" in info_recs[0].getMessage()
