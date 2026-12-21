# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for CUDA VMM single-copy GPU-resident weight caching.

Exercises real `AF_UNIX` `SCM_RIGHTS` file-descriptor passing (including
multi-batch >128 FD transfers), incremental chunked cold populate, single-copy
eviction, concurrent 8-GPU access, crash/abort/OOM rollback, `PROT_READ` access
protection, HTTP health reporting, CLI `--evict`/`--status`, and storage layout
alignment math without requiring a physical GPU.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import mmap
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_test

# Load `vram_weight_holder.py` directly by file path so pure-stdlib tests run
# cleanly even on hosts without `torch` installed, matching standalone daemon
# execution.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_HOLDER_PATH = (
    _REPO_ROOT / "vllm" / "model_executor" / "model_loader" / "vram_weight_holder.py"
)
_spec = importlib.util.spec_from_file_location("vram_weight_holder_mod", _HOLDER_PATH)
assert _spec is not None and _spec.loader is not None
holder_mod = importlib.util.module_from_spec(_spec)
sys.modules["vram_weight_holder_mod"] = holder_mod
_spec.loader.exec_module(holder_mod)


def _make_backing_fd(size: int) -> int:
    """Create a real sharable anonymous FD on Linux (memfd) or macOS (temp file)."""
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("fake_vmm_slab", getattr(os, "MFD_CLOEXEC", 0))
        os.ftruncate(fd, size)
        return fd
    with tempfile.TemporaryFile() as tmp:
        tmp.truncate(size)
        return holder_mod.dup_cloexec(tmp.fileno())


class FakeVmmDriver:
    """Thread-safe in-memory CUDA VMM driver backed by real OS file descriptors.

    Tracks live and peak allocated bytes per GPU so tests can strictly assert
    the single-copy guarantee (no 2x VRAM spikes and zero handle leaks).
    """

    dlpack_device_type = 2

    def __init__(
        self,
        *,
        num_devices: int = 8,
        granularity: int = 4096,
        fail_create_after: int | None = None,
    ) -> None:
        self.num_devices = num_devices
        self._granularity = granularity
        self._fail_create_after = fail_create_after
        self._lock = threading.Lock()
        self._next_handle = 100
        self._create_count = 0
        # handle -> (device_index, size, fd, is_primary)
        self._handles: dict[int, tuple[int, int, int, bool]] = {}
        # Per-device live & peak bytes (primary `create()` allocations only)
        self.live_bytes: dict[int, int] = {i: 0 for i in range(num_devices)}
        self.peak_bytes: dict[int, int] = {i: 0 for i in range(num_devices)}
        # Virtual-address reservations: ptr -> (size, backing ctypes buf)
        self._reserved: dict[int, tuple[int, ctypes.Array[ctypes.c_uint8]]] = {}
        # Mapped chunks: (ptr, size) -> (handle, fd_dup)
        self._mapped: dict[tuple[int, int], tuple[int, int]] = {}
        # Access log: (ptr, size, device_index, read_only)
        self.access_log: list[tuple[int, int, int, bool]] = []
        self.uuids = {
            i: f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(num_devices)
        }

    def init_driver(self) -> None:
        return None

    def ensure_context(self, device_index: int) -> None:
        return None

    def device_count(self) -> int:
        return self.num_devices

    def device_uuid(self, device_index: int) -> str:
        return self.uuids[device_index]

    def granularity(self, device_index: int, export_handle_types: int = 0) -> int:
        return self._granularity

    def create(self, size: int, device_index: int, export_handle_types: int = 0) -> int:
        assert size > 0 and size % self._granularity == 0
        assert export_handle_types == holder_mod.MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        with self._lock:
            self._create_count += 1
            if (
                self._fail_create_after is not None
                and self._create_count > self._fail_create_after
            ):
                raise RuntimeError("Simulated CUDA_ERROR_OUT_OF_MEMORY")
            fd = _make_backing_fd(size)
            handle = self._next_handle
            self._next_handle += 1
            self._handles[handle] = (device_index, size, fd, True)
            self.live_bytes[device_index] = self.live_bytes.get(device_index, 0) + size
            self.peak_bytes[device_index] = max(
                self.peak_bytes.get(device_index, 0),
                self.live_bytes[device_index],
            )
            return handle

    def export_fd(self, handle: int) -> int:
        with self._lock:
            _, _, fd, _ = self._handles[handle]
            return holder_mod.dup_cloexec(fd)

    def import_fd(self, fd: int) -> int:
        dup = holder_mod.dup_cloexec(fd)
        size = os.fstat(dup).st_size
        with self._lock:
            handle = self._next_handle
            self._next_handle += 1
            self._handles[handle] = (-1, size, dup, False)
            return handle

    def release(self, handle: int) -> None:
        with self._lock:
            entry = self._handles.pop(handle, None)
            if entry is None:
                return
            dev_idx, size, fd, is_primary = entry
            if is_primary:
                self.live_bytes[dev_idx] -= size
        holder_mod.close_fds_quietly([fd])

    def reserve(self, size: int) -> int:
        buf = (ctypes.c_uint8 * size)()
        ptr = ctypes.addressof(buf)
        with self._lock:
            self._reserved[ptr] = (size, buf)
        return ptr

    def free_reserved(self, ptr: int, size: int) -> None:
        with self._lock:
            rec = self._reserved.pop(ptr, None)
            assert rec is not None and rec[0] == size

    def map(self, ptr: int, size: int, handle: int) -> None:
        with self._lock:
            _, h_size, fd, _ = self._handles[handle]
            assert h_size == size
            self._mapped[(ptr, size)] = (handle, holder_mod.dup_cloexec(fd))

    def unmap(self, ptr: int, size: int) -> None:
        with self._lock:
            entry = self._mapped.pop((ptr, size), None)
        if entry is not None:
            holder_mod.close_fds_quietly([entry[1]])

    def set_access(
        self,
        ptr: int,
        size: int,
        device_index: int,
        *,
        read_only: bool = False,
    ) -> None:
        with self._lock:
            self.access_log.append((ptr, size, device_index, read_only))

    def active_handle_count(self) -> int:
        with self._lock:
            return len(self._handles)


def _start_holder(
    driver: FakeVmmDriver,
    *,
    health_port: int | None = None,
    min_chunk_bytes: int = 4096,
):
    # macOS AF_UNIX path limit is 104 bytes; keep socket path short under /tmp.
    sock_dir = Path(tempfile.mkdtemp(prefix="vmmh-"))
    sock_path = str(sock_dir / "h.sock")
    holder = holder_mod.VramWeightHolder(
        socket_path=sock_path,
        driver=driver,
        health_port=health_port,
        min_chunk_bytes=min_chunk_bytes,
    )
    holder.bind()
    thread = threading.Thread(
        target=holder.serve_forever,
        kwargs={"install_signals": False},
        daemon=True,
    )
    thread.start()
    return holder, thread, sock_path, sock_dir


def _stop_holder(holder, thread: threading.Thread, sock_dir: Path) -> None:
    holder.request_stop()
    thread.join(timeout=5.0)
    holder.close()
    for p in sock_dir.glob("*"):
        p.unlink(missing_ok=True)
    sock_dir.rmdir()


def _write_fd_pattern(fd: int, size: int, seed: int) -> bytes:
    data = bytes(((seed + i) % 251) for i in range(size))
    with mmap.mmap(fd, size) as mm:
        mm[:] = data
    return data


def _read_fd_bytes(fd: int, size: int) -> bytes:
    with mmap.mmap(fd, size, access=mmap.ACCESS_READ) as mm:
        return bytes(mm[:])


def test_plan_chunk_sizes_and_alignment() -> None:
    assert holder_mod.plan_chunk_sizes(0, 4096, 8192) == (0, [])
    aligned, chunks = holder_mod.plan_chunk_sizes(10000, 4096, 8192)
    assert aligned == 12288
    assert chunks == [8192, 4096]
    aligned2, chunks2 = holder_mod.plan_chunk_sizes(51 * (1 << 30), 2 << 20, 256 << 20)
    assert aligned2 == 51 * (1 << 30)
    assert len(chunks2) == 204
    assert sum(chunks2) == aligned2
    assert all(c == (256 << 20) for c in chunks2)


def test_vmm_driver_prot_read_flag() -> None:
    """Verify `vllm/utils/vmm_driver.py` sets `PROT_READ=1` when `read_only=True`."""
    vmm_path = _REPO_ROOT / "vllm" / "utils" / "vmm_driver.py"
    src = vmm_path.read_text(encoding="utf-8")
    assert "_MEM_ACCESS_FLAGS_PROT_READ = 1" in src
    assert "_MEM_ACCESS_FLAGS_PROT_READWRITE = 3" in src
    assert "read_only: bool = False" in src


def test_plan_storage_layout_alignment_and_data_ptr_order() -> None:
    """GPU storages sort by ascending `data_ptr` with 512-byte alignment and
    CPU storages pack with 64-byte alignment."""
    specs = [
        (0, "cuda", 100, 0x3000),
        (1, "cpu", 33, 0x1000),
        (2, "cuda", 700, 0x1000),
        (3, "cuda", 0, 0x0),
        (4, "cuda", 512, 0x2000),
        (5, "cpu", 64, 0x2000),
    ]
    plan = holder_mod.plan_storage_layout(specs)
    # Ascending data_ptr order: idx 2 (0x1000), idx 4 (0x2000), idx 0 (0x3000)
    assert plan.gpu_order == [2, 4, 0]
    assert plan.gpu_offsets[2] == 0
    assert plan.gpu_offsets[4] == 1024  # round_up(700, 512)
    assert plan.gpu_offsets[0] == 1536  # 1024 + 512
    assert plan.total_gpu_bytes == 1636
    assert 3 not in plan.gpu_offsets
    assert plan.cpu_order == [1, 5]
    assert plan.cpu_offsets[1] == 0
    assert plan.cpu_offsets[5] == 64  # round_up(33, 64)
    assert plan.total_cpu_bytes == 128


def test_cold_chunked_populate_warm_hit_and_data_integrity() -> None:
    drv = FakeVmmDriver(num_devices=4, granularity=4096)
    holder, thread, sock_path, sock_dir = _start_holder(drv)
    try:
        gpu_uuid = drv.device_uuid(1)
        manifest = {
            "schema": 1,
            "role": "target",
            "storages": [{"nbytes": 20000, "device": "cuda", "slab_offset": 0}],
            "tensors": {
                "w": {
                    "storage": 0,
                    "offset": 0,
                    "shape": [20000],
                    "stride": [1],
                    "dtype": "uint8",
                    "is_param": True,
                }
            },
            "aliases": {},
            "attrs": {"_humming_w13_paired_gate_up": True},
            "scales": {"layer0": {"k_scale_float": 1.25}},
        }
        norm_id = {"version": 9, "config": {"tp": 8}, "env": {"VLLM_FOO": "1"}}

        # 1. Cold miss
        with holder_mod.VramHolderClient(sock_path) as client:
            resp, fds = client.get(
                gpu_uuid=gpu_uuid,
                device_index=1,
                role="target",
                cache_key="key-v1",
                norm_identity=norm_id,
            )
            assert resp["hit"] is False
            assert resp["reason"] == "empty"
            assert fds == []

            # 2. Incremental chunked cold populate (3 chunks: 8192 + 8192 + 4096)
            begin = client.begin_write(
                gpu_uuid=gpu_uuid,
                device_index=1,
                role="target",
                cache_key="key-v1",
                norm_identity=norm_id,
                total_bytes=20000,
                chunk_bytes=8192,
            )
            assert begin["chunk_sizes"] == [8192, 8192, 4096]
            assert begin["aligned_total_bytes"] == 20480
            assert drv.live_bytes[1] == 0  # No physical VRAM allocated yet!

            expected_chunks: list[bytes] = []
            for idx, expected_sz in enumerate(begin["chunk_sizes"]):
                fd, sz = client.alloc_chunk(begin["session_id"], idx)
                try:
                    assert sz == expected_sz
                    expected_chunks.append(_write_fd_pattern(fd, sz, seed=idx * 37 + 5))
                finally:
                    os.close(fd)
                # Allocation grows incrementally one chunk at a time
                assert drv.live_bytes[1] == sum(begin["chunk_sizes"][: idx + 1])

            # Attach an optional CPU memfd as well
            cpu_fd = _make_backing_fd(128)
            cpu_expected = _write_fd_pattern(cpu_fd, 128, seed=99)
            try:
                commit = client.commit_write(
                    begin["session_id"],
                    manifest,
                    cpu_memfd=cpu_fd,
                    cpu_memfd_size=128,
                )
            finally:
                os.close(cpu_fd)
            assert commit["total_bytes"] == 20480
            assert drv.live_bytes[1] == 20480

        # 3. Warm hit (exact key)
        with holder_mod.VramHolderClient(sock_path) as client:
            mem = client.get_memory(gpu_uuid=gpu_uuid, device_index=1)
            assert mem["total_bytes"] == 20480
            assert mem["by_role"] == {"target": 20480}

            resp, fds = client.get(
                gpu_uuid=gpu_uuid,
                device_index=1,
                role="target",
                cache_key="key-v1",
            )
            try:
                assert resp["hit"] is True
                assert resp["has_cpu_memfd"] is True
                assert resp["cpu_memfd_size"] == 128
                assert len(fds) == 4  # 3 GPU chunks + 1 CPU memfd
                for i, sz in enumerate(resp["chunk_sizes"]):
                    assert _read_fd_bytes(fds[i], sz) == expected_chunks[i]
                assert _read_fd_bytes(fds[3], 128) == cpu_expected
                assert resp["manifest"]["scales"] == {"layer0": {"k_scale_float": 1.25}}
            finally:
                holder_mod.close_fds_quietly(fds)

            # 4. Warm hit under IGNORE_CODE_HASH (different key, same norm_identity)
            resp2, fds2 = client.get(
                gpu_uuid=gpu_uuid,
                device_index=1,
                role="target",
                cache_key="key-v2-different-code-hash",
                norm_identity=norm_id,
            )
            try:
                assert resp2["hit"] is True
                assert len(fds2) == 4
            finally:
                holder_mod.close_fds_quietly(fds2)

        # Single-copy guarantee: peak VRAM on GPU 1 never exceeded 1x slab size
        assert drv.peak_bytes[1] == 20480
    finally:
        _stop_holder(holder, thread, sock_dir)
    assert drv.active_handle_count() == 0
    assert drv.live_bytes[1] == 0


def test_single_copy_eviction_on_key_mismatch_and_role_isolation() -> None:
    """New key for `target` evicts old `target` BEFORE allocating (never 2x),
    while preserving `dspark` draft slab on the same GPU."""
    drv = FakeVmmDriver(num_devices=2, granularity=4096)
    holder, thread, sock_path, sock_dir = _start_holder(drv)
    try:
        gpu_uuid = drv.device_uuid(0)
        with holder_mod.VramHolderClient(sock_path) as client:
            for role, key, size in (
                ("target", "t-v1", 16384),
                ("dspark", "d-v1", 4096),
            ):
                b = client.begin_write(
                    gpu_uuid=gpu_uuid,
                    device_index=0,
                    role=role,
                    cache_key=key,
                    norm_identity=None,
                    total_bytes=size,
                    chunk_bytes=8192,
                )
                for idx in range(len(b["chunk_sizes"])):
                    fd, _ = client.alloc_chunk(b["session_id"], idx)
                    os.close(fd)
                client.commit_write(
                    b["session_id"],
                    {"role": role, "storages": [], "tensors": {}},
                )

            assert drv.live_bytes[0] == 16384 + 4096
            assert drv.peak_bytes[0] == 16384 + 4096

            miss, fds = client.get(
                gpu_uuid=gpu_uuid, device_index=0, role="target", cache_key="t-v2"
            )
            assert miss["hit"] is False
            assert miss["reason"] == "key_mismatch"
            assert miss["held_bytes"] == 16384
            assert fds == []

            # BEGIN_WRITE for t-v2 MUST evict t-v1 BEFORE allocating a single byte!
            b2 = client.begin_write(
                gpu_uuid=gpu_uuid,
                device_index=0,
                role="target",
                cache_key="t-v2",
                norm_identity=None,
                total_bytes=16384,
                chunk_bytes=8192,
            )
            assert b2["evicted_bytes"] == 16384
            assert drv.live_bytes[0] == 4096  # Only dspark remains!

            for idx in range(len(b2["chunk_sizes"])):
                fd, _ = client.alloc_chunk(b2["session_id"], idx)
                os.close(fd)
            client.commit_write(
                b2["session_id"],
                {"role": "target", "storages": [], "tensors": {}},
            )

            assert drv.peak_bytes[0] == 16384 + 4096
            assert drv.live_bytes[0] == 16384 + 4096

            dhit, dfds = client.get(
                gpu_uuid=gpu_uuid, device_index=0, role="dspark", cache_key="d-v1"
            )
            try:
                assert dhit["hit"] is True
            finally:
                holder_mod.close_fds_quietly(dfds)
    finally:
        _stop_holder(holder, thread, sock_dir)
    assert drv.active_handle_count() == 0


def test_batched_scm_rights_over_128_fds() -> None:
    """Exercise >128 chunks (205 chunks, like 51 GiB / 256 MiB) across multiple
    `SCM_RIGHTS` batches without truncation or FD leak."""
    drv = FakeVmmDriver(num_devices=1, granularity=4096)
    holder, thread, sock_path, sock_dir = _start_holder(drv)
    try:
        num_chunks = 205
        total_bytes = num_chunks * 4096
        with holder_mod.VramHolderClient(sock_path) as client:
            b = client.begin_write(
                gpu_uuid=drv.device_uuid(0),
                device_index=0,
                role="target",
                cache_key="big-205",
                norm_identity=None,
                total_bytes=total_bytes,
                chunk_bytes=4096,
            )
            assert len(b["chunk_sizes"]) == num_chunks
            for idx in range(num_chunks):
                fd, sz = client.alloc_chunk(b["session_id"], idx)
                try:
                    with mmap.mmap(fd, sz) as mm:
                        mm[0] = idx % 256
                finally:
                    os.close(fd)
            client.commit_write(b["session_id"], {"storages": [], "tensors": {}})

            resp, fds = client.get(
                gpu_uuid=drv.device_uuid(0),
                device_index=0,
                role="target",
                cache_key="big-205",
            )
            try:
                assert resp["hit"] is True
                assert len(fds) == num_chunks
                for idx, fd in enumerate(fds):
                    with mmap.mmap(fd, 4096, access=mmap.ACCESS_READ) as mm:
                        assert mm[0] == idx % 256
            finally:
                holder_mod.close_fds_quietly(fds)
    finally:
        _stop_holder(holder, thread, sock_dir)
    assert drv.active_handle_count() == 0


def test_corrupt_partial_upload_oom_and_disconnect_rollback() -> None:
    """Partial commit is rejected; mid-write OOM and abrupt client disconnect
    automatically release all allocated chunks so zero VRAM leaks."""
    drv = FakeVmmDriver(num_devices=1, granularity=4096)
    holder, thread, sock_path, sock_dir = _start_holder(drv)
    try:
        gpu_uuid = drv.device_uuid(0)
        # 1. Partial commit (missing chunk 2) -> error; disconnect -> auto rollback
        client = holder_mod.VramHolderClient(sock_path).connect()
        b = client.begin_write(
            gpu_uuid=gpu_uuid,
            device_index=0,
            role="target",
            cache_key="partial",
            norm_identity=None,
            total_bytes=12288,
            chunk_bytes=4096,
        )
        for idx in (0, 1):
            fd, _ = client.alloc_chunk(b["session_id"], idx)
            os.close(fd)
        assert drv.live_bytes[0] == 8192

        with pytest.raises(RuntimeError, match="unallocated chunks"):
            client.commit_write(b["session_id"], {"storages": [], "tensors": {}})

        client.close()
        deadline = time.monotonic() + 3.0
        while drv.live_bytes[0] != 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert drv.live_bytes[0] == 0
        assert drv.active_handle_count() == 0

        # 2. Explicit ABORT_WRITE frees chunks synchronously
        with holder_mod.VramHolderClient(sock_path) as c2:
            b2 = c2.begin_write(
                gpu_uuid=gpu_uuid,
                device_index=0,
                role="target",
                cache_key="aborted",
                norm_identity=None,
                total_bytes=8192,
                chunk_bytes=4096,
            )
            fd, _ = c2.alloc_chunk(b2["session_id"], 0)
            os.close(fd)
            assert drv.live_bytes[0] == 4096
            ab = c2.abort_write(b2["session_id"])
            assert ab["freed_bytes"] == 4096
            assert drv.live_bytes[0] == 0
    finally:
        _stop_holder(holder, thread, sock_dir)

    # 3. Simulated CUDA OOM on chunk 3 cleans up chunks 0 & 1 cleanly
    oom_drv = FakeVmmDriver(num_devices=1, granularity=4096, fail_create_after=2)
    h2, t2, sp2, sd2 = _start_holder(oom_drv)
    try:
        with holder_mod.VramHolderClient(sp2) as c3:
            b3 = c3.begin_write(
                gpu_uuid=oom_drv.device_uuid(0),
                device_index=0,
                role="target",
                cache_key="oom-test",
                norm_identity=None,
                total_bytes=12288,
                chunk_bytes=4096,
            )
            for idx in (0, 1):
                fd, _ = c3.alloc_chunk(b3["session_id"], idx)
                os.close(fd)
            with pytest.raises(RuntimeError, match="CUDA_ERROR_OUT_OF_MEMORY"):
                c3.alloc_chunk(b3["session_id"], 2)
            assert oom_drv.live_bytes[0] == 8192
        deadline = time.monotonic() + 3.0
        while oom_drv.live_bytes[0] != 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert oom_drv.live_bytes[0] == 0
        assert oom_drv.active_handle_count() == 0
    finally:
        _stop_holder(h2, t2, sd2)


def test_concurrent_8_gpu_populate_and_warm_hits() -> None:
    """8 worker threads concurrently populate and hit GPUs 0..7 in parallel."""
    drv = FakeVmmDriver(num_devices=8, granularity=4096)
    holder, thread, sock_path, sock_dir = _start_holder(drv)
    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    def worker(gpu_idx: int) -> None:
        try:
            gpu_uuid = drv.device_uuid(gpu_idx)
            barrier.wait()
            with holder_mod.VramHolderClient(sock_path) as client:
                b = client.begin_write(
                    gpu_uuid=gpu_uuid,
                    device_index=gpu_idx,
                    role="target",
                    cache_key=f"rank-{gpu_idx}",
                    norm_identity=None,
                    total_bytes=16384,
                    chunk_bytes=4096,
                )
                expected: list[bytes] = []
                for idx, sz in enumerate(b["chunk_sizes"]):
                    fd, _ = client.alloc_chunk(b["session_id"], idx)
                    try:
                        expected.append(
                            _write_fd_pattern(fd, sz, seed=gpu_idx * 17 + idx)
                        )
                    finally:
                        os.close(fd)
                client.commit_write(
                    b["session_id"],
                    {"rank": gpu_idx, "storages": [], "tensors": {}},
                )
            barrier.wait()
            with holder_mod.VramHolderClient(sock_path) as client:
                resp, fds = client.get(
                    gpu_uuid=gpu_uuid,
                    device_index=gpu_idx,
                    role="target",
                    cache_key=f"rank-{gpu_idx}",
                )
                try:
                    assert resp["hit"] is True
                    assert resp["manifest"]["rank"] == gpu_idx
                    assert len(fds) == 4
                    for idx, fd in enumerate(fds):
                        assert _read_fd_bytes(fd, 4096) == expected[idx]
                finally:
                    holder_mod.close_fds_quietly(fds)
        except Exception as exc:
            errors.append(exc)

    try:
        workers = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15.0)
        assert not errors
        for i in range(8):
            assert drv.live_bytes[i] == 16384
            assert drv.peak_bytes[i] == 16384
    finally:
        _stop_holder(holder, thread, sock_dir)
    assert drv.active_handle_count() == 0


def test_health_endpoint_and_cli_status_evict(capsys) -> None:
    """Verify HTTP `/health`, CLI `--status`, and CLI `--evict` end-to-end."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    drv = FakeVmmDriver(num_devices=2, granularity=4096)
    holder, thread, sock_path, sock_dir = _start_holder(drv, health_port=port)
    try:
        with holder_mod.VramHolderClient(sock_path) as client:
            b = client.begin_write(
                gpu_uuid=drv.device_uuid(0),
                device_index=0,
                role="target",
                cache_key="k1",
                norm_identity=None,
                total_bytes=8192,
                chunk_bytes=4096,
            )
            for idx in range(len(b["chunk_sizes"])):
                fd, _ = client.alloc_chunk(b["session_id"], idx)
                os.close(fd)
            client.commit_write(b["session_id"], {"storages": [], "tensors": {}})

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["total_bytes"] == 8192
        assert len(health["slabs"]) == 1

        rc = holder_mod.main(["--status", "--socket", sock_path])
        assert rc == 0
        st = json.loads(capsys.readouterr().out)
        assert st["total_bytes"] == 8192

        rc = holder_mod.main(["--evict", "--socket", sock_path])
        assert rc == 0
        ev = json.loads(capsys.readouterr().out)
        assert ev["evicted_count"] == 1
        assert ev["evicted_bytes"] == 8192
        assert drv.live_bytes[0] == 0
        assert drv.active_handle_count() == 0
    finally:
        _stop_holder(holder, thread, sock_dir)


def test_vram_mapped_slab_prot_read_and_multi_dtype_views() -> None:
    """Verify `VramMappedSlab` maps FDs into one contiguous VA range, flips to
    `PROT_READ`, supports zero-copy multi-dtype strided views, and cleans up."""
    torch = pytest.importorskip("torch")
    from vllm.model_executor.model_loader.weight_snapshot_vram import (
        VramMappedSlab,
    )
    from vllm.preload.weight_seed.utils import rebuild_tensors

    drv = FakeVmmDriver(num_devices=1, granularity=4096)
    h0 = drv.create(4096, 0, holder_mod.MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    h1 = drv.create(4096, 0, holder_mod.MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)
    fd0 = drv.export_fd(h0)
    fd1 = drv.export_fd(h1)

    slab = VramMappedSlab.from_fds(
        [fd0, fd1], [4096, 4096], device_index=0, read_only=True, driver=drv
    )
    assert slab.aligned_total_bytes == 8192
    assert slab.read_only is True
    assert drv.access_log[-1] == (slab.base_ptr, 8192, 0, True)

    base_u8 = torch.zeros(8192, dtype=torch.uint8)
    manifest = {
        "storages": [
            {"nbytes": 256, "device": "cpu", "slab_offset": 0},
            {"nbytes": 256, "device": "cpu", "slab_offset": 512},
            {"nbytes": 64, "device": "cpu", "slab_offset": 1024},
        ],
        "tensors": {
            "bf16_w": {
                "storage": 0,
                "offset": 0,
                "shape": [8, 16],
                "stride": [16, 1],
                "dtype": "bfloat16",
                "is_param": True,
            },
            "fp8_w": {
                "storage": 1,
                "offset": 0,
                "shape": [16, 16],
                "stride": [1, 16],  # transposed non-contiguous view
                "dtype": "float8_e4m3fn",
                "is_param": True,
            },
            "i32_s": {
                "storage": 2,
                "offset": 0,
                "shape": [16],
                "stride": [1],
                "dtype": "int32",
                "is_param": False,
            },
        },
    }
    buffers = [
        base_u8[0:256],
        base_u8[512:768],
        base_u8[1024:1088],
    ]
    rebuilt = rebuild_tensors(manifest, buffers)
    assert rebuilt["bf16_w"].dtype == torch.bfloat16
    assert rebuilt["bf16_w"].data_ptr() == base_u8.data_ptr()
    assert rebuilt["fp8_w"].dtype == torch.float8_e4m3fn
    assert rebuilt["fp8_w"].stride() == (1, 16)
    assert rebuilt["fp8_w"].data_ptr() == base_u8.data_ptr() + 512
    assert rebuilt["i32_s"].dtype == torch.int32
    assert rebuilt["i32_s"].data_ptr() == base_u8.data_ptr() + 1024

    slab.close()
    drv.release(h0)
    drv.release(h1)
    assert drv.active_handle_count() == 0
    assert drv._reserved == {}
    assert drv._mapped == {}


def test_external_weight_charges_eviction_accounting() -> None:
    """Verify `ExternalWeightCharges` tracks per-role eviction cleanly."""
    pytest.importorskip("torch")
    from vllm.preload.utils import (
        ExternalWeightCharges,
        record_external_weight_charge,
        record_external_weight_eviction,
    )

    charges = ExternalWeightCharges()
    with charges.track():
        record_external_weight_charge("vram_snapshot:/s:gpu0:target", 50 << 30)
        record_external_weight_charge("vram_snapshot:/s:gpu0:dspark", 1 << 30)
        assert charges.current_bytes == 51 << 30
        record_external_weight_eviction("vram_snapshot:/s:gpu0:dspark", 1 << 30)
        assert charges.current_bytes == 50 << 30
        assert charges.evicted_bytes == 1 << 30


def test_default_2gib_chunk_env_override_tail_sizing_and_legacy_256mib_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default VMM chunk size is 2 GiB (cutting 191.31 GiB B300 slabs from 766
    to 96 chunks), small models allocate an exact tail chunk without wasting
    VRAM, `VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB` overrides and clamps cleanly,
    and existing 256 MiB daemon slabs remain 100% readable."""
    assert holder_mod.DEFAULT_CHUNK_MB == 2048
    assert holder_mod.DEFAULT_CHUNK_BYTES == 2 << 30
    assert holder_mod.DEFAULT_CHUNK_BYTES == holder_mod.MAX_CHUNK_BYTES

    # B300 191.31 GiB slab -> 96 chunks (95 * 2 GiB + exact tail) instead of 766.
    b300_bytes = int(191.31 * (1 << 30))
    aligned_b300, b300_chunks = holder_mod.plan_chunk_sizes(b300_bytes, 2 << 20)
    assert len(b300_chunks) == 96
    assert b300_chunks[:95] == [2 << 30] * 95
    assert b300_chunks[-1] == aligned_b300 - 95 * (2 << 30)
    assert 0 < b300_chunks[-1] < (2 << 30)

    # Small 300 MiB model -> 1 exact 300 MiB tail chunk (0 wasted VRAM).
    aligned_small, small_chunks = holder_mod.plan_chunk_sizes(300 << 20, 2 << 20)
    assert aligned_small == 300 << 20
    assert small_chunks == [300 << 20]

    # Env override & clamping in standalone holder + weight_snapshot_vram.
    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB", raising=False)
    assert holder_mod.resolve_default_chunk_bytes() == 2 << 30
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB", "1024")
    assert holder_mod.resolve_default_chunk_bytes() == 1 << 30
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB", "4")
    assert holder_mod.resolve_default_chunk_bytes() == holder_mod.MIN_CHUNK_BYTES
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB", "8192")
    assert holder_mod.resolve_default_chunk_bytes() == holder_mod.MAX_CHUNK_BYTES
    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB", raising=False)

    import vllm.envs as envs
    from vllm.model_executor.model_loader.weight_snapshot_vram import _vram_chunk_bytes

    assert envs.VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB == 2048
    assert _vram_chunk_bytes() == 2 << 30
    monkeypatch.setenv("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB", "512")
    assert _vram_chunk_bytes() == 512 << 20
    monkeypatch.delenv("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB", raising=False)

    # Legacy multi-chunk (e.g. 256 MiB-equivalent) slab already resident in
    # daemon remains 100% readable by VramMappedSlab.from_fds under 2 GiB default.
    drv = FakeVmmDriver(num_devices=1, granularity=4096)
    holder, thread, sock_path, sock_dir = _start_holder(drv)
    try:
        with holder_mod.VramHolderClient(sock_path) as client:
            begin = client.begin_write(
                gpu_uuid=drv.device_uuid(0),
                device_index=0,
                role="target",
                cache_key="legacy-256m-layout",
                norm_identity=None,
                total_bytes=10000,
                chunk_bytes=4096,
            )
            assert begin["chunk_sizes"] == [4096, 4096, 4096]
            written: list[bytes] = []
            for idx, sz in enumerate(begin["chunk_sizes"]):
                fd, alloc_sz = client.alloc_chunk(begin["session_id"], idx)
                try:
                    assert alloc_sz == sz
                    written.append(_write_fd_pattern(fd, sz, seed=idx + 11))
                finally:
                    os.close(fd)
            client.commit_write(begin["session_id"], {"storages": [], "tensors": {}})

            hit, fds = client.get(
                gpu_uuid=drv.device_uuid(0),
                device_index=0,
                role="target",
                cache_key="legacy-256m-layout",
            )
            assert hit["hit"] is True
            assert hit["chunk_sizes"] == [4096, 4096, 4096]
            from vllm.model_executor.model_loader.weight_snapshot_vram import (
                VramMappedSlab,
            )

            slab = VramMappedSlab.from_fds(
                fds, hit["chunk_sizes"], device_index=0, read_only=True, driver=drv
            )
            assert slab.aligned_total_bytes == 12288
            slab.close()
    finally:
        _stop_holder(holder, thread, sock_dir)
