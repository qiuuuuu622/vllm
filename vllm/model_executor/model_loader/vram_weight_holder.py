# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent standalone CUDA VMM weight holder daemon & Unix-socket protocol.

Holds post-processed, per-rank GPU model weights in a single physical CUDA VMM
allocation (`cuMemCreate` + `CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`) per
`(gpu, role)` across vLLM hot-restarts so workers zero-copy map them in <0.2s
without consuming host `/dev/shm` RAM.

This module intentionally has ZERO top-level `torch` or heavy `vllm` imports:
- It can run as a tiny pure-Python + `ctypes` (`libcuda.so.1`) helper process
  (~25 MiB RSS, zero PyTorch CUDA context) alongside `vllm warm-pool` without
  ever initializing CUDA in a `fork()` zygote parent.
- It can be invoked directly (`python3 .../vram_weight_holder.py serve ...`) or
  as a module (`python3 -m vllm.model_executor.model_loader.vram_weight_holder`).
"""

from __future__ import annotations

import argparse
import array
import contextlib
import ctypes
import fcntl
import http.server
import json
import os
import resource
import signal
import socket
import stat
import struct
import sys
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_VRAM_HOLDER_SOCKET = "/run/vllm-warm-pool/vram-weights.sock"
DEFAULT_CHUNK_MB = 2048
DEFAULT_CHUNK_BYTES = DEFAULT_CHUNK_MB << 20  # 2 GiB chunks -> ~8x fewer VMM ioctls
MIN_CHUNK_BYTES = 16 << 20
MAX_CHUNK_BYTES = 2 << 30
MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
GPU_SLAB_ALIGNMENT = 512
CPU_SLAB_ALIGNMENT = 64

_LEN_STRUCT = struct.Struct("!Q")
_FD_BATCH_SIZE = 128
_MAX_HEADER_BYTES = 64 << 20
_MAX_FDS = 1 << 16
_DEFAULT_CLIENT_TIMEOUT_S = 60.0
_WRITE_CLIENT_TIMEOUT_S = 600.0
_TARGET_NOFILE = 65536


def _log(msg: str) -> None:
    sys.stderr.write(f"[vram-weight-holder pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def resolve_default_chunk_bytes() -> int:
    """Resolve default VMM chunk size in bytes, honoring
    `VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB` (default 2048 MiB = 2 GiB)."""
    raw = os.environ.get("VLLM_WEIGHT_SNAPSHOT_VRAM_CHUNK_MB")
    if raw is None or not raw.strip():
        return DEFAULT_CHUNK_BYTES
    try:
        mb = int(raw.strip())
    except ValueError:
        return DEFAULT_CHUNK_BYTES
    return max(MIN_CHUNK_BYTES, min(mb << 20, MAX_CHUNK_BYTES))


def round_up(value: int, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return ((value + multiple - 1) // multiple) * multiple


def plan_chunk_sizes(
    total_bytes: int,
    granularity: int,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> tuple[int, list[int]]:
    """Split `total_bytes` (rounded up to `granularity`) into VMM chunk sizes."""
    if total_bytes < 0:
        raise ValueError(f"total_bytes must be non-negative, got {total_bytes}")
    if granularity <= 0:
        raise ValueError(f"granularity must be positive, got {granularity}")
    if total_bytes == 0:
        return 0, []
    aligned_total = round_up(total_bytes, granularity)
    clamped_chunk = max(granularity, round_up(max(1, chunk_bytes), granularity))
    chunks: list[int] = []
    remaining = aligned_total
    while remaining > 0:
        size = min(clamped_chunk, remaining)
        chunks.append(size)
        remaining -= size
    return aligned_total, chunks


@dataclass(frozen=True, slots=True)
class PackedStoragePlan:
    """Deterministic offset plan for packing model storages into VMM + memfd."""

    gpu_order: list[int]
    gpu_offsets: dict[int, int]
    total_gpu_bytes: int
    cpu_order: list[int]
    cpu_offsets: dict[int, int]
    total_cpu_bytes: int


def plan_storage_layout(
    storage_specs: Sequence[tuple[int, str, int, int]],
    *,
    gpu_alignment: int = GPU_SLAB_ALIGNMENT,
    cpu_alignment: int = CPU_SLAB_ALIGNMENT,
) -> PackedStoragePlan:
    """Pack `(storage_index, device_type, nbytes, data_ptr)` into aligned slabs.

    GPU storages are ordered by ascending `data_ptr` so chunked cold streaming
    drains PyTorch/CuMem allocator segments contiguously and frees each segment
    immediately instead of pinning fragmented blocks across the whole load.
    """
    gpu_entries = [
        (data_ptr, idx, nbytes)
        for idx, dev_type, nbytes, data_ptr in storage_specs
        if dev_type != "cpu" and nbytes > 0
    ]
    gpu_entries.sort(key=lambda item: (item[0], item[1]))

    gpu_order: list[int] = []
    gpu_offsets: dict[int, int] = {}
    cursor = 0
    for _ptr, idx, nbytes in gpu_entries:
        offset = round_up(cursor, gpu_alignment) if cursor else 0
        gpu_order.append(idx)
        gpu_offsets[idx] = offset
        cursor = offset + nbytes
    total_gpu_bytes = cursor

    cpu_order: list[int] = []
    cpu_offsets: dict[int, int] = {}
    cpu_cursor = 0
    for idx, dev_type, nbytes, _ptr in storage_specs:
        if dev_type != "cpu" or nbytes <= 0:
            continue
        offset = round_up(cpu_cursor, cpu_alignment) if cpu_cursor else 0
        cpu_order.append(idx)
        cpu_offsets[idx] = offset
        cpu_cursor = offset + nbytes
    total_cpu_bytes = cpu_cursor

    return PackedStoragePlan(
        gpu_order=gpu_order,
        gpu_offsets=gpu_offsets,
        total_gpu_bytes=total_gpu_bytes,
        cpu_order=cpu_order,
        cpu_offsets=cpu_offsets,
        total_cpu_bytes=total_cpu_bytes,
    )


def dup_cloexec(fd: int) -> int:
    """Duplicate `fd` with `FD_CLOEXEC` set atomically where supported."""
    f_dupfd_cloexec = getattr(fcntl, "F_DUPFD_CLOEXEC", None)
    if f_dupfd_cloexec is not None:
        return fcntl.fcntl(fd, f_dupfd_cloexec, 0)
    new_fd = os.dup(fd)
    try:
        os.set_inheritable(new_fd, False)
    except BaseException:
        os.close(new_fd)
        raise
    return new_fd


def close_fds_quietly(fds: Sequence[int]) -> None:
    for fd in fds:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _current_uid() -> int:
    getuid = getattr(os, "getuid", None)
    return getuid() if getuid is not None else -1


def verify_peer_is_owner(conn: socket.socket) -> None:
    """Reject Unix-socket peers running under a different UID (Linux SO_PEERCRED)."""
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is None:
        return
    try:
        creds = conn.getsockopt(socket.SOL_SOCKET, so_peercred, struct.calcsize("3i"))
        _, peer_uid, _ = struct.unpack("3i", creds)
    except OSError:
        return
    uid = _current_uid()
    if uid != -1 and peer_uid != uid:
        raise PermissionError(
            f"Rejecting VRAM weight holder connection from uid {peer_uid} "
            f"(expected {uid})"
        )


def verify_socket_owner(socket_path: str) -> None:
    """Ensure `socket_path` and parent dir are not symlinks owned by others."""
    parent = os.path.dirname(os.path.abspath(socket_path))
    pinfo = os.lstat(parent)
    if stat.S_ISLNK(pinfo.st_mode) or not stat.S_ISDIR(pinfo.st_mode):
        raise OSError(f"Invalid VRAM holder socket directory: {parent}")
    sinfo = os.lstat(socket_path)
    if stat.S_ISLNK(sinfo.st_mode) or not stat.S_ISSOCK(sinfo.st_mode):
        raise OSError(f"Invalid VRAM holder socket path: {socket_path}")
    uid = _current_uid()
    if uid != -1 and sinfo.st_uid != uid:
        raise PermissionError(
            f"VRAM holder socket {socket_path} is owned by uid {sinfo.st_uid}, "
            f"expected {uid}"
        )


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise EOFError("Socket closed while reading frame")
        buf.extend(chunk)
    return bytes(buf)


def send_descriptors(sock: socket.socket, fds: Sequence[int]) -> None:
    """Send POSIX file descriptors over `sock` in bounded `SCM_RIGHTS` batches."""
    for start in range(0, len(fds), _FD_BATCH_SIZE):
        batch = array.array("i", fds[start : start + _FD_BATCH_SIZE])
        sent = sock.sendmsg([b"F"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, batch)])
        if sent != 1:
            raise ConnectionError("Failed to send SCM_RIGHTS file descriptors")


def recv_descriptors(sock: socket.socket, count: int) -> list[int]:
    """Receive `count` POSIX file descriptors over `sock` with CLOEXEC set."""
    if not isinstance(count, int) or count < 0 or count > _MAX_FDS:
        raise ValueError(f"Invalid descriptor count: {count!r}")
    if count == 0:
        return []
    received: list[int] = []
    itemsize = array.array("i").itemsize
    msg_flags = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
    try:
        while len(received) < count:
            data, ancillary, flags, _ = sock.recvmsg(
                1, socket.CMSG_SPACE(_FD_BATCH_SIZE * itemsize), msg_flags
            )
            batch: list[int] = []
            for level, kind, payload in ancillary:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    vals = array.array("i")
                    vals.frombytes(payload[: len(payload) // itemsize * itemsize])
                    batch.extend(vals)
            received.extend(batch)
            if (
                data != b"F"
                or not batch
                or (flags & socket.MSG_CTRUNC)
                or len(received) > count
            ):
                raise ConnectionError(
                    f"Invalid or truncated SCM_RIGHTS batch "
                    f"(got {len(received)}/{count}, data={data!r})"
                )
            if not msg_flags:
                for fd in batch:
                    os.set_inheritable(fd, False)
        return received
    except BaseException:
        close_fds_quietly(received)
        raise


def send_frame(
    sock: socket.socket,
    header: dict[str, Any],
    fds: Sequence[int] = (),
) -> None:
    """Send a length-prefixed JSON frame with optional `SCM_RIGHTS` FDs."""
    wire_header = dict(header)
    wire_header["num_fds"] = len(fds)
    payload = json.dumps(wire_header, separators=(",", ":")).encode("utf-8")
    if len(payload) > _MAX_HEADER_BYTES:
        raise ValueError(f"Frame header too large: {len(payload)} bytes")
    sock.sendall(_LEN_STRUCT.pack(len(payload)))
    sock.sendall(payload)
    if fds:
        send_descriptors(sock, fds)


def recv_frame(sock: socket.socket) -> tuple[dict[str, Any], list[int]]:
    """Receive a length-prefixed JSON frame plus any `SCM_RIGHTS` FDs."""
    (length,) = _LEN_STRUCT.unpack(_recv_exact(sock, _LEN_STRUCT.size))
    if length > _MAX_HEADER_BYTES:
        raise ValueError(f"Frame header too large: {length} bytes")
    header = json.loads(_recv_exact(sock, length).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Frame header must be a JSON object")
    num_fds = int(header.get("num_fds", 0))
    fds = recv_descriptors(sock, num_fds) if num_fds > 0 else []
    return header, fds


class HolderVmmDriver(Protocol):
    """Minimal CUDA VMM allocation interface required by `VramWeightHolder`."""

    def init_driver(self) -> None: ...

    def device_count(self) -> int: ...

    def device_uuid(self, device_index: int) -> str: ...

    def granularity(self, device_index: int, export_handle_types: int = 0) -> int: ...

    def create(
        self, size: int, device_index: int, export_handle_types: int = 0
    ) -> int: ...

    def export_fd(self, handle: int) -> int: ...

    def release(self, handle: int) -> None: ...


class _MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _MemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _MemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _MemAllocFlags),
    ]


class StandaloneCudaVmmDriver:
    """Zero-torch `ctypes` wrapper over `libcuda.so.1` for the VMM holder daemon.

    Avoids importing `torch` or creating unnecessary CUDA primary contexts on
    every GPU (lazily retaining a primary context only if the driver returns
    `CUDA_ERROR_INVALID_CONTEXT`).
    """

    _SUCCESS = 0
    _ERROR_INVALID_CONTEXT = 201
    _MEM_ALLOCATION_TYPE_PINNED = 1
    _MEM_LOCATION_TYPE_DEVICE = 1
    _MEM_ALLOC_GRANULARITY_MINIMUM = 0
    _MEM_ALLOCATION_COMP_NONE = 0

    def __init__(self) -> None:
        lib: ctypes.CDLL | None = None
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError(
                "Could not load libcuda.so.1; NVIDIA driver is required for "
                "VRAM weight holder."
            )
        self._lib = lib
        ptr = ctypes.POINTER
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ptr(ctypes.c_char_p)]
        lib.cuGetErrorString.restype = ctypes.c_int
        lib.cuDeviceGetCount.argtypes = [ptr(ctypes.c_int)]
        lib.cuDeviceGetCount.restype = ctypes.c_int
        lib.cuDeviceGet.argtypes = [ptr(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int
        self._cu_uuid: Any = getattr(
            lib, "cuDeviceGetUuid_v2", getattr(lib, "cuDeviceGetUuid", None)
        )
        if self._cu_uuid is not None:
            self._cu_uuid.argtypes = [ptr(ctypes.c_ubyte * 16), ctypes.c_int]
            self._cu_uuid.restype = ctypes.c_int
        lib.cuDevicePrimaryCtxRetain.argtypes = [ptr(ctypes.c_void_p), ctypes.c_int]
        lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        lib.cuCtxSetCurrent.restype = ctypes.c_int
        lib.cuMemGetAllocationGranularity.argtypes = [
            ptr(ctypes.c_size_t),
            ptr(_MemAllocationProp),
            ctypes.c_int,
        ]
        lib.cuMemGetAllocationGranularity.restype = ctypes.c_int
        lib.cuMemCreate.argtypes = [
            ptr(ctypes.c_ulonglong),
            ctypes.c_size_t,
            ptr(_MemAllocationProp),
            ctypes.c_ulonglong,
        ]
        lib.cuMemCreate.restype = ctypes.c_int
        lib.cuMemExportToShareableHandle.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulonglong,
            ctypes.c_int,
            ctypes.c_ulonglong,
        ]
        lib.cuMemExportToShareableHandle.restype = ctypes.c_int
        lib.cuMemRelease.argtypes = [ctypes.c_ulonglong]
        lib.cuMemRelease.restype = ctypes.c_int
        self._inited = False

    def _error_string(self, code: int) -> str:
        msg = ctypes.c_char_p()
        self._lib.cuGetErrorString(code, ctypes.byref(msg))
        return msg.value.decode() if msg.value else f"CUDA error {code}"

    def _check(self, result: int) -> None:
        if result != self._SUCCESS:
            raise RuntimeError(
                f"CUDA driver error {result}: {self._error_string(result)}"
            )

    def init_driver(self) -> None:
        if not self._inited:
            self._check(self._lib.cuInit(0))
            self._inited = True

    def _ensure_context(self, device_index: int) -> None:
        self.init_driver()
        ctx = ctypes.c_void_p()
        self._check(self._lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), device_index))
        self._check(self._lib.cuCtxSetCurrent(ctx))

    def device_count(self) -> int:
        self.init_driver()
        count = ctypes.c_int()
        self._check(self._lib.cuDeviceGetCount(ctypes.byref(count)))
        return count.value

    def device_uuid(self, device_index: int) -> str:
        self.init_driver()
        if self._cu_uuid is None:
            raise RuntimeError("libcuda does not export cuDeviceGetUuid")
        dev = ctypes.c_int()
        self._check(self._lib.cuDeviceGet(ctypes.byref(dev), device_index))
        raw = (ctypes.c_ubyte * 16)()
        self._check(self._cu_uuid(ctypes.byref(raw), dev))
        return f"GPU-{uuid.UUID(bytes=bytes(raw))}"

    def _make_prop(
        self, device_index: int, export_handle_types: int
    ) -> _MemAllocationProp:
        prop = _MemAllocationProp()
        prop.type = self._MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = self._MEM_LOCATION_TYPE_DEVICE
        prop.location.id = device_index
        prop.requestedHandleTypes = (
            export_handle_types & MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        prop.allocFlags.compressionType = self._MEM_ALLOCATION_COMP_NONE
        return prop

    def granularity(self, device_index: int, export_handle_types: int = 0) -> int:
        self.init_driver()
        prop = self._make_prop(device_index, export_handle_types)
        gran = ctypes.c_size_t()
        res = self._lib.cuMemGetAllocationGranularity(
            ctypes.byref(gran), ctypes.byref(prop), self._MEM_ALLOC_GRANULARITY_MINIMUM
        )
        if res == self._ERROR_INVALID_CONTEXT:
            self._ensure_context(device_index)
            res = self._lib.cuMemGetAllocationGranularity(
                ctypes.byref(gran),
                ctypes.byref(prop),
                self._MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        self._check(res)
        return gran.value

    def create(self, size: int, device_index: int, export_handle_types: int = 0) -> int:
        self.init_driver()
        prop = self._make_prop(device_index, export_handle_types)
        handle = ctypes.c_ulonglong()
        res = self._lib.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0)
        if res == self._ERROR_INVALID_CONTEXT:
            self._ensure_context(device_index)
            res = self._lib.cuMemCreate(
                ctypes.byref(handle), size, ctypes.byref(prop), 0
            )
        self._check(res)
        return handle.value

    def export_fd(self, handle: int) -> int:
        fd = ctypes.c_int(-1)
        self._check(
            self._lib.cuMemExportToShareableHandle(
                ctypes.byref(fd),
                handle,
                MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                0,
            )
        )
        try:
            os.set_inheritable(fd.value, False)
        except BaseException:
            os.close(fd.value)
            raise
        return fd.value

    def release(self, handle: int) -> None:
        self._check(self._lib.cuMemRelease(handle))


@dataclass(slots=True)
class _ChunkRecord:
    handle: int
    fd: int
    size: int


@dataclass(slots=True)
class _ReadySlab:
    gpu_key: str
    device_index: int
    role: str
    cache_key: str
    norm_identity: dict[str, Any] | None
    granularity: int
    total_bytes: int
    aligned_total_bytes: int
    chunk_sizes: list[int]
    chunks: list[_ChunkRecord]
    manifest: dict[str, Any]
    cpu_memfd: int | None = None
    cpu_memfd_size: int = 0
    created_at: float = field(default_factory=time.time)


@dataclass(slots=True)
class _WriteSession:
    session_id: str
    gpu_key: str
    device_index: int
    role: str
    cache_key: str
    norm_identity: dict[str, Any] | None
    granularity: int
    total_bytes: int
    aligned_total_bytes: int
    chunk_sizes: list[int]
    owner_conn_id: int
    chunks: list[_ChunkRecord | None] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def allocated_bytes(self) -> int:
        return sum(c.size for c in self.chunks if c is not None)


class VramWeightHolder:
    """Thread-safe, per-GPU-locked persistent CUDA VMM weight slab daemon.

    Guarantees:
    - Single physical copy per `(gpu_key, role)`: `BEGIN_WRITE` evicts any
      existing slab for that `(gpu_key, role)` before allocating new chunks.
    - Incremental chunked allocation: chunks are created on demand via
      `ALLOC_CHUNK` / `ALLOC_CHUNKS` so cold population streams tensors from
      the worker without a 2x VRAM spike.
    - Crash-safe rollback: uncommitted write sessions are automatically aborted
      and released when their owning socket disconnects.
    - Zero FD races: FDs sent to readers/writers are duplicated (`F_DUPFD_CLOEXEC`)
      under the per-GPU lock before socket transmission.
    """

    def __init__(
        self,
        socket_path: str = DEFAULT_VRAM_HOLDER_SOCKET,
        *,
        driver: HolderVmmDriver | None = None,
        health_port: int | None = None,
        health_host: str = "127.0.0.1",
        verify_peer: bool = True,
        min_chunk_bytes: int = MIN_CHUNK_BYTES,
    ) -> None:
        self.socket_path = socket_path
        self._driver: HolderVmmDriver = driver or StandaloneCudaVmmDriver()
        self.health_port = health_port
        self.health_host = health_host
        self._verify_peer = verify_peer
        self._min_chunk_bytes = max(1, int(min_chunk_bytes))

        self._meta_lock = threading.Lock()
        self._gpu_locks: dict[str, threading.RLock] = {}
        # Keyed by (gpu_key, role)
        self._ready: dict[tuple[str, str], _ReadySlab] = {}
        self._writing: dict[tuple[str, str], _WriteSession] = {}
        self._sessions: dict[str, _WriteSession] = {}

        self._uuid_to_dev: dict[str, int] = {}
        self._dev_to_uuid: dict[int, str] = {}

        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._health_server: http.server.HTTPServer | None = None
        self._client_threads: set[threading.Thread] = set()
        self._conn_seq = 0
        self._discover_devices()

    def _discover_devices(self) -> None:
        self._driver.init_driver()
        try:
            count = self._driver.device_count()
        except Exception as exc:
            _log(f"Warning: could not enumerate CUDA devices at startup: {exc}")
            return
        for idx in range(count):
            try:
                dev_uuid = self._driver.device_uuid(idx)
            except Exception:
                dev_uuid = f"dev:{idx}"
            self._uuid_to_dev[dev_uuid] = idx
            self._dev_to_uuid[idx] = dev_uuid

    def _resolve_gpu(
        self, gpu_uuid: str | None, device_index: int | None
    ) -> tuple[str, int]:
        if gpu_uuid:
            if gpu_uuid in self._uuid_to_dev:
                return gpu_uuid, self._uuid_to_dev[gpu_uuid]
            if device_index is not None and device_index >= 0:
                return gpu_uuid, int(device_index)
            raise ValueError(f"Unknown gpu_uuid {gpu_uuid!r} and no device_index given")
        if device_index is None or int(device_index) < 0:
            raise ValueError(
                "Request must specify gpu_uuid or non-negative device_index"
            )
        idx = int(device_index)
        gpu_key = self._dev_to_uuid.get(idx, f"dev:{idx}")
        return gpu_key, idx

    def _gpu_lock(self, gpu_key: str) -> threading.RLock:
        with self._meta_lock:
            lock = self._gpu_locks.get(gpu_key)
            if lock is None:
                lock = threading.RLock()
                self._gpu_locks[gpu_key] = lock
            return lock

    def _release_chunks(
        self,
        chunks: Sequence[_ChunkRecord | None],
        cpu_memfd: int | None = None,
    ) -> int:
        freed = 0
        for chunk in chunks:
            if chunk is None:
                continue
            freed += chunk.size
            if chunk.fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(chunk.fd)
            if chunk.handle:
                with contextlib.suppress(Exception):
                    self._driver.release(chunk.handle)
        if cpu_memfd is not None and cpu_memfd >= 0:
            with contextlib.suppress(OSError):
                os.close(cpu_memfd)
        return freed

    def _evict_slot_locked(self, gpu_key: str, role: str) -> tuple[int, int]:
        """Evict any ready slab and active write session for `(gpu_key, role)`.

        Caller MUST hold `self._gpu_lock(gpu_key)`.
        """
        slot = (gpu_key, role)
        evicted_count = 0
        evicted_bytes = 0
        with self._meta_lock:
            ready = self._ready.pop(slot, None)
            writing = self._writing.pop(slot, None)
            if writing is not None:
                self._sessions.pop(writing.session_id, None)
        if ready is not None:
            evicted_count += 1
            evicted_bytes += self._release_chunks(ready.chunks, ready.cpu_memfd)
        if writing is not None:
            evicted_count += 1
            evicted_bytes += self._release_chunks(writing.chunks)
        return evicted_count, evicted_bytes

    def status_snapshot(self) -> dict[str, Any]:
        with self._meta_lock:
            slabs = [
                {
                    "gpu_key": s.gpu_key,
                    "device_index": s.device_index,
                    "role": s.role,
                    "cache_key": s.cache_key,
                    "total_bytes": s.total_bytes,
                    "aligned_total_bytes": s.aligned_total_bytes,
                    "num_chunks": len(s.chunks),
                    "cpu_memfd_size": s.cpu_memfd_size,
                    "ready": True,
                }
                for s in self._ready.values()
            ]
            writing = [
                {
                    "gpu_key": w.gpu_key,
                    "device_index": w.device_index,
                    "role": w.role,
                    "cache_key": w.cache_key,
                    "allocated_bytes": w.allocated_bytes(),
                    "aligned_total_bytes": w.aligned_total_bytes,
                    "ready": False,
                }
                for w in self._writing.values()
            ]
        total_bytes = sum(s["aligned_total_bytes"] for s in slabs) + sum(
            w["allocated_bytes"] for w in writing
        )
        return {
            "status": "ok",
            "pid": os.getpid(),
            "device_count": len(self._dev_to_uuid),
            "total_bytes": total_bytes,
            "slabs": slabs,
            "writing": writing,
        }

    def evict(
        self,
        *,
        gpu_uuid: str | None = None,
        device_index: int | None = None,
        role: str | None = None,
    ) -> tuple[int, int]:
        """Evict matching slabs and return `(evicted_count, evicted_bytes)`."""
        if gpu_uuid is not None or device_index is not None:
            gpu_key, _ = self._resolve_gpu(gpu_uuid, device_index)
            gpu_keys = [gpu_key]
        else:
            with self._meta_lock:
                gpu_keys = sorted(
                    {k[0] for k in self._ready} | {k[0] for k in self._writing}
                )
        total_count = 0
        total_bytes = 0
        for gkey in gpu_keys:
            with self._gpu_lock(gkey):
                with self._meta_lock:
                    roles = sorted(
                        {
                            r
                            for g, r in (set(self._ready) | set(self._writing))
                            if g == gkey and (role is None or r == role)
                        }
                    )
                for r in roles:
                    cnt, nbytes = self._evict_slot_locked(gkey, r)
                    total_count += cnt
                    total_bytes += nbytes
        return total_count, total_bytes

    def _cleanup_connection_sessions(self, conn_id: int) -> None:
        with self._meta_lock:
            owned = [
                (s.gpu_key, s.role, s.session_id)
                for s in self._sessions.values()
                if s.owner_conn_id == conn_id
            ]
        for gpu_key, role, session_id in owned:
            with self._gpu_lock(gpu_key):
                with self._meta_lock:
                    session = self._sessions.get(session_id)
                    if session is None or session.owner_conn_id != conn_id:
                        continue
                    self._sessions.pop(session_id, None)
                    if self._writing.get((gpu_key, role)) is session:
                        self._writing.pop((gpu_key, role), None)
                freed = self._release_chunks(session.chunks)
                _log(
                    f"Rolled back uncommitted write session {session_id} for "
                    f"({gpu_key}, {role}): freed {freed / (1 << 30):.2f} GiB"
                )

    def _handle_request(
        self,
        conn: socket.socket,
        conn_id: int,
        req: dict[str, Any],
        fds: list[int],
    ) -> None:
        cmd = str(req.get("cmd", "")).upper()
        if cmd in ("PING", "STATUS"):
            close_fds_quietly(fds)
            send_frame(conn, self.status_snapshot())
            return

        if cmd == "GET_MEMORY":
            close_fds_quietly(fds)
            gpu_key, _ = self._resolve_gpu(req.get("gpu_uuid"), req.get("device_index"))
            with self._gpu_lock(gpu_key), self._meta_lock:
                by_role = {
                    r: s.aligned_total_bytes
                    for (g, r), s in self._ready.items()
                    if g == gpu_key
                }
            send_frame(
                conn,
                {
                    "status": "ok",
                    "gpu_key": gpu_key,
                    "total_bytes": sum(by_role.values()),
                    "by_role": by_role,
                },
            )
            return

        if cmd == "GET":
            close_fds_quietly(fds)
            gpu_key, _ = self._resolve_gpu(req.get("gpu_uuid"), req.get("device_index"))
            role = str(req.get("role", "target"))
            cache_key = str(req.get("cache_key", ""))
            norm_identity = req.get("norm_identity")
            dup_fds: list[int] = []
            try:
                with self._gpu_lock(gpu_key):
                    with self._meta_lock:
                        slab = self._ready.get((gpu_key, role))
                    if slab is None:
                        send_frame(
                            conn,
                            {
                                "status": "ok",
                                "hit": False,
                                "reason": "empty",
                                "held_bytes": 0,
                                "held_cache_key": None,
                            },
                        )
                        return
                    matched = slab.cache_key == cache_key or (
                        norm_identity is not None
                        and slab.norm_identity is not None
                        and slab.norm_identity == norm_identity
                    )
                    if not matched:
                        send_frame(
                            conn,
                            {
                                "status": "ok",
                                "hit": False,
                                "reason": "key_mismatch",
                                "held_bytes": slab.aligned_total_bytes,
                                "held_cache_key": slab.cache_key,
                            },
                        )
                        return
                    for chunk in slab.chunks:
                        dup_fds.append(dup_cloexec(chunk.fd))
                    if slab.cpu_memfd is not None:
                        dup_fds.append(dup_cloexec(slab.cpu_memfd))
                    resp = {
                        "status": "ok",
                        "hit": True,
                        "gpu_key": slab.gpu_key,
                        "role": slab.role,
                        "cache_key": slab.cache_key,
                        "granularity": slab.granularity,
                        "total_bytes": slab.total_bytes,
                        "aligned_total_bytes": slab.aligned_total_bytes,
                        "chunk_sizes": list(slab.chunk_sizes),
                        "manifest": slab.manifest,
                        "cpu_memfd_size": slab.cpu_memfd_size,
                        "has_cpu_memfd": slab.cpu_memfd is not None,
                    }
                send_frame(conn, resp, fds=dup_fds)
            finally:
                close_fds_quietly(dup_fds)
            return

        if cmd == "BEGIN_WRITE":
            close_fds_quietly(fds)
            gpu_key, dev_idx = self._resolve_gpu(
                req.get("gpu_uuid"), req.get("device_index")
            )
            role = str(req.get("role", "target"))
            cache_key = str(req.get("cache_key", ""))
            norm_identity = req.get("norm_identity")
            total_bytes = int(req.get("total_bytes", 0))
            raw_chunk_bytes = req.get("chunk_bytes")
            chunk_bytes = (
                resolve_default_chunk_bytes()
                if raw_chunk_bytes is None
                else int(raw_chunk_bytes)
            )
            chunk_bytes = max(self._min_chunk_bytes, min(chunk_bytes, MAX_CHUNK_BYTES))
            with self._gpu_lock(gpu_key):
                _, evicted_bytes = self._evict_slot_locked(gpu_key, role)
                granularity = self._driver.granularity(
                    dev_idx, MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
                )
                aligned_total, chunk_sizes = plan_chunk_sizes(
                    total_bytes, granularity, chunk_bytes
                )
                session_id = uuid.uuid4().hex
                session = _WriteSession(
                    session_id=session_id,
                    gpu_key=gpu_key,
                    device_index=dev_idx,
                    role=role,
                    cache_key=cache_key,
                    norm_identity=norm_identity,
                    granularity=granularity,
                    total_bytes=total_bytes,
                    aligned_total_bytes=aligned_total,
                    chunk_sizes=chunk_sizes,
                    owner_conn_id=conn_id,
                    chunks=[None] * len(chunk_sizes),
                )
                with self._meta_lock:
                    self._writing[(gpu_key, role)] = session
                    self._sessions[session_id] = session
            send_frame(
                conn,
                {
                    "status": "ok",
                    "session_id": session_id,
                    "gpu_key": gpu_key,
                    "granularity": granularity,
                    "aligned_total_bytes": aligned_total,
                    "chunk_sizes": chunk_sizes,
                    "evicted_bytes": evicted_bytes,
                },
            )
            return

        if cmd in ("ALLOC_CHUNK", "ALLOC_CHUNKS"):
            close_fds_quietly(fds)
            session_id = str(req.get("session_id", ""))
            if cmd == "ALLOC_CHUNK":
                start_idx = int(req["chunk_index"])
                count = 1
            else:
                start_idx = int(req["start_index"])
                count = int(req.get("count", 1))
            if count < 1 or count > _FD_BATCH_SIZE:
                raise ValueError(f"Invalid chunk batch count {count}")
            with self._meta_lock:
                session = self._sessions.get(session_id)
            if session is None or session.owner_conn_id != conn_id:
                raise ValueError(f"Unknown or unowned write session {session_id!r}")
            dup_fds = []
            try:
                with self._gpu_lock(session.gpu_key):
                    with self._meta_lock:
                        cur = self._sessions.get(session_id)
                    if cur is not session:
                        raise ValueError(f"Write session {session_id!r} was aborted")
                    end_idx = start_idx + count
                    if start_idx < 0 or end_idx > len(session.chunk_sizes):
                        raise IndexError(
                            f"Chunk range [{start_idx}, {end_idx}) out of bounds "
                            f"(total {len(session.chunk_sizes)})"
                        )
                    sizes: list[int] = []
                    for idx in range(start_idx, end_idx):
                        chunk = session.chunks[idx]
                        if chunk is None:
                            size = session.chunk_sizes[idx]
                            handle = self._driver.create(
                                size,
                                session.device_index,
                                MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                            )
                            try:
                                exported_fd = self._driver.export_fd(handle)
                            except BaseException:
                                with contextlib.suppress(Exception):
                                    self._driver.release(handle)
                                raise
                            chunk = _ChunkRecord(
                                handle=handle, fd=exported_fd, size=size
                            )
                            session.chunks[idx] = chunk
                        dup_fds.append(dup_cloexec(chunk.fd))
                        sizes.append(chunk.size)
                send_frame(
                    conn,
                    {
                        "status": "ok",
                        "start_index": start_idx,
                        "chunk_sizes": sizes,
                    },
                    fds=dup_fds,
                )
            finally:
                close_fds_quietly(dup_fds)
            return

        if cmd == "COMMIT_WRITE":
            session_id = str(req.get("session_id", ""))
            manifest = req.get("manifest")
            cpu_memfd_size = int(req.get("cpu_memfd_size", 0))
            cpu_memfd: int | None = None
            try:
                if len(fds) > 1:
                    raise ValueError(
                        f"COMMIT_WRITE expects at most 1 FD, got {len(fds)}"
                    )
                if len(fds) == 1:
                    cpu_memfd = fds[0]
                    fds = []
                if not isinstance(manifest, dict):
                    raise ValueError("COMMIT_WRITE requires a manifest dict")
                with self._meta_lock:
                    session = self._sessions.get(session_id)
                if session is None or session.owner_conn_id != conn_id:
                    raise ValueError(f"Unknown or unowned write session {session_id!r}")
                with self._gpu_lock(session.gpu_key):
                    with self._meta_lock:
                        cur = self._sessions.get(session_id)
                    if cur is not session:
                        raise ValueError(f"Write session {session_id!r} was aborted")
                    missing = [i for i, c in enumerate(session.chunks) if c is None]
                    if missing:
                        raise ValueError(
                            f"Cannot commit session {session_id!r}: "
                            f"{len(missing)} unallocated chunks (first={missing[0]})"
                        )
                    ready_chunks = [c for c in session.chunks if c is not None]
                    slab = _ReadySlab(
                        gpu_key=session.gpu_key,
                        device_index=session.device_index,
                        role=session.role,
                        cache_key=session.cache_key,
                        norm_identity=session.norm_identity,
                        granularity=session.granularity,
                        total_bytes=session.total_bytes,
                        aligned_total_bytes=session.aligned_total_bytes,
                        chunk_sizes=list(session.chunk_sizes),
                        chunks=ready_chunks,
                        manifest=manifest,
                        cpu_memfd=cpu_memfd,
                        cpu_memfd_size=cpu_memfd_size,
                    )
                    cpu_memfd = None  # Ownership transferred to slab
                    with self._meta_lock:
                        self._sessions.pop(session_id, None)
                        self._writing.pop((session.gpu_key, session.role), None)
                        self._ready[(session.gpu_key, session.role)] = slab
                _log(
                    f"Committed VRAM slab ({slab.gpu_key}, {slab.role}, "
                    f"key={slab.cache_key[:12]}): "
                    f"{slab.aligned_total_bytes / (1 << 30):.2f} GiB in "
                    f"{len(slab.chunks)} chunks"
                )
                send_frame(
                    conn,
                    {
                        "status": "ok",
                        "total_bytes": slab.aligned_total_bytes,
                        "num_chunks": len(slab.chunks),
                    },
                )
            finally:
                close_fds_quietly(fds)
                if cpu_memfd is not None:
                    close_fds_quietly([cpu_memfd])
            return

        if cmd == "ABORT_WRITE":
            close_fds_quietly(fds)
            session_id = str(req.get("session_id", ""))
            with self._meta_lock:
                session = self._sessions.get(session_id)
            freed = 0
            if session is not None and session.owner_conn_id == conn_id:
                with self._gpu_lock(session.gpu_key):
                    with self._meta_lock:
                        cur = self._sessions.pop(session_id, None)
                        if (
                            cur is session
                            and self._writing.get((session.gpu_key, session.role))
                            is session
                        ):
                            self._writing.pop((session.gpu_key, session.role), None)
                    if cur is session:
                        freed = self._release_chunks(session.chunks)
            send_frame(conn, {"status": "ok", "freed_bytes": freed})
            return

        if cmd == "EVICT":
            close_fds_quietly(fds)
            req_uuid = req.get("gpu_uuid")
            req_dev = req.get("device_index")
            resolved_key: str | None = None
            if req_uuid is not None or req_dev is not None:
                resolved_key, _ = self._resolve_gpu(req_uuid, req_dev)
            cnt, nbytes = self.evict(
                gpu_uuid=req_uuid,
                device_index=req_dev,
                role=req.get("role"),
            )
            send_frame(
                conn,
                {
                    "status": "ok",
                    "gpu_key": resolved_key,
                    "evicted_count": cnt,
                    "evicted_bytes": nbytes,
                },
            )
            return

        close_fds_quietly(fds)
        send_frame(conn, {"status": "error", "message": f"Unknown command: {cmd!r}"})

    def _serve_client(self, conn: socket.socket, conn_id: int) -> None:
        try:
            if self._verify_peer:
                verify_peer_is_owner(conn)
            conn.settimeout(_WRITE_CLIENT_TIMEOUT_S)
            while not self._stop_event.is_set():
                try:
                    req, fds = recv_frame(conn)
                except EOFError:
                    break
                try:
                    self._handle_request(conn, conn_id, req, fds)
                except Exception as exc:
                    close_fds_quietly(fds)
                    with contextlib.suppress(OSError):
                        send_frame(conn, {"status": "error", "message": str(exc)})
        except (OSError, PermissionError):
            pass
        finally:
            self._cleanup_connection_sessions(conn_id)
            with contextlib.suppress(OSError):
                conn.close()
            with self._meta_lock:
                self._client_threads.discard(threading.current_thread())

    def _start_health_server(self) -> None:
        if self.health_port is None:
            return
        holder = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path not in ("/health", "/status"):
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(holder.status_snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        class _Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._health_server = _Server((self.health_host, self.health_port), _Handler)
        t = threading.Thread(
            target=self._health_server.serve_forever,
            name="vram-holder-health",
            daemon=True,
        )
        t.start()

    def _raise_nofile_limit(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = (
                min(_TARGET_NOFILE, hard)
                if hard != resource.RLIM_INFINITY
                else _TARGET_NOFILE
            )
            if soft < target:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))

    def bind(self) -> None:
        """Bind and listen on `self.socket_path`."""
        self._raise_nofile_limit()
        parent = os.path.dirname(os.path.abspath(self.socket_path))
        os.makedirs(parent, mode=0o755, exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.socket_path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.socket_path)
        os.chmod(self.socket_path, 0o600)
        sock.listen(64)
        sock.settimeout(0.5)
        self._server_sock = sock
        self._start_health_server()
        _log(
            f"Listening on {self.socket_path} "
            f"(devices={len(self._dev_to_uuid)}, health_port={self.health_port})"
        )

    def request_stop(self) -> None:
        self._stop_event.set()

    def close(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            with contextlib.suppress(OSError):
                self._server_sock.close()
            self._server_sock = None
        if self._health_server is not None:
            with contextlib.suppress(Exception):
                self._health_server.shutdown()
                self._health_server.server_close()
            self._health_server = None
        with self._meta_lock:
            threads = list(self._client_threads)
        for t in threads:
            if t is not threading.current_thread():
                t.join(timeout=2.0)
        self.evict()
        with contextlib.suppress(OSError):
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)

    def serve_forever(self, *, install_signals: bool = True) -> None:
        prev_handlers: dict[signal.Signals, Any] = {}
        if install_signals and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                prev_handlers[sig] = signal.signal(
                    sig, lambda _s, _f: self.request_stop()
                )
        try:
            if self._server_sock is None:
                self.bind()
            assert self._server_sock is not None
            while not self._stop_event.is_set():
                try:
                    conn, _ = self._server_sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._stop_event.is_set():
                        break
                    raise
                with self._meta_lock:
                    self._conn_seq += 1
                    cid = self._conn_seq
                    t = threading.Thread(
                        target=self._serve_client,
                        args=(conn, cid),
                        name=f"vram-holder-client-{cid}",
                        daemon=True,
                    )
                    self._client_threads.add(t)
                t.start()
        finally:
            self.close()
            for sig, handler in prev_handlers.items():
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, handler)


class VramHolderClient:
    """Synchronous Unix-socket client for `VramWeightHolder`."""

    def __init__(
        self,
        socket_path: str,
        *,
        timeout_s: float = _DEFAULT_CLIENT_TIMEOUT_S,
        verify_owner: bool = True,
    ) -> None:
        self.socket_path = socket_path
        self.timeout_s = timeout_s
        self._verify_owner = verify_owner
        self._sock: socket.socket | None = None

    def connect(self) -> VramHolderClient:
        if self._sock is not None:
            return self
        if self._verify_owner:
            verify_socket_owner(self.socket_path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        try:
            sock.connect(self.socket_path)
        except BaseException:
            sock.close()
            raise
        self._sock = sock
        return self

    def close(self) -> None:
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
            self._sock = None

    def __enter__(self) -> VramHolderClient:
        return self.connect()

    def __exit__(self, *args: object) -> None:
        self.close()

    def request(
        self,
        payload: dict[str, Any],
        fds: Sequence[int] = (),
    ) -> tuple[dict[str, Any], list[int]]:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        send_frame(self._sock, payload, fds=fds)
        resp, resp_fds = recv_frame(self._sock)
        if resp.get("status") != "ok":
            close_fds_quietly(resp_fds)
            raise RuntimeError(f"VRAM weight holder error: {resp.get('message', resp)}")
        return resp, resp_fds

    def status(self) -> dict[str, Any]:
        resp, fds = self.request({"cmd": "STATUS"})
        close_fds_quietly(fds)
        return resp

    def get_memory(
        self, *, gpu_uuid: str | None = None, device_index: int | None = None
    ) -> dict[str, Any]:
        resp, fds = self.request(
            {
                "cmd": "GET_MEMORY",
                "gpu_uuid": gpu_uuid,
                "device_index": device_index,
            }
        )
        close_fds_quietly(fds)
        return resp

    def get(
        self,
        *,
        gpu_uuid: str | None,
        device_index: int,
        role: str,
        cache_key: str,
        norm_identity: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[int]]:
        return self.request(
            {
                "cmd": "GET",
                "gpu_uuid": gpu_uuid,
                "device_index": device_index,
                "role": role,
                "cache_key": cache_key,
                "norm_identity": norm_identity,
            }
        )

    def begin_write(
        self,
        *,
        gpu_uuid: str | None,
        device_index: int,
        role: str,
        cache_key: str,
        norm_identity: dict[str, Any] | None,
        total_bytes: int,
        chunk_bytes: int,
    ) -> dict[str, Any]:
        resp, fds = self.request(
            {
                "cmd": "BEGIN_WRITE",
                "gpu_uuid": gpu_uuid,
                "device_index": device_index,
                "role": role,
                "cache_key": cache_key,
                "norm_identity": norm_identity,
                "total_bytes": total_bytes,
                "chunk_bytes": chunk_bytes,
            }
        )
        close_fds_quietly(fds)
        return resp

    def alloc_chunk(self, session_id: str, chunk_index: int) -> tuple[int, int]:
        resp, fds = self.request(
            {
                "cmd": "ALLOC_CHUNK",
                "session_id": session_id,
                "chunk_index": chunk_index,
            }
        )
        if len(fds) != 1:
            close_fds_quietly(fds)
            raise RuntimeError(f"Expected 1 chunk FD, received {len(fds)}")
        return fds[0], int(resp["chunk_sizes"][0])

    def commit_write(
        self,
        session_id: str,
        manifest: dict[str, Any],
        *,
        cpu_memfd: int | None = None,
        cpu_memfd_size: int = 0,
    ) -> dict[str, Any]:
        fds = [cpu_memfd] if cpu_memfd is not None else []
        resp, resp_fds = self.request(
            {
                "cmd": "COMMIT_WRITE",
                "session_id": session_id,
                "manifest": manifest,
                "cpu_memfd_size": cpu_memfd_size,
            },
            fds=fds,
        )
        close_fds_quietly(resp_fds)
        return resp

    def abort_write(self, session_id: str) -> dict[str, Any]:
        resp, fds = self.request({"cmd": "ABORT_WRITE", "session_id": session_id})
        close_fds_quietly(fds)
        return resp

    def evict(
        self,
        *,
        gpu_uuid: str | None = None,
        device_index: int | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        resp, fds = self.request(
            {
                "cmd": "EVICT",
                "gpu_uuid": gpu_uuid,
                "device_index": device_index,
                "role": role,
            }
        )
        close_fds_quietly(fds)
        return resp


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vram_weight_holder",
        description=(
            "Persistent CUDA VMM weight holder daemon & control CLI for "
            "single-copy GPU-resident vLLM weight caching."
        ),
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=("serve", "evict", "status"),
        default=None,
        help="Action to perform (default: serve, unless --evict/--status is set).",
    )
    parser.add_argument(
        "--socket",
        type=str,
        default=DEFAULT_VRAM_HOLDER_SOCKET,
        help=f"Unix domain socket path (default: {DEFAULT_VRAM_HOLDER_SOCKET}).",
    )
    parser.add_argument(
        "--health-port",
        type=int,
        default=None,
        help="Optional TCP port serving GET /health JSON status when serving.",
    )
    parser.add_argument(
        "--health-host",
        type=str,
        default="127.0.0.1",
        help="Bind host for --health-port (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--evict",
        action="store_true",
        help="Evict cached VRAM slabs on a running holder and exit.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print JSON status of a running holder and exit.",
    )
    parser.add_argument(
        "--gpu-uuid",
        type=str,
        default=None,
        help="Optional GPU UUID filter for --evict.",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=None,
        help="Optional device index filter for --evict.",
    )
    parser.add_argument(
        "--role",
        type=str,
        default=None,
        help="Optional model role filter (e.g. 'target', 'dspark') for --evict.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    action = args.action
    if args.evict:
        action = "evict"
    elif args.status:
        action = "status"
    elif action is None:
        action = "serve"

    if action == "evict":
        with VramHolderClient(args.socket) as client:
            res = client.evict(
                gpu_uuid=args.gpu_uuid,
                device_index=args.device_index,
                role=args.role,
            )
        print(json.dumps(res, indent=2))
        return 0

    if action == "status":
        with VramHolderClient(args.socket) as client:
            res = client.status()
        print(json.dumps(res, indent=2))
        return 0

    holder = VramWeightHolder(
        socket_path=args.socket,
        health_port=args.health_port,
        health_host=args.health_host,
    )
    holder.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
