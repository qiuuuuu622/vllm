# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank manifests over content-addressed tensor blobs, and restoring them.

Each tensor is stored once per content, in a blob named by the SHA-256 of its
bytes. Manifests of different configurations, ranks and builds share the
blobs of identical tensors, so a snapshot writes only tensors that changed.
"""

import os
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import msgspec
import torch

import vllm.envs as envs
from vllm.model_executor.model_loader.weight_snapshot_state import (
    SnapshotState,
    describe_state,
)

CHUNK = 256 << 20
_GPU_READ_CHUNK = 32 << 20
_GPU_READ_CHUNK_MAX_MB = 64
_GPU_PINNED_SLOTS = 12
_GPU_READ_THREADS = 8
_CPU_READ_CHUNK = 64 << 20
_CPU_READ_THREADS = 2
_MAX_SHARED_CPU_FDS = 64
SCHEMA = 4
_MANIFEST_LIMIT = 64 << 20


def _gpu_read_chunk_bytes() -> int:
    if envs.is_set("VLLM_WEIGHT_SNAPSHOT_READ_CHUNK_MB"):
        mb = max(
            1,
            min(envs.VLLM_WEIGHT_SNAPSHOT_READ_CHUNK_MB, _GPU_READ_CHUNK_MAX_MB),
        )
        return mb << 20
    return _GPU_READ_CHUNK


def _gpu_pinned_slots() -> int:
    if envs.is_set("VLLM_WEIGHT_SNAPSHOT_PINNED_SLOTS"):
        return max(1, envs.VLLM_WEIGHT_SNAPSHOT_PINNED_SLOTS)
    return _GPU_PINNED_SLOTS


def _gpu_read_threads() -> int:
    if envs.is_set("VLLM_WEIGHT_SNAPSHOT_READ_THREADS"):
        return max(1, envs.VLLM_WEIGHT_SNAPSHOT_READ_THREADS)
    return _GPU_READ_THREADS


class SnapshotTensor(msgspec.Struct, frozen=True):  # type: ignore[call-arg]
    key: str
    device: str
    shape: list[int]
    stride: list[int]
    dtype: str
    nbytes: int
    digest: str = ""


class SnapshotManifest(msgspec.Struct, frozen=True):  # type: ignore[call-arg]
    schema: int
    name: str
    tensors: list[SnapshotTensor]
    scales: dict[str, dict[str, float]]
    model_attrs: dict[str, bool]
    identity: dict[str, Any]

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.tensors)


def describe_tensors(state: SnapshotState) -> list[SnapshotTensor]:
    return [SnapshotTensor(**entry) for entry in describe_state(state)]


def _blob_filename(digest: str) -> str:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"Invalid weight snapshot digest {digest!r}")
    return f"{digest}.bin"


def blob_path(root: Path, digest: str) -> Path:
    return root / "blobs" / _blob_filename(digest)


def has_blob(root: Path, digest: str, nbytes: int) -> bool:
    try:
        return blob_path(root, digest).stat().st_size == nbytes
    except FileNotFoundError:
        return False


def _scan_blob_sizes(root: Path, filenames: set[str]) -> dict[str, int] | None:
    """Build `{filename: st_size}` for `filenames` in one `os.scandir` pass.

    Returns None if `blobs/` cannot be listed so callers can fall back to
    per-file `stat()`.
    """
    sizes: dict[str, int] = {}
    remaining = len(filenames)
    if remaining == 0:
        return sizes
    try:
        with os.scandir(root / "blobs") as entries:
            for entry in entries:
                name = entry.name
                if name in filenames:
                    try:
                        sizes[name] = entry.stat().st_size
                    except FileNotFoundError:
                        continue
                    remaining -= 1
                    if remaining == 0:
                        break
    except FileNotFoundError:
        return sizes
    except OSError:
        return None
    return sizes


def manifest_bytes(manifest: SnapshotManifest) -> bytes:
    raw = msgspec.json.encode(manifest)
    if len(raw) > _MANIFEST_LIMIT:
        raise ValueError("Weight snapshot manifest too large")
    return raw


def read_manifest(path: Path) -> SnapshotManifest:
    """A rank manifest whose blobs are all present at their recorded sizes."""
    with path.open("rb") as file:
        raw = file.read(_MANIFEST_LIMIT + 1)
    if len(raw) > _MANIFEST_LIMIT:
        raise ValueError(f"Weight snapshot manifest too large: {path}")
    manifest = msgspec.json.decode(raw, type=SnapshotManifest)
    if manifest.schema != SCHEMA or manifest.name != path.stem or not manifest.tensors:
        raise ValueError(f"Invalid weight snapshot manifest {path}")
    root = path.parent.parent
    filenames = [_blob_filename(tensor.digest) for tensor in manifest.tensors]
    blob_sizes = _scan_blob_sizes(root, set(filenames))
    if blob_sizes is not None:
        for tensor, filename in zip(manifest.tensors, filenames):
            if blob_sizes.get(filename) != tensor.nbytes:
                raise ValueError(
                    f"Missing or truncated weight snapshot blob {tensor.digest}"
                )
    else:
        for tensor in manifest.tensors:
            if not has_blob(root, tensor.digest, tensor.nbytes):
                raise ValueError(
                    f"Missing or truncated weight snapshot blob {tensor.digest}"
                )
    return manifest


def byte_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().view(-1).view(torch.uint8)


def host_chunks(
    source: torch.Tensor, staging: torch.Tensor | None
) -> Iterator[memoryview]:
    """The bytes of `source` in host memory, chunk by chunk."""
    if source.device.type == "cpu":
        data = memoryview(source.numpy())
        for offset in range(0, len(data), CHUNK):
            yield data[offset : offset + CHUNK]
        return
    assert staging is not None
    view = memoryview(staging.numpy())
    for part in source.split(staging.numel()):
        staging[: part.numel()].copy_(part)
        yield view[: part.numel()]


def pinned(size: int, tensors: list[torch.Tensor]) -> torch.Tensor | None:
    if all(tensor.device.type == "cpu" for tensor in tensors):
        return None
    return torch.empty(size, dtype=torch.uint8, pin_memory=True)


def _pread_exact(fd: int, dst: memoryview, offset: int, key: str) -> None:
    pos = 0
    total = len(dst)
    while pos < total:
        n = os.preadv(fd, [dst[pos:]], offset + pos)
        if n <= 0:
            raise OSError(f"Short weight snapshot read of {key}")
        pos += n


def _fadvise_sequential(fd: int, offset: int, length: int) -> None:
    fadvise = getattr(os, "posix_fadvise", None)
    if fadvise is not None:
        fadvise(fd, offset, length, os.POSIX_FADV_SEQUENTIAL)


def _read_blob_slice(
    path: Path, offset: int, dst: memoryview, key: str, *, fadvise: bool
) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        if fadvise:
            _fadvise_sequential(fd, offset, len(dst))
        _pread_exact(fd, dst, offset, key)
    finally:
        os.close(fd)


class _SharedBlobFd:
    """Ref-counted read-only fd shared across chunks of a multi-chunk blob.

    Closes itself once its last chunk finishes reading, and supports an
    idempotent `close()` in `finally` after thread-pool shutdown so errors or
    cancelled futures never leak file descriptors.
    """

    __slots__ = ("_fd", "_remaining", "_lock")

    def __init__(self, path: Path, nbytes: int, num_chunks: int) -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            _fadvise_sequential(fd, 0, nbytes)
        except Exception:
            os.close(fd)
            raise
        self._fd: int | None = fd
        self._remaining = num_chunks
        self._lock = threading.Lock()

    def read_into(self, offset: int, dst: memoryview, key: str) -> None:
        try:
            fd = self._fd
            if fd is None:
                raise OSError(f"Weight snapshot blob fd already closed for {key}")
            _pread_exact(fd, dst, offset, key)
        finally:
            self.release()

    def release(self) -> None:
        fd_to_close: int | None = None
        with self._lock:
            self._remaining -= 1
            if self._remaining <= 0 and self._fd is not None:
                fd_to_close = self._fd
                self._fd = None
        if fd_to_close is not None:
            os.close(fd_to_close)

    def close(self) -> None:
        fd_to_close: int | None = None
        with self._lock:
            if self._fd is not None:
                fd_to_close = self._fd
                self._fd = None
                self._remaining = 0
        if fd_to_close is not None:
            os.close(fd_to_close)


def _load_cpu_tensor_chunk(path: Path, offset: int, dst: memoryview, key: str) -> None:
    _read_blob_slice(path, offset, dst, key, fadvise=True)


def load_blobs(
    root: Path, manifest: SnapshotManifest, tensors: list[torch.Tensor]
) -> None:
    """Read each tensor from its blob concurrently; overlap CPU tensors with
    pipelined GPU copies through a ring of pinned host buffers."""
    cpu_items: list[tuple[SnapshotTensor, torch.Tensor, torch.Tensor, memoryview]] = []
    gpu_items: list[tuple[SnapshotTensor, torch.Tensor, Path]] = []
    for entry, tensor in zip(manifest.tensors, tensors):
        dst = tensor.detach()
        if dst.device.type != "cpu":
            gpu_items.append((entry, dst, blob_path(root, entry.digest)))
        else:
            target = (
                dst.view(-1).view(torch.uint8)
                if dst.is_contiguous()
                else torch.empty(dst.nbytes, dtype=torch.uint8, device="cpu")
            )
            cpu_items.append((entry, dst, target, memoryview(target.numpy())))

    cpu_futures: list[Future[None]] = []
    cpu_pool = ThreadPoolExecutor(_CPU_READ_THREADS) if cpu_items else None
    gpu_pool = ThreadPoolExecutor(_gpu_read_threads()) if gpu_items else None
    open_handles: list[_SharedBlobFd] = []
    on_gpu = bool(gpu_items)
    try:
        if cpu_pool is not None:
            shared_cpu_fds = 0
            for entry, _dst, target, host_mv in cpu_items:
                path = blob_path(root, entry.digest)
                nbytes = target.numel()
                num_chunks = (nbytes + _CPU_READ_CHUNK - 1) // _CPU_READ_CHUNK
                if num_chunks > 1 and shared_cpu_fds < _MAX_SHARED_CPU_FDS:
                    handle = _SharedBlobFd(path, nbytes, num_chunks)
                    open_handles.append(handle)
                    shared_cpu_fds += 1
                    for offset in range(0, nbytes, _CPU_READ_CHUNK):
                        size = min(_CPU_READ_CHUNK, nbytes - offset)
                        cpu_futures.append(
                            cpu_pool.submit(
                                handle.read_into,
                                offset,
                                host_mv[offset : offset + size],
                                entry.key,
                            )
                        )
                else:
                    for offset in range(0, nbytes, _CPU_READ_CHUNK):
                        size = min(_CPU_READ_CHUNK, nbytes - offset)
                        cpu_futures.append(
                            cpu_pool.submit(
                                _load_cpu_tensor_chunk,
                                path,
                                offset,
                                host_mv[offset : offset + size],
                                entry.key,
                            )
                        )

        if gpu_pool is not None:
            max_gpu = max(entry.nbytes for entry, _, _ in gpu_items)
            slot_bytes = min(_gpu_read_chunk_bytes(), max(max_gpu, 1))
            total_gpu_chunks = sum(
                (entry.nbytes + slot_bytes - 1) // slot_bytes
                for entry, _, _ in gpu_items
            )
            num_slots = min(_gpu_pinned_slots(), max(1, total_gpu_chunks))
            buffers = [
                torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
                for _ in range(num_slots)
            ]
            views = [memoryview(buf.numpy()) for buf in buffers]
            accel_dev = gpu_items[0][1].device
            events = [torch.Event(device=accel_dev) for _ in range(num_slots)]
            torch.accelerator.synchronize()

            scratch: torch.Tensor | None = None
            targets: list[torch.Tensor | None] = [None] * len(gpu_items)
            remaining_chunks: list[int] = [0] * len(gpu_items)
            pending: deque[tuple[int, int, int, int, Future[None]]] = deque()
            next_slot = 0

            def _drain_one() -> None:
                nonlocal scratch
                slot, idx, offset, size, fut = pending.popleft()
                fut.result()
                _entry, dst, _path = gpu_items[idx]
                target = targets[idx]
                if target is None:
                    if dst.is_contiguous():
                        target = dst.view(-1).view(torch.uint8)
                    else:
                        if scratch is None or scratch.numel() < dst.nbytes:
                            scratch = torch.empty(
                                dst.nbytes, dtype=torch.uint8, device=dst.device
                            )
                        target = scratch[: dst.nbytes]
                    targets[idx] = target
                target[offset : offset + size].copy_(
                    buffers[slot][:size], non_blocking=True
                )
                remaining_chunks[idx] -= 1
                if remaining_chunks[idx] == 0:
                    if not dst.is_contiguous():
                        dst.copy_(target.view(dst.dtype).view(dst.shape))
                    targets[idx] = None
                events[slot].record()

            for idx, (entry, dst, path) in enumerate(gpu_items):
                nbytes = dst.nbytes
                num_chunks = (nbytes + slot_bytes - 1) // slot_bytes
                remaining_chunks[idx] = num_chunks
                shared_fd: _SharedBlobFd | None = None
                if num_chunks > 1:
                    shared_fd = _SharedBlobFd(path, nbytes, num_chunks)
                    open_handles.append(shared_fd)
                for offset in range(0, nbytes, slot_bytes):
                    if len(pending) == num_slots:
                        _drain_one()
                    slot = next_slot
                    next_slot = (next_slot + 1) % num_slots
                    events[slot].synchronize()
                    size = min(slot_bytes, nbytes - offset)
                    if shared_fd is not None:
                        fut = gpu_pool.submit(
                            shared_fd.read_into,
                            offset,
                            views[slot][:size],
                            entry.key,
                        )
                    else:
                        fut = gpu_pool.submit(
                            _read_blob_slice,
                            path,
                            offset,
                            views[slot][:size],
                            entry.key,
                            fadvise=nbytes >= slot_bytes,
                        )
                    pending.append((slot, idx, offset, size, fut))

            while pending:
                _drain_one()

        for fut in cpu_futures:
            fut.result()
        for _entry, dst, target, _host_mv in cpu_items:
            if not dst.is_contiguous():
                dst.copy_(target.view(dst.dtype).view(dst.shape))
    finally:
        if gpu_pool is not None:
            gpu_pool.shutdown(wait=True, cancel_futures=True)
        if cpu_pool is not None:
            cpu_pool.shutdown(wait=True, cancel_futures=True)
        for handle in open_handles:
            handle.close()
        if on_gpu:
            torch.accelerator.synchronize()
