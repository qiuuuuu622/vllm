# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank manifests over content-addressed tensor blobs, and restoring them.

Each tensor is stored once per content, in a blob named by the SHA-256 of its
bytes. Manifests of different configurations, ranks and builds share the
blobs of identical tensors, so a snapshot writes only tensors that changed.
"""

import os
import sys
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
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
_GPU_H2D_RESERVE_SLOTS = 4
_GPU_READ_THREADS = 8
_SMALL_GPU_TENSOR_BYTES = 4 << 20
_SMALL_BATCH_BYTES = 16 << 20
_SMALL_BATCH_MAX_ITEMS = 64
_FADVISE_MIN_BYTES = 1 << 20
_PREFETCH_LOOKAHEAD_BYTES = 256 << 20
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


def _is_memory_backed_fs(path: Path) -> bool:
    """True when `path` resides on a memory-backed filesystem (`tmpfs`/`ramfs`)."""
    if sys.platform != "linux":
        return False
    try:
        resolved = os.path.realpath(path)
        best_mount = ""
        best_fstype = ""
        with open("/proc/mounts", encoding="utf-8") as mounts:
            for line in mounts:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mount = parts[1].replace("\\040", " ")
                fstype = parts[2]
                if (
                    mount == "/"
                    or resolved == mount
                    or resolved.startswith(mount.rstrip("/") + "/")
                ) and len(mount) > len(best_mount):
                    best_mount = mount
                    best_fstype = fstype
        return best_fstype in ("tmpfs", "ramfs")
    except OSError:
        return False


def _fadvise_sequential(fd: int, offset: int, length: int) -> None:
    fadvise = getattr(os, "posix_fadvise", None)
    if fadvise is not None:
        with suppress(OSError):
            fadvise(fd, offset, length, os.POSIX_FADV_SEQUENTIAL)


def _fadvise_willneed(fd: int, offset: int, length: int) -> None:
    fadvise = getattr(os, "posix_fadvise", None)
    if fadvise is not None:
        with suppress(OSError):
            fadvise(fd, offset, length, os.POSIX_FADV_WILLNEED)


class _BlobPrefetcher:
    """Bounded sliding-window `POSIX_FADV_WILLNEED` lookahead for disk-backed blobs.

    Runs on a single background thread so cold NVMe reads stay queued ahead of
    `gpu_pool` without blocking the H2D submission loop or exceeding the
    bounded lookahead window on memory-constrained hosts.
    """

    def __init__(
        self,
        items: list[tuple[Path, int]],
        lookahead_bytes: int = _PREFETCH_LOOKAHEAD_BYTES,
    ) -> None:
        self._items = items
        self._lookahead = max(1, lookahead_bytes)
        self._cond = threading.Condition()
        self._consumed = 0
        self._prefetched = 0
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run, name="vllm-snap-prefetch", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        idx = 0
        items = self._items
        n = len(items)
        while idx < n:
            with self._cond:
                while (
                    not self._stopped
                    and self._prefetched - self._consumed >= self._lookahead
                ):
                    self._cond.wait()
                if self._stopped:
                    return
            path, size = items[idx]
            idx += 1
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                _fadvise_willneed(fd, 0, size)
            finally:
                os.close(fd)
            with self._cond:
                self._prefetched += size

    def advance(self, nbytes: int) -> None:
        with self._cond:
            self._consumed += nbytes
            if self._prefetched - self._consumed < self._lookahead // 2:
                self._cond.notify()

    def close(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        self._thread.join()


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


def _read_small_batch(
    items: list[tuple[Path, int, int, str]], dst: memoryview
) -> None:
    for path, slot_off, size, key in items:
        _read_blob_slice(path, 0, dst[slot_off : slot_off + size], key, fadvise=False)


class _SharedBlobFd:
    """Ref-counted read-only fd shared across chunks of a multi-chunk blob.

    Closes itself once its last chunk finishes reading, and supports an
    idempotent `close()` in `finally` after thread-pool shutdown so errors or
    cancelled futures never leak file descriptors.
    """

    __slots__ = ("_fd", "_remaining", "_lock")

    def __init__(
        self, path: Path, nbytes: int, num_chunks: int, *, fadvise: bool = True
    ) -> None:
        fd = os.open(path, os.O_RDONLY)
        try:
            if fadvise:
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


def _load_cpu_tensor_chunk(
    path: Path, offset: int, dst: memoryview, key: str, *, fadvise: bool = True
) -> None:
    _read_blob_slice(path, offset, dst, key, fadvise=fadvise)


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

    use_fadvise = hasattr(os, "posix_fadvise") and not _is_memory_backed_fs(root)
    cpu_futures: list[Future[None]] = []
    cpu_pool = ThreadPoolExecutor(_CPU_READ_THREADS) if cpu_items else None
    gpu_pool = ThreadPoolExecutor(_gpu_read_threads()) if gpu_items else None
    open_handles: list[_SharedBlobFd] = []
    prefetcher: _BlobPrefetcher | None = None
    on_gpu = bool(gpu_items)
    try:
        if cpu_pool is not None:
            shared_cpu_fds = 0
            for entry, _dst, target, host_mv in cpu_items:
                path = blob_path(root, entry.digest)
                nbytes = target.numel()
                num_chunks = (nbytes + _CPU_READ_CHUNK - 1) // _CPU_READ_CHUNK
                if num_chunks > 1 and shared_cpu_fds < _MAX_SHARED_CPU_FDS:
                    handle = _SharedBlobFd(
                        path, nbytes, num_chunks, fadvise=use_fadvise
                    )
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
                                fadvise=use_fadvise,
                            )
                        )

        if gpu_pool is not None:
            max_gpu = max(entry.nbytes for entry, _, _ in gpu_items)
            slot_bytes = min(_gpu_read_chunk_bytes(), max(max_gpu, 1))
            small_limit = min(slot_bytes // 4, _SMALL_GPU_TENSOR_BYTES)
            small_batch_limit = min(slot_bytes, _SMALL_BATCH_BYTES)

            large_indices: list[int] = []
            small_indices: list[int] = []
            for idx, (_entry, dst, _path) in enumerate(gpu_items):
                if dst.is_contiguous() and dst.nbytes <= small_limit:
                    small_indices.append(idx)
                else:
                    large_indices.append(idx)
            # Schedule largest blobs first (LPT) to avoid tail stragglers.
            large_indices.sort(key=lambda i: -gpu_items[i][1].nbytes)

            # Pack tiny contiguous GPU tensors into shared pinned-buffer batches
            # so bursts of norms/biases/scales do not starve the slot ring or
            # issue per-tensor event syncs.
            small_batches: list[list[tuple[int, int, int]]] = []
            cur_batch: list[tuple[int, int, int]] = []
            cur_bytes = 0
            for idx in small_indices:
                nbytes = gpu_items[idx][1].nbytes
                if cur_batch and (
                    cur_bytes + nbytes > small_batch_limit
                    or len(cur_batch) >= _SMALL_BATCH_MAX_ITEMS
                ):
                    small_batches.append(cur_batch)
                    cur_batch = []
                    cur_bytes = 0
                cur_batch.append((idx, cur_bytes, nbytes))
                cur_bytes += nbytes
            if cur_batch:
                small_batches.append(cur_batch)

            if use_fadvise:
                prefetch_items: list[tuple[Path, int]] = [
                    (gpu_items[i][2], gpu_items[i][1].nbytes)
                    for i in large_indices
                    if gpu_items[i][1].nbytes >= _FADVISE_MIN_BYTES
                ]
                for batch in small_batches:
                    for idx, _slot_off, nbytes in batch:
                        if nbytes >= _FADVISE_MIN_BYTES:
                            prefetch_items.append((gpu_items[idx][2], nbytes))
                if prefetch_items:
                    prefetcher = _BlobPrefetcher(prefetch_items)

            total_work_units = (
                sum(
                    (gpu_items[i][1].nbytes + slot_bytes - 1) // slot_bytes
                    for i in large_indices
                )
                + len(small_batches)
            )
            num_slots = min(_gpu_pinned_slots(), max(1, total_work_units))
            # Reserve slots for in-flight async H2D copies so draining a read
            # does not immediately synchronize the same slot's just-launched H2D.
            h2d_reserve = min(_GPU_H2D_RESERVE_SLOTS, num_slots // 2)
            max_read_inflight = max(1, num_slots - h2d_reserve)

            buffers = [
                torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
                for _ in range(num_slots)
            ]
            views = [memoryview(buf.numpy()) for buf in buffers]
            accel_dev = gpu_items[0][1].device
            events = [torch.Event(device=accel_dev) for _ in range(num_slots)]
            slot_has_event = [False] * num_slots
            free_slots: deque[int] = deque(range(num_slots))
            torch.accelerator.synchronize()

            scratch: torch.Tensor | None = None
            scratch_owner: int | None = None
            targets: list[torch.Tensor | None] = [None] * len(gpu_items)
            remaining_chunks: list[int] = [0] * len(gpu_items)
            pending: list[
                tuple[
                    int,
                    tuple[int, int, int] | None,
                    list[tuple[int, int, int]] | None,
                    Future[None],
                ]
            ] = []

            def _drain_one() -> None:
                nonlocal scratch, scratch_owner
                pick = 0
                for pos, (_s, _c, _b, fut) in enumerate(pending):
                    if fut.done():
                        pick = pos
                        break
                slot, chunk_info, batch_info, fut = pending.pop(pick)
                fut.result()
                if batch_info is not None:
                    for b_idx, slot_off, size in batch_info:
                        _entry, dst, _path = gpu_items[b_idx]
                        dst.view(-1).view(torch.uint8).copy_(
                            buffers[slot][slot_off : slot_off + size],
                            non_blocking=True,
                        )
                else:
                    assert chunk_info is not None
                    idx, offset, size = chunk_info
                    _entry, dst, _path = gpu_items[idx]
                    target = targets[idx]
                    if target is None:
                        if dst.is_contiguous():
                            target = dst.view(-1).view(torch.uint8)
                        elif scratch_owner is None:
                            if scratch is None or scratch.numel() < dst.nbytes:
                                scratch = torch.empty(
                                    dst.nbytes, dtype=torch.uint8, device=dst.device
                                )
                            target = scratch[: dst.nbytes]
                            scratch_owner = idx
                        else:
                            target = torch.empty(
                                dst.nbytes, dtype=torch.uint8, device=dst.device
                            )
                        targets[idx] = target
                    target[offset : offset + size].copy_(
                        buffers[slot][:size], non_blocking=True
                    )
                    remaining_chunks[idx] -= 1
                    if remaining_chunks[idx] == 0:
                        if not dst.is_contiguous():
                            dst.copy_(target.view(dst.dtype).view(dst.shape))
                        if scratch_owner == idx:
                            scratch_owner = None
                        targets[idx] = None
                events[slot].record()
                slot_has_event[slot] = True
                free_slots.append(slot)

            def _acquire_slot() -> int:
                while not free_slots or len(pending) >= max_read_inflight:
                    _drain_one()
                slot = free_slots.popleft()
                if slot_has_event[slot]:
                    events[slot].synchronize()
                return slot

            for idx in large_indices:
                entry, dst, path = gpu_items[idx]
                nbytes = dst.nbytes
                num_chunks = (nbytes + slot_bytes - 1) // slot_bytes
                remaining_chunks[idx] = num_chunks
                shared_fd: _SharedBlobFd | None = None
                if num_chunks > 1:
                    shared_fd = _SharedBlobFd(
                        path, nbytes, num_chunks, fadvise=use_fadvise
                    )
                    open_handles.append(shared_fd)
                for offset in range(0, nbytes, slot_bytes):
                    slot = _acquire_slot()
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
                            fadvise=use_fadvise and nbytes >= _FADVISE_MIN_BYTES,
                        )
                    pending.append((slot, (idx, offset, size), None, fut))
                    if prefetcher is not None and nbytes >= _FADVISE_MIN_BYTES:
                        prefetcher.advance(size)

            for batch in small_batches:
                slot = _acquire_slot()
                read_items = [
                    (gpu_items[b_idx][2], slot_off, size, gpu_items[b_idx][0].key)
                    for b_idx, slot_off, size in batch
                ]
                fut = gpu_pool.submit(_read_small_batch, read_items, views[slot])
                pending.append((slot, None, batch, fut))
                if prefetcher is not None:
                    prefetched_batch_bytes = sum(
                        size
                        for _b_idx, _off, size in batch
                        if size >= _FADVISE_MIN_BYTES
                    )
                    if prefetched_batch_bytes:
                        prefetcher.advance(prefetched_batch_bytes)

            while pending:
                _drain_one()

        for fut in cpu_futures:
            fut.result()
        for _entry, dst, target, _host_mv in cpu_items:
            if not dst.is_contiguous():
                dst.copy_(target.view(dst.dtype).view(dst.shape))
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if gpu_pool is not None:
            gpu_pool.shutdown(wait=True, cancel_futures=True)
        if cpu_pool is not None:
            cpu_pool.shutdown(wait=True, cancel_futures=True)
        for handle in open_handles:
            handle.close()
        if on_gpu:
            torch.accelerator.synchronize()
