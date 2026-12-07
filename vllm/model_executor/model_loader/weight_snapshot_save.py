# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write a rank snapshot without putting the engine at risk.

Saving only speeds up later starts. The ranks agree on the space every missing
blob needs, write through temporary files, and publish their manifests only
when all of them succeeded; any error removes what this save wrote.
"""

import fcntl
import hashlib
import os
import queue
import shutil
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, NamedTuple, Protocol

import msgspec
import torch

from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_snapshot_state import SnapshotState
from vllm.model_executor.model_loader.weight_snapshot_store import (
    CHUNK,
    SCHEMA,
    SnapshotManifest,
    blob_path,
    byte_view,
    describe_tensors,
    has_blob,
    host_chunks,
    manifest_bytes,
    pinned,
    read_manifest,
)

logger = init_logger(__name__)

_HASH_THREADS = 4
_HASH_CHUNK = 64 << 20
# A save keeps at least this fraction of the file system free.
FREE_RESERVE = 0.10
# Temporary files this old belong to a save that died.
_STALE_SECONDS = 3600
_LOCK_RETRY_LIMIT = 8


class SavedSnapshot(NamedTuple):
    nbytes: int
    written: int


class Ranks(Protocol):
    """Collective decisions of the ranks that save one snapshot together."""

    def all(self, ok: bool) -> bool: ...

    def gather(self, item: Any) -> list[Any]: ...


def _digests(tensors: list[torch.Tensor]) -> list[str]:
    buffers: queue.SimpleQueue[torch.Tensor | None] = queue.SimpleQueue()
    for _ in range(_HASH_THREADS):
        buffers.put(pinned(_HASH_CHUNK, tensors))

    def digest(tensor: torch.Tensor) -> str:
        staging = buffers.get()
        try:
            sha = hashlib.sha256()
            device = (
                torch.accelerator.device_index(tensor.device.index)
                if tensor.device.type != "cpu"
                else nullcontext()
            )
            with device:
                for data in host_chunks(byte_view(tensor), staging):
                    sha.update(data)
            return sha.hexdigest()
        finally:
            buffers.put(staging)

    with ThreadPoolExecutor(_HASH_THREADS) as pool:
        return list(pool.map(digest, tensors))


def _write_blob(
    root: Path,
    digest: str,
    tensor: torch.Tensor,
    staging: torch.Tensor | None,
    created: list[Path],
) -> None:
    path = blob_path(root, digest)
    with NamedTemporaryFile(dir=path.parent, prefix=".blob-", delete=False) as file:
        temporary = Path(file.name)
        try:
            for data in host_chunks(byte_view(tensor), staging):
                file.write(data)
            file.flush()
            os.fsync(file.fileno())
            try:
                os.link(temporary, path)
                created.append(path)
            except FileExistsError:
                if path.stat().st_size != tensor.nbytes:
                    os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _remove_stale(directory: Path, prefix: str, exclude: Path | None = None) -> None:
    cutoff = time.time() - _STALE_SECONDS
    for path in directory.glob(f"{prefix}*"):
        if path == exclude:
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except FileNotFoundError:
            pass


def _lock_path(path: Path) -> Path:
    return path.parent / f".save-{path.stem}.lock"


def _is_leader_rank_path(path: Path) -> bool:
    _, sep, suffix = path.stem.rpartition("-rank")
    return not sep or suffix == "0"


def _try_acquire_save_lock(lock_path: Path) -> int | None:
    """Acquire a non-blocking exclusive flock on `lock_path`.

    Verifies the locked descriptor still matches the directory entry so a
    releasing holder can safely unlink `lock_path` while holding the lock.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(_LOCK_RETRY_LIMIT):
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        try:
            fd_stat = os.fstat(fd)
            path_stat = os.stat(lock_path)
        except FileNotFoundError:
            os.close(fd)
            continue
        except BaseException:
            os.close(fd)
            raise
        if (fd_stat.st_dev, fd_stat.st_ino) == (path_stat.st_dev, path_stat.st_ino):
            with suppress(OSError):
                os.utime(fd, None)
            return fd
        os.close(fd)
    return None


def _release_save_lock(lock_path: Path, fd: int) -> None:
    try:
        with suppress(OSError):
            fd_stat = os.fstat(fd)
            path_stat = os.stat(lock_path)
            if (fd_stat.st_dev, fd_stat.st_ino) == (
                path_stat.st_dev,
                path_stat.st_ino,
            ):
                lock_path.unlink(missing_ok=True)
    finally:
        os.close(fd)


def _has_usable_manifest(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        read_manifest(path)
    except Exception:
        return False
    return True


def _fits(root: Path, need: int) -> bool:
    usage = shutil.disk_usage(root)
    reserve = int(usage.total * FREE_RESERVE)
    if usage.free - need >= reserve:
        return True
    logger.warning(
        "Weight snapshot not saved: the ranks need %.1f GiB and %s has %.1f GiB "
        "free, %.1f GiB of which stays free",
        need / 2**30,
        root,
        usage.free / 2**30,
        reserve / 2**30,
    )
    return False


def _write_manifest(path: Path, manifest: SnapshotManifest) -> Path:
    raw = manifest_bytes(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".manifest-", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    return temporary


def save_snapshot(
    path: Path,
    state: SnapshotState,
    model_attrs: dict[str, bool],
    identity: dict[str, Any],
    ranks: Ranks,
) -> SavedSnapshot | None:
    """Save this rank's snapshot; the ranks publish their manifests together.

    The ranks first agree that the missing blobs of the ranks sharing each
    file system fit while keeping `FREE_RESERVE` of it free, then that every
    rank wrote its blobs and manifest. Otherwise each rank removes what it wrote and the
    snapshot is skipped: snapshots only speed up later starts, so no error
    reaches the caller.
    """
    root = path.parent.parent
    lock_path = _lock_path(path)
    lock_fd: int | None = None
    is_leader = _is_leader_rank_path(path)
    try:
        # Rank 0 acquires its lock first so concurrent local replicas elect one
        # designated writer instead of splitting per-rank locks across replicas.
        leader_ok = True
        if is_leader:
            try:
                lock_fd = _try_acquire_save_lock(lock_path)
            except OSError as exc:
                logger.warning("Weight snapshot not saved: %s", exc)
            leader_ok = lock_fd is not None
        if not ranks.all(leader_ok):
            if is_leader and not leader_ok:
                logger.info(
                    "Weight snapshot %s skipped: another local replica is saving it",
                    path.stem,
                )
            return None

        if lock_fd is None:
            try:
                lock_fd = _try_acquire_save_lock(lock_path)
            except OSError as exc:
                logger.warning("Weight snapshot not saved: %s", exc)
        if not ranks.all(lock_fd is not None):
            if lock_fd is None:
                logger.info(
                    "Weight snapshot %s skipped: another local replica is saving it",
                    path.stem,
                )
            return None

        if ranks.all(_has_usable_manifest(path)):
            if is_leader:
                logger.info(
                    "Weight snapshot %s skipped: already saved by another replica",
                    path.stem,
                )
            return None

        tensors = list(state.tensors.values())
        missing: dict[str, torch.Tensor] = {}
        digests: list[str] = []
        planned = False
        file_system = None
        try:
            (root / "blobs").mkdir(parents=True, exist_ok=True)
            file_system = (socket.gethostname(), os.stat(root).st_dev)
            _remove_stale(root / "blobs", ".blob-")
            if path.parent.is_dir():
                _remove_stale(path.parent, ".manifest-")
                _remove_stale(path.parent, ".save-", exclude=lock_path)
            digests = _digests(tensors)
            for digest, tensor in zip(digests, tensors):
                if digest not in missing and not has_blob(root, digest, tensor.nbytes):
                    missing[digest] = tensor
            planned = True
        except Exception as exc:
            logger.warning("Weight snapshot not saved: %s", exc)
        need = sum(tensor.nbytes for tensor in missing.values())
        total = sum(
            n for fs, n in ranks.gather((file_system, need)) if fs == file_system
        )
        fits = False
        if planned:
            try:
                fits = _fits(root, total)
            except OSError as exc:
                logger.warning("Weight snapshot not saved: %s", exc)
        if not ranks.all(fits):
            return None

        created: list[Path] = []
        manifest_file: Path | None = None
        try:
            staging = pinned(CHUNK, list(missing.values()))
            for digest, tensor in missing.items():
                _write_blob(root, digest, tensor, staging, created)
            manifest = SnapshotManifest(
                SCHEMA,
                path.stem,
                [
                    msgspec.structs.replace(entry, digest=digest)
                    for entry, digest in zip(describe_tensors(state), digests)
                ],
                state.scales,
                model_attrs,
                identity,
            )
            manifest_file = _write_manifest(path, manifest)
        except Exception as exc:
            logger.warning("Weight snapshot not saved: %s", exc)
        if not ranks.all(manifest_file is not None):
            for leftover in [*created, manifest_file]:
                if leftover is not None:
                    leftover.unlink(missing_ok=True)
            return None
        assert manifest_file is not None
        try:
            os.replace(manifest_file, path)
        except OSError as exc:
            manifest_file.unlink(missing_ok=True)
            logger.warning("Weight snapshot manifest %s not published: %s", path, exc)
            return None
        return SavedSnapshot(sum(tensor.nbytes for tensor in tensors), need)
    finally:
        if lock_fd is not None:
            _release_save_lock(lock_path, lock_fd)
