# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank manifests over content-addressed tensor blobs, and restoring them.

Each tensor is stored once per content, in a blob named by the SHA-256 of its
bytes. Manifests of different configurations, ranks and builds share the
blobs of identical tensors, so a snapshot writes only tensors that changed.
"""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgspec
import torch

from vllm.model_executor.model_loader.weight_snapshot_state import (
    SnapshotState,
    describe_state,
)

CHUNK = 256 << 20
SCHEMA = 4
_MANIFEST_LIMIT = 64 << 20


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


def blob_path(root: Path, digest: str) -> Path:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"Invalid weight snapshot digest {digest!r}")
    return root / "blobs" / f"{digest}.bin"


def has_blob(root: Path, digest: str, nbytes: int) -> bool:
    try:
        return blob_path(root, digest).stat().st_size == nbytes
    except FileNotFoundError:
        return False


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


def load_blobs(
    root: Path, manifest: SnapshotManifest, tensors: list[torch.Tensor]
) -> None:
    """Read each tensor from its blob; GPU tensors through two pinned buffers."""
    on_gpu = any(tensor.is_cuda for tensor in tensors)
    buffers = [
        torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True)
        for _ in range(2 if on_gpu else 0)
    ]
    views = [memoryview(buffer.numpy()) for buffer in buffers]
    events = [torch.cuda.Event() for _ in buffers]
    if on_gpu:
        torch.accelerator.synchronize()
    i = 0
    try:
        for entry, tensor in zip(manifest.tensors, tensors):
            dst = tensor.detach()
            if dst.is_contiguous():
                target = dst.view(-1).view(torch.uint8)
            else:
                target = torch.empty(dst.nbytes, dtype=torch.uint8, device=dst.device)
            fd = os.open(blob_path(root, entry.digest), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                host = None if target.is_cuda else memoryview(target.numpy())
                for offset in range(0, target.numel(), CHUNK):
                    size = min(CHUNK, target.numel() - offset)
                    if host is not None:
                        read = os.preadv(fd, [host[offset : offset + size]], offset)
                    else:
                        events[i].synchronize()
                        read = os.preadv(fd, [views[i][:size]], offset)
                    if read != size:
                        raise OSError(f"Short weight snapshot read of {entry.key}")
                    if host is None:
                        target[offset : offset + size].copy_(
                            buffers[i][:size], non_blocking=True
                        )
                        events[i].record()
                        i ^= 1
            finally:
                os.close(fd)
            if not dst.is_contiguous():
                dst.copy_(target.view(dst.dtype).view(dst.shape))
    finally:
        if on_gpu:
            torch.accelerator.synchronize()
