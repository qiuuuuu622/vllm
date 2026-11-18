# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank manifests and immutable, content-addressed snapshot payloads."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import msgspec
import torch

from vllm.model_executor.model_loader.weight_snapshot_state import (
    SnapshotState,
    describe_state,
)

ALIGN = 4096
CHUNK = 256 << 20
SCHEMA = 3
_MANIFEST_LIMIT = 16 << 20


def aligned(size: int) -> int:
    return (size + ALIGN - 1) // ALIGN * ALIGN


class SnapshotManifest(msgspec.Struct, frozen=True):  # type: ignore[call-arg]
    schema: int
    key: str
    digest: str
    tensors: list[dict[str, Any]]
    scales: dict[str, dict[str, float]]
    model_attrs: dict[str, bool]

    @property
    def nbytes(self) -> int:
        return sum(aligned(tensor["nbytes"]) for tensor in self.tensors)


def payload_path(manifest_path: Path, digest: str) -> Path:
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"Invalid weight snapshot digest in {manifest_path}")
    return manifest_path.parent.parent / "blobs" / f"{digest}.bin"


def read_manifest(path: Path) -> tuple[SnapshotManifest, Path]:
    with path.open("rb") as file:
        raw = file.read(_MANIFEST_LIMIT + 1)
    if len(raw) > _MANIFEST_LIMIT:
        raise ValueError(f"Weight snapshot manifest too large: {path}")
    manifest = msgspec.json.decode(raw, type=SnapshotManifest)
    if manifest.schema != SCHEMA or manifest.key != path.stem or not manifest.tensors:
        raise ValueError(f"Invalid weight snapshot identity in {path}")
    payload = payload_path(path, manifest.digest)
    if payload.stat().st_size != manifest.nbytes:
        raise ValueError(f"Invalid weight snapshot length in {payload}")
    return manifest, payload


def _publish_payload(temporary: Path, path: Path, nbytes: int) -> None:
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.stat().st_size != nbytes:
            raise ValueError(f"Invalid weight snapshot length in {path}") from None


def save_snapshot(
    path: Path, state: SnapshotState, model_attrs: dict[str, bool]
) -> int:
    if not state.tensors:
        raise ValueError("Invalid weight snapshot tensor inventory")
    blobs = path.parent.parent / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    staging = torch.empty(CHUNK, dtype=torch.uint8, pin_memory=True)
    data = memoryview(staging.numpy())
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=blobs, prefix=".weight-", delete=False) as file:
        temporary = Path(file.name)
        try:
            for tensor in state.tensors.values():
                source = tensor.detach().contiguous().view(-1).view(torch.uint8)
                for chunk in source.split(CHUNK):
                    staging[: chunk.numel()].copy_(chunk)
                    contents = data[: chunk.numel()]
                    file.write(contents)
                    digest.update(contents)
                padding = b"\0" * (aligned(source.numel()) - source.numel())
                file.write(padding)
                digest.update(padding)
            file.flush()
            os.fsync(file.fileno())
            manifest = SnapshotManifest(
                SCHEMA,
                path.stem,
                digest.hexdigest(),
                describe_state(state),
                state.scales,
                model_attrs,
            )
            _publish_payload(
                temporary, payload_path(path, manifest.digest), manifest.nbytes
            )
        finally:
            temporary.unlink(missing_ok=True)

    raw = msgspec.json.encode(manifest)
    if len(raw) > _MANIFEST_LIMIT:
        raise ValueError("Weight snapshot manifest too large")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".manifest-", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return manifest.nbytes
