# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import os
import shutil

import msgspec
import pytest
import torch
from torch import nn

from vllm.model_executor.model_loader.weight_snapshot import _checkpoint
from vllm.model_executor.model_loader.weight_snapshot_state import collect_state
from vllm.model_executor.model_loader.weight_snapshot_store import (
    SCHEMA,
    SnapshotManifest,
    _publish_payload,
    aligned,
    payload_path,
    read_manifest,
)
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


def test_snapshot_rejects_a_truncated_rank_file(tmp_path):
    path = tmp_path / "target" / "checkpoint-rank0.json"
    path.parent.mkdir()
    data = bytes(aligned(19))
    digest = hashlib.sha256(data).hexdigest()
    manifest = SnapshotManifest(SCHEMA, path.stem, digest, [{"nbytes": 19}], {}, {})
    payload = payload_path(path, digest)
    payload.parent.mkdir()
    payload.write_bytes(data)
    path.write_bytes(msgspec.json.encode(manifest))

    assert read_manifest(path) == (manifest, payload)

    with payload.open("r+b") as file:
        file.truncate(18)
    with pytest.raises(ValueError, match="Invalid weight snapshot length"):
        read_manifest(path)


def test_snapshot_reuses_the_payload_inode_across_configuration_keys(tmp_path):
    directory = tmp_path / "target"
    directory.mkdir()
    data = bytes(aligned(19))
    digest = hashlib.sha256(data).hexdigest()
    payload = payload_path(directory / "a.json", digest)
    payload.parent.mkdir()
    for key in ("a", "b"):
        staged = tmp_path / key
        staged.write_bytes(data)
        _publish_payload(staged, payload, len(data))
        staged.unlink()
        manifest = SnapshotManifest(SCHEMA, key, digest, [{"nbytes": 19}], {}, {})
        (directory / f"{key}.json").write_bytes(msgspec.json.encode(manifest))
        if key == "a":
            inode = payload.stat().st_ino
    for key in ("a", "b"):
        _, restored = read_manifest(directory / f"{key}.json")
        assert restored.stat().st_ino == inode


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA memory")
def test_snapshot_keeps_each_byte_once():
    """A packed table and the views a module exposes over it (and the device
    alias of pinned host memory) are one span: only the containing tensor is
    saved and restored."""
    table = nn.Module()
    table._packed = torch.zeros(96, dtype=torch.uint8, device="cuda")
    table.weight = nn.Parameter(table._packed[:64].view(8, 8), requires_grad=False)
    table.scale = nn.Parameter(table._packed[64:].view(8, 4), requires_grad=False)
    table.other = torch.zeros(16, device="cuda")
    table.host = torch.zeros(32, dtype=torch.uint8, pin_memory=True)
    table.host_on_device = get_accelerator_view_from_cpu_tensor(table.host)
    model = nn.Module()
    model.table = table

    assert sorted(collect_state(model).tensors) == [
        "table/_packed",
        "table/host",
        "table/other",
    ]


def test_checkpoint_identity_survives_copies_that_keep_mtimes(tmp_path):
    src, dst, tar = tmp_path / "src", tmp_path / "dst", tmp_path / "tar"
    src.mkdir()
    (src / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (src / "config.json").write_text("{}")
    for path in src.iterdir():
        os.utime(path, ns=(0, 1_792_241_011_908_221_187))
    shutil.copytree(src, dst)  # copy2 keeps mtimes; the copies get new ctimes
    shutil.copytree(src, tar)
    for path in tar.iterdir():  # tar and scp -p keep whole seconds
        os.utime(path, (0, 1_792_241_011))

    assert _checkpoint(str(dst)) == _checkpoint(str(src))
    assert _checkpoint(str(tar)) == _checkpoint(str(src))

    # A rewrite is caught by its size or by its modification time in seconds.
    (tar / "config.json").write_text("{ }")
    os.utime(tar / "config.json", (0, 1_792_241_011))
    assert _checkpoint(str(tar)) != _checkpoint(str(src))
    os.utime(dst / "config.json", (0, 1_792_241_012))
    assert _checkpoint(str(dst)) != _checkpoint(str(src))
