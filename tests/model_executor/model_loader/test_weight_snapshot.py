# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import os
import shutil
from dataclasses import dataclass

import msgspec
import pytest
import torch
from torch import nn

from vllm.model_executor.model_loader.weight_snapshot import _checkpoint
from vllm.model_executor.model_loader.weight_snapshot_state import _walk, collect_state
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


def test_walk_traverses_slots_inherited_slots_unset_and_cycles():
    @dataclass(slots=True)
    class SlottedBmmWeight:
        values: torch.Tensor
        scales: torch.Tensor
        prepared: object

    class BaseSlot:
        __slots__ = ("base_t", "unset_t", "__secret")

        def __init__(self, base_t: torch.Tensor, secret: torch.Tensor) -> None:
            self.base_t = base_t
            self.__secret = secret

        def __getattr__(self, name: str):
            raise AssertionError(f"__getattr__ must not run for unset slot {name!r}")

    class ChildSlot(BaseSlot):
        __slots__ = ("child_t", "peer")

        def __init__(
            self, base_t: torch.Tensor, secret: torch.Tensor, child_t: torch.Tensor
        ) -> None:
            super().__init__(base_t, secret)
            self.child_t = child_t
            self.peer = None

    class SingleStringSlot:
        __slots__ = "only"

        def __init__(self, only: torch.Tensor) -> None:
            self.only = only

    class MixedDictAndSlots(BaseSlot):
        def __init__(
            self, base_t: torch.Tensor, secret: torch.Tensor, dict_t: torch.Tensor
        ) -> None:
            super().__init__(base_t, secret)
            self.dict_t = dict_t

    t_vals = torch.zeros(4)
    t_scales = torch.zeros(2)
    bmm = SlottedBmmWeight(t_vals, t_scales, prepared="opaque")
    assert not hasattr(bmm, "__dict__")
    assert dict(_walk(bmm, "attn/W_UK_T_mxfp8", 6, set())) == {
        "attn/W_UK_T_mxfp8.values": t_vals,
        "attn/W_UK_T_mxfp8.scales": t_scales,
    }

    t_base = torch.zeros(3)
    t_secret = torch.zeros(5)
    t_child = torch.zeros(7)
    node_a = ChildSlot(t_base, t_secret, t_child)
    node_b = ChildSlot(t_base, t_secret, t_child)
    node_a.peer = node_b
    node_b.peer = node_a
    walked_cycle = dict(_walk(node_a, "m/node", 6, set()))
    assert walked_cycle["m/node.child_t"] is t_child
    assert walked_cycle["m/node.base_t"] is t_base
    assert walked_cycle["m/node._BaseSlot__secret"] is t_secret
    assert walked_cycle["m/node.peer.child_t"] is t_child

    t_only = torch.zeros(6)
    assert dict(_walk(SingleStringSlot(t_only), "m/s", 6, set())) == {
        "m/s.only": t_only
    }

    t_dict = torch.zeros(8)
    mixed = MixedDictAndSlots(t_base, t_secret, t_dict)
    assert dict(_walk(mixed, "m/mixed", 6, set())) == {
        "m/mixed.dict_t": t_dict,
        "m/mixed.base_t": t_base,
        "m/mixed._BaseSlot__secret": t_secret,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA memory")
def test_snapshot_collects_slotted_dataclass_and_inherited_slots():
    @dataclass(slots=True)
    class SlottedBmmWeight:
        values: torch.Tensor
        scales: torch.Tensor
        prepared: object

    class BaseSlot:
        __slots__ = ("base_t", "unset_t")

        def __init__(self, base_t: torch.Tensor) -> None:
            self.base_t = base_t

    class ChildSlot(BaseSlot):
        __slots__ = ("child_t",)

        def __init__(self, base_t: torch.Tensor, child_t: torch.Tensor) -> None:
            super().__init__(base_t)
            self.child_t = child_t

    attn = nn.Module()
    attn.W_UK_T_mxfp8 = SlottedBmmWeight(
        torch.zeros(16, dtype=torch.uint8, device="cuda"),
        torch.zeros(8, dtype=torch.uint8, device="cuda"),
        prepared=object(),
    )
    attn.extra = ChildSlot(
        torch.zeros(4, device="cuda"),
        torch.zeros(4, device="cuda"),
    )
    model = nn.Module()
    model.attn = attn

    assert sorted(collect_state(model).tensors) == [
        "attn/W_UK_T_mxfp8.scales",
        "attn/W_UK_T_mxfp8.values",
        "attn/extra.base_t",
        "attn/extra.child_t",
    ]
