# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for TorchIPCBackend coalesced slab packing & legacy compat."""

from __future__ import annotations

import socket
from contextlib import nullcontext

import pytest
import torch

import vllm.preload.ipc_backends.torch_ipc as torch_ipc_mod
from vllm.preload.ipc_backends import serial_utils
from vllm.preload.ipc_backends.base import StorageRecord, rebuild_entries, record_bytes
from vllm.preload.ipc_backends.torch_ipc import (
    SlabTensorEntry,
    TensorEntry,
    TorchIPCBackend,
)
from vllm.preload.utils import collect_tensors, exported_weight_bytes
from vllm.preload.weight_seed.utils import build_manifest, rebuild_tensors

pytestmark = pytest.mark.cpu_test


class _FakeCudaByteTensor(torch.Tensor):
    """Real Tensor subclass advertising `is_cuda=True` on CPU test hosts."""

    @staticmethod
    def wrap(t: torch.Tensor) -> _FakeCudaByteTensor:
        return t.as_subclass(_FakeCudaByteTensor)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def test_torch_ipc_plan_packs_512b_alignment_and_oversized_singletons():
    sizes = [13, 1024, 7, 8192, 500, 300]
    packs = TorchIPCBackend._plan_packs(sizes, max_allocation_bytes=4096)
    assert packs == [
        [0, 512, 1536],
        [0],
        [0, 512],
    ]
    for pack in packs:
        for off in pack:
            assert off % 512 == 0


def test_torch_ipc_coalesced_slabs_single_handle_open_and_exact_tensor_views(
    monkeypatch,
):
    """Packing N GPU storages into K slabs runs K reduce + K rebuild calls."""
    model = torch.nn.Module()
    base_tensors: dict[str, torch.Tensor] = {}
    expected_strides: dict[str, tuple[int, ...]] = {}
    for i in range(16):
        dtype = [torch.float32, torch.float16, torch.bfloat16, torch.int8][i % 4]
        raw = torch.arange(64 + i * 8, dtype=torch.float32).to(dtype)
        if i % 3 == 1:
            mat = raw[:64].reshape(8, 8)
            t = mat.T
        elif i % 3 == 2:
            mat = raw[:64].reshape(8, 8)
            t = mat[1:7, ::2]
        else:
            t = raw
        name = f"layer_{i}_weight"
        expected_strides[name] = t.stride()
        model.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
        base_tensors[name] = t.clone()

    model.register_parameter("tied_head", model.layer_0_weight)
    host_buf = torch.tensor([10, 20, 30], dtype=torch.int64)
    model.register_buffer("cpu_meta", host_buf)

    tensors, kinds, aliases = collect_tensors(model)
    manifest, source_storages = build_manifest(tensors, kinds)
    assert aliases == {"tied_head": "layer_0_weight"}

    gpu_storage_ptrs = {
        t.untyped_storage().data_ptr()
        for name, t in tensors.items()
        if name != "cpu_meta"
    }
    ipc_handle_store: dict[str, torch.Tensor] = {}
    reduce_calls = 0
    rebuild_calls = 0
    rebuilt_devices: list[int] = []

    class _FakeCudaStorageProxy:
        def __init__(self, backing: torch.UntypedStorage):
            self._backing = backing

        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def device(self) -> torch.device:
            return torch.device("cuda", 0)

        def nbytes(self) -> int:
            return self._backing.nbytes()

        def data_ptr(self) -> int:
            return self._backing.data_ptr()

    orig_empty = torch.empty

    def _fake_storage_bytes(storage) -> torch.Tensor:
        raw = (
            storage._backing if isinstance(storage, _FakeCudaStorageProxy) else storage
        )
        t = orig_empty(0, dtype=torch.uint8).set_(raw)
        if raw.data_ptr() in gpu_storage_ptrs or isinstance(
            storage, _FakeCudaStorageProxy
        ):
            return _FakeCudaByteTensor.wrap(t)
        return t

    def _patched_empty(*args, **kwargs):
        t = orig_empty(*args, **kwargs)
        if (
            len(args) == 1
            and isinstance(args[0], int)
            and kwargs.get("dtype") == torch.uint8
            and args[0] > 0
        ):
            gpu_storage_ptrs.add(t.untyped_storage().data_ptr())
        return t

    def _fake_reduce_tensor(buffer: torch.Tensor):
        nonlocal reduce_calls
        reduce_calls += 1
        plain = buffer.as_subclass(torch.Tensor)
        handle_id = f"ipc_slab_{reduce_calls}"
        ipc_handle_store[handle_id] = plain.clone()
        ipc_args = (
            torch.Tensor,
            (plain.numel(),),
            (1,),
            0,
            torch.TypedStorage,
            torch.uint8,
            0,
            handle_id,
            plain.numel(),
            0,
            False,
            None,
            0,
            None,
            False,
        )
        return (torch_ipc_mod.rebuild_cuda_tensor, ipc_args)

    def _fake_rebuild_cuda_tensor(*args):
        nonlocal rebuild_calls
        rebuild_calls += 1
        rebuilt_devices.append(args[6])
        return ipc_handle_store[args[7]]

    proxied_storages = [
        _FakeCudaStorageProxy(s) if s.data_ptr() in gpu_storage_ptrs else s
        for s in source_storages
    ]

    monkeypatch.setattr(torch_ipc_mod, "storage_bytes", _fake_storage_bytes)
    monkeypatch.setattr(torch_ipc_mod, "reduce_tensor", _fake_reduce_tensor)
    monkeypatch.setattr(torch_ipc_mod, "rebuild_cuda_tensor", _fake_rebuild_cuda_tensor)
    monkeypatch.setattr(torch_ipc_mod.torch, "empty", _patched_empty)
    monkeypatch.setattr(
        torch_ipc_mod.torch.accelerator, "device_index", lambda idx: nullcontext()
    )
    monkeypatch.setattr(
        torch_ipc_mod.torch.accelerator, "synchronize", lambda idx=None: None
    )
    monkeypatch.setattr(torch_ipc_mod.torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch_ipc_mod.torch.accelerator,
        "get_memory_info",
        lambda idx=None: (64 << 30, 80 << 30),
    )

    backend = TorchIPCBackend(max_allocation_bytes=4096)
    records = backend.materialize(proxied_storages)  # type: ignore[arg-type]

    slab_records = [
        StorageRecord(
            owner=r.owner,
            storage=_FakeCudaStorageProxy(r.storage)  # type: ignore[arg-type]
            if r.storage.data_ptr() in gpu_storage_ptrs
            and not isinstance(r.storage, _FakeCudaStorageProxy)
            else r.storage,
            byte_offset=r.byte_offset,
        )
        for r in records
    ]
    assert exported_weight_bytes(slab_records) > 0

    exported = backend.export_storages(slab_records)
    slab_entries = [e for e in exported if isinstance(e, SlabTensorEntry)]
    # 15 tensors packed into 2 multi-tensor slabs + 1 trailing singleton zero-copy entry
    assert len(slab_entries) >= 14
    assert 2 <= reduce_calls <= 4

    client, server = socket.socketpair()
    with client, server:
        serial_utils.send_msg(server, exported)
        wire_entries = serial_utils.recv_msg(client)

    rebuilt_records = rebuild_entries(wire_entries, device_index=5)
    assert rebuild_calls == reduce_calls
    assert rebuilt_devices == [5] * rebuild_calls

    buffers = [
        record_bytes(rec, st["nbytes"])
        for rec, st in zip(rebuilt_records, manifest["storages"], strict=True)
    ]
    rebuilt_views = rebuild_tensors(manifest, buffers)

    for name, expected in base_tensors.items():
        actual = rebuilt_views[name]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.stride() == expected_strides[name]
        assert torch.equal(actual, expected)
    assert torch.equal(rebuilt_views["cpu_meta"], host_buf)


def test_torch_ipc_legacy_daemon_per_tensor_backward_compatibility(monkeypatch):
    """An already-running legacy daemon returning 2-slot TensorEntry still works."""
    t0 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    t1 = torch.arange(12, dtype=torch.float16).reshape(3, 4)[:, ::2]
    model = torch.nn.Module()
    model.register_parameter("w0", torch.nn.Parameter(t0, requires_grad=False))
    model.register_buffer("w1", t1)

    tensors, kinds, _ = collect_tensors(model)
    manifest, source_storages = build_manifest(tensors, kinds)

    store = {
        "legacy_0": torch.empty(0, dtype=torch.uint8).set_(source_storages[0]).clone(),
        "legacy_1": torch.empty(0, dtype=torch.uint8).set_(source_storages[1]).clone(),
    }
    monkeypatch.setattr(
        torch_ipc_mod,
        "rebuild_cuda_tensor",
        lambda *args: store[args[7]],
    )

    legacy_entries = [
        TensorEntry(
            ipc_args=(
                torch.Tensor,
                (source_storages[i].nbytes(),),
                (1,),
                0,
                torch.TypedStorage,
                torch.uint8,
                0,
                f"legacy_{i}",
                source_storages[i].nbytes(),
                0,
                False,
                None,
                0,
                None,
                False,
            )
        )
        for i in range(2)
    ]

    client, server = socket.socketpair()
    with client, server:
        serial_utils.send_msg(server, legacy_entries)
        wire_entries = serial_utils.recv_msg(client)

    records = rebuild_entries(wire_entries, device_index=2)
    buffers = [
        record_bytes(rec, st["nbytes"])
        for rec, st in zip(records, manifest["storages"], strict=True)
    ]
    views = rebuild_tensors(manifest, buffers)
    assert torch.equal(views["w0"], t0)
    assert torch.equal(views["w1"], t1)


def test_torch_ipc_materialize_oom_falls_back_cleanly(monkeypatch):
    """If device HBM cannot fit a coalesced slab, materialize keeps original records."""
    raw0 = torch.arange(32, dtype=torch.uint8)
    raw1 = torch.arange(32, 64, dtype=torch.uint8)
    orig_empty = torch.empty

    class _Proxy:
        def __init__(self, s):
            self._s = s

        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return torch.device("cuda", 0)

        def nbytes(self):
            return self._s.nbytes()

        def data_ptr(self):
            return self._s.data_ptr()

    monkeypatch.setattr(
        torch_ipc_mod,
        "storage_bytes",
        lambda s: orig_empty(0, dtype=torch.uint8).set_(
            s._s if isinstance(s, _Proxy) else s
        ),
    )
    monkeypatch.setattr(
        torch_ipc_mod.torch.accelerator, "device_index", lambda idx: nullcontext()
    )
    monkeypatch.setattr(
        torch_ipc_mod.torch.accelerator,
        "get_memory_info",
        lambda idx=None: (1 << 30, 2 << 30),
    )
    emptied = []
    monkeypatch.setattr(
        torch_ipc_mod.torch.accelerator, "empty_cache", lambda: emptied.append(True)
    )

    def _oom_empty(*args, **kwargs):
        if args and args[0] > 0:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch_ipc_mod.torch, "empty", _oom_empty)

    storages = [_Proxy(raw0.untyped_storage()), _Proxy(raw1.untyped_storage())]
    backend = TorchIPCBackend(max_allocation_bytes=4096)
    records = backend.materialize(storages)  # type: ignore[arg-type]
    assert len(emptied) == 1
    assert [r.byte_offset for r in records] == [0, 0]
    assert records[0].storage is storages[0]
    assert records[1].storage is storages[1]
