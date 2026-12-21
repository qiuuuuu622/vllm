# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch CUDA/ROCm IPC weight-sharing backend with coalesced slab packing."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

from vllm.logger import init_logger
from vllm.preload.ipc_backends.base import (
    IPCBackendBase,
    StorageEntry,
    StorageRecord,
    storage_bytes,
)
from vllm.preload.ipc_backends.memfd_storage import (
    MemfdStorageEntry,
    materialize_pinned_cpu_storages,
)

logger = init_logger(__name__)

# Default max coalesced slab size (32 GiB -> ~7 IPC handles for a 195 GiB/rank
# shard instead of ~2,732 per-tensor IPC handles). Set 0 to disable coalescing.
DEFAULT_TORCH_IPC_MAX_SLAB_BYTES = 32 << 30
_MIN_ADAPTIVE_SLAB_BYTES = 256 << 20


def _resolve_default_max_slab_bytes() -> int:
    raw = os.environ.get("VLLM_TORCH_IPC_MAX_SLAB_BYTES")
    if raw is None:
        return DEFAULT_TORCH_IPC_MAX_SLAB_BYTES
    return max(0, int(raw))


@dataclass(slots=True)
class TensorEntry:
    """A single storage exported through CUDA IPC or shipped by value.

    Preserves the legacy 2-slot pickle schema so engines remain 100% compatible
    with already-running weight cache daemons on the host.
    """

    ipc_args: tuple | None = None
    cpu_tensor: torch.Tensor | None = None

    @classmethod
    def from_storage(cls, storage: torch.UntypedStorage) -> TensorEntry:
        buffer = storage_bytes(storage)
        if buffer.is_cuda:
            _, ipc_args = reduce_tensor(buffer)
            return cls(ipc_args=ipc_args)
        return cls(cpu_tensor=buffer.cpu())

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        if self.ipc_args is None:
            assert self.cpu_tensor is not None
            buffer = self.cpu_tensor
        else:
            args = list(self.ipc_args)
            # Index 6 of the args from reduce_tensor is the device index. It must
            # be retargeted to the local index since the daemon and the engine may
            # have different CUDA_VISIBLE_DEVICES mappings.
            args[6] = device_index
            buffer = rebuild_cuda_tensor(*args)
        storage = buffer.untyped_storage()
        return StorageRecord(owner=buffer, storage=storage)


@dataclass(slots=True, eq=False)
class TorchSlabHandle:
    """Shared CUDA/ROCm IPC handle backing multiple views in one coalesced slab.

    Identity-hashed (`eq=False`) so Python pickle deduplicates all references in
    one consumer response and `rebuild_entries(..., cache)` calls
    `rebuild_cuda_tensor` (`cudaIpcOpenMemHandle` / `hipIpcOpenMemHandle`)
    at most once per slab.
    """

    ipc_args: tuple

    @classmethod
    def from_storage(cls, storage: torch.UntypedStorage) -> TorchSlabHandle:
        buffer = storage_bytes(storage)
        assert buffer.is_cuda
        _, ipc_args = reduce_tensor(buffer)
        return cls(ipc_args=ipc_args)

    def rebuild(self, device_index: int) -> StorageRecord:
        args = list(self.ipc_args)
        args[6] = device_index
        buffer = rebuild_cuda_tensor(*args)
        return StorageRecord(owner=buffer, storage=buffer.untyped_storage())


@dataclass(slots=True)
class SlabTensorEntry:
    """A logical byte slice inside a coalesced `TorchSlabHandle`."""

    slab: TorchSlabHandle
    byte_offset: int = 0

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        base = cache.get(self.slab) if cache is not None else None
        if base is None:
            base = self.slab.rebuild(device_index)
            if cache is not None:
                cache[self.slab] = base
        return StorageRecord(
            owner=base.owner,
            storage=base.storage,
            byte_offset=self.byte_offset,
        )


def export_tensor(record: StorageRecord) -> StorageEntry:
    if isinstance(record.owner, MemfdStorageEntry):
        return record.owner
    if record.byte_offset:
        return SlabTensorEntry(
            slab=TorchSlabHandle.from_storage(record.storage),
            byte_offset=record.byte_offset,
        )
    return TensorEntry.from_storage(record.storage)


def _is_oom_error(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class TorchIPCBackend(IPCBackendBase):
    """Coalesces same-device GPU weight storages into 512B-aligned flat slabs."""

    _ALIGNMENT = 512

    def __init__(self, max_allocation_bytes: int | None = None):
        resolved = (
            _resolve_default_max_slab_bytes()
            if max_allocation_bytes is None
            else max_allocation_bytes
        )
        if resolved < 0:
            raise ValueError("max_allocation_bytes must be non-negative")
        self.max_allocation_bytes = resolved

    @classmethod
    def _plan_packs(
        cls, sizes: list[int], max_allocation_bytes: int
    ) -> list[list[int]]:
        packs: list[list[int]] = []
        offsets: list[int] = []
        end = 0
        for size in sizes:
            if not max_allocation_bytes or size > max_allocation_bytes:
                if offsets:
                    packs.append(offsets)
                    offsets = []
                packs.append([0])
                end = 0
                continue
            offset = (end + cls._ALIGNMENT - 1) // cls._ALIGNMENT * cls._ALIGNMENT
            if offsets and offset + size > max_allocation_bytes:
                packs.append(offsets)
                offsets = []
                offset = 0
            offsets.append(offset)
            end = offset + size
        if offsets:
            packs.append(offsets)
        return packs

    def _effective_max_slab_bytes(self, device_index: int) -> int:
        budget = self.max_allocation_bytes
        if budget <= 0:
            return 0
        try:
            free_bytes, _ = torch.accelerator.get_memory_info(device_index)
            if free_bytes > 0:
                budget = min(budget, max(_MIN_ADAPTIVE_SLAB_BYTES, free_bytes // 2))
        except Exception:
            pass
        return budget

    def materialize(self, storages: list[torch.UntypedStorage]) -> list[StorageRecord]:
        records = materialize_pinned_cpu_storages(storages)
        if self.max_allocation_bytes <= 0:
            return records

        groups: dict[int, list[int]] = {}
        for index, record in enumerate(records):
            storage = record.storage
            if not storage.is_cuda or not storage.nbytes():
                continue
            assert storage.device.index is not None
            groups.setdefault(storage.device.index, []).append(index)

        for device_index, indices in groups.items():
            if len(indices) < 2:
                continue
            effective_max = self._effective_max_slab_bytes(device_index)
            if effective_max <= 0:
                continue
            sizes = [records[index].storage.nbytes() for index in indices]
            position = 0
            for offsets in self._plan_packs(sizes, effective_max):
                pack_indices = indices[position : position + len(offsets)]
                position += len(offsets)
                # Keep singleton/oversized tensors in place without copying.
                if len(pack_indices) < 2:
                    continue
                sources = [
                    storage_bytes(records[index].storage) for index in pack_indices
                ]
                pack_nbytes = offsets[-1] + sources[-1].numel()
                target_device = sources[0].device
                with torch.accelerator.device_index(device_index):
                    try:
                        slab = torch.empty(
                            pack_nbytes, dtype=torch.uint8, device=target_device
                        )
                    except BaseException as exc:
                        del sources
                        if _is_oom_error(exc):
                            torch.accelerator.empty_cache()
                            logger.warning(
                                "Skipping TorchIPC slab coalescing for %d storages "
                                "(%.2f GiB) due to low free device memory",
                                len(pack_indices),
                                pack_nbytes / (1 << 30),
                            )
                            continue
                        raise
                    for source, offset in zip(sources, offsets, strict=True):
                        slab[offset : offset + source.numel()].copy_(source)
                    torch.accelerator.synchronize(device_index)
                    slab_storage = slab.untyped_storage()
                    for index, offset in zip(pack_indices, offsets, strict=True):
                        records[index] = StorageRecord(
                            owner=slab,
                            storage=slab_storage,
                            byte_offset=offset,
                        )
                        storages[index] = slab_storage
                    del sources, source, slab, slab_storage
                    torch.accelerator.empty_cache()
        return records

    def export_storage(self, record: StorageRecord) -> StorageEntry:
        return export_tensor(record)

    def export_storages(self, records: Iterable[StorageRecord]) -> list[StorageEntry]:
        record_list = list(records)
        cuda_counts = Counter(
            (r.storage.device, r.storage.data_ptr())
            for r in record_list
            if not isinstance(r.owner, MemfdStorageEntry)
            and r.storage.is_cuda
            and r.storage.nbytes() > 0
        )
        slab_handles: dict[tuple[torch.device, int], TorchSlabHandle] = {}
        entries: list[StorageEntry] = []
        for record in record_list:
            if isinstance(record.owner, MemfdStorageEntry):
                entries.append(record.owner)
                continue
            storage = record.storage
            if storage.is_cuda and storage.nbytes() > 0:
                key = (storage.device, storage.data_ptr())
                if cuda_counts[key] > 1 or record.byte_offset:
                    handle = slab_handles.get(key)
                    if handle is None:
                        handle = TorchSlabHandle.from_storage(storage)
                        slab_handles[key] = handle
                    entries.append(
                        SlabTensorEntry(slab=handle, byte_offset=record.byte_offset)
                    )
                    continue
            entries.append(export_tensor(record))
        return entries
