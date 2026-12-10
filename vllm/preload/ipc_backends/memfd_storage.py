# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Memfd-backed storage entries for shared pinned CPU weights."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import sys
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.logger import init_logger
from vllm.preload.ipc_backends.base import StorageRecord, storage_bytes
from vllm.preload.ipc_backends.serial_utils import SharedFileDescriptor
from vllm.utils.host_memory import collapse_huge_pages, huge_page_bytes
from vllm.utils.huge_page_mapping import (
    buffer_address,
    huge_page_mapped_bytes,
    map_huge_page_aligned,
)
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime

logger = init_logger(__name__)

# Apply THP hints and MADV_COLLAPSE only to large host tables (e.g. Engram).
_THP_MIN_BYTES = 64 << 20


def _advise_huge_pages(mapping: mmap.mmap, nbytes: int) -> None:
    if nbytes < _THP_MIN_BYTES or sys.platform != "linux":
        return
    madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", None)
    if madv_hugepage is None:
        return
    try:
        mapping.madvise(madv_hugepage)
    except OSError as e:
        logger.debug("MADV_HUGEPAGE failed on memfd mapping (%d bytes): %s", nbytes, e)


def _collapse_mapping_huge_pages(address: int, nbytes: int) -> None:
    if nbytes < _THP_MIN_BYTES or sys.platform != "linux":
        return
    if huge_page_bytes() <= mmap.PAGESIZE:
        return
    start = time.perf_counter()
    try:
        huge, span = collapse_huge_pages(address, nbytes)
    except OSError as e:
        logger.debug("MADV_COLLAPSE failed on memfd mapping (%d bytes): %s", nbytes, e)
        return
    elapsed = time.perf_counter() - start
    if span > 0 and huge < 0.9 * span:
        logger.warning(
            "Memfd weight storage: huge pages back %.0f%% of %.1f GiB after "
            "MADV_COLLAPSE in %.2fs; host memory may be fragmented or shmem "
            "THP disabled",
            100 * huge / span,
            span / (1 << 30),
            elapsed,
        )


def _unregister(runtime: DeviceRuntime, mapping: mmap.mmap) -> None:
    # The finalizer holds the mmap until the last tensor view releases its storage.
    runtime.unregister_host(ctypes.addressof(ctypes.c_char.from_buffer(mapping)))


@dataclass(slots=True)
class MemfdStorageEntry:
    fd: SharedFileDescriptor
    nbytes: int

    @classmethod
    def from_storage(cls, source: torch.UntypedStorage) -> StorageRecord:
        size = source.nbytes()
        fd = SharedFileDescriptor(os.memfd_create("vllm_weight_cache", os.MFD_CLOEXEC))
        os.ftruncate(fd.fileno(), size)
        mapping = mmap.mmap(fd.fileno(), size)
        _advise_huge_pages(mapping, size)
        tensor = torch.frombuffer(mapping, dtype=torch.uint8)
        tensor.copy_(storage_bytes(source))
        _collapse_mapping_huge_pages(tensor.data_ptr(), size)
        return StorageRecord(owner=cls(fd, size), storage=tensor.untyped_storage())

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        mapping = mmap.mmap(self.fd.fileno(), self.nbytes)
        _advise_huge_pages(mapping, self.nbytes)
        buffer = (ctypes.c_ubyte * self.nbytes).from_buffer(mapping)
        addr = ctypes.addressof(buffer)
        # Collapse into 2 MiB huge pages before CUDA registration pins them.
        _collapse_mapping_huge_pages(addr, self.nbytes)
        runtime = get_device_runtime()
        if not runtime.register_host(addr, self.nbytes):
            del buffer
            mapping.close()
            raise ValueError("Could not register pinned CPU weights")
        finalizer = weakref.finalize(buffer, _unregister, runtime, mapping)
        finalizer.atexit = False  # type: ignore[misc]
        tensor = torch.frombuffer(buffer, dtype=torch.uint8)
        return StorageRecord(owner=tensor, storage=tensor.untyped_storage())


# cudaHostRegisterReadOnly, and hipHostRegisterReadOnly on ROCm.
_HOST_REGISTER_READ_ONLY = 0x08


def _unregister_host(cudart: CudaRTLibrary, address: int, mapping: memoryview) -> None:
    # The finalizer holds the mapping until the registration is released.
    cudart.cudaHostUnregister(address)


@dataclass(slots=True)
class SharedHostFileEntry(MemfdStorageEntry):
    """A host table that co-located ranks map from one file (e.g. a DP-shared
    Engram table). Consumers map it read-only, so no engine writes the pages
    its siblings and later engines read, and huge-page-aligned, so the huge
    pages its creator collapsed stay PMD-mapped and pin quickly. Devices
    without read-only host registration map it writable."""

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        cudart = CudaRTLibrary()
        mapping = map_huge_page_aligned(self.fd.fileno(), self.nbytes, writable=False)
        address = buffer_address(mapping)
        if cudart.cudaHostRegister(address, self.nbytes, _HOST_REGISTER_READ_ONLY):
            cudart.cudaGetLastError()
            logger.warning_once(
                "Read-only host registration failed; mapping shared host "
                "tables writable"
            )
            mapping = map_huge_page_aligned(self.fd.fileno(), self.nbytes)
            address = buffer_address(mapping)
            if cudart.cudaHostRegister(address, self.nbytes, 0):
                cudart.cudaGetLastError()
                raise ValueError("Could not register pinned CPU weights")
        logger.info_once(
            "Shared host table: huge pages back %.0f%% of %.1f GiB",
            100 * huge_page_mapped_bytes(mapping) / self.nbytes,
            self.nbytes / 2**30,
        )
        owner = np.frombuffer(mapping, dtype=np.uint8)
        finalizer = weakref.finalize(owner, _unregister_host, cudart, address, mapping)
        finalizer.atexit = False  # type: ignore[misc]
        tensor = torch.from_numpy(owner)
        return StorageRecord(owner=tensor, storage=tensor.untyped_storage())


def collect_shared_host_entries(
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
    storages: Sequence[torch.UntypedStorage],
) -> dict[int, MemfdStorageEntry]:
    """Adopt backing FDs for shared host tensors carrying `shared_host_file`."""
    entries: dict[int, MemfdStorageEntry] = {}
    try:
        for name, tensor in tensors.items():
            if (backing := getattr(tensor, "shared_host_file", None)) is None:
                continue
            index = manifest["tensors"][name]["storage"]
            if index in entries:
                continue
            shared_fd = SharedFileDescriptor(
                fcntl.fcntl(backing.fileno(), fcntl.F_DUPFD_CLOEXEC, 0)
            )
            entries[index] = SharedHostFileEntry(shared_fd, storages[index].nbytes())
    except BaseException:
        for entry in entries.values():
            entry.fd.close()
        raise
    return entries


def materialize_pinned_cpu_storages(
    storages: list[torch.UntypedStorage],
) -> list[StorageRecord]:
    """Move nonempty pinned CPU storages into memfds and wrap the other storages."""
    records = []
    for index in range(len(storages)):
        storage = storages[index]
        if storage.device.type == "cpu" and storage.nbytes() and storage.is_pinned():
            record = MemfdStorageEntry.from_storage(storage)
            # Release the old pinned allocation before copying the next table.
            storages[index] = record.storage
            del storage
            torch.accelerator.empty_host_cache()
        else:
            record = StorageRecord(owner=storage, storage=storage)
        records.append(record)
    return records
