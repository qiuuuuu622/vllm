# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared file mappings that huge pages back, even with shmem THP off.

The kernel maps a file's huge pages with PMDs, and MADV_COLLAPSE creates them,
only where a mapping's address and file offset agree modulo the huge page size.
It aligns shmem mappings that way only when shmem THP is on, so tables shared
through /dev/shm files or memfds are mapped here at aligned addresses.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import weakref

import numpy as np

from vllm.utils.host_memory import collapse_huge_pages, huge_page_bytes

_PROT_NONE = 0
_MAP_FIXED = 0x10
_MAP_FAILED = ctypes.c_void_p(-1).value

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = (
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
)
_libc.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
_libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)


def map_huge_page_aligned(
    fd: int, num_bytes: int, *, writable: bool = True
) -> memoryview:
    """Map a file MAP_SHARED at a huge-page-aligned address.

    Returns a byte view of the mapping, which is unmapped once the view and
    every buffer taken from it are garbage-collected.
    """
    align = huge_page_bytes()
    span = num_bytes + align
    # Reserve room for the alignment, then put the file at its aligned start.
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    reserved = _libc.mmap(None, span, _PROT_NONE, flags, -1, 0)
    if reserved in (None, _MAP_FAILED):
        raise _mmap_error(num_bytes)
    address = -(-reserved // align) * align
    prot = mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0)
    flags = mmap.MAP_SHARED | _MAP_FIXED
    if _libc.mmap(address, num_bytes, prot, flags, fd, 0) != address:
        error = _mmap_error(num_bytes)
        _libc.munmap(reserved, span)
        raise error
    end = address + -(-num_bytes // mmap.PAGESIZE) * mmap.PAGESIZE
    for start, stop in ((reserved, address), (end, reserved + span)):
        if stop > start:
            _libc.munmap(start, stop - start)
    buffer = (ctypes.c_uint8 * num_bytes).from_address(address)
    finalizer = weakref.finalize(buffer, _libc.munmap, address, num_bytes)
    finalizer.atexit = False  # type: ignore[misc]
    return memoryview(buffer).cast("B")


def buffer_address(buffer: memoryview) -> int:
    """Start address of a view returned by `map_huge_page_aligned`."""
    return ctypes.addressof(ctypes.c_char.from_buffer(buffer))


def _mmap_error(num_bytes: int) -> OSError:
    error = ctypes.get_errno()
    return OSError(error, f"mmap of {num_bytes} bytes failed: {os.strerror(error)}")


def collapse_slice(buffer: memoryview, rank: int, num_ranks: int) -> None:
    """Back one rank's slice of a shared file mapping with huge pages.

    MADV_COLLAPSE skips huge pages whose range holds no page yet and puts a
    collapsed page on the NUMA node that holds most of its range, so each rank
    first faults in one page per huge page of its slice: the ranks collapse
    their slices in parallel, each onto its own node. Best effort; what does
    not collapse stays in base pages.
    """
    size = huge_page_bytes()
    if size <= mmap.PAGESIZE:
        return
    address = buffer_address(buffer)
    if (madv_hugepage := getattr(mmap, "MADV_HUGEPAGE", None)) is not None:
        _libc.madvise(address, len(buffer), madv_hugepage)
    pages = len(buffer) // size
    per_rank = -(-pages // num_ranks)
    first, last = rank * per_rank, min(pages, (rank + 1) * per_rank)
    if first >= last:
        return
    # Read faults allocate the pages without changing the file.
    np.frombuffer(buffer, dtype=np.uint8)[first * size : last * size : size].sum()
    collapse_huge_pages(address + first * size, (last - first) * size)


def huge_page_mapped_bytes(buffer: memoryview) -> int:
    """Bytes of a shmem mapping that the kernel maps with huge pages."""
    header = f"{buffer_address(buffer):x}-"
    try:
        with open("/proc/self/smaps") as smaps:
            for line in smaps:
                if line.startswith(header):
                    # Field lines follow the mapping's header line, up to the
                    # next header, which starts with a lowercase hex address.
                    for detail in smaps:
                        if not detail[:1].isupper():
                            break
                        if detail.startswith("ShmemPmdMapped:"):
                            return int(detail.split()[1]) << 10
    except OSError:
        pass
    return 0
