# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory registration for CUDA/HIP DMA transfers, huge pages, and core
dump exclusion."""

import ctypes
import errno
import math
import mmap

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

HOST_REGISTER_CHUNK_BYTES = 256 << 30
# Not in Python's mmap module yet (Linux 6.1+).
MADV_COLLAPSE = 25


def exclude_from_core_dump(mmap_obj: mmap.mmap) -> None:
    """Leave the mapping out of core dumps (MADV_DONTDUMP, Linux 3.4+).

    A CPU KV cache can be hundreds of GiB, so a crashing worker would
    otherwise write all of it to disk. Failure only costs a larger dump.
    """
    madv_dontdump = getattr(mmap, "MADV_DONTDUMP", None)
    if madv_dontdump is None:
        return
    try:
        mmap_obj.madvise(madv_dontdump)
    except OSError as e:
        logger.warning(
            "MADV_DONTDUMP failed; core dumps will include the CPU KV cache: %s", e
        )


def pin_tensor(tensor: torch.Tensor) -> None:
    """Register one CPU range, bypassing the caching host allocator's rounding."""
    err = torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), tensor.nbytes, 0)
    if err.value != 0:
        raise RuntimeError(f"cudaHostRegister failed: {err}")


def unpin_tensor(tensor: torch.Tensor) -> None:
    """Unregister exactly the range passed to pin_tensor."""
    cudart = torch.cuda.cudart()
    err = cudart.cudaHostUnregister(tensor.data_ptr())
    if err.value != 0:
        cudart.cudaGetLastError()
        raise RuntimeError(f"cudaHostUnregister failed (code={err.value}).")


def host_registration_ranges(
    tensor_sizes: list[int],
    num_blocks: int,
    total_size: int,
    max_chunk_bytes: int = HOST_REGISTER_CHUNK_BYTES,
    *,
    page_size: int = mmap.PAGESIZE,
) -> tuple[tuple[int, int], ...]:
    """Split a shared pool without bisecting any tensor's host block.

    Keep registration boundaries aligned to the backing pages. CUDA batch
    copies reject descriptors spanning adjacent registrations.
    """
    if total_size % page_size:
        raise ValueError("Host pool must be page aligned.")
    if max_chunk_bytes < page_size:
        raise ValueError("Host registration chunks must span at least one page.")

    tensors: list[tuple[int, int, int]] = []
    tensor_start = 0
    for tensor_size in tensor_sizes:
        if tensor_size % num_blocks:
            raise ValueError(
                f"Host tensor size {tensor_size} is not divisible by "
                f"{num_blocks} blocks."
            )
        tensor_end = tensor_start + tensor_size
        tensors.append((tensor_start, tensor_end, tensor_size // num_blocks))
        tensor_start = tensor_end
    if tensor_start > total_size:
        raise ValueError("Host tensors exceed the shared host pool.")

    def last_safe_boundary(lower: int, upper: int) -> int | None:
        best = None
        for start, end, block_bytes in tensors:
            first_block = max(0, (lower - start) // block_bytes + 1)
            last_block = min(num_blocks, (min(upper, end) - start) // block_bytes)
            if first_block > last_block:
                continue
            divisor = math.gcd(block_bytes, page_size)
            if start % divisor:
                continue
            period = page_size // divisor
            if period == 1:
                residue = 0
            else:
                # Find block boundaries that are also backing-page boundaries.
                residue = (
                    (-start // divisor) * pow(block_bytes // divisor, -1, period)
                ) % period
            block = last_block - (last_block - residue) % period
            if block >= first_block:
                candidate = start + block * block_bytes
                best = candidate if best is None else max(best, candidate)

        if upper >= tensor_start:
            candidate = upper // page_size * page_size
            if candidate >= tensor_start and candidate > lower:
                best = candidate if best is None else max(best, candidate)
        return best

    ranges: list[tuple[int, int]] = []
    start = 0
    while total_size - start > max_chunk_bytes:
        end = last_safe_boundary(start, start + max_chunk_bytes)
        if end is None:
            raise ValueError(
                "No block and page boundary fits the registration chunk limit."
            )
        ranges.append((start, end))
        start = end
    ranges.append((start, total_size))
    return tuple(ranges)


def huge_page_bytes() -> int:
    """The size of a transparent huge page: 2 MB, or 512 MB on 64 KB pages."""
    try:
        with open("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size") as f:
            return int(f.read())
    except OSError:
        return mmap.PAGESIZE


def collapse_huge_pages(
    address: int, num_bytes: int, *, chunk_bytes: int = 256 << 20
) -> tuple[int, int]:
    """MADV_COLLAPSE `[address, address + num_bytes)` using chunked bisection so
    healthy ranges take O(N/chunk) syscalls while a single uncollapsible page
    does not stop the rest.

    Returns the bytes that huge pages back afterwards and the bytes of the
    aligned huge pages in the range. A page already huge succeeds as is; pinned
    (e.g. CUDA-registered) small pages do not collapse.
    """
    size = huge_page_bytes()
    first = -(-address // size) * size
    end = (address + num_bytes) // size * size
    if end <= first:
        return 0, 0
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    step = max(size, (chunk_bytes // size) * size)

    def _collapse_range(start: int, length: int) -> int:
        if libc.madvise(start, length, MADV_COLLAPSE) == 0:
            return length
        if ctypes.get_errno() in (errno.EINVAL, errno.ENOSYS) or length <= size:
            return 0
        mid = (length // size // 2) * size
        return _collapse_range(start, mid) + _collapse_range(start + mid, length - mid)

    huge = 0
    for start in range(first, end, step):
        length = min(step, end - start)
        if libc.madvise(start, length, MADV_COLLAPSE) == 0:
            huge += length
            continue
        if ctypes.get_errno() in (errno.EINVAL, errno.ENOSYS):
            break
        if length > size:
            mid = (length // size // 2) * size
            huge += _collapse_range(start, mid) + _collapse_range(
                start + mid, length - mid
            )
    return huge, end - first
