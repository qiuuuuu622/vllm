# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory registration for CUDA/HIP DMA transfers, huge pages, and core
dump exclusion."""

import ctypes
import errno
import math
import mmap
import time

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

HOST_REGISTER_CHUNK_BYTES = 256 << 30
# Not in Python's mmap module yet (Linux 6.1+).
MADV_COLLAPSE = 25
DEFAULT_THP_COLLAPSE_CHUNK_BYTES = 64 << 20
DEFAULT_THP_COLLAPSE_MAX_CONSECUTIVE_FAILURES = 16
DEFAULT_THP_COLLAPSE_MIN_FAILED_PAGES_FOR_YIELD = 64
DEFAULT_THP_COLLAPSE_MIN_YIELD = 0.5
_FATAL_COLLAPSE_ERRNOS = frozenset(
    (errno.EINVAL, errno.ENOSYS, errno.EPERM, errno.EACCES)
)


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
    address: int,
    num_bytes: int,
    *,
    chunk_bytes: int = DEFAULT_THP_COLLAPSE_CHUNK_BYTES,
    timeout_s: float | None = None,
    max_consecutive_failures: int | None = (
        DEFAULT_THP_COLLAPSE_MAX_CONSECUTIVE_FAILURES
    ),
    min_yield: float | None = DEFAULT_THP_COLLAPSE_MIN_YIELD,
    min_failed_pages_for_yield: int = DEFAULT_THP_COLLAPSE_MIN_FAILED_PAGES_FOR_YIELD,
) -> tuple[int, int]:
    """MADV_COLLAPSE `[address, address + num_bytes)` using chunked bisection so
    healthy ranges take O(N/chunk) syscalls while a single uncollapsible page
    does not stop the rest.

    To avoid multi-minute synchronous kernel compaction stalls on fragmented
    NUMA nodes, stops early and falls back to `MADV_HUGEPAGE` (so `khugepaged`
    can collapse asynchronously) once any budget is exceeded:
    - `timeout_s`: wall-clock budget in seconds (defaults to
      `VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S`; `0` skips synchronous collapse,
      negative disables the time limit).
    - `max_consecutive_failures`: consecutive uncollapsible huge pages before
      aborting (`None` or `<= 0` disables).
    - `min_yield`: minimum huge-page success ratio required once
      `min_failed_pages_for_yield` failures accumulate since the last clean
      chunk (`None` or `<= 0` disables).

    Returns the bytes that huge pages back afterwards and the bytes of the
    aligned huge pages in the range. A page already huge succeeds as is; pinned
    (e.g. CUDA-registered) small pages do not collapse.
    """
    size = huge_page_bytes()
    first = -(-address // size) * size
    end = (address + num_bytes) // size * size
    if end <= first:
        return 0, 0
    span = end - first
    if timeout_s is None:
        timeout_s = envs.VLLM_ENGRAM_THP_COLLAPSE_TIMEOUT_S

    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", None)

    def _advise_async_hugepage() -> None:
        if madv_hugepage is not None:
            libc.madvise(first, span, madv_hugepage)

    if timeout_s == 0:
        _advise_async_hugepage()
        return 0, span

    step = max(size, (chunk_bytes // size) * size)
    t_start = time.monotonic()
    deadline = t_start + timeout_s if timeout_s > 0 else None

    huge = 0
    consecutive_failures = 0
    window_succeeded = 0
    window_failed = 0
    fatal_errno: int | None = None
    abort_reason: str | None = None
    abort_cursor = end

    def _check_deadline(cursor: int) -> bool:
        nonlocal abort_reason, abort_cursor
        if abort_reason is not None or fatal_errno is not None:
            return True
        if deadline is not None and time.monotonic() >= deadline:
            abort_reason = f"time budget ({timeout_s:.1f}s) exceeded"
            abort_cursor = cursor
            return True
        return False

    def _record_leaf_failure(cursor: int) -> None:
        nonlocal consecutive_failures, window_failed, abort_reason, abort_cursor
        consecutive_failures += 1
        window_failed += 1
        if (
            max_consecutive_failures is not None
            and max_consecutive_failures > 0
            and consecutive_failures >= max_consecutive_failures
        ):
            abort_reason = f"{consecutive_failures} consecutive huge-page failures"
            abort_cursor = cursor
            return
        if (
            min_yield is not None
            and min_yield > 0
            and min_failed_pages_for_yield > 0
            and window_failed >= min_failed_pages_for_yield
        ):
            examined = window_succeeded + window_failed
            ratio = window_succeeded / examined
            if ratio < min_yield:
                abort_reason = (
                    f"low collapse yield ({window_succeeded}/{examined} pages = "
                    f"{100 * ratio:.0f}%)"
                )
                abort_cursor = cursor

    def _collapse_range(start: int, length: int) -> int:
        nonlocal consecutive_failures, window_succeeded, fatal_errno
        if _check_deadline(start):
            return 0
        if libc.madvise(start, length, MADV_COLLAPSE) == 0:
            consecutive_failures = 0
            window_succeeded += length // size
            return length
        err = ctypes.get_errno()
        if err in _FATAL_COLLAPSE_ERRNOS:
            fatal_errno = err
            return 0
        if length <= size:
            _record_leaf_failure(start + length)
            return 0
        if _check_deadline(start):
            return 0
        mid = (length // size // 2) * size
        left = _collapse_range(start, mid)
        if abort_reason is not None or fatal_errno is not None:
            return left
        return left + _collapse_range(start + mid, length - mid)

    for start in range(first, end, step):
        if _check_deadline(start):
            break
        length = min(step, end - start)
        if libc.madvise(start, length, MADV_COLLAPSE) == 0:
            huge += length
            consecutive_failures = 0
            window_succeeded = 0
            window_failed = 0
            continue
        err = ctypes.get_errno()
        if err in _FATAL_COLLAPSE_ERRNOS:
            fatal_errno = err
            break
        if length <= size:
            _record_leaf_failure(start + length)
            if abort_reason is not None:
                break
            continue
        if _check_deadline(start):
            break
        mid = (length // size // 2) * size
        huge += _collapse_range(start, mid)
        if abort_reason is not None or fatal_errno is not None:
            break
        huge += _collapse_range(start + mid, length - mid)
        if abort_reason is not None or fatal_errno is not None:
            break

    if abort_reason is not None:
        elapsed = time.monotonic() - t_start
        _advise_async_hugepage()
        logger.warning(
            "MADV_COLLAPSE aborted early after %.2fs (%s); collapsed %.0f%% "
            "(%.2f/%.2f GiB), falling back to MADV_HUGEPAGE for remaining %.2f GiB",
            elapsed,
            abort_reason,
            100 * huge / span,
            huge / (1 << 30),
            span / (1 << 30),
            max(end - abort_cursor, 0) / (1 << 30),
        )
    return huge, span
