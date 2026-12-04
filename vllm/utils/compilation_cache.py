# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Coordinate builds for file-backed compiler caches."""

import threading
import time
from collections.abc import Callable
from typing import TypeVar

from filelock import FileLock, Timeout

_T = TypeVar("_T")
_build_state = threading.local()
_LOCK_WAIT_SECONDS = 30
_LOCK_POLL_SECONDS = 0.01


def load_or_compile(
    entry_path: str,
    lookup: Callable[[], _T | None],
    compile_and_publish: Callable[[], _T],
    *,
    writable: bool,
    record: Callable[[str, float], None],
) -> _T:
    """Load an entry or let one writer build it for this key.

    The publisher commits a complete entry atomically. All waiters read
    outside the lock and compile locally if no usable entry appears.
    """
    cached = lookup()
    if cached is not None:
        return cached
    if not writable or getattr(_build_state, "active", False):
        return compile_and_publish()

    lock = FileLock(entry_path + ".lock")
    try:
        writer = lock.acquire(timeout=0)
    except Timeout:
        start = time.perf_counter()
        record("lock_waits", 1)
        try:
            with lock.acquire(
                timeout=_LOCK_WAIT_SECONDS, poll_interval=_LOCK_POLL_SECONDS
            ):
                pass
        except Timeout:
            record("lock_timeouts", 1)
        except OSError:
            record("lock_errors", 1)
        finally:
            record("lock_wait_s", time.perf_counter() - start)
        cached = lookup()
        if cached is not None:
            record("waited_hits", 1)
            return cached
        return compile_and_publish()
    except OSError:
        record("lock_errors", 1)
        return compile_and_publish()

    with writer:
        # Another writer may have published between our lookup and acquire.
        cached = lookup()
        if cached is not None:
            return cached
        # Keep nested compiler calls from waiting on another writer's key.
        _build_state.active = True
        try:
            return compile_and_publish()
        finally:
            _build_state.active = False
