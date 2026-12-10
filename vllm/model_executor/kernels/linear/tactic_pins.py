# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tactics pinned over the cost model's choice for a range of row counts.

A pin keeps the tactic production ran before the cost model chose tactics,
where the model picks another one. Tactics with different split counts sum
in different orders, so a pin holds the results bit for bit until an A/B on
the hardware decides between the two.
"""

import logging
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from vllm.logger import init_logger

logger = init_logger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class Pin(Generic[T]):
    """`tactic` for `first <= rows <= last`."""

    first: int
    last: int
    tactic: T


_logged: set[tuple[str, Hashable, Pin]] = set()


def pinned(
    kernel: str,
    key: Hashable,
    rows: int,
    pins: Sequence[Pin[T]],
    model: Callable[[], T],
) -> T | None:
    """The tactic pinned for `rows`, else None. The first use of a pin logs
    it beside the cost model's choice, `model()`."""
    for pin in pins:
        if pin.first <= rows <= pin.last:
            if (kernel, key, pin) not in _logged:
                _logged.add((kernel, key, pin))
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "%s %s rows %d-%d: pinned %s over the cost model's %s",
                        kernel,
                        key,
                        pin.first,
                        pin.last,
                        pin.tactic,
                        model(),
                    )
            return pin.tactic
    return None
