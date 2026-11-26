# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker garbage collection freeze and deterministic interval controller."""

import gc

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.gc_utils import freeze_gc_heap

logger = init_logger(__name__)


class WorkerGCController:
    """Freeze post-warmup objects and run deterministic step-interval GC.

    Disabling automatic generational GC after warmup prevents unsynchronized
    per-rank GC pauses across data/expert-parallel workers. When
    `interval_steps > 0`, every rank invokes `gc.collect()` on the same
    deterministic step boundary.
    """

    def __init__(
        self,
        *,
        freeze: bool = False,
        interval_steps: int = 0,
    ) -> None:
        if interval_steps < 0:
            raise ValueError(
                f"VLLM_WORKER_GC_INTERVAL_STEPS must be >= 0, got {interval_steps}"
            )
        self.freeze_enabled: bool = bool(freeze or interval_steps > 0)
        self.interval_steps: int = interval_steps
        self._active: bool = False
        self._gc_was_enabled: bool = True
        self._step_count: int = 0
        self._total_collections: int = 0

    @classmethod
    def from_env(cls) -> "WorkerGCController":
        return cls(
            freeze=envs.VLLM_WORKER_GC_FREEZE,
            interval_steps=envs.VLLM_WORKER_GC_INTERVAL_STEPS,
        )

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def total_collections(self) -> int:
        return self._total_collections

    def activate(self) -> bool:
        """Collect, freeze the static heap, and disable automatic GC."""
        if not self.freeze_enabled:
            return False
        if not self._active:
            self._gc_was_enabled = gc.isenabled()
        gc.unfreeze()
        freeze_gc_heap()
        gc.disable()
        self._active = True
        self._step_count = 0
        logger.info_once(
            "Worker GC frozen and automatic GC disabled (interval_steps=%d).",
            self.interval_steps,
        )
        return True

    def step(self) -> bool:
        """Advance the deterministic step counter and collect at interval edges."""
        if not self._active or self.interval_steps == 0:
            return False
        self._step_count += 1
        if self._step_count >= self.interval_steps:
            self._step_count = 0
            gc.collect()
            self._total_collections += 1
            return True
        return False

    def collect_now(self) -> int:
        """Collect unfrozen cyclic garbage immediately and reset the counter."""
        self._step_count = 0
        collected = gc.collect()
        self._total_collections += 1
        return collected

    def restore(self) -> None:
        """Unfreeze the heap and restore the pre-activation GC enabled state."""
        if not self._active:
            return
        gc.unfreeze()
        self._active = False
        if self._gc_was_enabled:
            gc.enable()
