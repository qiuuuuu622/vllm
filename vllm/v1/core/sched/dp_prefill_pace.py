# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP-aware prefill chunk pacing for lockstep DP+EP MoE prefill domains.

Under DP+EP (e.g. SM120 DP4+EP4 prefill), every MoE layer executes a lockstep
AlltoAll dispatch/combine barrier across all DP ranks. When one rank schedules
a full 8K-token prefill chunk while peer ranks are idle, loading external CPU
KV cache asynchronously, or draining short warm-turn tails, those peer GPUs
finish Attention+Dense in ~0.3 ms and stall at every layer's RDMA barrier.

Each DP rank piggybacks a compact 3-float `_PaceRankRow` onto the existing
`DPEngineCoreProc` `sync_dp_state` CPU all-reduce (zero extra RPCs, zero GPU
syncs, zero KV pin mutations). From the gathered peer demand, every rank
deterministically bounds its next step's prefill token budget when peers are
idle or light, stays completely uncapped under saturated balanced load (so full
8K/12K batches hit large-M MoE kernels such as VLLM_HUMMING_MASKED_PREFILL_2CTA), and
escalates cleanly for persistent solo C=1 traffic.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

_MAX_QUEUE_SCAN = 64
_LOG_INTERVAL_S = 30.0
_DEFAULT_CHUNK_UNIT = 2048

_INT_KEYS = frozenset(
    {"min_tokens", "align_tokens", "solo_escalate_steps", "load_wait_tokens"}
)
_FLOAT_KEYS = frozenset({"skew_ratio", "saturate_ratio"})
_ALL_CONFIG_KEYS = _INT_KEYS | _FLOAT_KEYS


class _PaceRankRow(NamedTuple):
    """Per-rank read-only demand snapshot all-gathered via `sync_dp_state`."""

    # Prefill compute tokens this rank is ready to schedule on the next step.
    ready_tokens: float
    # Count of requests blocked on in-flight async KV load or about to launch one.
    pending_loads: float
    # 1.0 if this rank has running decode requests, else 0.0.
    has_decodes: float


PACE_ROW_SIZE = len(_PaceRankRow._fields)


@dataclass(frozen=True)
class DPPrefillPaceConfig:
    """Hyperparameters for :class:`DPPrefillPacePolicy`."""

    # Minimum paced prefill token budget (0 = auto: RDMA chunk cap or 2048).
    min_tokens: int = 0
    # Alignment granularity for paced caps (0 = auto: min_tokens).
    align_tokens: int = 0
    # Allowed ratio of a rank's step budget to its peers' mean demand.
    skew_ratio: float = 1.5
    # Peer mean demand fraction of max_budget above which pacing disengages.
    saturate_ratio: float = 0.75
    # Consecutive truly-solo steps (0 peer work & 0 peer pending KV loads)
    # before doubling the floor per step so low-concurrency C=1 stays fast.
    # 0 disables solo escalation.
    solo_escalate_steps: int = 2
    # Minimum cap when an idle peer has an in-flight/pending async KV load
    # (0 = use min_tokens).
    load_wait_tokens: int = 0

    def __post_init__(self) -> None:
        if self.min_tokens < 0:
            raise ValueError(f"min_tokens must be >= 0, got {self.min_tokens}.")
        if self.align_tokens < 0:
            raise ValueError(f"align_tokens must be >= 0, got {self.align_tokens}.")
        if self.skew_ratio <= 0.0 or not math.isfinite(self.skew_ratio):
            raise ValueError(
                f"skew_ratio must be finite and > 0, got {self.skew_ratio}."
            )
        if not (0.0 < self.saturate_ratio <= 1.0) or not math.isfinite(
            self.saturate_ratio
        ):
            raise ValueError(
                f"saturate_ratio must be in (0, 1], got {self.saturate_ratio}."
            )
        if self.solo_escalate_steps < 0:
            raise ValueError(
                f"solo_escalate_steps must be >= 0, got {self.solo_escalate_steps}."
            )
        if self.load_wait_tokens < 0:
            raise ValueError(
                f"load_wait_tokens must be >= 0, got {self.load_wait_tokens}."
            )


def parse_dp_prefill_pace_config(raw: str) -> DPPrefillPaceConfig:
    """Parse ``VLLM_DP_PREFILL_PACE_CONFIG`` from ``key=val,...`` or JSON."""
    text = raw.strip()
    if not text:
        return DPPrefillPaceConfig()

    if text.startswith(("{", "[")):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("VLLM_DP_PREFILL_PACE_CONFIG JSON must be an object.")
        items: dict[str, Any] = parsed
    else:
        items = {}
        for part in text.split(","):
            entry = part.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(
                    f"Invalid VLLM_DP_PREFILL_PACE_CONFIG entry {entry!r}; "
                    "expected key=value."
                )
            key, val = entry.split("=", 1)
            items[key.strip()] = val.strip()

    unknown = sorted(set(items) - _ALL_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown VLLM_DP_PREFILL_PACE_CONFIG keys: {unknown}. "
            f"Supported keys: {sorted(_ALL_CONFIG_KEYS)}."
        )

    kwargs: dict[str, Any] = {}
    for key, val in items.items():
        kwargs[key] = float(val) if key in _FLOAT_KEYS else int(val)
    return DPPrefillPaceConfig(**kwargs)


def default_dp_prefill_pace_chunk_unit(
    max_budget: int, *, rdma_chunk_tokens: int = 0
) -> int:
    """Resolve default `chunk_unit` when `DPPrefillPaceConfig.min_tokens == 0`.

    Uses `rdma_chunk_tokens` when explicitly configured; otherwise scales to
    `min(512, max(256, max_budget // 4))` so non-RDMA deployments (e.g. Track C
    with `max_num_batched_tokens=2048`) pace at 512 rather than becoming a
    no-op at 2048.
    """
    if rdma_chunk_tokens > 0:
        return rdma_chunk_tokens
    return min(512, max(256, max_budget // 4))


class DPPrefillPacePolicy:
    """Pure deterministic cross-DP prefill chunk pacing policy.

    Computes an optional prefill token cap for `dp_rank` given the gathered
    `_PaceRankRow` snapshots from every DP rank. Always fails open (`None`) on
    invalid/non-finite inputs, single-rank domains, idle resets, or saturated
    balanced loads.
    """

    def __init__(
        self,
        max_budget: int,
        *,
        chunk_unit: int = _DEFAULT_CHUNK_UNIT,
        config: DPPrefillPaceConfig | None = None,
    ) -> None:
        if max_budget <= 0:
            raise ValueError(f"max_budget must be > 0, got {max_budget}.")
        self.max_budget = max_budget
        self.config = config if config is not None else DPPrefillPaceConfig()

        default_unit = chunk_unit if chunk_unit > 0 else _DEFAULT_CHUNK_UNIT
        raw_min = self.config.min_tokens or default_unit
        self.min_tokens = max(1, min(raw_min, max_budget))
        raw_align = self.config.align_tokens or self.min_tokens
        self.align_tokens = max(1, min(raw_align, max_budget))
        raw_load_wait = self.config.load_wait_tokens or self.min_tokens
        self.load_wait_tokens = max(1, min(raw_load_wait, max_budget))

        self.step_token_cap: int | None = None
        self._solo_steps: int = 0
        self._num_ranks: int | None = None

    def reset(self) -> None:
        """Reset state when all DP ranks go idle."""
        self.step_token_cap = None
        self._solo_steps = 0

    def update(
        self,
        rows: Sequence[Sequence[float]],
        *,
        dp_rank: int,
        suppress_solo_escalation: bool = False,
    ) -> tuple[int | None, str]:
        """Update `step_token_cap` from all ranks' rows and return `(cap, reason)`."""
        num_ranks = len(rows)
        if (
            num_ranks < 2
            or dp_rank < 0
            or dp_rank >= num_ranks
            or any(
                len(r) != PACE_ROW_SIZE or any(not math.isfinite(v) for v in r)
                for r in rows
            )
        ):
            self.reset()
            return None, "invalid"

        if self._num_ranks is not None and num_ranks != self._num_ranks:
            self._solo_steps = 0
        self._num_ranks = num_ranks

        parsed = [_PaceRankRow(*r) for r in rows]
        demands = [
            max(0.0, min(float(self.max_budget), r.ready_tokens)) for r in parsed
        ]
        my_demand = demands[dp_rank]
        peer_demands = [demands[i] for i in range(num_ranks) if i != dp_rank]
        peer_pending_loads = sum(
            max(0.0, parsed[i].pending_loads) for i in range(num_ranks) if i != dp_rank
        )
        peer_has_decodes = any(
            parsed[i].has_decodes > 0.0 for i in range(num_ranks) if i != dp_rank
        )
        peer_mean = sum(peer_demands) / len(peer_demands)
        active_ranks = sum(1 for d in demands if d > 0.0)

        # Saturated balanced load: disengage completely so full batches hit
        # peak throughput and large-M MoE kernels (e.g. VLLM_HUMMING_MASKED_PREFILL_2CTA).
        if peer_mean >= self.max_budget * self.config.saturate_ratio:
            self._solo_steps = 0
            self.step_token_cap = None
            return None, "saturated"

        is_truly_solo = (
            active_ranks == 1
            and my_demand > 0.0
            and peer_pending_loads <= 0.0
            and not peer_has_decodes
        )
        if is_truly_solo:
            if not suppress_solo_escalation:
                self._solo_steps += 1
        else:
            self._solo_steps = 0

        # Determine the dynamic floor for this step.
        if peer_pending_loads > 0.0 and peer_mean == 0.0:
            floor_tokens = self.load_wait_tokens
            reason = "peer_kv_load"
        elif (
            is_truly_solo
            and not suppress_solo_escalation
            and self.config.solo_escalate_steps > 0
            and self._solo_steps > self.config.solo_escalate_steps
        ):
            shift = min(16, self._solo_steps - self.config.solo_escalate_steps)
            floor_tokens = min(self.max_budget, self.min_tokens << shift)
            reason = "solo_escalate"
        else:
            floor_tokens = self.min_tokens
            if peer_mean > 0.0:
                reason = "peer_skew"
            elif peer_has_decodes:
                reason = "peer_decode"
            else:
                reason = "peer_idle"

        raw_target = int(peer_mean * self.config.skew_ratio)
        if raw_target >= self.max_budget or floor_tokens >= self.max_budget:
            self.step_token_cap = None
            return None, "uncapped"

        if raw_target <= floor_tokens:
            cap = floor_tokens
        else:
            aligned = (raw_target // self.align_tokens) * self.align_tokens
            cap = max(floor_tokens, aligned)

        if cap >= self.max_budget:
            self.step_token_cap = None
            return None, "uncapped"

        self.step_token_cap = cap
        return cap, reason


class DPPrefillPacer:
    """Scheduler adapter driving :class:`DPPrefillPacePolicy` via DP state sync."""

    def __init__(
        self,
        scheduler: "Scheduler",
        *,
        chunk_unit: int = _DEFAULT_CHUNK_UNIT,
        config: DPPrefillPaceConfig | None = None,
    ) -> None:
        self._scheduler = scheduler
        self.policy = DPPrefillPacePolicy(
            max_budget=scheduler.max_num_scheduled_tokens,
            chunk_unit=chunk_unit,
            config=config,
        )
        self._bypass_next_step = False
        self._reasons: dict[str, int] = {}
        self._cap_sum = 0
        self._cap_count = 0
        self._logged_at = time.monotonic()

    @property
    def step_token_cap(self) -> int | None:
        return self.policy.step_token_cap

    def local_row(self) -> _PaceRankRow:
        """Strictly read-only snapshot of this rank's next-step prefill demand.

        Never calls `get_num_new_matched_tokens` or mutates connector/KV state.
        """
        from vllm.v1.core.sched.interface import PauseState
        from vllm.v1.request import RequestStatus

        sched = self._scheduler
        if sched._pause_state == PauseState.PAUSED_ALL:
            return _PaceRankRow(0.0, 0.0, 0.0)

        max_budget = self.policy.max_budget
        ready_tokens = 0
        pending_loads = 0
        has_decodes = False

        for req in sched.running:
            if not req.is_prefill_chunk:
                has_decodes = True
                continue
            if sched._needs_no_more_steps(req):
                continue
            rem = req.num_tokens - req.num_computed_tokens
            if rem > 0:
                ready_tokens = min(max_budget, ready_tokens + rem)

        free_slots = (
            sched.max_num_active_reqs
            - len(sched.running)
            - sched.num_waiting_for_streaming_input
        )
        if free_slots > 0 and ready_tokens < max_budget:
            if sched._pause_state == PauseState.UNPAUSED:
                queues = itertools.chain(
                    sched.kv_holding_waiting,
                    sched.waiting,
                    sched.async_kv_waiting,
                )
            else:
                # Under PAUSED_NEW, only KV holders can be admitted.
                queues = itertools.chain(sched.kv_holding_waiting)
            waiting_stream = itertools.islice(queues, _MAX_QUEUE_SCAN)
            slots_used = 0
            for req in waiting_stream:
                if ready_tokens >= max_budget:
                    break
                if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    if req.request_id not in sched.finished_recving_kv_req_ids:
                        pending_loads += 1
                        continue
                    # Finished async load waiting to resume compute.
                    if slots_used < free_slots:
                        rem = max(1, req.num_tokens - req.num_computed_tokens)
                        ready_tokens = min(max_budget, ready_tokens + rem)
                        slots_used += 1
                    continue
                if not sched._can_start_waiting(req):
                    continue
                if sched._will_start_async_kv_load(req):
                    pending_loads += 1
                    continue
                if slots_used < free_slots:
                    rem = max(1, sched._get_residual_sjf_tokens(req))
                    ready_tokens = min(max_budget, ready_tokens + rem)
                    slots_used += 1

        return _PaceRankRow(
            float(ready_tokens),
            float(pending_loads),
            1.0 if has_decodes else 0.0,
        )

    def on_dp_sync(
        self,
        rows: Sequence[Sequence[float]],
        *,
        idle: bool,
        held: bool = False,
    ) -> None:
        """Apply gathered DP rows from `sync_dp_state`; reset when all idle."""
        if idle:
            self.policy.reset()
            self._bypass_next_step = False
            return
        dp_rank = self._scheduler.parallel_config.data_parallel_rank
        cap, reason = self.policy.update(
            rows, dp_rank=dp_rank, suppress_solo_escalation=held
        )
        self._reasons[reason] = self._reasons.get(reason, 0) + 1
        if cap is not None:
            self._cap_sum += cap
            self._cap_count += 1
        if dp_rank == 0:
            self._maybe_log()

    def apply_token_budget(
        self, token_budget: int, *, planned_decode_tokens: int = 0
    ) -> tuple[int, bool]:
        """Apply the DP-paced cap to `token_budget`, preserving decode tokens.

        Returns `(effective_token_budget, was_capped)`.
        """
        if self._bypass_next_step:
            self._bypass_next_step = False
            return token_budget, False
        cap = self.policy.step_token_cap
        if cap is None or token_budget <= 0:
            return token_budget, False
        effective_cap = cap + max(0, planned_decode_tokens)
        if effective_cap < token_budget:
            return effective_cap, True
        return token_budget, False

    def on_scheduled(
        self,
        total_num_scheduled_tokens: int,
        *,
        was_capped: bool,
        has_compute_work: bool,
    ) -> None:
        """Livelock guard: if a paced step scheduled 0 tokens while compute
        work is present (e.g. an indivisible item larger than the cap), bypass
        pacing on the next step so forward progress is always guaranteed."""
        if was_capped and total_num_scheduled_tokens == 0 and has_compute_work:
            self._bypass_next_step = True

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._logged_at < _LOG_INTERVAL_S:
            return
        self._logged_at = now
        from vllm.logger import init_logger

        avg_cap = (
            self._cap_sum / self._cap_count
            if self._cap_count > 0
            else float(self.policy.max_budget)
        )
        init_logger(__name__).info(
            "D24 DP prefill pace: %s | avg_cap=%.0f (max=%d, min=%d)",
            " ".join(f"{k}={v}" for k, v in sorted(self._reasons.items())),
            avg_cap,
            self.policy.max_budget,
            self.policy.min_tokens,
        )
        self._reasons.clear()
        self._cap_sum = 0
        self._cap_count = 0
