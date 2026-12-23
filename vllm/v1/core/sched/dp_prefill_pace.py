# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP-aware prefill chunk pacing for lockstep DP+EP MoE prefill domains.

Under DP+EP (e.g. SM120 DP4+EP4 or SM103 DP4+EP32 prefill), every MoE layer
executes a lockstep AlltoAll dispatch/combine barrier across all DP ranks. When
one rank schedules a heavy prefill chunk (or a high-cached-KV chunk with slow
pre-MoE Attention) while peer ranks are idle, loading external KV cache
asynchronously, or running lighter/colder prefill chunks, faster peer GPUs
stall at every layer's RDMA dispatch barrier.

Each DP rank piggybacks a compact 3-float `_PaceRankRow` onto the existing
`DPEngineCoreProc` `sync_dp_state` CPU all-reduce (zero extra RPCs, zero GPU
syncs, zero KV pin mutations). From the gathered peer effective demand, every
rank deterministically bounds its next step's prefill token budget under
token-count or context-KV skew, stays completely uncapped under homogeneous
saturated load (including homogeneous 64K/128K high-hit batches), suppresses
false `peer_decode` clamps on disaggregated pure-Prefill (`kv_producer`)
workers, and escalates cleanly for persistent solo C=1 traffic.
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
    {
        "min_tokens",
        "align_tokens",
        "solo_escalate_steps",
        "load_wait_tokens",
        "context_scale_tokens",
        "active_subset_escalate",
    }
)
_FLOAT_KEYS = frozenset({"skew_ratio", "saturate_ratio", "max_ctx_extra"})
_KEY_ALIASES: dict[str, str] = {
    "ctx_scale": "context_scale_tokens",
    "subset_esc": "active_subset_escalate",
}
_ALL_CONFIG_KEYS = _INT_KEYS | _FLOAT_KEYS
_SUPPORTED_RAW_KEYS = _ALL_CONFIG_KEYS | frozenset(_KEY_ALIASES)


class _PaceRankRow(NamedTuple):
    """Per-rank read-only demand snapshot all-gathered via `sync_dp_state`."""

    # Context-weighted effective prefill demand this rank is ready to schedule.
    ready_tokens: float
    # Count of requests blocked on in-flight async KV load or about to launch one.
    pending_loads: float
    # 1.0 if this rank has interactive running decode requests, else 0.0.
    has_decodes: float


PACE_ROW_SIZE = len(_PaceRankRow._fields)


@dataclass(frozen=True)
class DPPrefillPaceConfig:
    """Hyperparameters for :class:`DPPrefillPacePolicy`."""

    # Minimum paced prefill token budget (0 = auto: TP-scaled RDMA chunk cap or 2048).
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
    # Cached KV context tokens per +1.0x pre-MoE Attention cost weight
    # (0 disables context-KV weighting; opt in via ctx_scale=32768).
    context_scale_tokens: int = 0
    # Maximum extra context multiplier above 1.0 (in [1.0, 1.0 + max_ctx_extra]).
    max_ctx_extra: float = 3.0
    # Opt-in (>0): also escalate balanced active rank subsets (1 < active < num_ranks)
    # when all other DP ranks are idle (0 demand, 0 pending KV loads, 0 decodes), so a
    # single busy multi-DP node does not lock at min_tokens during dummy EP barriers.
    active_subset_escalate: int = 0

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
        if self.context_scale_tokens < 0:
            raise ValueError(
                "context_scale_tokens must be >= 0, "
                f"got {self.context_scale_tokens}."
            )
        if self.max_ctx_extra < 0.0 or not math.isfinite(self.max_ctx_extra):
            raise ValueError(
                f"max_ctx_extra must be finite and >= 0, got {self.max_ctx_extra}."
            )
        if self.active_subset_escalate < 0:
            raise ValueError(
                "active_subset_escalate must be >= 0, "
                f"got {self.active_subset_escalate}."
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

    unknown = sorted(set(items) - _SUPPORTED_RAW_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown VLLM_DP_PREFILL_PACE_CONFIG keys: {unknown}. "
            f"Supported keys: {sorted(_SUPPORTED_RAW_KEYS)}."
        )

    kwargs: dict[str, Any] = {}
    for key, val in items.items():
        canon = _KEY_ALIASES.get(key, key)
        parsed_val: Any = float(val) if canon in _FLOAT_KEYS else int(val)
        if canon in kwargs and kwargs[canon] != parsed_val:
            raise ValueError(
                f"Conflicting values for {canon} in VLLM_DP_PREFILL_PACE_CONFIG: "
                f"{kwargs[canon]!r} vs {parsed_val!r}."
            )
        kwargs[canon] = parsed_val
    return DPPrefillPaceConfig(**kwargs)


def default_dp_prefill_pace_chunk_unit(
    max_budget: int,
    *,
    rdma_chunk_tokens: int = 0,
    tp_size: int = 1,
    mamba_block_size: int = 0,
) -> int:
    """Resolve default `chunk_unit` when `DPPrefillPaceConfig.min_tokens == 0`.

    `VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS` (`rdma_chunk_tokens`) is specified
    per TP rank (`max_tokens_per_rank` in `flashinfer_rdma.py`), whereas
    `max_budget` (`max_num_scheduled_tokens`) is batch-wide across TP ranks.
    Scales positive `rdma_chunk_tokens` by `max(1, tp_size)` (clamped to
    `max_budget` when positive); otherwise scales to
    `min(512, max(256, max_budget // 4))` so non-RDMA deployments (e.g. Track C
    with `max_num_batched_tokens=2048`) pace at 512 rather than becoming a
    no-op at 2048.

    When `mamba_block_size > 0` (hybrid Mamba/KDA/GDN prefix caching where
    `Scheduler._align_mamba_prefill_chunk` floors non-final chunks down to a
    multiple of `block_size`), rounds `unit` up to a `mamba_block_size`
    multiple within `max_budget` so paced steps never floor `< block_size`
    budgets to 0 tokens.
    """
    if rdma_chunk_tokens > 0:
        unit = rdma_chunk_tokens * max(1, tp_size)
        if max_budget > 0:
            unit = min(max_budget, unit)
    else:
        unit = min(512, max(256, max_budget // 4))
    if mamba_block_size > 0 and (max_budget <= 0 or mamba_block_size <= max_budget):
        unit = (
            (max(1, unit) + mamba_block_size - 1) // mamba_block_size
        ) * mamba_block_size
        if max_budget > 0 and unit > max_budget:
            unit = (max_budget // mamba_block_size) * mamba_block_size
    return unit


def is_disagg_prefill_config(vllm_config: Any) -> bool:
    """Whether `vllm_config` configures a disaggregated pure-Prefill worker.

    Handles both standalone P/D producers (`kv_role == "kv_producer"`) and
    `MultiConnector` deployments with outer `kv_role == "kv_both"` pairing a
    P/D handoff producer (e.g. `NixlConnector` with `kv_role == "kv_producer"`)
    with a shared KV store (e.g. `MooncakeStoreConnector` with
    `kv_role == "kv_both"`), while preserving `False` for Decode consumers and
    unified mixed P+D workers.
    """
    if vllm_config is None:
        return False
    if (
        getattr(vllm_config, "is_dsv41_encoder_only_prefill", False) is True
        or getattr(vllm_config, "is_dsv41_cache_only_prefill", False) is True
    ):
        return True

    ktc = getattr(vllm_config, "kv_transfer_config", None)
    if ktc is None:
        return False

    connector_name = getattr(ktc, "kv_connector", None)
    if connector_name == "MultiConnector":
        extra = getattr(ktc, "kv_connector_extra_config", None)
        children = extra.get("connectors", []) if isinstance(extra, dict) else []
        child_roles = [
            c.get("kv_role")
            for c in children
            if isinstance(c, dict) and c.get("kv_role")
        ]
        if child_roles:
            return any(r == "kv_producer" for r in child_roles) and not any(
                r == "kv_consumer" for r in child_roles
            )

    kv_role = getattr(ktc, "kv_role", None)
    if kv_role == "kv_producer":
        return True
    if kv_role in ("kv_consumer", "kv_both"):
        return False
    return bool(
        getattr(ktc, "is_kv_producer", False)
        and not getattr(ktc, "is_kv_consumer", False)
    )


def _is_non_interactive_decode_req(req: Any) -> bool:
    """Whether a `not req.is_prefill_chunk` running request is a disaggregated
    prefill handoff (`do_remote_decode`) or single-token/completed request that
    will never run interactive multi-token decode steps."""
    kv_params = getattr(req, "kv_transfer_params", None)
    if isinstance(kv_params, dict) and bool(kv_params.get("do_remote_decode")):
        return True
    if getattr(req, "single_token_output", False) is True:
        return True
    max_tokens = getattr(req, "max_tokens", None)
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
        if max_tokens <= 1:
            return True
        num_output = getattr(req, "num_output_tokens", 0)
        if isinstance(num_output, int) and num_output >= max_tokens:
            return True
    return False


class DPPrefillPacePolicy:
    """Pure deterministic cross-DP prefill chunk pacing policy.

    Computes an optional prefill token cap for `dp_rank` given the gathered
    `_PaceRankRow` snapshots from every DP rank. Always fails open (`None`) on
    invalid/non-finite inputs, single-rank domains, idle resets, or homogeneous
    saturated loads.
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

    @property
    def max_ctx_mult(self) -> float:
        if self.config.context_scale_tokens <= 0 or self.config.max_ctx_extra <= 0.0:
            return 1.0
        return 1.0 + self.config.max_ctx_extra

    @property
    def max_effective_demand(self) -> float:
        return float(self.max_budget) * self.max_ctx_mult

    def context_multiplier(self, mean_ctx_tokens: float) -> float:
        """Compute pre-MoE Attention cost multiplier in `[1.0, max_ctx_mult]`.

        Contexts up to half `context_scale_tokens` (16K at default 32K scale)
        stay at 1.0x where sparse/MLA prefill Attention is sub-millisecond;
        longer cached contexts scale linearly up to `1.0 + max_ctx_extra`.
        """
        scale = self.config.context_scale_tokens
        max_extra = self.config.max_ctx_extra
        if (
            scale <= 0
            or max_extra <= 0.0
            or not math.isfinite(mean_ctx_tokens)
            or mean_ctx_tokens <= 0.0
        ):
            return 1.0
        knee = 0.5 * float(scale)
        if mean_ctx_tokens <= knee:
            return 1.0
        return 1.0 + min(max_extra, (mean_ctx_tokens - knee) / float(scale))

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
        local_ctx_mult: float = 1.0,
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

        eff_mult = (
            min(local_ctx_mult, self.max_ctx_mult)
            if (
                self.config.context_scale_tokens > 0
                and math.isfinite(local_ctx_mult)
                and local_ctx_mult >= 1.0
            )
            else 1.0
        )

        parsed = [_PaceRankRow(*r) for r in rows]
        max_eff = self.max_effective_demand
        demands = [max(0.0, min(max_eff, r.ready_tokens)) for r in parsed]
        my_demand = demands[dp_rank]
        peer_demands = [demands[i] for i in range(num_ranks) if i != dp_rank]
        peer_pending_loads = sum(
            max(0.0, parsed[i].pending_loads) for i in range(num_ranks) if i != dp_rank
        )
        peer_has_decodes = any(
            parsed[i].has_decodes > 0.0 for i in range(num_ranks) if i != dp_rank
        )
        peer_mean_eff = sum(peer_demands) / len(peer_demands)
        # Convert peer effective pre-MoE demand into local-rank token units so
        # homogeneous high-context batches cancel `m / m == 1` (staying uncapped
        # at full `max_budget`) while high-context stragglers scale down to
        # match cold peers' pre-MoE Attention wall time before MoE dispatch.
        peer_mean = peer_mean_eff / eff_mult
        active_ranks = sum(1 for d in demands if d > 0.0)

        # Saturated balanced load: disengage completely so full batches hit
        # peak throughput and large-M MoE kernels (e.g. HUMMING_MASKED_PREFILL_2CTA).
        sat_threshold = self.max_budget * self.config.saturate_ratio
        if peer_mean >= sat_threshold:
            self._solo_steps = 0
            self.step_token_cap = None
            return None, "saturated"

        is_truly_solo = (
            active_ranks == 1
            and my_demand > 0.0
            and peer_pending_loads <= 0.0
            and not peer_has_decodes
        )
        is_subset_balanced = False
        if (
            self.config.active_subset_escalate > 0
            and 1 < active_ranks < num_ranks
            and my_demand > 0.0
            and peer_pending_loads <= 0.0
            and not peer_has_decodes
        ):
            active_peer_eff = [d for d in peer_demands if d > 0.0]
            if active_peer_eff:
                active_peer_mean = (
                    sum(active_peer_eff) / len(active_peer_eff)
                ) / eff_mult
                my_local_demand = my_demand / eff_mult
                is_subset_balanced = (
                    my_local_demand <= active_peer_mean * self.config.skew_ratio
                )
        can_escalate = is_truly_solo or is_subset_balanced
        if can_escalate:
            if not suppress_solo_escalation:
                self._solo_steps += 1
        else:
            self._solo_steps = 0

        # Determine the dynamic floor for this step.
        if peer_pending_loads > 0.0 and peer_mean == 0.0:
            floor_tokens = self.load_wait_tokens
            reason = "peer_kv_load"
        elif (
            can_escalate
            and not suppress_solo_escalation
            and self.config.solo_escalate_steps > 0
            and self._solo_steps > self.config.solo_escalate_steps
        ):
            shift = min(16, self._solo_steps - self.config.solo_escalate_steps)
            floor_tokens = min(self.max_budget, self.min_tokens << shift)
            reason = "solo_escalate" if is_truly_solo else "subset_escalate"
        else:
            floor_tokens = self.min_tokens
            if peer_mean > 0.0:
                reason = "ctx_skew" if peer_mean_eff >= sat_threshold else "peer_skew"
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
        scheduler: Scheduler,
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
        self._suppress_decode_active = is_disagg_prefill_config(
            getattr(scheduler, "vllm_config", None)
        )
        self._local_ctx_mult: float = 1.0
        self._bypass_next_step = False
        self._reasons: dict[str, int] = {}
        self._cap_sum = 0
        self._cap_count = 0
        self._logged_at = time.monotonic()

    @property
    def step_token_cap(self) -> int | None:
        return self.policy.step_token_cap

    @property
    def suppress_decode_active(self) -> bool:
        return self._suppress_decode_active

    @property
    def local_ctx_mult(self) -> float:
        return self._local_ctx_mult

    def local_row(self) -> _PaceRankRow:
        """Strictly read-only snapshot of this rank's next-step prefill demand.

        Never calls `get_num_new_matched_tokens` or mutates connector/KV state.
        """
        from vllm.v1.core.sched.interface import PauseState
        from vllm.v1.request import RequestStatus

        sched = self._scheduler
        if sched._pause_state == PauseState.PAUSED_ALL:
            self._local_ctx_mult = 1.0
            return _PaceRankRow(0.0, 0.0, 0.0)

        max_budget = self.policy.max_budget
        ready_tokens = 0
        weighted_ctx_tokens = 0.0
        pending_loads = 0
        has_decodes = False

        for req in sched.running:
            if sched._needs_no_more_steps(req):
                continue
            if not req.is_prefill_chunk:
                if (
                    not self._suppress_decode_active
                    and not _is_non_interactive_decode_req(req)
                ):
                    has_decodes = True
                continue
            rem = req.num_tokens - req.num_computed_tokens
            if rem > 0 and ready_tokens < max_budget:
                take = min(rem, max_budget - ready_tokens)
                ctx = max(0, req.num_computed_tokens)
                ready_tokens += take
                weighted_ctx_tokens += float(take) * float(ctx)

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
                        take = min(rem, max_budget - ready_tokens)
                        ctx = max(0, req.num_computed_tokens, req.num_tokens - rem)
                        ready_tokens += take
                        weighted_ctx_tokens += float(take) * float(ctx)
                        slots_used += 1
                    continue
                if not sched._can_start_waiting(req):
                    continue
                if sched._will_start_async_kv_load(req):
                    pending_loads += 1
                    continue
                if slots_used < free_slots:
                    rem = max(1, sched._get_residual_sjf_tokens(req))
                    take = min(rem, max_budget - ready_tokens)
                    ctx = max(0, req.num_computed_tokens, req.num_tokens - rem)
                    ready_tokens += take
                    weighted_ctx_tokens += float(take) * float(ctx)
                    slots_used += 1

        if ready_tokens > 0:
            mean_ctx = weighted_ctx_tokens / float(ready_tokens)
            self._local_ctx_mult = self.policy.context_multiplier(mean_ctx)
        else:
            self._local_ctx_mult = 1.0

        eff_ready = min(
            self.policy.max_effective_demand,
            float(ready_tokens) * self._local_ctx_mult,
        )
        return _PaceRankRow(
            eff_ready,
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
            self._local_ctx_mult = 1.0
            return
        dp_rank = self._scheduler.parallel_config.data_parallel_rank
        cap, reason = self.policy.update(
            rows,
            dp_rank=dp_rank,
            suppress_solo_escalation=held,
            local_ctx_mult=self._local_ctx_mult,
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
        decode_reserve = (
            0 if self._suppress_decode_active else max(0, planned_decode_tokens)
        )
        effective_cap = cap + decode_reserve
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
