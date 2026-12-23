# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native zero-SLA layer-boundary preemptive P/D coordinator.

Architecture (Phase 3):
1. Execution Plane (`PrefillFiber`):
   - `START(0, e)` (`e < L`): schedules a pure full-width Prefill batch once,
     detaches its ~30 KB `InputBatch` tensors in `GPUModelRunner` away from
     `FULL_DECODE_ONLY` CUDA Graph static buffers, and stashes cross-layer
     source-boundary activations.
   - `RESUME(s, e)`: sends a zero-payload `SchedulerOutput` (`num_scheduled_tokens={}`)
     that skips `update_requests` / `prepare_inputs` / H2D copies in the Worker.
   - Full span `(0, L)`: runs native un-sliced forward (`prefill_fiber_op=None`)
     with zero fiber or stash overhead.

2. Control Plane (`FiberPDPolicy` — Zero External SLA Parameters):
   - All DP ranks exchange raw step observations via `_FiberRankRow` in
     `sync_dp_state` and run the exact same deterministic `update(rows)`.
   - Gate 1 (Cross-DP Admission at `s == 0`): reuses `dp_prefill_hold._Cost3D`
     (`extra_ms(M, S) = F + a*M + b*S`) + Online Ski-Rental in `req*ms` units to
     coalesce skewed arrivals up to the physical anti-starvation ceiling
     `dp_size * T_full`, guarded by work-conserving `no_local_decode`, while
     releasing immediately (`buy_cost == 0`) under balanced full load.
   - Gate 2 (Super-Step Quantum DRR for `(s, e)`): unfolds vLLM's unified step
     temporally into `1 CG Decode pass + 1 Prefill quantum` with intrinsic
     per-Decode budget:
         B_quantum = min(T_full, T_dec * max(1.0, N_P / N_D))
     and minimum slice duration `>= 0.75 * T_dec` (unless `e == L`).
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Iterable, Sequence, Sized
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import (
    parse_layer_cuts,
    resolve_safe_layer_cuts,
)
from vllm.v1.core.sched.dp_prefill_hold import _Cost3D
from vllm.v1.core.sched.output import (
    CachedRequestData,
    FiberAction,
    PrefillFiberOp,
    SchedulerOutput,
)

if TYPE_CHECKING:
    from vllm.v1.request import Request

logger = init_logger(__name__)


class DoneStepKind(IntEnum):
    NONE = 0
    DECODE = 1
    PREFILL_ENC = 2
    PREFILL_WITH_TAIL = 3


class LayerPDStepMode(IntEnum):
    UNRESTRICTED = 0
    DECODE_ONLY = 1
    PREFILL_SLICE = 2


class _FiberRankRow(NamedTuple):
    """Per-rank raw observation all-reduced in `sync_dp_state`."""

    done_kind: float
    period_ms: float
    done_tokens: float
    done_enc_layers: float
    ready_tokens: float
    queued_prefills: float
    ready_decodes: float
    fiber_cursor: float


LAYER_PD_ROW_SIZE = len(_FiberRankRow._fields)

_EWMA_ALPHA = 0.25
_DEC_INIT_SAMPLES = 3
_STALL_FACTOR = 3.0
_MAX_STALL_REJECTS = 5
_MAX_VALID_STEP_MS = 10_000.0
_SPAN_FIT_TOLERANCE = 1.05
_MIN_SLICE_DEC_FRAC = 0.75
_TAIL_MERGE_FRAC = 0.92
_MAX_QUEUE_SCAN = 128
_LPD_LOG_INTERVAL_S = 15.0


@dataclass(frozen=True)
class LayerPreemptivePDConfig:
    num_layers: int
    cuts: tuple[int, ...]
    token_budget: int
    max_prefill_tokens: int = 0


def _ewma_update(old: float, sample: float, alpha: float = _EWMA_ALPHA) -> float:
    if old <= 0.0:
        return sample
    return (1.0 - alpha) * old + alpha * sample


class FiberPDPolicy:
    """Deterministic zero-SLA dual-gate policy replicated identically across DP ranks."""

    def __init__(self, config: LayerPreemptivePDConfig, *, dp_size: int) -> None:
        self.config = config
        self.dp_size = max(1, int(dp_size))
        self._last_cut = config.cuts[-1] if config.cuts else config.num_layers
        self._effective_budget = (
            min(config.token_budget, config.max_prefill_tokens)
            if config.max_prefill_tokens > 0
            else config.token_budget
        )

        # Online hardware timing estimators (updated identically from all-gathered rows).
        self._cost3d = _Cost3D()
        self._t_dec_ms: float = 0.0
        self._t_dec_init: list[float] = []
        self._t_dec_warm: bool = False
        self._t_dec_rejects: int = 0

        self._enc_ms_per_layer: float = 0.0
        self._tail_ms: float = 0.0

        # Gate 1: Cross-DP Ski-Rental admission state (in req * ms).
        self._ski_rent_req_ms: float = 0.0
        self._ski_held_steps: int = 0
        self._ski_peak_ranks: int = 0
        self._ski_stagnant_steps: int = 0

        # Gate 2: Super-Step Quantum Deficit Round-Robin state (in ms).
        self._deficit_ms: float = 0.0
        self._last_mode: LayerPDStepMode = LayerPDStepMode.UNRESTRICTED
        self._last_slice: tuple[int, int] | None = None
        self._cold_toggle_decode_done: bool = False

    def reset_idle(self) -> None:
        self._ski_rent_req_ms = 0.0
        self._ski_held_steps = 0
        self._ski_peak_ranks = 0
        self._ski_stagnant_steps = 0
        self._deficit_ms = 0.0
        self._last_mode = LayerPDStepMode.UNRESTRICTED
        self._last_slice = None
        self._cold_toggle_decode_done = False

    @property
    def timing_ready(self) -> bool:
        return self._t_dec_ms > 0.0 and (
            self._enc_ms_per_layer > 0.0 or self._tail_ms > 0.0
        )

    def estimate_slice_ms(self, s: int, e: int) -> float:
        enc_pl = self._enc_ms_per_layer
        tail = self._tail_ms
        if enc_pl <= 0.0 and tail > 0.0:
            enc_pl = tail / max(1, self.config.num_layers - self._last_cut)
        if tail <= 0.0 and enc_pl > 0.0:
            tail = enc_pl * max(1, self.config.num_layers - self._last_cut) * 0.5
        enc_layers = max(0, min(e, self._last_cut) - min(s, self._last_cut))
        has_tail = 1.0 if e > self._last_cut else 0.0
        return max(0.5, enc_layers * enc_pl + has_tail * tail)

    def estimate_full_ms(self) -> float:
        return self.estimate_slice_ms(0, self.config.num_layers)

    def _learn(self, rows: list[_FiberRankRow]) -> None:
        active = [
            r
            for r in rows
            if int(r.done_kind) != DoneStepKind.NONE
            and 0.05 <= r.period_ms <= _MAX_VALID_STEP_MS
        ]
        if not active:
            return

        # Pick dominant step kind across active ranks in this lockstep completion.
        kind = DoneStepKind(max(int(r.done_kind) for r in active))
        kind_rows = [r for r in active if int(r.done_kind) == int(kind)]
        dur_ms = sum(r.period_ms for r in kind_rows) / len(kind_rows)

        if kind == DoneStepKind.DECODE:
            if not self._t_dec_warm:
                self._t_dec_init.append(dur_ms)
                ordered = sorted(self._t_dec_init)
                self._t_dec_ms = ordered[(len(ordered) - 1) // 2]
                if len(self._t_dec_init) >= _DEC_INIT_SAMPLES:
                    self._t_dec_warm = True
                    self._t_dec_init.clear()
            elif dur_ms < _STALL_FACTOR * self._t_dec_ms:
                self._t_dec_rejects = 0
                self._t_dec_ms = _ewma_update(self._t_dec_ms, dur_ms)
            else:
                self._t_dec_rejects += 1
                if self._t_dec_rejects >= _MAX_STALL_REJECTS:
                    self._t_dec_ms = dur_ms
                    self._t_dec_rejects = 0
            return

        # Prefill slice or full-model prefill completed.
        max_tok = max(r.done_tokens for r in rows)
        sum_tok = sum(r.done_tokens for r in rows)
        if max_tok <= 0.0:
            # No rank executed prefill tokens (e.g. KV-blocked prefill while
            # idle ranks free-rode Decode): do not pollute prefill timers.
            return
        enc_layers = max(int(round(r.done_enc_layers)) for r in kind_rows)
        has_tail = kind == DoneStepKind.PREFILL_WITH_TAIL

        # Normalize encoder per-layer timing to full token budget when step ran
        # a smaller tail batch, so slice cost predictions reflect full chunks.
        width_scale = (
            min(2.0, max(0.35, max_tok / float(self._effective_budget)))
            if self._effective_budget > 0 and max_tok > 0.0
            else 1.0
        )
        norm_dur_ms = dur_ms / width_scale

        if enc_layers > 0 and not has_tail:
            self._enc_ms_per_layer = _ewma_update(
                self._enc_ms_per_layer, norm_dur_ms / enc_layers
            )
        elif enc_layers == 0 and has_tail:
            self._tail_ms = _ewma_update(self._tail_ms, norm_dur_ms)
        elif enc_layers > 0 and has_tail:
            if self._enc_ms_per_layer > 0.0 and self._tail_ms > 0.0:
                pred_enc = enc_layers * self._enc_ms_per_layer
                pred_tot = max(1e-3, pred_enc + self._tail_ms)
                enc_share = norm_dur_ms * (pred_enc / pred_tot)
                tail_share = norm_dur_ms - enc_share
            else:
                enc_frac = enc_layers / float(self.config.num_layers)
                enc_share = norm_dur_ms * enc_frac
                tail_share = norm_dur_ms - enc_share
            self._enc_ms_per_layer = _ewma_update(
                self._enc_ms_per_layer, enc_share / enc_layers
            )
            self._tail_ms = _ewma_update(self._tail_ms, tail_share)

        # Feed full-40L-equivalent extra cost into _Cost3D(M_ktok, S_ktok) for Gate 1.
        if max_tok > 0.0 and (self._enc_ms_per_layer > 0.0 or self._tail_ms > 0.0):
            t_full_est = self.estimate_full_ms()
            est_this = max(
                1.0,
                (enc_layers * self._enc_ms_per_layer if self._enc_ms_per_layer > 0 else 0.0)
                + (self._tail_ms if has_tail and self._tail_ms > 0 else 0.0),
            )
            full_equiv_ms = dur_ms * (t_full_est / est_this)
            # Marginal straggler delay above a pure Decode step (matches
            # dp_prefill_hold._Cost3D and reflects Cut 2 free-riding Decode
            # on idle ranks during full-layer passes).
            extra_ms = max(0.0, full_equiv_ms - self._t_dec_ms)
            self._cost3d.update(max_tok / 1e3, sum_tok / 1e3, extra_ms)

    def _should_hold_for_dp_coalescing(
        self, rows: list[_FiberRankRow], total_decode: float, total_prefill: float
    ) -> bool:
        """Gate 1: Online Ski-Rental cross-DP coalescing before starting `s == 0`."""
        if self.dp_size <= 1 or total_decode <= 0.0 or total_prefill <= 0.0:
            return False
        if self._t_dec_ms <= 0.0 or self._cost3d.w < 2.0:
            return False

        # Work-conserving guard: never hold if a rank with ready Prefill has
        # zero local Decode work to keep its GPU busy during the hold.
        if any(r.ready_decodes <= 0.0 and r.ready_tokens > 0.0 for r in rows):
            return False

        # Zero-magic-knob physical anti-starvation ceiling: one full-cluster
        # coalescing cycle `dp_size * T_full` caps orphan tail-drain holds
        # while allowing steady traffic to coalesce 6-8/8 ranks naturally.
        t_full = self.estimate_full_ms()
        if t_full > 0.0 and (self._ski_held_steps * self._t_dec_ms) >= (
            float(self.dp_size) * t_full
        ):
            return False

        m_ktok = max(r.ready_tokens for r in rows) / 1e3
        s_ktok = sum(r.ready_tokens for r in rows) / 1e3
        if m_ktok <= 0.0:
            return False

        # If every DP rank already has prefill work queued, holding saves nothing.
        active_prefill_ranks = sum(1 for r in rows if r.ready_tokens > 0.0)
        if active_prefill_ranks >= self.dp_size:
            return False

        # Zero-magic-knob arrival-stagnation early release: if no additional DP
        # rank joins for `1 * T_full`, we are in tail-drain or sparse-arrival
        # regime; release promptly instead of starving tail latency.
        if active_prefill_ranks > self._ski_peak_ranks:
            self._ski_peak_ranks = active_prefill_ranks
            self._ski_stagnant_steps = 0
        if t_full > 0.0 and (self._ski_stagnant_steps * self._t_dec_ms) >= t_full:
            return False

        cluster_cap_ktok = (self.dp_size * self._effective_budget) / 1e3
        c = self._cost3d
        f_waste = (
            c.f * max(0.0, 1.0 - s_ktok / cluster_cap_ktok)
            if cluster_cap_ktok > 0.0
            else 0.0
        )
        a_waste = c.a * max(0.0, m_ktok - s_ktok / float(self.dp_size))
        buy_cost_req_ms = 0.5 * total_decode * (f_waste + a_waste)
        step_rent_req_ms = total_prefill * self._t_dec_ms

        return (self._ski_rent_req_ms + step_rent_req_ms) < buy_cost_req_ms

    def _choose_slice_span(self, start_layer: int, budget_ms: float) -> tuple[int, int] | None:
        """Choose contiguous `(start_layer, end_layer)` matching `budget_ms`.

        Enforces `min_quantum_ms = 0.75 * T_dec` (unless reaching `num_layers`) so
        small prefix segments like `L0..2` (`~16ms`) automatically coalesce into
        `L0..8` under DSpark (`T_dec ~ 42ms`) while unlocking automatically under
        short non-speculative Decode steps (`T_dec ~ 15ms`).
        """
        boundaries = [c for c in self.config.cuts if c > start_layer] + [
            self.config.num_layers
        ]
        min_quantum_ms = _MIN_SLICE_DEC_FRAC * self._t_dec_ms

        # Find smallest valid boundary `>= min_quantum_ms` (or `num_layers`).
        min_valid_end = boundaries[0]
        for b in boundaries:
            min_valid_end = b
            if b == self.config.num_layers or self.estimate_slice_ms(start_layer, b) >= min_quantum_ms:
                break

        min_seg_ms = self.estimate_slice_ms(start_layer, min_valid_end)
        if budget_ms * _SPAN_FIT_TOLERANCE < min_seg_ms:
            return None

        rem_full_ms = self.estimate_slice_ms(start_layer, self.config.num_layers)
        if budget_ms >= _TAIL_MERGE_FRAC * rem_full_ms:
            return (start_layer, self.config.num_layers)

        chosen_end = min_valid_end
        for b in boundaries:
            if b <= min_valid_end:
                continue
            cand_ms = self.estimate_slice_ms(start_layer, b)
            if cand_ms <= budget_ms * _SPAN_FIT_TOLERANCE:
                chosen_end = b
            else:
                break

        # Never leave a tiny orphan tail cheaper than `0.5 * T_dec`.
        if chosen_end < self.config.num_layers:
            tail_rem_ms = self.estimate_slice_ms(chosen_end, self.config.num_layers)
            if tail_rem_ms < 0.5 * self._t_dec_ms and (
                budget_ms * 1.25 >= rem_full_ms
            ):
                chosen_end = self.config.num_layers
        return (start_layer, chosen_end)

    def _cold_start_slice(self, start_layer: int) -> tuple[int, int]:
        """Before 2-3 timing samples arrive, coalesce `<4`-layer micro-cuts."""
        boundaries = [c for c in self.config.cuts if c > start_layer] + [
            self.config.num_layers
        ]
        for b in boundaries:
            if b == self.config.num_layers or (b - start_layer) >= 4:
                return (start_layer, b)
        return (start_layer, boundaries[0])

    def update(
        self, rows: Sequence[Sequence[float]], *, idle: bool = False
    ) -> tuple[LayerPDStepMode, tuple[int, int] | None]:
        if idle or not rows or any(
            len(r) != LAYER_PD_ROW_SIZE or any(not math.isfinite(v) for v in r)
            for r in rows
        ):
            self.reset_idle()
            return LayerPDStepMode.UNRESTRICTED, None

        parsed = [_FiberRankRow(*r) for r in rows]
        self._learn(parsed)

        total_decode = sum(r.ready_decodes for r in parsed)
        total_prefill = sum(r.queued_prefills for r in parsed)
        global_cursor = max(int(round(r.fiber_cursor)) for r in parsed)
        has_prefill_work = (global_cursor > 0) or (total_prefill > 0.0)

        # 1. Pure single-phase fast paths.
        if not has_prefill_work:
            self._ski_rent_req_ms = 0.0
            self._ski_held_steps = 0
            self._ski_peak_ranks = 0
            self._ski_stagnant_steps = 0
            self._deficit_ms = 0.0
            mode = (
                LayerPDStepMode.DECODE_ONLY
                if total_decode > 0.0
                else LayerPDStepMode.UNRESTRICTED
            )
            self._last_mode, self._last_slice = mode, None
            return mode, None

        if total_decode <= 0.0:
            self._ski_rent_req_ms = 0.0
            self._ski_held_steps = 0
            self._ski_peak_ranks = 0
            self._ski_stagnant_steps = 0
            self._deficit_ms = 0.0
            if global_cursor > 0:
                span = (global_cursor, self.config.num_layers)
                self._last_mode, self._last_slice = LayerPDStepMode.PREFILL_SLICE, span
                return LayerPDStepMode.PREFILL_SLICE, span
            self._last_mode, self._last_slice = LayerPDStepMode.UNRESTRICTED, None
            return LayerPDStepMode.UNRESTRICTED, None

        # 2. Both Decode and Prefill exist.
        # Cold-start fallback for the first ~2 steps before online timers warm up.
        if not self.timing_ready:
            if self._last_mode == LayerPDStepMode.PREFILL_SLICE:
                self._last_mode, self._last_slice = LayerPDStepMode.DECODE_ONLY, None
                return LayerPDStepMode.DECODE_ONLY, None
            span = self._cold_start_slice(global_cursor)
            self._last_mode, self._last_slice = LayerPDStepMode.PREFILL_SLICE, span
            return LayerPDStepMode.PREFILL_SLICE, span

        t_dec = self._t_dec_ms
        t_full = self.estimate_full_ms()

        # Credit Super-Step Quantum earned if previous global turn was DECODE_ONLY.
        if self._last_mode == LayerPDStepMode.DECODE_ONLY:
            b_quantum = min(t_full, t_dec * max(1.0, total_prefill / total_decode))
            self._deficit_ms = min(t_full, self._deficit_ms + b_quantum)

        # Gate 1: Cross-DP Ski-Rental Admission (strictly before `s == 0`).
        if global_cursor == 0 and self._should_hold_for_dp_coalescing(
            parsed, total_decode, total_prefill
        ):
            self._ski_rent_req_ms += total_prefill * t_dec
            self._ski_held_steps += 1
            self._ski_stagnant_steps += 1
            self._last_mode, self._last_slice = LayerPDStepMode.DECODE_ONLY, None
            return LayerPDStepMode.DECODE_ONLY, None

        self._ski_rent_req_ms = 0.0
        self._ski_held_steps = 0
        self._ski_peak_ranks = 0
        self._ski_stagnant_steps = 0

        # Work-conserving full-layer fast path: in un-sliced mode (`cuts == ()`),
        # if a rank with ready Prefill has zero local Decode work, launch full
        # `(0, L)` immediately so it never sits idle (while peer Decode ranks
        # free-ride via Cut 2).
        if (
            not self.config.cuts
            and global_cursor == 0
            and any(r.ready_decodes <= 0.0 and r.ready_tokens > 0.0 for r in parsed)
        ):
            self._deficit_ms = 0.0
            span = (0, self.config.num_layers)
            self._last_mode, self._last_slice = LayerPDStepMode.PREFILL_SLICE, span
            return LayerPDStepMode.PREFILL_SLICE, span

        # Gate 2: Super-Step Quantum DRR span selection.
        span = self._choose_slice_span(global_cursor, self._deficit_ms)
        if span is None:
            self._last_mode, self._last_slice = LayerPDStepMode.DECODE_ONLY, None
            return LayerPDStepMode.DECODE_ONLY, None

        spent_ms = self.estimate_slice_ms(span[0], span[1])
        self._deficit_ms = max(0.0, self._deficit_ms - spent_ms)
        self._last_mode, self._last_slice = LayerPDStepMode.PREFILL_SLICE, span
        return LayerPDStepMode.PREFILL_SLICE, span


class LayerPreemptivePDCoordinator:
    """Per-rank Scheduler coordinator driving `PrefillFiber` and `FiberPDPolicy`."""

    def __init__(
        self,
        config: LayerPreemptivePDConfig,
        *,
        dp_size: int,
        dp_rank: int = 0,
    ) -> None:
        self.config = config
        self.dp_size = max(1, int(dp_size))
        self.dp_rank = int(dp_rank)
        self.uses_dp_sync = self.dp_size > 1
        self._last_cut = config.cuts[-1] if config.cuts else config.num_layers
        self.policy = FiberPDPolicy(config, dp_size=self.dp_size)

        self.next_mode: LayerPDStepMode = LayerPDStepMode.UNRESTRICTED
        self.next_layer_slice: tuple[int, int] | None = None

        # Scheduled step telemetry (consumed by EngineCore lag-free timer).
        self.last_scheduled_mode: LayerPDStepMode = LayerPDStepMode.UNRESTRICTED
        self.last_scheduled_slice: tuple[int, int] | None = None
        self.last_scheduled_prefill_tokens: int = 0
        self._completed_obs: deque[tuple[DoneStepKind, float, int, int]] = deque()

        # Active suspended PrefillFiber handle on this rank.
        self._fiber_seq: int = 0
        self.active_fiber_id: int = 0
        self.paused_orig_output: SchedulerOutput | None = None
        self.paused_req_ids: set[str] = set()
        self.paused_next_layer: int = 0

        self._in_flight_finals: deque[tuple[SchedulerOutput, set[str]]] = deque()
        self._deferred_aborts: list[tuple[list[str], Any]] = []

        # Diagnostics counters (periodic summary logged on DP rank 0).
        self.total_prefill_slices: int = 0
        self.total_full_prefill_turns: int = 0
        self.total_decode_turns: int = 0
        self.total_ski_hold_steps: int = 0
        self.total_prefill_start_turns: int = 0
        self.total_prefill_start_active_ranks: int = 0
        self.total_freeride_rank_slots: int = 0
        self._last_log_ts: float = time.monotonic()
        self._last_log_events: int = 0

    @property
    def num_layers(self) -> int:
        return self.config.num_layers

    @property
    def has_paused_prefill(self) -> bool:
        return self.paused_orig_output is not None

    @property
    def protected_req_ids(self) -> set[str]:
        if not self._in_flight_finals:
            return self.paused_req_ids
        merged = set(self.paused_req_ids)
        for _, rids in self._in_flight_finals:
            merged.update(rids)
        return merged

    def record_scheduled_step(
        self,
        mode: LayerPDStepMode,
        layer_slice: tuple[int, int] | None,
        prefill_tokens: int = 0,
    ) -> None:
        self.last_scheduled_mode = mode
        self.last_scheduled_slice = layer_slice
        self.last_scheduled_prefill_tokens = max(0, int(prefill_tokens))

    def observe_step_duration(
        self,
        mode: LayerPDStepMode,
        layer_slice: tuple[int, int] | None,
        dur_ms: float,
        prefill_tokens: int = 0,
    ) -> None:
        if not (0.05 <= dur_ms <= _MAX_VALID_STEP_MS):
            return
        if mode == LayerPDStepMode.DECODE_ONLY:
            self._completed_obs.append((DoneStepKind.DECODE, dur_ms, 0, 0))
            return
        if mode == LayerPDStepMode.PREFILL_SLICE and layer_slice is not None:
            s, e = layer_slice
            enc_layers = max(0, min(e, self._last_cut) - min(s, self._last_cut))
            kind = (
                DoneStepKind.PREFILL_WITH_TAIL
                if e > self._last_cut
                else DoneStepKind.PREFILL_ENC
            )
            self._completed_obs.append((kind, dur_ms, int(prefill_tokens), enc_layers))

    def observe_decode_yield(self, decoding_reqs: int, generated_tokens: int) -> None:
        # Kept as no-op hook for API compatibility; Phase 3 control law requires
        # zero external TPOT/yield SLA targets.
        pass

    def _estimate_prefill_demand(
        self, running: Sequence["Request"], waiting: Iterable["Request"] | Sized
    ) -> tuple[int, int, int]:
        """Return `(ready_decode_reqs, queued_prefill_reqs, ready_prefill_tokens)`."""
        protected = self.protected_req_ids
        budget = self.policy._effective_budget
        ready_decode = 0
        queued_prefill = 0
        ready_toks = 0

        for req in running:
            if req.request_id in protected:
                continue
            if req.is_prefill_chunk:
                queued_prefill += 1
                rem = max(0, req.num_tokens - req.num_computed_tokens)
                if ready_toks < budget:
                    ready_toks += min(rem, budget - ready_toks)
            else:
                ready_decode += 1

        scanned = 0
        for req in waiting:  # type: ignore[union-attr]
            if scanned >= _MAX_QUEUE_SCAN:
                break
            scanned += 1
            if req.request_id in protected:
                continue
            queued_prefill += 1
            if ready_toks < budget:
                rem = max(0, req.num_tokens - req.num_computed_tokens)
                if rem == 0:
                    rem = max(1, getattr(req, "num_prompt_tokens", 1))
                ready_toks += min(rem, budget - ready_toks)

        return ready_decode, queued_prefill, ready_toks

    def local_row(
        self, running: Sequence["Request"], waiting: Iterable["Request"] | Sized
    ) -> tuple[float, ...]:
        ready_decode, queued_prefill, ready_toks = self._estimate_prefill_demand(
            running, waiting
        )
        if self._completed_obs:
            kind, dur_ms, done_toks, done_enc = self._completed_obs.popleft()
        else:
            kind, dur_ms, done_toks, done_enc = DoneStepKind.NONE, 0.0, 0, 0

        return _FiberRankRow(
            done_kind=float(int(kind)),
            period_ms=float(dur_ms),
            done_tokens=float(done_toks),
            done_enc_layers=float(done_enc),
            ready_tokens=float(ready_toks),
            queued_prefills=float(queued_prefill),
            ready_decodes=float(ready_decode),
            fiber_cursor=float(self.paused_next_layer),
        )

    def on_dp_sync(
        self, rows: Sequence[Sequence[float]], *, idle: bool = False
    ) -> None:
        prev_ski_steps = self.policy._ski_held_steps
        mode, span = self.policy.update(rows, idle=idle)
        self.next_mode = mode
        self.next_layer_slice = span
        if mode == LayerPDStepMode.DECODE_ONLY:
            self.total_decode_turns += 1
            if self.policy._ski_held_steps > prev_ski_steps:
                self.total_ski_hold_steps += 1
        elif mode == LayerPDStepMode.PREFILL_SLICE:
            self.total_prefill_slices += 1
            if span is not None and span[0] == 0:
                self.total_prefill_start_turns += 1
                active_ranks = sum(
                    1 for r in rows if len(r) == LAYER_PD_ROW_SIZE and r[4] > 0.0
                )
                self.total_prefill_start_active_ranks += active_ranks
                if span[1] >= self.config.num_layers:
                    self.total_full_prefill_turns += 1
                    self.total_freeride_rank_slots += sum(
                        1
                        for r in rows
                        if len(r) == LAYER_PD_ROW_SIZE
                        and r[4] <= 0.0
                        and r[6] > 0.0
                    )
        if self.dp_rank == 0:
            now = time.monotonic()
            total_events = self.total_decode_turns + self.total_prefill_slices
            if (
                total_events > self._last_log_events
                and (now - self._last_log_ts) >= _LPD_LOG_INTERVAL_S
            ):
                self._last_log_ts = now
                self._last_log_events = total_events
                avg_active = (
                    self.total_prefill_start_active_ranks
                    / float(self.total_prefill_start_turns)
                    if self.total_prefill_start_turns > 0
                    else 0.0
                )
                c = self.policy._cost3d
                logger.info(
                    "[LPD DP0] dec=%d ski_holds=%d pref_slices=%d full_pref=%d "
                    "start_turns=%d avg_active_ranks=%.2f/%d freeride_ranks=%d "
                    "T_dec=%.1fms T_full=%.1fms Cost3D=(F=%.1f a=%.1f b=%.1f w=%.0f)",
                    self.total_decode_turns,
                    self.total_ski_hold_steps,
                    self.total_prefill_slices,
                    self.total_full_prefill_turns,
                    self.total_prefill_start_turns,
                    avg_active,
                    self.dp_size,
                    self.total_freeride_rank_slots,
                    self.policy._t_dec_ms,
                    self.policy.estimate_full_ms(),
                    c.f,
                    c.a,
                    c.b,
                    c.w,
                )

    def on_new_prefill_slice_scheduled(
        self, orig_output: SchedulerOutput, layer_slice: tuple[int, int]
    ) -> PrefillFiberOp:
        s, e = layer_slice
        assert s == 0 and e < self.config.num_layers
        assert self.paused_orig_output is None
        self._fiber_seq += 1
        self.active_fiber_id = self._fiber_seq
        self.paused_orig_output = orig_output
        self.paused_req_ids = set(orig_output.num_scheduled_tokens.keys())
        self.paused_next_layer = e
        op = PrefillFiberOp(
            action=FiberAction.START,
            start_layer=s,
            end_layer=e,
            is_final=False,
            fiber_id=self.active_fiber_id,
        )
        orig_output.prefill_fiber_op = op
        return op

    def on_resume_slice_scheduled(
        self, layer_slice: tuple[int, int]
    ) -> SchedulerOutput:
        assert self.paused_orig_output is not None
        s, e = layer_slice
        assert s == self.paused_next_layer, (
            f"PrefillFiber cursor mismatch: local={self.paused_next_layer}, slice={layer_slice}"
        )
        orig = self.paused_orig_output
        fid = self.active_fiber_id
        is_final = e >= self.config.num_layers
        # Zero-payload IPC envelope: Worker already owns the detached PrefillFiber!
        resume_out = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=orig.total_num_scheduled_tokens,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=orig.num_spec_tokens_to_schedule,
            skip_drafts=orig.skip_drafts if is_final else True,
            prefill_fiber_op=PrefillFiberOp(
                action=FiberAction.RESUME,
                start_layer=s,
                end_layer=e,
                is_final=is_final,
                fiber_id=fid,
            ),
        )
        if is_final:
            self._in_flight_finals.append((orig, set(self.paused_req_ids)))
            self.paused_orig_output = None
            self.paused_req_ids = set()
            self.paused_next_layer = 0
            self.active_fiber_id = 0
        else:
            self.paused_next_layer = e
        return resume_out

    def peek_final_output(self) -> SchedulerOutput:
        assert self._in_flight_finals, "No in-flight final PrefillFiber slice to peek"
        return self._in_flight_finals[0][0]

    def pop_final_output(self) -> SchedulerOutput:
        assert self._in_flight_finals, "No in-flight final PrefillFiber slice to pop"
        orig, _ = self._in_flight_finals.popleft()
        return orig

    def defer_aborts_if_protected(
        self, request_ids: set[str], finished_status: Any
    ) -> set[str]:
        protected = self.protected_req_ids
        if not protected:
            return request_ids
        deferred = [rid for rid in request_ids if rid in protected]
        if not deferred:
            return request_ids
        self._deferred_aborts.append((deferred, finished_status))
        return request_ids.difference(deferred)

    def take_ready_deferred_aborts(self) -> list[tuple[list[str], Any]]:
        if not self._deferred_aborts:
            return []
        protected = self.protected_req_ids
        ready: list[tuple[list[str], Any]] = []
        still: list[tuple[list[str], Any]] = []
        for rids, status in self._deferred_aborts:
            r_ready = [rid for rid in rids if rid not in protected]
            r_wait = [rid for rid in rids if rid in protected]
            if r_ready:
                ready.append((r_ready, status))
            if r_wait:
                still.append((r_wait, status))
        self._deferred_aborts = still
        return ready


__all__ = [
    "DoneStepKind",
    "FiberPDPolicy",
    "LAYER_PD_ROW_SIZE",
    "LayerPDStepMode",
    "LayerPreemptivePDConfig",
    "LayerPreemptivePDCoordinator",
    "parse_layer_cuts",
    "resolve_safe_layer_cuts",
]
