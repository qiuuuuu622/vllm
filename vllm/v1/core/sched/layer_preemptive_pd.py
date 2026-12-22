# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-boundary preemptive P/D time-multiplexing coordinator.

When `target_tpot_ms > 0` (Phase 2 adaptive mode), replaces static cadence
with an online-measured, zero-hardcoding SLA credit + request-proportional
fair-share controller with dynamic multi-segment spanning:
    B_sla  = max(0, target_tpot_ms * tok_per_step - T_dec)
    B_fair = T_dec * (N_prefill / N_decode)
    B_step = min(T_full, max(B_sla, B_fair))
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence, Sized
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

# [num_ready_decode, num_pending_prefill_reqs, paused_next_layer,
#  ewma_decode_ms, ewma_enc_ms_per_layer, ewma_tail_ms, ewma_tok_per_step]
LAYER_PD_ROW_SIZE = 7

_EWMA_ALPHA = 0.25
_MAX_VALID_STEP_MS = 10_000.0
_SPAN_FIT_TOLERANCE = 1.05


class LayerPDStepMode(Enum):
    UNRESTRICTED = 0
    DECODE_ONLY = 1
    PREFILL_SLICE = 2


@dataclass(frozen=True)
class LayerPreemptivePDConfig:
    num_layers: int
    cuts: tuple[int, ...] = (8, 14, 20)
    decode_cadence: int = 1
    prefill_slices_per_turn: int = 1
    max_prefill_tokens: int = 0
    target_tpot_ms: float = 20.0
    num_spec_tokens: int = 0


def parse_layer_cuts(raw: str, num_layers: int) -> tuple[int, ...]:
    cuts: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if 0 < val < num_layers:
            cuts.append(val)
    return tuple(sorted(set(cuts)))


def _ewma_update(old: float, sample: float, alpha: float = _EWMA_ALPHA) -> float:
    if old <= 0.0:
        return sample
    return (1.0 - alpha) * old + alpha * sample


class LayerPreemptivePDCoordinator:
    """Deterministic per-rank coordinator kept in exact DP lockstep via sync_dp_state."""

    def __init__(self, config: LayerPreemptivePDConfig, *, dp_size: int) -> None:
        self.config = config
        self.dp_size = max(1, int(dp_size))
        self.uses_dp_sync = self.dp_size > 1
        self._last_cut: int = config.cuts[-1] if config.cuts else config.num_layers
        self._default_tok_per_step: float = (
            1.0 + 0.5 * max(0, int(config.num_spec_tokens))
            if config.num_spec_tokens > 0
            else 1.0
        )

        self.next_mode: LayerPDStepMode = LayerPDStepMode.UNRESTRICTED
        self.next_layer_slice: tuple[int, int] | None = None
        self._last_global_mode: LayerPDStepMode = LayerPDStepMode.UNRESTRICTED
        self._last_global_slice: tuple[int, int] | None = None
        self._decodes_since_prefill: int = 0
        self._slices_since_decode: int = 0
        self._sla_credit_ms: float = 0.0

        self._ewma_decode_ms: float = 0.0
        self._ewma_enc_ms_per_layer: float = 0.0
        self._ewma_tail_ms: float = 0.0
        self._ewma_tok_per_step: float = 0.0

        self.last_scheduled_mode: LayerPDStepMode = LayerPDStepMode.UNRESTRICTED
        self.last_scheduled_slice: tuple[int, int] | None = None

        self.paused_orig_output: SchedulerOutput | None = None
        self.paused_req_ids: set[str] = set()
        self.paused_next_layer: int = 0

        self._in_flight_finals: deque[tuple[SchedulerOutput, set[str]]] = deque()
        self._deferred_aborts: list[tuple[list[str], Any]] = []

        self.total_prefill_slices: int = 0
        self.total_full_prefill_turns: int = 0
        self.total_decode_turns: int = 0

    @property
    def num_layers(self) -> int:
        return self.config.num_layers

    @property
    def adaptive_enabled(self) -> bool:
        return self.config.target_tpot_ms > 0.0

    @property
    def has_paused_prefill(self) -> bool:
        return self.paused_orig_output is not None and self.paused_next_layer > 0

    @property
    def has_in_flight_final(self) -> bool:
        return bool(self._in_flight_finals)

    @property
    def protected_req_ids(self) -> set[str]:
        if not self._in_flight_finals:
            return self.paused_req_ids
        out = set(self.paused_req_ids)
        for _, rids in self._in_flight_finals:
            out.update(rids)
        return out

    def next_slice(self, cur_layer: int) -> tuple[int, int]:
        for c in self.config.cuts:
            if c > cur_layer:
                return (cur_layer, c)
        return (cur_layer, self.config.num_layers)

    def _estimate_slice_ms(
        self, s: int, e: int, enc_ms_pl: float, tail_ms: float
    ) -> float:
        if enc_ms_pl <= 0.0 and tail_ms <= 0.0:
            return 0.0
        enc_layers = max(0, min(e, self._last_cut) - s)
        has_tail = e > self._last_cut
        est = 0.0
        if enc_layers > 0:
            if enc_ms_pl > 0.0:
                est += enc_layers * enc_ms_pl
            elif tail_ms > 0.0:
                tail_layers = max(1, self.config.num_layers - self._last_cut)
                est += enc_layers * (tail_ms / tail_layers)
        if has_tail:
            if tail_ms > 0.0:
                est += tail_ms
            elif enc_ms_pl > 0.0:
                tail_layers = max(1, self.config.num_layers - self._last_cut)
                est += tail_layers * enc_ms_pl
        return est

    def _choose_slice_span(
        self, start_layer: int, credit_ms: float, enc_ms_pl: float, tail_ms: float
    ) -> tuple[int, int]:
        s0, e_min = self.next_slice(start_layer)
        if enc_ms_pl <= 0.0 and tail_ms <= 0.0:
            return (s0, e_min)
        candidates = [c for c in self.config.cuts if c > e_min]
        if e_min < self.config.num_layers:
            candidates.append(self.config.num_layers)
        best_e = e_min
        limit = credit_ms * _SPAN_FIT_TOLERANCE
        for cand_e in candidates:
            if self._estimate_slice_ms(s0, cand_e, enc_ms_pl, tail_ms) <= limit:
                best_e = cand_e
            else:
                break
        return (s0, best_e)

    def record_scheduled_step(
        self, mode: LayerPDStepMode, layer_slice: tuple[int, int] | None
    ) -> None:
        self.last_scheduled_mode = mode
        self.last_scheduled_slice = layer_slice

    def observe_step_duration(
        self, mode: LayerPDStepMode, layer_slice: tuple[int, int] | None, dur_ms: float
    ) -> None:
        if dur_ms <= 0.0 or dur_ms > _MAX_VALID_STEP_MS:
            return
        if mode == LayerPDStepMode.DECODE_ONLY:
            self._ewma_decode_ms = _ewma_update(self._ewma_decode_ms, dur_ms)
            return
        if mode == LayerPDStepMode.PREFILL_SLICE:
            s, e = layer_slice if layer_slice is not None else (0, self.config.num_layers)
            if e <= s:
                return
            enc_layers = max(0, min(e, self._last_cut) - s)
            has_tail = e > self._last_cut
            if enc_layers > 0 and not has_tail:
                self._ewma_enc_ms_per_layer = _ewma_update(
                    self._ewma_enc_ms_per_layer, dur_ms / enc_layers
                )
            elif enc_layers == 0 and has_tail:
                self._ewma_tail_ms = _ewma_update(self._ewma_tail_ms, dur_ms)
            elif enc_layers > 0 and has_tail:
                if self._ewma_tail_ms > 0.0:
                    enc_part = max(0.25 * dur_ms, dur_ms - self._ewma_tail_ms)
                    self._ewma_enc_ms_per_layer = _ewma_update(
                        self._ewma_enc_ms_per_layer, enc_part / enc_layers
                    )
                else:
                    per_layer = dur_ms / (e - s)
                    self._ewma_enc_ms_per_layer = _ewma_update(
                        self._ewma_enc_ms_per_layer, per_layer
                    )
                    tail_layers = max(1, self.config.num_layers - self._last_cut)
                    self._ewma_tail_ms = per_layer * tail_layers

    def observe_decode_yield(
        self, num_decode_reqs: int, num_generated_tokens: int
    ) -> None:
        if num_decode_reqs <= 0 or num_generated_tokens <= 0:
            return
        sample = float(num_generated_tokens) / float(num_decode_reqs)
        if sample > 0.0:
            self._ewma_tok_per_step = _ewma_update(self._ewma_tok_per_step, sample)

    def count_ready_decode(self, running: Sequence[Request]) -> int:
        protected = self.protected_req_ids
        return sum(
            1
            for r in running
            if (not r.is_prefill_chunk) and (r.request_id not in protected)
        )

    def count_pending_prefill(
        self, running: Sequence[Request], waiting: Iterable[Request]
    ) -> int:
        waiting_cnt = (
            len(waiting) if isinstance(waiting, Sized) else sum(1 for _ in waiting)
        )
        protected = self.protected_req_ids
        running_prefill_cnt = sum(
            1 for r in running if r.is_prefill_chunk and (r.request_id not in protected)
        )
        paused_cnt = len(self.paused_req_ids) if self.paused_next_layer > 0 else 0
        return waiting_cnt + running_prefill_cnt + paused_cnt

    def has_ready_decode(self, running: Sequence[Request]) -> bool:
        return self.count_ready_decode(running) > 0

    def has_pending_prefill(
        self, running: Sequence[Request], waiting: Iterable[Request]
    ) -> bool:
        return self.count_pending_prefill(running, waiting) > 0

    def local_row(
        self, running: Sequence[Request], waiting: Iterable[Request]
    ) -> tuple[float, float, float, float, float, float, float]:
        return (
            float(self.count_ready_decode(running)),
            float(self.count_pending_prefill(running, waiting)),
            float(self.paused_next_layer),
            float(self._ewma_decode_ms),
            float(self._ewma_enc_ms_per_layer),
            float(self._ewma_tail_ms),
            float(self._ewma_tok_per_step),
        )

    def _on_dp_sync_static(self, global_paused: int) -> None:
        if self._last_global_mode == LayerPDStepMode.PREFILL_SLICE:
            self._slices_since_decode += 1
            if self._slices_since_decode >= self.config.prefill_slices_per_turn:
                self.next_mode = LayerPDStepMode.DECODE_ONLY
                self.next_layer_slice = None
                self._decodes_since_prefill = 0
                self._slices_since_decode = 0
            else:
                self.next_mode = LayerPDStepMode.PREFILL_SLICE
                self.next_layer_slice = self.next_slice(global_paused)
        else:
            if self._last_global_mode == LayerPDStepMode.DECODE_ONLY:
                self._decodes_since_prefill += 1
            else:
                self._decodes_since_prefill = 0
            if self._decodes_since_prefill >= self.config.decode_cadence:
                self.next_mode = LayerPDStepMode.PREFILL_SLICE
                self.next_layer_slice = self.next_slice(global_paused)
                self._slices_since_decode = 0
                self._decodes_since_prefill = 0
            else:
                self.next_mode = LayerPDStepMode.DECODE_ONLY
                self.next_layer_slice = None

    def _on_dp_sync_adaptive(
        self,
        total_decode: float,
        total_prefill: float,
        global_paused: int,
        t_dec: float,
        enc_ms_pl: float,
        tail_ms: float,
        tok_per_step: float,
    ) -> None:
        if t_dec <= 0.0:
            self.next_mode = LayerPDStepMode.DECODE_ONLY
            self.next_layer_slice = None
            self._sla_credit_ms = 0.0
            return

        t_full = self._estimate_slice_ms(0, self.config.num_layers, enc_ms_pl, tail_ms)
        t_sla = self.config.target_tpot_ms * tok_per_step
        b_sla = max(0.0, t_sla - t_dec)
        b_fair = t_dec * (total_prefill / max(total_decode, 1.0))
        b_raw = max(b_sla, b_fair)
        b_step = min(t_full, b_raw) if t_full > 0.0 else b_raw
        credit_cap = max(t_full, b_step, 1.0)

        if self._last_global_mode == LayerPDStepMode.DECODE_ONLY:
            self._sla_credit_ms = min(credit_cap, self._sla_credit_ms + b_step)
        elif self._last_global_mode == LayerPDStepMode.PREFILL_SLICE:
            if self._last_global_slice is not None:
                spent = self._estimate_slice_ms(
                    self._last_global_slice[0],
                    self._last_global_slice[1],
                    enc_ms_pl,
                    tail_ms,
                )
            else:
                spent = t_full
            if spent <= 0.0:
                self._sla_credit_ms = 0.0
            else:
                self._sla_credit_ms = max(-credit_cap, self._sla_credit_ms - spent)
        else:
            self._sla_credit_ms = 0.0

        s0, e_min = self.next_slice(global_paused)
        min_cost = self._estimate_slice_ms(s0, e_min, enc_ms_pl, tail_ms)
        if min_cost <= 0.0:
            can_prefill = self._last_global_mode == LayerPDStepMode.DECODE_ONLY
        else:
            can_prefill = self._sla_credit_ms >= min_cost

        if can_prefill:
            self.next_mode = LayerPDStepMode.PREFILL_SLICE
            self.next_layer_slice = self._choose_slice_span(
                global_paused, self._sla_credit_ms, enc_ms_pl, tail_ms
            )
        else:
            self.next_mode = LayerPDStepMode.DECODE_ONLY
            self.next_layer_slice = None

    def on_dp_sync(self, rows: Sequence[Sequence[float]], *, idle: bool) -> None:
        if idle or not rows:
            self.next_mode = LayerPDStepMode.UNRESTRICTED
            self.next_layer_slice = None
            self._last_global_mode = LayerPDStepMode.UNRESTRICTED
            self._last_global_slice = None
            self._decodes_since_prefill = 0
            self._slices_since_decode = 0
            self._sla_credit_ms = 0.0
            return

        total_decode = sum(max(0.0, float(r[0])) for r in rows)
        total_prefill = sum(max(0.0, float(r[1])) for r in rows)
        global_paused = max(int(round(r[2])) for r in rows)

        if total_decode <= 0.5:
            if global_paused > 0:
                self.next_mode = LayerPDStepMode.PREFILL_SLICE
                self.next_layer_slice = (global_paused, self.config.num_layers)
                self._last_global_mode = LayerPDStepMode.PREFILL_SLICE
                self._last_global_slice = self.next_layer_slice
            else:
                self.next_mode = LayerPDStepMode.UNRESTRICTED
                self.next_layer_slice = None
                self._last_global_mode = LayerPDStepMode.UNRESTRICTED
                self._last_global_slice = None
            self._decodes_since_prefill = 0
            self._slices_since_decode = 0
            self._sla_credit_ms = 0.0
            return

        if total_prefill <= 0.5:
            self.next_mode = LayerPDStepMode.DECODE_ONLY
            self.next_layer_slice = None
            self._last_global_mode = LayerPDStepMode.DECODE_ONLY
            self._last_global_slice = None
            self._decodes_since_prefill = 0
            self._slices_since_decode = 0
            self._sla_credit_ms = 0.0
            return

        if self.adaptive_enabled:
            t_dec = float(rows[0][3]) if len(rows[0]) > 3 else 0.0
            enc_ms_pl = float(rows[0][4]) if len(rows[0]) > 4 else 0.0
            tail_ms = float(rows[0][5]) if len(rows[0]) > 5 else 0.0
            tok_vals = [float(r[6]) for r in rows if len(r) > 6 and float(r[6]) > 0.0]
            tok_per_step = (
                sum(tok_vals) / len(tok_vals) if tok_vals else self._default_tok_per_step
            )
            self._on_dp_sync_adaptive(
                total_decode=total_decode,
                total_prefill=total_prefill,
                global_paused=global_paused,
                t_dec=t_dec,
                enc_ms_pl=enc_ms_pl,
                tail_ms=tail_ms,
                tok_per_step=tok_per_step,
            )
        else:
            self._on_dp_sync_static(global_paused)

        self._last_global_mode = self.next_mode
        self._last_global_slice = self.next_layer_slice
        if self.next_mode == LayerPDStepMode.DECODE_ONLY:
            self.total_decode_turns += 1
        elif self.next_mode == LayerPDStepMode.PREFILL_SLICE:
            self.total_prefill_slices += 1
            if (
                self.next_layer_slice is not None
                and self.next_layer_slice[0] == 0
                and self.next_layer_slice[1] >= self.config.num_layers
            ):
                self.total_full_prefill_turns += 1

    def on_new_prefill_slice_scheduled(
        self, orig_output: SchedulerOutput, layer_slice: tuple[int, int]
    ) -> None:
        s, e = layer_slice
        assert s == 0 and e < self.config.num_layers
        assert self.paused_orig_output is None
        self.paused_orig_output = orig_output
        self.paused_req_ids = set(orig_output.num_scheduled_tokens.keys())
        self.paused_next_layer = e

    def on_resume_slice_scheduled(self, layer_slice: tuple[int, int]) -> SchedulerOutput:
        from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

        assert self.paused_orig_output is not None
        s, e = layer_slice
        assert s == self.paused_next_layer, (
            f"Paused prefill layer mismatch: local={self.paused_next_layer}, slice={layer_slice}"
        )
        orig = self.paused_orig_output
        is_final = e >= self.config.num_layers
        resume_out = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=dict(orig.num_scheduled_tokens),
            total_num_scheduled_tokens=orig.total_num_scheduled_tokens,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=orig.num_spec_tokens_to_schedule,
            skip_drafts=orig.skip_drafts if is_final else True,
            prefill_layer_slice=(s, e),
            resume_paused_prefill=True,
            is_partial_prefill_slice=not is_final,
            is_final_prefill_slice=is_final,
        )
        if is_final:
            self._in_flight_finals.append((orig, set(self.paused_req_ids)))
            self.paused_orig_output = None
            self.paused_req_ids = set()
            self.paused_next_layer = 0
        else:
            self.paused_next_layer = e
        return resume_out

    def pop_final_output(self) -> SchedulerOutput:
        assert self._in_flight_finals, "No in-flight final prefill slice to settle"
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
