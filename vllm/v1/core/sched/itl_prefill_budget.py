# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Closed-loop ITL-budgeted adaptive prefill cadence controller."""

from collections import deque
from typing import Literal

StepKind = Literal["none", "decode", "prefill"]

_EMA_ALPHA = 0.1
_MIN_PAYDOWN_FRAC = 0.25
_MAX_DEFER_STEPS = 8.0
_MAX_DT_CLAMP_MS = 2000.0


class PrefillItlBudgetController:
    """Adaptive token-bucket controller pacing prefills to a TPOT budget.

    Target per-step budget is ``target_tpot_ms * ema_tokens_per_step``, where
    ``ema_tokens_per_step`` tracks generated tokens per decoding request per
    step (handling both standard and speculative decoding). Prefill steps over
    budget accumulate capped ITL debt; pure-decode steps pay it down with a
    ``_MIN_PAYDOWN_FRAC`` liveness floor; fast/cached prefills add zero debt.

    Supports both direct inter-step timing (``on_step_start``/``on_step_scheduled``)
    and exact async completion tracking (``step_token`` + ``on_step_finished``).
    """

    def __init__(
        self,
        target_tpot_ms: float,
        num_spec_tokens: int = 0,
    ) -> None:
        if target_tpot_ms <= 0.0:
            raise ValueError(f"target_tpot_ms must be > 0, got {target_tpot_ms}")
        spec = max(0, int(num_spec_tokens))
        self.target_tpot_ms: float = float(target_tpot_ms)
        self.max_tokens_per_step: float = 1.0 + spec
        self.ema_tokens_per_step: float = 1.0 + 0.5 * spec if spec > 0 else 1.0
        self.debt_ms: float = 0.0
        self.last_step_ts: float | None = None
        self.last_step_kind: StepKind = "none"

        # Exact per-step completion tracking for async scheduling.
        self._pending: deque[tuple[object, float, StepKind]] = deque()
        self._last_done_ts: float | None = None
        self._uses_step_completion: bool = False
        self._last_prefill_excess_ms: float = 0.0
        self._last_decode_paydown_ms: float = 0.0

    @property
    def target_step_ms(self) -> float:
        return self.target_tpot_ms * self.ema_tokens_per_step

    def _apply_step_duration(self, kind: StepKind, dt_ms: float) -> None:
        target = self.target_step_ms
        if kind == "prefill":
            excess = max(0.0, dt_ms - target)
            self._last_prefill_excess_ms = excess
            self.debt_ms = min(self.debt_ms + excess, target * _MAX_DEFER_STEPS)
        elif kind == "decode":
            paydown = max(target * _MIN_PAYDOWN_FRAC, target - dt_ms)
            self._last_decode_paydown_ms = paydown
            self.debt_ms = max(0.0, self.debt_ms - paydown)

    def on_step_start(self, now: float, has_decoding_reqs: bool) -> bool:
        """Update debt for the last step and return whether to defer prefills."""
        if (
            not self._uses_step_completion
            and self.last_step_ts is not None
            and self.last_step_kind != "none"
            and now >= self.last_step_ts
        ):
            dt_ms = min((now - self.last_step_ts) * 1000.0, _MAX_DT_CLAMP_MS)
            self._apply_step_duration(self.last_step_kind, dt_ms)

        if not has_decoding_reqs:
            self.debt_ms = 0.0
            return False

        if not self._pending:
            return self.debt_ms > 0.0

        max_debt = self.target_step_ms * _MAX_DEFER_STEPS
        projected_debt_ms = self.debt_ms
        for _, _, pending_kind in self._pending:
            if pending_kind == "prefill":
                projected_debt_ms = min(
                    projected_debt_ms + self._last_prefill_excess_ms, max_debt
                )
            elif pending_kind == "decode":
                projected_debt_ms = max(
                    0.0, projected_debt_ms - self._last_decode_paydown_ms
                )
        return projected_debt_ms > 0.0

    def on_step_scheduled(
        self,
        now: float,
        total_scheduled_tokens: int,
        prefill_scheduled: bool,
        step_token: object | None = None,
    ) -> None:
        """Record the scheduled step's timestamp and kind."""
        self.last_step_ts = now
        if total_scheduled_tokens <= 0:
            kind: StepKind = "none"
        elif prefill_scheduled:
            kind = "prefill"
        else:
            kind = "decode"
        self.last_step_kind = kind
        if step_token is not None:
            self._uses_step_completion = True
            if kind != "none":
                self._pending.append((step_token, now, kind))

    def on_step_finished(self, now: float, step_token: object) -> None:
        """Settle exact GPU step duration when a scheduled step completes."""
        for i, (pending_token, scheduled_ts, kind) in enumerate(self._pending):
            if pending_token is step_token:
                for _ in range(i + 1):
                    self._pending.popleft()
                effective_start = (
                    scheduled_ts
                    if self._last_done_ts is None
                    else max(scheduled_ts, self._last_done_ts)
                )
                self._last_done_ts = max(now, effective_start)
                if now >= effective_start:
                    dt_ms = min((now - effective_start) * 1000.0, _MAX_DT_CLAMP_MS)
                    self._apply_step_duration(kind, dt_ms)
                return

    def on_decode_tokens_observed(
        self, num_decoding_reqs: int, total_generated_tokens: int
    ) -> None:
        """Update EWMA of generated tokens per decoding request per step."""
        if num_decoding_reqs > 0 and total_generated_tokens > 0:
            obs = min(
                max(total_generated_tokens / num_decoding_reqs, 1.0),
                self.max_tokens_per_step,
            )
            self.ema_tokens_per_step = (
                1.0 - _EMA_ALPHA
            ) * self.ema_tokens_per_step + _EMA_ALPHA * obs
