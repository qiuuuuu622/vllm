# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive controller for dynamic speculative decoding depth."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.v1.spec_decode.dynamic.utils import (
    build_candidate_depths,
    build_default_batch_thresholds,
    build_dynamic_sd_schedule_lookup,
    validate_and_normalize_batch_thresholds,
)

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig


class DynamicSpeculationController:
    """Selects discrete speculation depth `k in [min_k, max_k]` from active
    batch size and an EMA of recent acceptance rate with hysteresis/cooldown."""

    def __init__(
        self,
        *,
        max_k: int,
        min_k: int = 1,
        batch_thresholds: Sequence[tuple[int, int]] | None = None,
        ema_alpha: float = 0.2,
        cooldown_steps: int = 4,
        hysteresis: float = 0.05,
        candidate_depths: Sequence[int] | None = None,
        low_accept_rate: float = 0.20,
        high_accept_rate: float = 0.85,
        initial_acceptance_rate: float = 0.50,
        initial_k: int | None = None,
    ) -> None:
        if min_k < 1 or max_k < min_k:
            raise ValueError(f"Expected 1 <= min_k ({min_k}) <= max_k ({max_k}).")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}.")
        if cooldown_steps < 0 or not 0.0 <= hysteresis < 0.5:
            raise ValueError("Expected cooldown_steps >= 0 and 0 <= hysteresis < 0.5.")
        if not (0.0 <= low_accept_rate < high_accept_rate <= 1.0):
            raise ValueError("Acceptance bounds must satisfy 0 <= low < high <= 1.")
        if not 0.0 <= initial_acceptance_rate <= 1.0:
            raise ValueError("initial_acceptance_rate must be in [0, 1].")

        self.min_k = min_k
        self.max_k = max_k
        self.ema_alpha = ema_alpha
        self.cooldown_steps = cooldown_steps
        self.hysteresis = hysteresis

        if candidate_depths is None:
            self.candidate_depths = build_candidate_depths(min_k, max_k)
        else:
            depths = tuple(sorted({int(d) for d in candidate_depths}))
            if not depths or depths[0] < min_k or depths[-1] > max_k:
                raise ValueError(
                    f"candidate_depths must lie within [{min_k}, {max_k}]."
                )
            self.candidate_depths = depths

        self.batch_thresholds = (
            build_default_batch_thresholds(min_k, max_k)
            if batch_thresholds is None
            else validate_and_normalize_batch_thresholds(
                batch_thresholds, min_k=min_k, max_k=max_k
            )
        )
        n = len(self.candidate_depths)
        span = high_accept_rate - low_accept_rate
        self._boundaries = (
            tuple(low_accept_rate + (i + 0.5) * span / (n - 1) for i in range(n - 1))
            if n > 1
            else ()
        )
        self._acceptance_ema = initial_acceptance_rate
        self._current_k = (
            self._snap_depth(initial_k)
            if initial_k is not None
            else self.candidate_depths[n // 2]
        )
        self._steps_since_change = 0

    @classmethod
    def from_speculative_config(
        cls,
        speculative_config: "SpeculativeConfig",
        *,
        max_batch_size: int,
        max_k: int | None = None,
    ) -> "DynamicSpeculationController":
        resolved_max_k = (
            speculative_config.num_speculative_tokens if max_k is None else max_k
        )
        min_k = min(speculative_config.min_speculative_tokens, resolved_max_k)
        thresholds = speculative_config.dynamic_spec_batch_thresholds
        if (
            thresholds is None
            and speculative_config.num_speculative_tokens_per_batch_size is not None
        ):
            dense = build_dynamic_sd_schedule_lookup(
                speculative_config.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=max_batch_size,
                vllm_num_speculative_tokens=resolved_max_k,
            )
            extracted: list[tuple[int, int]] = []
            prev = resolved_max_k
            for bs in range(1, max_batch_size + 1):
                cap = max(min_k, min(prev, dense[bs]))
                if cap < prev:
                    extracted.append((bs, cap))
                    prev = cap
            thresholds = extracted or [(1, resolved_max_k)]
        return cls(
            max_k=resolved_max_k,
            min_k=min_k,
            batch_thresholds=thresholds,
            ema_alpha=speculative_config.dynamic_spec_ema_alpha,
            cooldown_steps=speculative_config.dynamic_spec_cooldown_steps,
            hysteresis=speculative_config.dynamic_spec_hysteresis,
        )

    @property
    def current_k(self) -> int:
        return self._current_k

    def _snap_depth(self, k: int) -> int:
        return next(
            (d for d in reversed(self.candidate_depths) if d <= k),
            self.candidate_depths[0],
        )

    def batch_cap(self, active_batch_size: int) -> int:
        cap = self.max_k
        for threshold, threshold_cap in self.batch_thresholds:
            if active_batch_size < threshold:
                break
            cap = min(cap, threshold_cap)
        return self._snap_depth(max(self.min_k, min(self.max_k, cap)))

    def observe_acceptance(
        self,
        num_accepted: int,
        num_drafted: int,
        num_trials: int | None = None,
    ) -> float:
        """Update the acceptance-rate EMA from a verified step."""
        del num_trials
        if num_drafted <= 0:
            return self._acceptance_ema
        rate = max(0.0, min(1.0, num_accepted / num_drafted))
        self._acceptance_ema = (
            self.ema_alpha * rate + (1.0 - self.ema_alpha) * self._acceptance_ema
        )
        return self._acceptance_ema

    def _rate_target_k(self) -> int:
        n = len(self.candidate_depths)
        if n == 1:
            return self.candidate_depths[0]
        cur_idx = self.candidate_depths.index(self._current_k)
        idx, ema, hyst = cur_idx, self._acceptance_ema, self.hysteresis
        while idx < n - 1 and ema >= self._boundaries[idx] + hyst:
            idx += 1
        if idx == cur_idx:
            while idx > 0 and ema <= self._boundaries[idx - 1] - hyst:
                idx -= 1
        return self.candidate_depths[idx]

    def select_num_spec_tokens(self, active_batch_size: int) -> int:
        """Compute the discrete speculation depth for the next draft step."""
        cap_k = self.batch_cap(active_batch_size)
        if self._current_k > cap_k:
            self._current_k = cap_k
            self._steps_since_change = 0
            return self._current_k
        self._steps_since_change += 1
        desired_k = min(self._rate_target_k(), cap_k)
        if desired_k != self._current_k and (
            self._steps_since_change >= self.cooldown_steps
        ):
            self._current_k = desired_k
            self._steps_since_change = 0
        return self._current_k

    def cudagraph_query_lens(
        self, max_batch_size: int, num_new_sampled_tokens: int = 1
    ) -> dict[int, int]:
        """Map each reachable decode query length to its widest batch size."""
        max_reqs_by_k = {
            depth: bs
            for bs in range(1, max_batch_size + 1)
            for depth in self.candidate_depths
            if depth <= self.batch_cap(bs)
        }
        return {
            depth + num_new_sampled_tokens: max_reqs
            for depth, max_reqs in sorted(max_reqs_by_k.items())
        }
