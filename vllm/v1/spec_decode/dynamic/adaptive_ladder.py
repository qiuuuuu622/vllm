# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPOT-optimal adaptive speculative depth controller over a CG-captured ladder.

Selects discrete depth ``K`` strictly within the CUDA-Graph-captured set for the
current batch size ``B`` by minimizing predicted TPOT:

    TPOT_hat(B, K | p) = T_step(B, K) / E[acc(K | p)],

with geometric ``E[acc(K | p)] = (1 - p^(K+1)) / (1 - p)`` fitted online via the
K-invariant truncated-geometric MLE ``p_step = sum_i a_i / sum_i min(a_i+1, K_i)``
(zero GPU syncs; CPU-side counters from the prior step) and piecewise-linear
``T_step(B, K)`` calibrated to SM120 Pure-TP8 DeepSeek-V4.1-Flash DSpark.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from vllm.v1.spec_decode.dynamic.utils import (
    build_dynamic_sd_schedule_lookup,
    get_dynamic_sd_cudagraph_query_lens,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# SM120 Pure-TP8 DeepSeek-V4.1-Flash DSpark (narrow_dflash_draft_block=True).
DEFAULT_BASE_MS = 12.0
DEFAULT_REQ_MS = 0.24
DEFAULT_TOK_MS = 0.042
DEFAULT_KNEE_MS = 0.090
DEFAULT_KNEE_TOKENS = 136

_COST_FLOAT_KEYS = frozenset({"base_ms", "req_ms", "tok_ms", "knee_ms"})
_COST_INT_KEYS = frozenset({"knee_tokens"})
_CTRL_FLOAT_KEYS = frozenset(
    {"ema_alpha", "shrink_margin", "expand_margin", "margin", "initial_p"}
)
_CTRL_INT_KEYS = frozenset({"dwell_steps", "min_k"})
_ALL_CONFIG_KEYS = (
    _COST_FLOAT_KEYS | _COST_INT_KEYS | _CTRL_FLOAT_KEYS | _CTRL_INT_KEYS
)


@dataclass(frozen=True)
class AdaptiveSpecCostModel:
    """Convex piecewise-linear decode step latency and geometric acceptance model."""

    base_ms: float = DEFAULT_BASE_MS
    req_ms: float = DEFAULT_REQ_MS
    tok_ms: float = DEFAULT_TOK_MS
    knee_ms: float = DEFAULT_KNEE_MS
    knee_tokens: int = DEFAULT_KNEE_TOKENS

    def __post_init__(self) -> None:
        if self.base_ms <= 0.0:
            raise ValueError(f"base_ms must be > 0, got {self.base_ms}.")
        if self.req_ms < 0.0 or self.tok_ms < 0.0 or self.knee_ms < 0.0:
            raise ValueError(
                "req_ms, tok_ms, and knee_ms must be >= 0, got "
                f"({self.req_ms}, {self.tok_ms}, {self.knee_ms})."
            )
        if self.knee_tokens < 0:
            raise ValueError(f"knee_tokens must be >= 0, got {self.knee_tokens}.")

    def step_ms(self, batch_size: int, k: int) -> float:
        m = batch_size * (k + 1)
        excess = m - self.knee_tokens
        return (
            self.base_ms
            + self.req_ms * batch_size
            + self.tok_ms * m
            + (self.knee_ms * excess if excess > 0 else 0.0)
        )

    @staticmethod
    def expected_tokens(k: int, p: float) -> float:
        if k <= 0:
            return 1.0
        pc = 0.0 if p <= 0.0 else (1.0 if p >= 1.0 else p)
        if 1.0 - pc < 1e-6:
            return float(k + 1)
        return (1.0 - pc ** (k + 1)) / (1.0 - pc)

    def expected_tpot(self, batch_size: int, k: int, p: float) -> float:
        return self.step_ms(batch_size, k) / self.expected_tokens(k, p)


@dataclass(frozen=True)
class AdaptiveSpecLadderConfig:
    """Hyperparameters for :class:`AdaptiveSpecLadderController`."""

    ema_alpha: float = 0.15
    dwell_steps: int = 5
    shrink_margin: float = 0.02
    expand_margin: float = 0.005
    initial_p: float = 0.75
    min_k: int = 1
    cost_model: AdaptiveSpecCostModel = field(default_factory=AdaptiveSpecCostModel)

    def __post_init__(self) -> None:
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}.")
        if self.dwell_steps < 0:
            raise ValueError(f"dwell_steps must be >= 0, got {self.dwell_steps}.")
        if not 0.0 <= self.shrink_margin < 1.0:
            raise ValueError(
                f"shrink_margin must be in [0, 1), got {self.shrink_margin}."
            )
        if not 0.0 <= self.expand_margin < 1.0:
            raise ValueError(
                f"expand_margin must be in [0, 1), got {self.expand_margin}."
            )
        if not 0.0 <= self.initial_p <= 1.0:
            raise ValueError(f"initial_p must be in [0, 1], got {self.initial_p}.")
        if self.min_k < 1:
            raise ValueError(f"min_k must be >= 1, got {self.min_k}.")


def parse_adaptive_spec_config(raw: str) -> AdaptiveSpecLadderConfig:
    """Parse ``VLLM_D23_ADAPTIVE_SPEC_CONFIG`` from ``key=val,...`` or JSON."""
    text = raw.strip()
    if not text:
        return AdaptiveSpecLadderConfig()

    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("VLLM_D23_ADAPTIVE_SPEC_CONFIG JSON must be an object.")
        items: dict[str, Any] = parsed
    else:
        items = {}
        for part in text.split(","):
            entry = part.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(
                    f"Invalid VLLM_D23_ADAPTIVE_SPEC_CONFIG entry {entry!r}; "
                    "expected key=value."
                )
            key, val = entry.split("=", 1)
            items[key.strip()] = val.strip()

    unknown = sorted(set(items) - _ALL_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown VLLM_D23_ADAPTIVE_SPEC_CONFIG keys: {unknown}. "
            f"Supported keys: {sorted(_ALL_CONFIG_KEYS)}."
        )

    cost_kw: dict[str, Any] = {}
    ctrl_kw: dict[str, Any] = {}
    for key, val in items.items():
        if key in _COST_FLOAT_KEYS:
            cost_kw[key] = float(val)
        elif key in _COST_INT_KEYS:
            cost_kw[key] = int(val)
        elif key == "margin":
            m = float(val)
            ctrl_kw.setdefault("shrink_margin", m)
            ctrl_kw.setdefault("expand_margin", m)
        elif key in _CTRL_FLOAT_KEYS:
            ctrl_kw[key] = float(val)
        else:
            ctrl_kw[key] = int(val)

    return replace(
        AdaptiveSpecLadderConfig(),
        cost_model=replace(AdaptiveSpecCostModel(), **cost_kw),
        **ctrl_kw,
    )


def _invert_geometric_rate(accept_rate: float, k: int) -> float:
    """Invert ``(p / k) * (1 - p^k) / (1 - p) = accept_rate`` for ``p in [0, 1]``."""
    if accept_rate <= 0.0:
        return 0.0
    if accept_rate >= 1.0 or k <= 1:
        return max(0.0, min(1.0, accept_rate))
    target = accept_rate * k
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if mid * (1.0 - mid**k) / (1.0 - mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _resolve_cg_max_reqs_by_k(
    query_lens: dict[int, int],
    *,
    max_batch_size: int,
    num_new_sampled_tokens: int,
    max_decode_tokens: int | None,
) -> dict[int, int]:
    """Intersect ``query_lens`` with ``max_decode_tokens // q`` to match CG capture."""
    out: dict[int, int] = {}
    for q, max_reqs in query_lens.items():
        k = q - num_new_sampled_tokens
        if k < 1:
            continue
        limit = min(max_reqs, max_batch_size)
        if max_decode_tokens is not None and max_decode_tokens > 0 and q > 0:
            limit = min(limit, max_decode_tokens // q)
        if limit >= 1:
            out[k] = limit
    return out


class AdaptiveSpecLadderController:
    """CG-safe, TPOT-optimal online depth controller over a static ladder."""

    def __init__(
        self,
        *,
        max_reqs_by_k: dict[int, int],
        static_lookup: list[int],
        max_batch_size: int,
        config: AdaptiveSpecLadderConfig | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}.")
        if len(static_lookup) <= max_batch_size:
            raise ValueError("static_lookup must be 1-indexed through max_batch_size.")

        self.config = config or AdaptiveSpecLadderConfig()
        self.cost_model = self.config.cost_model
        self.max_batch_size = max_batch_size
        self.static_lookup = static_lookup
        self.max_reqs_by_k: dict[int, int] = {
            int(k): min(int(max_reqs), max_batch_size)
            for k, max_reqs in sorted(max_reqs_by_k.items())
            if int(k) >= 1 and int(max_reqs) >= 1
        }
        self.candidate_depths: tuple[int, ...] = tuple(self.max_reqs_by_k.keys())

        # Precompute 1-indexed CG-safe allowed depths for O(1) hot-path lookup.
        min_k = self.config.min_k
        allowed: list[tuple[int, ...]] = [()] * (max_batch_size + 1)
        for bs in range(1, max_batch_size + 1):
            cg_valid = tuple(k for k, mb in self.max_reqs_by_k.items() if bs <= mb)
            bounded = tuple(k for k in cg_valid if k >= min_k)
            allowed[bs] = bounded if bounded else cg_valid
        self._allowed_by_batch = allowed

        self._p_ema: float = self.config.initial_p
        self._current_k: int = (
            self.candidate_depths[-1] if self.candidate_depths else static_lookup[1]
        )
        self._steps_since_change: int = 0
        self._pending_dir: int = 0
        self._pending_streak: int = 0
        self._num_observations: int = 0
        self._num_transitions: int = 0

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        *,
        max_batch_size: int,
        max_k: int,
        num_new_sampled_tokens: int = 1,
        config: AdaptiveSpecLadderConfig | None = None,
    ) -> AdaptiveSpecLadderController:
        """Build using exact CUDA Graph query-length bounds from ``vllm_config``."""
        spec_cfg = vllm_config.speculative_config
        assert spec_cfg is not None
        assert spec_cfg.num_speculative_tokens_per_batch_size is not None

        dense = build_dynamic_sd_schedule_lookup(
            spec_cfg.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=max_batch_size,
            vllm_num_speculative_tokens=max_k,
        )
        query_lens = get_dynamic_sd_cudagraph_query_lens(
            spec_cfg,
            max_batch_size=max_batch_size,
            max_k=max_k,
            num_new_sampled_tokens=num_new_sampled_tokens,
        )
        comp_cfg = getattr(vllm_config, "compilation_config", None)
        max_decode_tokens: int | None = None
        if comp_cfg is not None:
            recorded = getattr(comp_cfg, "max_cudagraph_capture_size", None)
            explicit = getattr(comp_cfg, "max_decode_cudagraph_capture_tokens", None)
            if recorded and explicit:
                max_decode_tokens = min(int(recorded), int(explicit))
            elif recorded or explicit:
                max_decode_tokens = int(recorded or explicit)

        max_reqs_by_k = _resolve_cg_max_reqs_by_k(
            query_lens,
            max_batch_size=max_batch_size,
            num_new_sampled_tokens=num_new_sampled_tokens,
            max_decode_tokens=max_decode_tokens,
        )
        resolved_cfg = config or AdaptiveSpecLadderConfig()
        spec_min_k = getattr(spec_cfg, "min_speculative_tokens", 1)
        if config is None and spec_min_k > resolved_cfg.min_k:
            resolved_cfg = replace(resolved_cfg, min_k=min(spec_min_k, max_k))

        return cls(
            max_reqs_by_k=max_reqs_by_k,
            static_lookup=dense,
            max_batch_size=max_batch_size,
            config=resolved_cfg,
        )

    @property
    def current_k(self) -> int:
        return self._current_k

    @property
    def acceptance_p_ema(self) -> float:
        return self._p_ema

    @property
    def num_transitions(self) -> int:
        return self._num_transitions

    def allowed_depths(self, active_batch_size: int) -> tuple[int, ...]:
        return self._allowed_by_batch[max(1, min(active_batch_size, self.max_batch_size))]

    def observe_acceptance(
        self,
        num_accepted: int,
        num_drafted: int,
        num_trials: int | None = None,
    ) -> float:
        """Update K-invariant acceptance EMA from CPU-side step counters."""
        if num_trials is not None and num_trials > 0:
            p_step = max(0.0, min(1.0, num_accepted / num_trials))
        elif num_drafted > 0:
            raw_rate = max(0.0, min(1.0, num_accepted / num_drafted))
            p_step = _invert_geometric_rate(raw_rate, max(1, self._current_k))
        else:
            return self._p_ema

        alpha = self.config.ema_alpha
        self._p_ema = alpha * p_step + (1.0 - alpha) * self._p_ema
        self._num_observations += 1
        return self._p_ema

    def _pick_best_k(self, batch_size: int, allowed: tuple[int, ...]) -> tuple[int, float]:
        best_k = allowed[0]
        best_tpot = self.cost_model.expected_tpot(batch_size, best_k, self._p_ema)
        for k in allowed[1:]:
            tpot = self.cost_model.expected_tpot(batch_size, k, self._p_ema)
            if tpot <= best_tpot:
                best_tpot = tpot
                best_k = k
        return best_k, best_tpot

    def _commit(self, new_k: int) -> int:
        if new_k != self._current_k:
            self._current_k = new_k
            self._num_transitions += 1
        self._steps_since_change = 0
        self._pending_dir = 0
        self._pending_streak = 0
        return self._current_k

    def select_num_spec_tokens(self, active_batch_size: int) -> int:
        """Select CG-safe optimal ``K`` for the next draft step."""
        if active_batch_size <= 0:
            return self._current_k

        bs = min(active_batch_size, self.max_batch_size)
        allowed = self._allowed_by_batch[bs]
        if not allowed:
            return self._commit(self.static_lookup[bs]) if self.static_lookup[bs] != self._current_k else self._current_k

        # Hard CG invariant: clamp immediately if current_k is not captured for B.
        if self._current_k not in allowed:
            best_k, _ = self._pick_best_k(bs, allowed)
            return self._commit(best_k)

        self._steps_since_change += 1
        if len(allowed) == 1:
            self._pending_dir = 0
            self._pending_streak = 0
            return self._current_k

        best_k, best_tpot = self._pick_best_k(bs, allowed)
        if best_k == self._current_k:
            self._pending_dir = 0
            self._pending_streak = 0
            return self._current_k

        cur_tpot = self.cost_model.expected_tpot(bs, self._current_k, self._p_ema)
        rel_gain = (cur_tpot - best_tpot) / cur_tpot if cur_tpot > 0.0 else 0.0
        direction = -1 if best_k < self._current_k else 1
        req_margin = (
            self.config.shrink_margin if direction < 0 else self.config.expand_margin
        )
        if rel_gain < req_margin:
            self._pending_dir = 0
            self._pending_streak = 0
            return self._current_k

        if direction == self._pending_dir:
            self._pending_streak += 1
        else:
            self._pending_dir = direction
            self._pending_streak = 1

        if self.config.dwell_steps == 0:
            confirm = 1
        elif direction < 0:
            # Faster escape from large-gain congestion/low-acc regimes.
            confirm = (
                1
                if rel_gain >= 2.0 * self.config.shrink_margin
                else min(self.config.dwell_steps, 2)
            )
        else:
            confirm = min(self.config.dwell_steps, 3)
        if (
            self._steps_since_change >= self.config.dwell_steps
            and self._pending_streak >= confirm
        ):
            return self._commit(best_k)
        return self._current_k
