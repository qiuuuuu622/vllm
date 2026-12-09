# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-call choice among the collective backends of one process group."""

from collections.abc import Mapping, Sequence

import torch

from .backend import CollectiveBackend, CollectiveOp, Regime
from .cost_model import AlphaBeta, Ranking


class CollectiveSelector:
    """Chooses the backend of every collective call on one process group.

    `backends` come in the priority order of the tuned tables. A call whose
    `(op, regime)` has a validated cost model goes to the feasible backend
    with the lowest predicted cost. Any other call follows the tables: when
    the first feasible backend they prefer is one upstream's dispatch chain
    reaches itself, `choose` returns None and leaves the call to that chain.
    With `require_deterministic` only deterministic backends compete.
    """

    def __init__(
        self, backends: Sequence[CollectiveBackend], *, require_deterministic: bool
    ) -> None:
        self.candidates = tuple(
            b for b in backends if b.deterministic or not require_deterministic
        )
        # Past the last backend the fork runs itself, the tables are exactly
        # upstream's chain.
        forked = [i for i, b in enumerate(self.candidates) if not b.upstream]
        self._table_scan = self.candidates[: forked[-1] + 1] if forked else ()
        self._cost_rankings: dict[
            tuple[CollectiveOp, Regime],
            tuple[Ranking, tuple[CollectiveBackend, ...]],
        ] = {}

    def choose(
        self, op: CollectiveOp, inp: torch.Tensor, regime: Regime | None = None
    ) -> CollectiveBackend | None:
        """The backend to run `op` on `inp` with, or None to leave the call
        to upstream's dispatch chain."""
        if not self._table_scan and not self._cost_rankings:
            return None
        if regime is None:
            regime = Regime.of(inp)
        if ranked := self._cost_rankings.get((op, regime)):
            ranking, backends = ranked
            for k in ranking.order(inp.nbytes):
                if backends[k].feasible(op, inp, regime):
                    return backends[k]
        for backend in self._table_scan:
            if backend.feasible(op, inp, regime) and backend.preferred_by_tables(
                op, inp, regime
            ):
                return None if backend.upstream else backend
        return None

    def use_cost_model(
        self,
        op: CollectiveOp,
        regime: Regime,
        models: Mapping[str, AlphaBeta],
    ) -> str:
        """Route `(op, regime)` by predicted cost among the candidates that
        `models` covers; returns the cheapest backend per size range."""
        backends = tuple(b for b in self.candidates if b.name in models)
        ranking = Ranking.build([models[b.name] for b in backends])
        self._cost_rankings[(op, regime)] = (ranking, backends)
        return ranking.describe([b.name for b in backends])
