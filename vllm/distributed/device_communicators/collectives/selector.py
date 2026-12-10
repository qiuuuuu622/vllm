# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-call choice among the collective backends of one process group."""

from collections.abc import Mapping, Sequence

import torch

from .backend import CollectiveBackend, CollectiveOp, Regime
from .cost_model import AlphaBeta, Ranking


class CollectiveSelector:
    """Chooses collective backends for one process group alongside
    upstream's dispatch chain.

    The communicator consults it at two points of that chain. At the entry, a
    call whose `(op, regime)` has a validated cost model runs on the feasible
    backend with the lowest predicted cost. Any other call follows upstream's
    chain, which routes upstream's backends by its own tables; where that
    chain would hand the call to NCCL, the fork's own backends
    (`upstream=False`) take it by theirs, in registration order. Upstream's
    predicates thus run once per call, in upstream's order. With
    `require_deterministic` only deterministic backends compete.
    """

    def __init__(
        self, backends: Sequence[CollectiveBackend], *, require_deterministic: bool
    ) -> None:
        self.candidates = tuple(
            b for b in backends if b.deterministic or not require_deterministic
        )
        self._forked = tuple(b for b in self.candidates if not b.upstream)
        self._cost_rankings: dict[
            tuple[CollectiveOp, Regime],
            tuple[Ranking, tuple[CollectiveBackend, ...]],
        ] = {}

    def by_cost_model(
        self, op: CollectiveOp, inp: torch.Tensor, regime: Regime | None = None
    ) -> CollectiveBackend | None:
        """The feasible backend predicted cheapest for `inp`, or None where no
        validated cost model covers the call."""
        if not self._cost_rankings:
            return None
        if regime is None:
            regime = Regime.of(inp)
        ranked = self._cost_rankings.get((op, regime))
        if ranked is None:
            return None
        ranking, backends = ranked
        for k in ranking.order(inp.nbytes):
            if backends[k].feasible(op, inp, regime):
                return backends[k]
        return None

    def by_tables(
        self, op: CollectiveOp, inp: torch.Tensor, regime: Regime | None = None
    ) -> CollectiveBackend | None:
        """The first of the fork's backends whose tables take `inp`, or None
        to leave it to NCCL."""
        if not self._forked:
            return None
        if regime is None:
            regime = Regime.of(inp)
        for backend in self._forked:
            if backend.feasible(op, inp, regime) and backend.preferred_by_tables(
                op, inp, regime
            ):
                return backend
        return None

    def run_by_cost_model(
        self, op: CollectiveOp, inp: torch.Tensor
    ) -> torch.Tensor | None:
        """Run `op` where the cost model routes it; None leaves the call to
        upstream's chain."""
        backend = self.by_cost_model(op, inp)
        return None if backend is None else backend.run(op, inp)

    def run_by_tables(self, op: CollectiveOp, inp: torch.Tensor) -> torch.Tensor | None:
        """Run `op` on the fork's backend the tables route it to; None leaves
        the call to NCCL."""
        backend = self.by_tables(op, inp)
        return None if backend is None else backend.run(op, inp)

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
