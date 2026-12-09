# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-call choice among the collective backends of one process group."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager

import torch

from .backend import CollectiveBackend, CollectiveOp, Regime
from .cost_model import AlphaBeta, Ranking


class CollectiveSelector:
    """Chooses the backend of every collective call on one process group.

    `backends` come in the priority order of the tuned tables. A call whose
    `(op, regime)` has a validated cost model goes to the feasible backend
    with the lowest predicted cost; any other call goes to the first feasible
    backend the tables prefer. Lossy backends compete only with
    `allow_lossy`; with `require_deterministic` only deterministic ones do.
    `fallback` (NCCL, or `torch.distributed` without it) takes every call no
    candidate accepts, whatever the policy.
    """

    def __init__(
        self,
        backends: Sequence[CollectiveBackend],
        fallback: CollectiveBackend,
        *,
        allow_lossy: bool,
        require_deterministic: bool,
    ) -> None:
        self.backends = tuple(backends)
        self.fallback = fallback
        self.candidates = tuple(
            b
            for b in self.backends
            if (allow_lossy or not b.lossy)
            and (b.deterministic or not require_deterministic)
        )
        self._cost_rankings: dict[
            tuple[CollectiveOp, Regime],
            tuple[Ranking, tuple[CollectiveBackend, ...]],
        ] = {}

    def choose(
        self, op: CollectiveOp, inp: torch.Tensor, regime: Regime | None = None
    ) -> CollectiveBackend:
        if regime is None:
            regime = Regime.of(inp)
        ranked = self._cost_rankings.get((op, regime))
        if ranked is None:
            for backend in self.candidates:
                if backend.feasible(op, inp, regime) and backend.preferred_by_tables(
                    op, inp, regime
                ):
                    return backend
            return self.fallback
        ranking, backends = ranked
        for k in ranking.order(inp.nbytes):
            if backends[k].feasible(op, inp, regime):
                return backends[k]
        return self.fallback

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

    @contextmanager
    def capture(self) -> Generator[None, None, None]:
        with ExitStack() as stack:
            for backend in self.backends:
                stack.enter_context(backend.capture())
            yield

    def suspend(self) -> None:
        for backend in self.backends:
            backend.suspend()

    def resume(self) -> None:
        for backend in self.backends:
            backend.resume()

    def destroy(self) -> None:
        """Release the backends' resources and drop the backends."""
        for backend in self.backends:
            backend.destroy()
        self.backends = self.candidates = ()
        self._cost_rankings.clear()
