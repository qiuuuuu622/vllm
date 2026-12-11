# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hockney (alpha-beta) cost model for choosing collective backends.

A backend moves an `n`-byte message in `T(n) = alpha + beta * n` (Hockney,
1994): `alpha` collects the fixed costs (launch, synchronization, protocol
handshakes; LogGP's `o + L`) and `beta` is the inverse bandwidth (LogGP's
`G`). A backend that switches protocol with the message size (custom
all-reduce one-stage to two-stage, FlashInfer PCIe IPC UNSTAGED to
STAGED_RING, NCCL LL to Simple) gets one affine segment per protocol.

Two segments `a` and `b` cost the same at

    n* = (alpha_a - alpha_b) / (beta_b - beta_a)

so the cheapest backend can only change at segment boundaries and at these
crossovers. `Ranking` computes them once and orders the backends on every
interval in between, which leaves one binary search per call.

Error bound. Suppose every prediction `P_b(n)` is within a relative error
`eps` of the true cost `T_b(n)`, which calibration checks at every probe.
For the chosen backend `c = argmin P` and the optimum `o = argmin T`:

    T_c <= P_c / (1 - eps) <= P_o / (1 - eps) <= (1 + eps) / (1 - eps) * T_o

so the regret `T_c - T_o` is at most `2 * eps / (1 - eps) * T_o`, about
`2 * eps` of the optimum. A wrong choice also needs both true costs within
that margin of each other, which confines it to a narrow band around a true
crossover. A per-point lookup table has no such bound between its probes;
a fit that misses `eps` is rejected and the selector keeps the tables.
"""

import math
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

# Each segment fits two parameters; a third sample makes the residual check
# meaningful.
MIN_SAMPLES_PER_SEGMENT = 3
MAX_SEGMENTS = 3

Sample = tuple[int, float]
"""Message size in bytes and its measured latency in microseconds."""


@dataclass(frozen=True)
class Segment:
    """`alpha + beta * n` for messages of at least `start` bytes."""

    start: int
    alpha: float
    """Fixed cost in microseconds."""
    beta: float
    """Microseconds per byte."""

    def cost(self, nbytes: float) -> float:
        return self.alpha + self.beta * nbytes


@dataclass(frozen=True)
class AlphaBeta:
    """Piecewise Hockney model; each segment runs up to the next one's start."""

    segments: tuple[Segment, ...]

    def segment(self, nbytes: float) -> Segment:
        for seg in reversed(self.segments):
            if nbytes >= seg.start:
                return seg
        return self.segments[0]

    def predict(self, nbytes: float) -> float:
        return self.segment(nbytes).cost(nbytes)

    def relative_error(self, samples: Sequence[Sample]) -> float:
        """Worst relative residual over `samples`."""
        return max(abs(self.predict(n) / t - 1.0) for n, t in samples)

    def spans(self) -> Iterator[tuple[Segment, float]]:
        """Each segment with the end of its range."""
        ends = [seg.start for seg in self.segments[1:]] + [math.inf]
        yield from zip(self.segments, ends)


def crossover(a: Segment, b: Segment) -> float | None:
    """Message size at which `a` and `b` cost the same, when positive:
    `(alpha_a - alpha_b) / (beta_b - beta_a)`."""
    if a.beta == b.beta:
        return None
    nbytes = (a.alpha - b.alpha) / (b.beta - a.beta)
    return nbytes if nbytes > 0 else None


def _fit_affine(samples: Sequence[Sample]) -> tuple[float, float]:
    """Nonnegative `(alpha, beta)` minimizing the squared relative residuals
    `sum(((alpha + beta * n) / t - 1) ** 2)`."""
    scale = float(max(n for n, _ in samples))
    sxx = sxy = syy = sx = sy = 0.0
    for n, t in samples:
        x, y = 1.0 / t, n / scale / t
        sxx += x * x
        sxy += x * y
        syy += y * y
        sx += x
        sy += y
    det = sxx * syy - sxy * sxy
    alpha = beta = -1.0
    if det > 1e-12 * sxx * syy:
        alpha = (sx * syy - sy * sxy) / det
        beta = (sy * sxx - sx * sxy) / det
    if beta < 0:
        alpha, beta = sx / sxx, 0.0
    elif alpha < 0:
        alpha, beta = 0.0, sy / syy
    return alpha, beta / scale


Group = tuple[int, list[Sample]]


def _groups(points: list[Sample], breakpoints: Sequence[int]) -> list[Group]:
    """Points binned at `breakpoints`, merging bins too small to fit."""
    bins: list[Group] = [(0, [])]
    bins += [(b, []) for b in sorted(set(breakpoints)) if b > 0]
    starts = [start for start, _ in bins]
    for point in points:
        bins[bisect_right(starts, point[0]) - 1][1].append(point)
    merged: list[Group] = []
    for start, pts in bins:
        if merged and len(merged[-1][1]) < MIN_SAMPLES_PER_SEGMENT:
            merged[-1] = (merged[-1][0], merged[-1][1] + pts)
        else:
            merged.append((start, list(pts)))
    if len(merged) > 1 and len(merged[-1][1]) < MIN_SAMPLES_PER_SEGMENT:
        _, tail = merged.pop()
        merged[-1] = (merged[-1][0], merged[-1][1] + tail)
    return merged


def _model(groups: list[Group]) -> AlphaBeta:
    return AlphaBeta(tuple(Segment(start, *_fit_affine(pts)) for start, pts in groups))


def fit(
    samples: Sequence[Sample],
    breakpoints: Sequence[int] = (),
    max_error: float = 0.1,
) -> AlphaBeta | None:
    """Fit a piecewise Hockney model to measured `(bytes, microseconds)`.

    Starts with one segment per side of each protocol `breakpoint` (merging
    sides with fewer than `MIN_SAMPLES_PER_SEGMENT` samples). While some
    sample's relative residual exceeds `max_error`, splits the segment whose
    split lowers the worst residual most, up to `MAX_SEGMENTS`. Returns None
    when the residual stays above `max_error`.
    """
    points = sorted((int(n), float(t)) for n, t in samples if n > 0 and t > 0)
    if len(points) < MIN_SAMPLES_PER_SEGMENT:
        return None
    groups = _groups(points, breakpoints)
    model = _model(groups)
    error = model.relative_error(points)
    while error > max_error and len(groups) < MAX_SEGMENTS:
        best: tuple[float, list[Group], AlphaBeta] | None = None
        for k, (start, pts) in enumerate(groups):
            for i in range(MIN_SAMPLES_PER_SEGMENT, len(pts) - 2):
                split = math.ceil(math.sqrt(pts[i - 1][0] * pts[i][0]))
                trial = [*groups[:k], (start, pts[:i]), (split, pts[i:])]
                trial += groups[k + 1 :]
                trial_model = _model(trial)
                trial_error = trial_model.relative_error(points)
                if best is None or trial_error < best[0]:
                    best = (trial_error, trial, trial_model)
        if best is None or best[0] >= error:
            break
        error, groups, model = best
    return model if error <= max_error else None


@dataclass(frozen=True)
class Ranking:
    """Backends in ascending predicted cost on each interval between the
    models' segment starts and pairwise crossovers."""

    bounds: tuple[float, ...]
    """Interval starts after the first, which starts at 0."""
    orders: tuple[tuple[int, ...], ...]
    """Model indices by predicted cost, one tuple per interval."""

    @classmethod
    def build(cls, models: Sequence[AlphaBeta]) -> "Ranking":
        cuts: set[float] = set()
        for model in models:
            cuts.update(seg.start for seg in model.segments[1:])
        for i, a in enumerate(models):
            for b in models[i + 1 :]:
                for seg_a, end_a in a.spans():
                    for seg_b, end_b in b.spans():
                        n = crossover(seg_a, seg_b)
                        start = max(seg_a.start, seg_b.start)
                        if n is not None and start <= n < min(end_a, end_b):
                            cuts.add(n)
        edges = [0.0, *sorted(cuts)]
        bounds: list[float] = []
        orders: list[tuple[int, ...]] = []
        for k, lo in enumerate(edges):
            hi = edges[k + 1] if k + 1 < len(edges) else math.inf
            x = (lo + hi) / 2 if math.isfinite(hi) else 2 * lo + 1
            order = tuple(
                sorted(range(len(models)), key=lambda j: (models[j].predict(x), j))
            )
            if orders and order == orders[-1]:
                continue
            if orders:
                bounds.append(lo)
            orders.append(order)
        return cls(tuple(bounds), tuple(orders))

    def order(self, nbytes: int) -> tuple[int, ...]:
        return self.orders[bisect_right(self.bounds, nbytes)]

    def describe(self, names: Sequence[str]) -> str:
        """The cheapest backend from each message size on, for logging."""
        parts: list[str] = []
        last = None
        for k, order in enumerate(self.orders):
            if names[order[0]] != last:
                last = names[order[0]]
                start = 0.0 if k == 0 else self.bounds[k - 1]
                parts.append(f"{last} from {format_bytes(start)}")
        return ", ".join(parts)


def format_bytes(nbytes: float) -> str:
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if nbytes >= scale:
            return f"{nbytes / scale:.1f} {unit}"
    return f"{nbytes:.0f} B"
