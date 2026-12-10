# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hockney fits, crossovers and rankings, the selection policy, and the
cached startup calibration of the all-reduce cost model."""

import math
import random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config.comm import CommConfig
from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators.collectives import calibration
from vllm.distributed.device_communicators.collectives.backend import (
    CollectiveBackend,
    CollectiveOp,
    Regime,
)
from vllm.distributed.device_communicators.collectives.cost_model import (
    AlphaBeta,
    Ranking,
    Segment,
    crossover,
    fit,
)
from vllm.distributed.device_communicators.collectives.selector import (
    CollectiveSelector,
)

AR = CollectiveOp.ALL_REDUCE
EAGER = Regime(graph=False, sm_contended=False)
GRAPH = Regime(graph=True, sm_contended=False)
KiB, MiB = 1 << 10, 1 << 20
SIZES = [4 * KiB * 4**k for k in range(8)]


def _line(alpha: float, beta: float) -> AlphaBeta:
    return AlphaBeta((Segment(0, alpha, beta),))


def _message(nbytes: int) -> SimpleNamespace:
    return SimpleNamespace(nbytes=nbytes)


class _Backend(CollectiveBackend):
    def __init__(self, name, *, max_bytes=math.inf, preferred=True, **flags):
        self.name = name
        self.deterministic = flags.get("deterministic", False)
        self.upstream = flags.get("upstream", True)
        self.max_bytes = max_bytes
        self.preferred = preferred

    def feasible(self, op, inp, regime) -> bool:
        return inp.nbytes <= self.max_bytes

    def preferred_by_tables(self, op, inp, regime) -> bool:
        return self.preferred

    def run(self, op, inp):
        return inp


def test_crossover_is_the_closed_form():
    a, b = Segment(0, 10.0, 2e-5), Segment(0, 30.0, 1e-5)
    assert crossover(a, b) == pytest.approx((10.0 - 30.0) / (1e-5 - 2e-5))
    assert crossover(a, Segment(0, 1.0, 2e-5)) is None
    assert crossover(a, Segment(0, 1.0, 1e-5)) is None


def test_fit_recovers_alpha_beta_within_the_noise():
    rng = random.Random(0)
    samples = [(n, (12.0 + 3e-6 * n) * rng.uniform(0.98, 1.02)) for n in SIZES[:6]]
    model = fit(samples)
    assert model is not None and len(model.segments) == 1
    assert model.segments[0].alpha == pytest.approx(12.0, rel=0.05)
    assert model.segments[0].beta == pytest.approx(3e-6, rel=0.05)
    assert model.relative_error(samples) <= 0.03


def _two_protocols(n: int) -> float:
    # One-shot below 256 KiB, two-shot above, as custom all-reduce on TP8.
    return 5.0 + 8e-5 * n if n < 256 * KiB else 30.0 + 1e-5 * n


@pytest.mark.parametrize("declared", [(256 * KiB,), ()])
def test_fit_segments_at_protocol_switches(declared):
    samples = [(n, _two_protocols(n)) for n in SIZES]
    model = fit(samples, declared)
    assert model is not None and len(model.segments) == 2
    low, high = model.segments
    assert (low.alpha, low.beta) == pytest.approx((5.0, 8e-5))
    assert (high.alpha, high.beta) == pytest.approx((30.0, 1e-5))
    assert 64 * KiB < high.start <= 256 * KiB


def test_fit_rejects_latency_no_hockney_model_matches():
    samples = [(n, 50.0 * (1.6 if i % 2 else 1.0)) for i, n in enumerate(SIZES)]
    assert fit(samples) is None
    assert fit(samples[:2]) is None


def test_ranking_orders_by_predicted_cost_between_crossovers():
    fast_start, bandwidth = _line(5.0, 4e-6), _line(20.0, 2e-6)
    ranking = Ranking.build([fast_start, bandwidth])
    assert ranking.bounds == pytest.approx((7.5e6,))
    assert ranking.order(MiB) == (0, 1)
    assert ranking.order(16 * MiB) == (1, 0)
    assert ranking.describe(["a", "b"]) == "a from 0 B, b from 7.2 MiB"


def test_selection_regret_stays_within_two_eps():
    """With every prediction within a relative `eps` of the true cost, the
    chosen backend costs at most (1 + eps) / (1 - eps) times the best."""
    rng = random.Random(1)
    eps = 0.1

    def skewed(alpha: float, beta: float) -> AlphaBeta:
        return _line(
            alpha * rng.uniform(1 - eps, 1 + eps), beta * rng.uniform(1 - eps, 1 + eps)
        )

    for _ in range(200):
        params = [(rng.uniform(1, 50), rng.uniform(1e-6, 1e-4)) for _ in range(3)]
        true = [_line(*p) for p in params]
        ranking = Ranking.build([skewed(*p) for p in params])
        for n in SIZES:
            chosen = ranking.order(n)[0]
            best = min(model.predict(n) for model in true)
            assert true[chosen].predict(n) <= (1 + eps) / (1 - eps) * best * (1 + 1e-9)


def test_tables_route_only_the_fork_backends():
    ipc = _Backend("ipc", max_bytes=64 * KiB)
    shy = _Backend("shy", preferred=False, upstream=False)
    ring = _Backend("ring", max_bytes=8 * MiB, upstream=False)
    nccl = _Backend("nccl")
    selector = CollectiveSelector([ipc, shy, ring, nccl], require_deterministic=False)
    # Upstream's chain routes the IPC all-reduce and NCCL itself; the tables
    # see the calls it would hand to NCCL.
    assert selector.by_tables(AR, _message(KiB), EAGER) is ring
    assert selector.by_tables(AR, _message(16 * MiB), EAGER) is None
    # Without validated models the entry hook never takes a call.
    assert selector.by_cost_model(AR, _message(KiB), EAGER) is None
    upstream_only = CollectiveSelector([ipc, nccl], require_deterministic=False)
    assert upstream_only.by_tables(AR, _message(KiB)) is None


def test_a_backend_failing_at_run_time_leaves_the_call_to_the_chain():
    class _Failing(_Backend):
        def run(self, op, inp):
            return None

    ring = _Failing("ring", upstream=False)
    selector = CollectiveSelector([ring], require_deterministic=False)
    selector.use_cost_model(AR, EAGER, {"ring": _line(1.0, 0.0)})
    message = SimpleNamespace(nbytes=MiB, is_cuda=False)
    assert selector.by_tables(AR, message) is ring
    assert selector.run_by_tables(AR, message) is None
    assert selector.by_cost_model(AR, message) is ring
    assert selector.run_by_cost_model(AR, message) is None


def test_batch_invariance_keeps_only_deterministic_backends():
    fast = _Backend("fast")
    ordered = _Backend("ordered", deterministic=True, max_bytes=MiB)
    nccl = _Backend("nccl")
    selector = CollectiveSelector([fast, ordered, nccl], require_deterministic=True)
    assert selector.candidates == (ordered,)
    selector.use_cost_model(
        AR, EAGER, {"fast": _line(1.0, 0.0), "ordered": _line(5.0, 1e-6)}
    )
    assert selector.by_cost_model(AR, _message(KiB), EAGER) is ordered
    assert selector.by_cost_model(AR, _message(2 * MiB), EAGER) is None


def test_cost_model_routes_only_its_regime():
    small = _Backend("small", max_bytes=8 * MiB)
    nccl = _Backend("nccl")
    selector = CollectiveSelector([nccl, small], require_deterministic=False)
    summary = selector.use_cost_model(
        AR, EAGER, {"small": _line(5.0, 4e-6), "nccl": _line(20.0, 2e-6)}
    )
    assert summary == "small from 0 B, nccl from 7.2 MiB"
    assert selector.by_cost_model(AR, _message(MiB), EAGER) is small
    assert selector.by_cost_model(AR, _message(16 * MiB), EAGER) is nccl
    # Uncalibrated regimes keep the tables, here upstream's chain.
    assert selector.by_cost_model(AR, _message(MiB), GRAPH) is None


def test_plan_probes_log_spaced_with_three_per_protocol_segment():
    rows = list(range(1, 4097))
    picks = calibration.plan_probes(rows, ())
    assert len(picks) == 6 and picks[0] == 1 and picks[-1] == 4096
    assert all(b / a > 3 for a, b in zip(picks, picks[1:]))
    split = calibration.plan_probes(rows, (32,))
    assert sum(r < 32 for r in split) >= 3 and sum(r >= 32 for r in split) >= 3


def test_fingerprint_covers_the_nccl_settings(monkeypatch):
    props = SimpleNamespace(
        name="RTX PRO 6000",
        major=12,
        minor=0,
        pci_domain_id=0,
        pci_bus_id=0x41,
        pci_device_id=0,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: props)

    def _gather(out, value, _group):
        out[:] = [value] * len(out)

    monkeypatch.setattr(calibration.dist, "all_gather_object", _gather)
    comm = SimpleNamespace(
        device="cuda:0",
        world_size=2,
        cpu_group=None,
        pynccl_comm=SimpleNamespace(nccl_version=23103),
    )
    monkeypatch.setenv("NCCL_ALGO", "Ring")
    monkeypatch.setenv("NCCL_DEBUG", "INFO")
    key = calibration.fingerprint(comm)
    assert key["nccl_env"]["NCCL_ALGO"] == "Ring"
    assert "NCCL_DEBUG" not in key["nccl_env"]
    assert key["topology"] == ["0/0000:41:00", "0/0000:41:00"]
    assert key["nccl_version"] == 23103
    monkeypatch.setenv("NCCL_PROTO", "LL,Simple")
    assert calibration.fingerprint(comm) != key


class _Timed(_Backend):
    """Latency `alpha + beta * nbytes` microseconds, as the fake clock reads."""

    def __init__(self, name, alpha, beta, clock, max_bytes=math.inf):
        super().__init__(name, max_bytes=max_bytes)
        self.alpha, self.beta, self.clock = alpha, beta, clock

    def run(self, op, inp):
        self.clock.append(self.alpha + self.beta * inp.nbytes)
        return inp


def _calibrate(monkeypatch, tmp_path, selector, timer):
    comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    comm.__dict__.update(
        collectives=selector, device=torch.device("cpu"), unique_name="tp:0"
    )
    group = SimpleNamespace(
        world_size=2,
        device_communicator=comm,
        rank_in_group=0,
        cpu_group=None,
        ranks=[0, 1],
    )
    monkeypatch.setattr(calibration, "get_tp_group", lambda: group)
    monkeypatch.setattr(calibration, "fingerprint", lambda _comm: {"gpu": "fake"})
    monkeypatch.setattr(calibration, "time_cuda_op", timer)
    monkeypatch.setattr(calibration, "graph_timer", lambda _group: timer)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            comm_config=CommConfig(all_reduce_selection="cost_model"),
            model_config=SimpleNamespace(
                get_hidden_size=lambda: 64, dtype=torch.bfloat16
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=1 << 16),
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
            ),
        )
    )
    calibration.calibrate_all_reduce(worker)


def test_calibration_routes_by_the_measured_crossover_and_caches(monkeypatch, tmp_path):
    clock: list[float] = []
    ipc = _Timed("ipc", 4.0, 2e-5, clock, max_bytes=4 * MiB)
    nccl = _Timed("nccl", 30.0, 1e-5, clock)
    selector = CollectiveSelector([ipc, nccl], require_deterministic=False)

    def timer(fn, _device):
        fn()
        return clock.pop()

    _calibrate(monkeypatch, tmp_path, selector, timer)
    # Measured crossover: (4 - 30) / (1e-5 - 2e-5) = 2.6 MB.
    for regime in (GRAPH, EAGER):
        assert selector.by_cost_model(AR, _message(2 * MiB), regime) is ipc
        assert selector.by_cost_model(AR, _message(3 * MiB), regime) is nccl

    cached = CollectiveSelector([ipc, nccl], require_deterministic=False)
    _calibrate(monkeypatch, tmp_path, cached, Mock(side_effect=AssertionError))
    assert cached.by_cost_model(AR, _message(3 * MiB), EAGER) is nccl


def test_calibration_refuses_to_time_a_backend_that_fell_back(monkeypatch, tmp_path):
    """A backend whose run falls back to NCCL ran nothing: timing it would
    model it as free."""

    class _Failing(_Backend):
        def run(self, op, inp):
            return None

    selector = CollectiveSelector(
        [_Failing("ring", upstream=False)], require_deterministic=False
    )

    def timer(fn, _device):
        fn()
        return 1.0

    with pytest.raises(RuntimeError, match="ring failed a calibration probe"):
        _calibrate(monkeypatch, tmp_path, selector, timer)


def test_calibration_keeps_the_tables_when_a_fit_misses(monkeypatch, tmp_path):
    clock: list[float] = []
    nccl = _Timed("nccl", 30.0, 1e-5, clock)
    shy = _Backend("shy", preferred=False, upstream=False)
    selector = CollectiveSelector([shy, nccl], require_deterministic=False)
    jitter = iter([1.0, 3.0] * 64)

    def timer(fn, _device):
        fn()
        return clock.pop() * next(jitter) if clock else 1.0

    _calibrate(monkeypatch, tmp_path, selector, timer)
    # A model would send this to `shy`, whose constant timing fits exactly.
    assert selector.by_cost_model(AR, _message(KiB), EAGER) is None
    assert selector.by_tables(AR, _message(KiB), EAGER) is None


def test_comm_config_never_enters_the_compile_hash():
    assert CommConfig().compile_factors() == {}
    assert (
        CommConfig(
            all_reduce_selection="cost_model", lossy_all_reduce=True
        ).compile_factors()
        == {}
    )
    with pytest.raises(ValueError):
        CommConfig(all_reduce_selection="fastest")  # type: ignore[arg-type]
