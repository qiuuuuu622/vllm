# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for D24 (#15) DP-aware prefill chunk pacing, residual_sjf
adaptive aged-lane escalation, and single-chunk RDMA pipeline env gates.

Designed to run both in full vLLM pytest environments and in lightweight
pure-Python environments (without torch/CUDA installed).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import types
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_direct(mod_name: str, rel_path: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_dpp() -> Any:
    try:
        from vllm.v1.core.sched import dp_prefill_pace

        return dp_prefill_pace
    except ModuleNotFoundError:
        return _load_direct("_dp_prefill_pace", "vllm/v1/core/sched/dp_prefill_pace.py")


class _FallbackRequestStatus(Enum):
    WAITING = 0
    WAITING_FOR_FSM = 1
    WAITING_FOR_REMOTE_KVS = 2
    WAITING_FOR_STREAMING_REQ = 3
    RUNNING = 4
    PREEMPTED = 5


class _FallbackPauseState(Enum):
    UNPAUSED = 0
    PAUSED_NEW = 1
    PAUSED_ALL = 2


def _import_rsjf() -> tuple[Any, Any]:
    try:
        from vllm.v1.core.sched import residual_sjf
        from vllm.v1.request import RequestStatus

        return residual_sjf, RequestStatus
    except ModuleNotFoundError:
        # Lightweight pure-Python stub for vllm.v1.request so residual_sjf
        # executes verbatim without requiring torch.
        if "vllm.v1.request" not in sys.modules:
            for pkg in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
                if pkg not in sys.modules:
                    m = types.ModuleType(pkg)
                    m.__path__ = [str(_REPO_ROOT / pkg.replace(".", "/"))]
                    sys.modules[pkg] = m
            req_mod = types.ModuleType("vllm.v1.request")
            req_mod.Request = object  # type: ignore[attr-defined]
            req_mod.RequestStatus = _FallbackRequestStatus  # type: ignore[attr-defined]
            sys.modules["vllm.v1.request"] = req_mod
            iface_mod = types.ModuleType("vllm.v1.core.sched.interface")
            iface_mod.PauseState = _FallbackPauseState  # type: ignore[attr-defined]
            sys.modules["vllm.v1.core.sched.interface"] = iface_mod
        rsjf = _load_direct("_residual_sjf", "vllm/v1/core/sched/residual_sjf.py")
        return rsjf, sys.modules["vllm.v1.request"].RequestStatus


dpp = _import_dpp()
rsjf, RequestStatus = _import_rsjf()
PauseState: Any
try:
    from vllm.v1.core.sched.interface import PauseState as _ImportedPauseState

    PauseState = _ImportedPauseState
except ModuleNotFoundError:
    _iface_mod = sys.modules.get("vllm.v1.core.sched.interface")
    PauseState = (
        _iface_mod.PauseState if _iface_mod is not None else _FallbackPauseState
    )


def _row(
    ready_tokens: float = 0.0,
    pending_loads: float = 0.0,
    has_decodes: float = 0.0,
) -> Any:
    return dpp._PaceRankRow(ready_tokens, pending_loads, has_decodes)


# ---------------------------------------------------------------------------
# 1. DPPrefillPaceConfig & parsing
# ---------------------------------------------------------------------------


def test_pace_config_parsing_and_validation():
    default = dpp.parse_dp_prefill_pace_config("")
    assert default == dpp.DPPrefillPaceConfig()

    kv = dpp.parse_dp_prefill_pace_config(
        "min_tokens=1024, align_tokens=1024, skew_ratio=1.25, "
        "saturate_ratio=0.8, solo_escalate_steps=3, load_wait_tokens=1024"
    )
    assert kv.min_tokens == 1024
    assert kv.align_tokens == 1024
    assert kv.skew_ratio == pytest.approx(1.25)
    assert kv.saturate_ratio == pytest.approx(0.8)
    assert kv.solo_escalate_steps == 3
    assert kv.load_wait_tokens == 1024

    js = dpp.parse_dp_prefill_pace_config('{"min_tokens": 2048, "skew_ratio": 1.5}')
    assert js.min_tokens == 2048 and js.skew_ratio == pytest.approx(1.5)

    with pytest.raises(ValueError, match="Unknown"):
        dpp.parse_dp_prefill_pace_config("bogus=1")
    with pytest.raises(ValueError, match="expected key=value"):
        dpp.parse_dp_prefill_pace_config("min_tokens")
    with pytest.raises(ValueError, match="JSON must be an object"):
        dpp.parse_dp_prefill_pace_config("[1, 2]")
    with pytest.raises(ValueError, match="skew_ratio"):
        dpp.DPPrefillPaceConfig(skew_ratio=0.0)
    with pytest.raises(ValueError, match="saturate_ratio"):
        dpp.DPPrefillPaceConfig(saturate_ratio=1.5)


# ---------------------------------------------------------------------------
# 2. DPPrefillPacePolicy core scenarios (SM120 DP4+EP4)
# ---------------------------------------------------------------------------


def test_pace_solo_straggler_and_c1_escalation():
    """Solo straggler [0, 8192, 0, 0] is paced to 2048 (4x skew cut) for the
    first solo_escalate_steps, then escalates 2048->4096->uncapped so pure C=1
    single-user prompts do not pay permanent chunk overhead."""
    policy = dpp.DPPrefillPacePolicy(max_budget=8192, chunk_unit=2048)
    rows = [_row(0), _row(8192), _row(0), _row(0)]

    cap1, r1 = policy.update(rows, dp_rank=1)
    assert cap1 == 2048 and r1 == "peer_idle"

    cap2, r2 = policy.update(rows, dp_rank=1)
    assert cap2 == 2048 and r2 == "peer_idle"

    # Step 3 (> solo_escalate_steps=2): escalates to 4096.
    cap3, r3 = policy.update(rows, dp_rank=1)
    assert cap3 == 4096 and r3 == "solo_escalate"

    # Step 4: escalates to 8192 -> uncapped.
    cap4, r4 = policy.update(rows, dp_rank=1)
    assert cap4 is None and r4 == "uncapped"

    # Peer wakes up -> solo counter resets immediately.
    cap5, r5 = policy.update([_row(512), _row(8192), _row(0), _row(0)], dp_rank=1)
    assert cap5 == 2048 and r5 == "peer_skew"
    assert policy._solo_steps == 0


def test_pace_peer_async_kv_load_suppresses_solo_escalation():
    """When an idle peer has an in-flight SimpleCPUOffload H2D KV load,
    keep fast load_wait_tokens steps without escalating so the peer joins
    on the very next step."""
    cfg = dpp.DPPrefillPaceConfig(load_wait_tokens=2048, solo_escalate_steps=1)
    policy = dpp.DPPrefillPacePolicy(max_budget=8192, chunk_unit=2048, config=cfg)
    rows = [_row(0, pending_loads=1), _row(8192), _row(0), _row(0)]

    for _ in range(5):
        cap, reason = policy.update(rows, dp_rank=1)
        assert cap == 2048 and reason == "peer_kv_load"
        assert policy._solo_steps == 0


@pytest.mark.parametrize(
    ("demands", "dp_rank", "expected_cap", "expected_reason"),
    [
        # Light short tails on peers -> cap straggler to 2048 (4x reduction).
        ([512, 8192, 1024, 0], 1, 2048, "peer_skew"),
        # 3 peers at 2048, 1 heavy at 8192 -> match 2048 (0 skew, sum=8192).
        ([2048, 8192, 2048, 2048], 1, 2048, "peer_skew"),
        # 2 ranks at 8192, 2 idle -> both heavy ranks pace symmetrically to 4096.
        ([0, 8192, 0, 8192], 1, 4096, "peer_skew"),
        ([0, 8192, 0, 8192], 3, 4096, "peer_skew"),
        # 3 peers at 4096, 1 heavy at 8192 -> pace to 6144 (sum=18432 hits D22 C2!).
        ([4096, 8192, 4096, 4096], 1, 6144, "peer_skew"),
        # Saturated balanced loads -> completely UNCAPPED (full 8192 + D22 C2!).
        ([6144, 8192, 6144, 8192], 1, None, "saturated"),
        ([8192, 8192, 8192, 8192], 0, None, "saturated"),
    ],
)
def test_pace_dp4_skew_matrix_and_c2_preservation(
    demands: list[int],
    dp_rank: int,
    expected_cap: int | None,
    expected_reason: str,
):
    policy = dpp.DPPrefillPacePolicy(max_budget=8192, chunk_unit=2048)
    rows = [_row(d) for d in demands]
    cap, reason = policy.update(rows, dp_rank=dp_rank)
    assert cap == expected_cap
    assert reason == expected_reason

    # Verify effective global tokens preserve HUMMING_MASKED_PREFILL_2CTA (sum >= 6401
    # for E_local=100, prefill_cut=12801) whenever at least 2 ranks have >=2K work.
    if sum(1 for d in demands if d >= 2048) >= 2:
        effective = []
        for r, d in enumerate(demands):
            p = dpp.DPPrefillPacePolicy(max_budget=8192, chunk_unit=2048)
            c, _ = p.update(rows, dp_rank=r)
            effective.append(d if c is None else min(d, c))
        assert sum(effective) >= 6401, f"Lost D22 C2 hit: {effective}"


def test_pace_max_budget_12288_saturated_and_skewed():
    policy = dpp.DPPrefillPacePolicy(max_budget=12288, chunk_unit=2048)
    cap_solo, _ = policy.update([_row(0), _row(12288), _row(0), _row(0)], dp_rank=1)
    assert cap_solo == 2048

    cap_sat, reason_sat = policy.update(
        [_row(9216), _row(12288), _row(9216), _row(12288)], dp_rank=1
    )
    assert cap_sat is None and reason_sat == "saturated"


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_pace_invalid_rows_and_elastic_ep_fail_open(bad_val: float):
    policy = dpp.DPPrefillPacePolicy(max_budget=8192, chunk_unit=2048)
    assert policy.update([_row(0), _row(8192), _row(0), _row(0)], dp_rank=1)[0] == 2048

    # Non-finite row fails open.
    assert policy.update([_row(bad_val), _row(8192)], dp_rank=1) == (None, "invalid")
    assert policy.step_token_cap is None

    # Wrong row width or dp_size < 2 or rank out of bounds fails open.
    assert policy.update([[1.0, 2.0], [3.0, 4.0]], dp_rank=0) == (None, "invalid")
    assert policy.update([_row(8192)], dp_rank=0) == (None, "invalid")
    assert policy.update([_row(0), _row(8192)], dp_rank=2) == (None, "invalid")

    # Elastic EP resize from 4 to 2 ranks resets solo_steps cleanly.
    policy.update([_row(0), _row(8192), _row(0), _row(0)], dp_rank=1)
    assert policy._solo_steps == 1
    cap, reason = policy.update([_row(0), _row(8192)], dp_rank=1)
    assert cap == 2048 and reason == "peer_idle" and policy._solo_steps == 1


# ---------------------------------------------------------------------------
# 3. DPPrefillPacer adapter: read-only invariant, decode protection, livelock guard
# ---------------------------------------------------------------------------


@dataclass
class _FakeReq:
    request_id: str
    num_tokens: int
    num_computed_tokens: int = 0
    arrival_time: float = 0.0
    status: Any = field(default_factory=lambda: RequestStatus.WAITING)
    num_preemptions: int = 0
    is_prefill_chunk: bool = True
    will_async_load: bool = False
    can_start: bool = True


class _FakeScheduler:
    def __init__(self, dp_rank: int = 0, max_budget: int = 8192) -> None:
        self.max_num_scheduled_tokens = max_budget
        self.max_num_active_reqs = 32
        self.num_waiting_for_streaming_input = 0
        self._pause_state = PauseState.UNPAUSED
        self.running: list[_FakeReq] = []
        self.kv_holding_waiting: list[_FakeReq] = []
        self.waiting: list[_FakeReq] = []
        self.async_kv_waiting: list[_FakeReq] = []
        self.finished_recving_kv_req_ids: set[str] = set()
        self.parallel_config = types.SimpleNamespace(data_parallel_rank=dp_rank)
        self.pin_mutations = 0

    def _needs_no_more_steps(self, req: _FakeReq) -> bool:
        return req.num_computed_tokens >= req.num_tokens

    def _can_start_waiting(self, req: _FakeReq) -> bool:
        return req.can_start

    def _will_start_async_kv_load(self, req: _FakeReq) -> bool:
        return req.will_async_load

    def _get_residual_sjf_tokens(self, req: _FakeReq) -> int:
        return max(0, req.num_tokens - req.num_computed_tokens)

    def get_num_new_matched_tokens(self, req: _FakeReq) -> int:
        # Must NEVER be called by DPPrefillPacer.local_row() (prevents stale pins).
        self.pin_mutations += 1
        raise AssertionError("Mutating connector lookup must never run in local_row")


def test_pacer_local_row_is_strictly_read_only_and_tracks_async_loads():
    sched = _FakeScheduler(dp_rank=0, max_budget=8192)
    pacer = dpp.DPPrefillPacer(sched, chunk_unit=2048)

    # Running prefill (1500 rem) + running decode + in-flight remote KV +
    # finished remote KV (700 rem) + waiting async load + waiting compute (1000).
    sched.running = [
        _FakeReq(
            "run_pf",
            num_tokens=5000,
            num_computed_tokens=3500,
            status=RequestStatus.RUNNING,
        ),
        _FakeReq(
            "run_dec",
            num_tokens=100,
            num_computed_tokens=99,
            status=RequestStatus.RUNNING,
            is_prefill_chunk=False,
        ),
    ]
    sched.kv_holding_waiting = [
        _FakeReq(
            "kv_inflight", num_tokens=4000, status=RequestStatus.WAITING_FOR_REMOTE_KVS
        ),
        _FakeReq(
            "kv_done",
            num_tokens=4000,
            num_computed_tokens=3300,
            status=RequestStatus.WAITING_FOR_REMOTE_KVS,
        ),
    ]
    sched.finished_recving_kv_req_ids = {"kv_done"}
    sched.waiting = [
        _FakeReq("wait_async", num_tokens=8000, will_async_load=True),
        _FakeReq("wait_comp", num_tokens=1000),
    ]

    row = pacer.local_row()
    assert sched.pin_mutations == 0
    assert row.ready_tokens == pytest.approx(1500 + 700 + 1000)
    assert row.pending_loads == pytest.approx(2.0)
    assert row.has_decodes == pytest.approx(1.0)

    # PAUSED_ALL reports zero work.
    sched._pause_state = PauseState.PAUSED_ALL
    assert pacer.local_row() == _row(0.0, 0.0, 0.0)


def test_pacer_decode_protection_and_livelock_bypass_and_idle_reset():
    sched = _FakeScheduler(dp_rank=1, max_budget=8192)
    pacer = dpp.DPPrefillPacer(sched, chunk_unit=2048)

    # Before first sync: uncapped.
    assert pacer.apply_token_budget(8192) == (8192, False)

    # After sync with idle peers: capped to 2048.
    pacer.on_dp_sync([_row(0), _row(8192), _row(0), _row(0)], idle=False)
    assert pacer.apply_token_budget(8192) == (2048, True)

    # Running decode tokens are added on top of the prefill cap so decodes
    # are never starved.
    assert pacer.apply_token_budget(8192, planned_decode_tokens=128) == (2176, True)

    # Livelock guard: 0 tokens scheduled while capped + compute work exists ->
    # next step bypasses cap once.
    pacer.on_scheduled(0, was_capped=True, has_compute_work=True)
    assert pacer.apply_token_budget(8192) == (8192, False)
    # Subsequent step resumes cap cleanly.
    assert pacer.apply_token_budget(8192) == (2048, True)

    # Idle reset clears cap immediately.
    pacer.on_dp_sync([_row(0)] * 4, idle=True)
    assert pacer.step_token_cap is None
    assert pacer.apply_token_budget(8192) == (8192, False)


def test_dp4_lockstep_simulation_eliminates_barrier_skew_without_deadlock():
    """Wall-clock simulation of a 4-rank DP4+EP4 prefill domain with staggered
    cold+warm waves: verify zero deadlocks, full completion, and sharp p95
    per-layer barrier-skew reduction on asymmetric steps."""

    def _step_wall_s(scheduled: list[int]) -> float:
        max_t = max(scheduled)
        sum_t = sum(scheduled)
        return 0.008 + 0.000032 * max_t + 0.000004 * sum_t

    def _run_sim(enable_pace: bool) -> tuple[float, float]:
        arrivals: list[tuple[float, int, int]] = []
        for wave in range(4):
            base = wave * 0.90
            for r in range(4):
                arrivals.append((base + r * 0.075, r, 32768))
                arrivals.append((base + 0.35 + r * 0.04, r, 4096))
                arrivals.append((base + 0.55 + r * 0.04, r, 4096))
        arrivals.sort()
        arr_idx = 0
        queues: list[list[list[int]]] = [[] for _ in range(4)]
        policies = [
            dpp.DPPrefillPacePolicy(max_budget=8192, chunk_unit=2048) for _ in range(4)
        ]
        now_s = 0.0
        step_skews_tok: list[int] = []
        steps = 0

        while arr_idx < len(arrivals) or any(queues):
            steps += 1
            assert steps < 500, "Simulation deadlocked"
            if not any(queues):
                now_s = max(now_s, arrivals[arr_idx][0])
            while arr_idx < len(arrivals) and arrivals[arr_idx][0] <= now_s:
                _, r, toks = arrivals[arr_idx]
                queues[r].append([toks])
                arr_idx += 1

            scheduled = []
            for r in range(4):
                cap = policies[r].step_token_cap if enable_pace else None
                budget = 8192 if cap is None else min(8192, cap)
                take_total = 0
                for item in queues[r]:
                    if budget <= 0:
                        break
                    take = min(item[0], budget)
                    item[0] -= take
                    budget -= take
                    take_total += take
                scheduled.append(take_total)

            now_s += _step_wall_s(scheduled)
            step_skews_tok.append(max(scheduled) - min(scheduled))
            for r in range(4):
                queues[r] = [item for item in queues[r] if item[0] > 0]

            rows = [
                _row(min(8192.0, float(sum(item[0] for item in queues[r]))), 0.0, 0.0)
                for r in range(4)
            ]
            all_idle = not any(queues)
            for r in range(4):
                if all_idle:
                    policies[r].reset()
                else:
                    policies[r].update(rows, dp_rank=r)

        assert not any(queues)
        step_skews_tok.sort()
        p95_skew = float(step_skews_tok[int(0.95 * len(step_skews_tok))])
        return p95_skew, now_s

    p95_off, wall_off = _run_sim(enable_pace=False)
    p95_on, wall_on = _run_sim(enable_pace=True)
    # P95 per-step cross-rank skew drops by >=45% with negligible wall overhead.
    assert p95_on <= p95_off * 0.55, f"p95 skew: {p95_on} vs {p95_off}"
    assert wall_on <= wall_off * 1.05, f"wall time regressed: {wall_on} vs {wall_off}"


# ---------------------------------------------------------------------------
# 4. residual_sjf adaptive aged-lane escalation (c33 2P+6D C=1400 P90/P99 fix)
# ---------------------------------------------------------------------------


def test_adaptive_aged_config_parsing_and_effective_fraction():
    cfg = rsjf.parse_adaptive_aged_config("")
    assert cfg == rsjf.AdaptiveAgedConfig(
        max_fraction=0.80, ramp_mult=2.0, starvation_mult=2.0
    )

    cfg2 = rsjf.parse_adaptive_aged_config(
        "max_fraction=0.85, ramp_mult=2.5, starvation_mult=2.0"
    )
    assert cfg2.max_fraction == pytest.approx(0.85)
    assert cfg2.ramp_mult == pytest.approx(2.5)
    assert cfg2.starvation_mult == pytest.approx(2.0)

    # Linear ramp over [max_wait, ramp_mult * max_wait].
    assert cfg.effective_fraction(0.25, 1.5, 1.5) == pytest.approx(0.25)
    assert cfg.effective_fraction(0.25, 2.25, 1.5) == pytest.approx(0.525)
    assert cfg.effective_fraction(0.25, 3.0, 1.5) == pytest.approx(0.80)
    assert cfg.effective_fraction(0.25, 10.0, 1.5) == pytest.approx(0.80)

    # If base_fraction >= max_fraction, never shrinks below base_fraction.
    assert cfg.effective_fraction(0.90, 5.0, 1.5) == pytest.approx(0.90)

    with pytest.raises(ValueError, match="Unknown"):
        rsjf.parse_adaptive_aged_config("bad=1")
    with pytest.raises(ValueError, match="max_fraction"):
        rsjf.AdaptiveAgedConfig(max_fraction=0.0)
    with pytest.raises(ValueError, match="ramp_mult"):
        rsjf.AdaptiveAgedConfig(ramp_mult=0.5)


def test_residual_sjf_adaptive_aged_default_off_vs_escalation(monkeypatch):
    now = 100.0
    monkeypatch.setattr(rsjf.time, "time", lambda: now)

    # Cold running prefill aged 5.0s (max_wait_ms=2000 -> 2.5x max_wait).
    cold = _FakeReq(
        "cold",
        num_tokens=90000,
        num_computed_tokens=8192,
        arrival_time=95.0,
        status=RequestStatus.RUNNING,
    )
    hot1 = _FakeReq("hot1", num_tokens=4096, arrival_time=99.9)
    hot2 = _FakeReq("hot2", num_tokens=4096, arrival_time=99.95)
    cost = lambda r: max(0, r.num_tokens - r.num_computed_tokens)

    # Default OFF (adaptive_aged_config=None): static 25% = 2048 for cold.
    lim_off, _, _ = rsjf.get_prefill_token_limits(
        running=[cold],
        waiting=[hot1, hot2],
        residual_tokens_fn=cost,
        max_wait_ms=2000,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=16,
        draft_slots=0,
        aged_budget_fraction=0.25,
        adaptive_aged_config=None,
    )
    assert lim_off["cold"] == 2048
    assert lim_off["hot1"] == 4096
    assert lim_off["hot2"] == 2048

    # Enabled: wait=5.0s >= ramp_end=4.0s -> escalated to 80% = 6553 for cold,
    # while still reserving 20% (1639) for hot1 so express lane never stalls.
    cfg = rsjf.AdaptiveAgedConfig(max_fraction=0.80, ramp_mult=2.0, starvation_mult=2.0)
    lim_on, _, _ = rsjf.get_prefill_token_limits(
        running=[cold],
        waiting=[hot1, hot2],
        residual_tokens_fn=cost,
        max_wait_ms=2000,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=16,
        draft_slots=0,
        aged_budget_fraction=0.25,
        adaptive_aged_config=cfg,
    )
    assert lim_on["cold"] == int(8192 * 0.80)
    assert lim_on["hot1"] == 8192 - int(8192 * 0.80)
    assert sum(lim_on.values()) == 8192


def test_residual_sjf_adaptive_aged_fifo_starvation_promotion(monkeypatch):
    """At starvation_mult=2.0 (4s for max_wait_ms=2000), older giant prompt
    beats newer shorter aged prompt in FIFO order, whereas default 4.0 keeps SRPT."""
    now = 100.0
    monkeypatch.setattr(rsjf.time, "time", lambda: now)

    older_giant = _FakeReq(
        "giant",
        num_tokens=90000,
        num_computed_tokens=8192,
        arrival_time=95.0,  # wait=5s
        status=RequestStatus.RUNNING,
    )
    newer_med = _FakeReq(
        "med",
        num_tokens=30000,
        num_computed_tokens=8192,
        arrival_time=97.0,  # wait=3s
        status=RequestStatus.RUNNING,
    )
    # Two single-chunk hot turns fill the express lane so only the aged lane's
    # reserved budget goes to the aged requests.
    hot1 = _FakeReq("hot1", num_tokens=3072, arrival_time=99.9)
    hot2 = _FakeReq("hot2", num_tokens=3072, arrival_time=99.95)
    cost = lambda r: max(0, r.num_tokens - r.num_computed_tokens)

    # Default OFF (starvation=8s): neither is starving -> SRPT serves newer_med first.
    lim_off, _, _ = rsjf.get_prefill_token_limits(
        running=[older_giant, newer_med],
        waiting=[hot1, hot2],
        residual_tokens_fn=cost,
        max_wait_ms=2000,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=16,
        draft_slots=0,
        aged_budget_fraction=0.25,
        adaptive_aged_config=None,
    )
    assert lim_off["med"] == 2048 and lim_off["giant"] == 0
    assert lim_off["hot1"] == 3072 and lim_off["hot2"] == 3072

    # Adaptive ON (starvation=4s): giant (wait=5s >= 4s) gets FIFO priority at 80%.
    cfg = rsjf.AdaptiveAgedConfig(max_fraction=0.80, ramp_mult=2.0, starvation_mult=2.0)
    lim_on, _, _ = rsjf.get_prefill_token_limits(
        running=[older_giant, newer_med],
        waiting=[hot1, hot2],
        residual_tokens_fn=cost,
        max_wait_ms=2000,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=16,
        draft_slots=0,
        aged_budget_fraction=0.25,
        adaptive_aged_config=cfg,
    )
    assert lim_on["giant"] == int(8192 * 0.80) and lim_on["med"] == 0
    assert lim_on["hot1"] == 8192 - int(8192 * 0.80)


def test_residual_sjf_adaptive_aged_cures_cold_p90_starvation(monkeypatch):
    """Closed-loop queueing simulation mirroring c33 2P+6D C=1400 (~600W):
    175 sessions/rank, 14% 65K-91K cold prompts + 86% 2.5K-4.5K warm turns.
    Verify adaptive aged escalation cuts P99/max starvation dramatically
    while keeping P50 < 3,770ms and P90 < 10,000ms SLO."""
    import random

    def _simulate(
        aged_frac: float, max_wait_ms: int, adaptive_cfg: Any
    ) -> tuple[float, float, float, float]:
        rng = random.Random(42)
        sim_now = 0.0
        monkeypatch.setattr(rsjf.time, "time", lambda: sim_now)
        running: list[_FakeReq] = []
        waiting: list[_FakeReq] = []
        ttfts: list[float] = []
        returning: list[tuple[float, int]] = []
        req_id = 0
        for _ in range(175):
            t_ret = rng.uniform(0.0, 26.0)
            toks = (
                rng.choice([65000, 80000, 91000])
                if rng.random() < 0.14
                else rng.choice([2500, 3500, 4500])
            )
            returning.append((t_ret, toks))
        returning.sort()
        cost = lambda r: max(0, r.num_tokens - r.num_computed_tokens)

        while sim_now < 240.0:
            while returning and returning[0][0] <= sim_now:
                t_a, toks = returning.pop(0)
                waiting.append(
                    _FakeReq(
                        request_id=f"r{req_id}",
                        num_tokens=toks,
                        arrival_time=t_a,
                        status=RequestStatus.WAITING,
                    )
                )
                req_id += 1
            if not running and not waiting:
                sim_now = max(sim_now + 0.02, returning[0][0] if returning else 240.0)
                continue
            waiting.sort(
                key=lambda r: rsjf.residual_sjf_key(
                    r, cost, sim_now, max_wait_ms / 1000.0
                )
            )
            limits, _, _ = rsjf.get_prefill_token_limits(
                running=running,
                waiting=waiting,
                residual_tokens_fn=cost,
                max_wait_ms=max_wait_ms,
                token_budget=8192,
                input_budget=8192,
                chunk_limit=0,
                free_slots=max(0, 32 - len(running)),
                draft_slots=0,
                aged_budget_fraction=aged_frac,
                adaptive_aged_config=adaptive_cfg,
            )
            budget = 8192
            for r in list(running):
                lim = limits.get(r.request_id, budget)
                take = min(budget, lim, r.num_tokens - r.num_computed_tokens)
                r.num_computed_tokens += take
                budget -= take
            admitted = []
            for r in list(waiting):
                if budget <= 0 or len(running) >= 32:
                    break
                if limits.get(r.request_id) == 0:
                    continue
                lim = limits.get(r.request_id, budget)
                take = min(budget, lim, r.num_tokens - r.num_computed_tokens)
                if take <= 0:
                    continue
                r.status = RequestStatus.RUNNING
                r.num_computed_tokens += take
                budget -= take
                running.append(r)
                admitted.append(r)
            for r in admitted:
                waiting.remove(r)

            sim_now += 0.100
            done = [r for r in running if r.num_computed_tokens >= r.num_tokens]
            for r in done:
                running.remove(r)
                if sim_now >= 40.0:
                    ttfts.append((sim_now - r.arrival_time) * 1000.0)
                t_next = sim_now + rng.uniform(22.0, 30.0)
                toks_next = (
                    rng.choice([65000, 80000, 91000])
                    if rng.random() < 0.14
                    else rng.choice([2500, 3500, 4500])
                )
                returning.append((t_next, toks_next))
                returning.sort()

        ttfts.sort()
        n = len(ttfts)
        return (
            ttfts[int(0.50 * n)],
            ttfts[int(0.90 * n)],
            ttfts[int(0.99 * n)],
            ttfts[-1],
        )

    p50_base, p90_base, p99_base, max_base = _simulate(0.25, 3000, None)
    p50_opt, p90_opt, p99_opt, max_opt = _simulate(
        0.50,
        2000,
        rsjf.AdaptiveAgedConfig(max_fraction=0.80, ramp_mult=2.0, starvation_mult=2.0),
    )
    assert p99_opt < p99_base * 0.70, (
        f"P99 did not drop: {p99_opt:.0f} vs {p99_base:.0f}"
    )
    assert max_opt < max_base * 0.75, (
        f"Max did not drop: {max_opt:.0f} vs {max_base:.0f}"
    )
    assert p50_opt < 3770.0, f"P50 breached 3770ms SLO: {p50_opt:.0f}"
    assert p90_opt < 10000.0, f"P90 breached 10000ms SLO: {p90_opt:.0f}"


def test_residual_sjf_adaptive_aged_express_warm_turn_not_blocked_by_multi_chunk(
    monkeypatch,
):
    """When 2 cold prompts are running and aged lane escalates to 80%
    (step_avail=1639), a single-chunk 3072-token warm turn (<= avail=8192)
    must NOT be misclassified as multi-chunk and locked out of Phase 2."""
    now = 100.0
    monkeypatch.setattr(rsjf.time, "time", lambda: now)
    c1 = _FakeReq(
        "c1",
        num_tokens=91000,
        num_computed_tokens=8192,
        arrival_time=94.0,
        status=RequestStatus.RUNNING,
    )
    c2 = _FakeReq(
        "c2",
        num_tokens=91000,
        num_computed_tokens=8192,
        arrival_time=95.0,
        status=RequestStatus.RUNNING,
    )
    warm = _FakeReq("warm", num_tokens=3072, arrival_time=99.9)
    cold_wait = _FakeReq("cold_wait", num_tokens=91000, arrival_time=99.95)
    cost = lambda r: max(0, r.num_tokens - r.num_computed_tokens)
    cfg = rsjf.AdaptiveAgedConfig(max_fraction=0.80, ramp_mult=2.0, starvation_mult=2.0)

    limits, reserved_waiting, _ = rsjf.get_prefill_token_limits(
        running=[c1, c2],
        waiting=[warm, cold_wait],
        residual_tokens_fn=cost,
        max_wait_ms=2000,
        token_budget=8192,
        input_budget=8192,
        chunk_limit=0,
        free_slots=16,
        draft_slots=0,
        aged_budget_fraction=0.25,
        adaptive_aged_config=cfg,
    )
    assert reserved_waiting is True
    assert limits["c1"] == int(8192 * 0.80)
    assert limits["warm"] == 8192 - int(8192 * 0.80)
    # True multi-chunk cold_wait (> avail=8192) stays blocked by active_multi_chunk==2.
    assert limits.get("cold_wait", 0) == 0


def test_pacer_and_hold_dp_state_row_composition():
    """Verify collect_dp_state / update_dp_state row slicing when composing
    PrefillHold (7 floats) and DPPrefillPacer (3 floats)."""
    hold_row_size = 7
    pace_row_size = dpp.PACE_ROW_SIZE
    assert pace_row_size == 3

    sched = _FakeScheduler(dp_rank=1, max_budget=8192)
    pacer = dpp.DPPrefillPacer(sched, chunk_unit=2048)

    # Simulate combined row from 4 ranks: 7 hold floats + 3 pace floats.
    hold_rows = [[0.0] * hold_row_size for _ in range(4)]
    pace_rows = [list(_row(0)), list(_row(8192)), list(_row(0)), list(_row(0))]
    combined = [h + p for h, p in zip(hold_rows, pace_rows)]
    assert all(len(r) == hold_row_size + pace_row_size for r in combined)

    pacer.on_dp_sync([r[hold_row_size:] for r in combined], idle=False)
    assert pacer.step_token_cap == 2048

    # Malformed row length fails open safely.
    pacer.on_dp_sync([], idle=True)
    assert pacer.step_token_cap is None


# ---------------------------------------------------------------------------
# 5. Env var registration, default-OFF invariants, and compile factor hygiene
# ---------------------------------------------------------------------------


def test_env_vars_registered_default_off_and_classified():
    envs_src = (_REPO_ROOT / "vllm/envs.py").read_text()
    envs_tree = ast.parse(envs_src)
    env_dict_keys: set[str] = set()
    for node in ast.walk(envs_tree):
        target = None
        val = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, val = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, val = node.target, node.value
        if (
            isinstance(target, ast.Name)
            and target.id == "environment_variables"
            and isinstance(val, ast.Dict)
        ):
            for k in val.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    env_dict_keys.add(k.value)

    cf = _load_direct("_compile_factors", "vllm/envs_compile_factors.py")
    expected_compile = {"VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK"}
    expected_not_compile = {
        "VLLM_DP_PREFILL_PACE",
        "VLLM_DP_PREFILL_PACE_CONFIG",
        "VLLM_SJF_ADAPTIVE_AGED",
        "VLLM_SJF_ADAPTIVE_AGED_CONFIG",
    }
    all_new = expected_compile | expected_not_compile
    assert all_new <= env_dict_keys
    assert expected_compile <= cf.COMPILE_FACTORS.keys()
    assert expected_not_compile <= cf.NOT_COMPILE_FACTORS.keys()
    assert not (cf.COMPILE_FACTORS.keys() & cf.NOT_COMPILE_FACTORS.keys())

    # Verify every new env var is actually read in vllm/ and defaults to OFF/empty.
    for name in all_new:
        assert f'"{name}"' in envs_src
    assert 'os.environ.get("VLLM_DP_PREFILL_PACE", "0")' in envs_src
    assert (
        'os.environ.get("VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_SINGLE_CHUNK", "0")'
        in envs_src
    )
    assert 'os.environ.get("VLLM_SJF_ADAPTIVE_AGED", "0")' in envs_src


def test_default_chunk_unit_scales_rdma_chunk_by_tp_size():
    # Per-TP-rank 512 rows on TP=8 -> 4096 batch-wide chunk unit (not 512!).
    assert (
        dpp.default_dp_prefill_pace_chunk_unit(
            8192, rdma_chunk_tokens=512, tp_size=8
        )
        == 4096
    )
    # Clamps to max_budget when rdma_chunk * tp_size exceeds max_budget.
    assert (
        dpp.default_dp_prefill_pace_chunk_unit(
            8192, rdma_chunk_tokens=2048, tp_size=8
        )
        == 8192
    )
    # Legacy tp_size=1 unchanged.
    assert (
        dpp.default_dp_prefill_pace_chunk_unit(8192, rdma_chunk_tokens=2048)
        == 2048
    )


def test_disagg_prefill_multiconnector_suppresses_false_peer_decode():
    class _FakeKTC:
        def __init__(self, kv_connector, kv_role, extra=None):
            self.kv_connector = kv_connector
            self.kv_role = kv_role
            self.kv_connector_extra_config = extra or {}
            self.is_kv_producer = kv_role in ("kv_producer", "kv_both")
            self.is_kv_consumer = kv_role in ("kv_consumer", "kv_both")

    class _FakeVllmCfg:
        def __init__(self, ktc):
            self.kv_transfer_config = ktc

    # sg308 MultiConnector(NixlConnector[kv_producer] + MooncakeStoreConnector[kv_both])
    mc_prefill = _FakeVllmCfg(
        _FakeKTC(
            "MultiConnector",
            "kv_both",
            {
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                    {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
                ]
            },
        )
    )
    assert dpp.is_disagg_prefill_config(mc_prefill) is True

    # Decode MultiConnector(Nixl[kv_consumer] + MooncakeStore[kv_both])
    mc_decode = _FakeVllmCfg(
        _FakeKTC(
            "MultiConnector",
            "kv_both",
            {
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
                    {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"},
                ]
            },
        )
    )
    assert dpp.is_disagg_prefill_config(mc_decode) is False

    sched = _FakeScheduler(dp_rank=0, max_budget=8192)
    sched.vllm_config = mc_prefill
    pacer = dpp.DPPrefillPacer(sched, chunk_unit=4096)
    assert pacer.suppress_decode_active is True

    # 1-token post-prefill handoff request must NOT emit has_decodes=1.0
    handoff = _FakeReq(
        "pf_done",
        num_tokens=8192,
        num_computed_tokens=8192,
        status=RequestStatus.RUNNING,
        is_prefill_chunk=False,
    )
    sched.running = [handoff]
    row = pacer.local_row()
    assert row.has_decodes == 0.0


def test_context_kv_weighting_homogeneous_invariance_and_skew_equalization():
    assert dpp.DPPrefillPaceConfig().context_scale_tokens == 0
    cfg = dpp.parse_dp_prefill_pace_config("ctx_scale=32768")
    assert cfg.context_scale_tokens == 32768

    # 1. Homogeneous 64K 90%-hit across all 4 DP ranks -> uncapped (None, "saturated")!
    scheds = [_FakeScheduler(dp_rank=r, max_budget=8192) for r in range(4)]
    pacers = [dpp.DPPrefillPacer(s, chunk_unit=2048, config=cfg) for s in scheds]
    for s in scheds:
        s.running = [
            _FakeReq(
                "hit64k",
                num_tokens=67192,
                num_computed_tokens=59000,
                status=RequestStatus.RUNNING,
            )
        ]
    rows = [tuple(p.local_row()) for p in pacers]
    assert pacers[0].local_ctx_mult > 2.0
    for p in pacers:
        p.on_dp_sync(rows, idle=False)
        assert p.step_token_cap is None

    # 2. Cross-DP context skew: Rank 0 has 140K cached KV (heavy DSA Attention)
    # while Ranks 1..3 run cold 8K (0 cached KV) -> Rank 0 caps down to 4096
    # while cold Ranks 1..3 run uncapped 8192!
    scheds[0].running = [
        _FakeReq(
            "heavy_ctx",
            num_tokens=148192,
            num_computed_tokens=140000,
            status=RequestStatus.RUNNING,
        )
    ]
    for r in (1, 2, 3):
        scheds[r].running = [
            _FakeReq(
                f"cold_{r}",
                num_tokens=8192,
                num_computed_tokens=0,
                status=RequestStatus.RUNNING,
            )
        ]
    skew_rows = [tuple(p.local_row()) for p in pacers]
    for p in pacers:
        p.on_dp_sync(skew_rows, idle=False)
    assert pacers[0].step_token_cap is not None
    assert pacers[0].step_token_cap <= 4096
    for r in (1, 2, 3):
        assert pacers[r].step_token_cap is None


def test_default_chunk_unit_rounds_up_to_mamba_block_size():
    # TP=4 x DCP=4 with rdma_chunk=512 (2048) and hybrid Mamba block_size=2304
    # must round up to 2304 so _align_mamba_prefill_chunk never floors 2048 -> 0.
    assert (
        dpp.default_dp_prefill_pace_chunk_unit(
            4096, rdma_chunk_tokens=512, tp_size=4, mamba_block_size=2304
        )
        == 2304
    )
    # TP=8 with rdma_chunk=512 (4096) and mamba_block_size=2304 -> 4608 (2 blocks)
    # when max_budget=8192, or 2304 (1 block) when max_budget=4096.
    assert (
        dpp.default_dp_prefill_pace_chunk_unit(
            8192, rdma_chunk_tokens=512, tp_size=8, mamba_block_size=2304
        )
        == 4608
    )
    assert (
        dpp.default_dp_prefill_pace_chunk_unit(
            4096, rdma_chunk_tokens=512, tp_size=8, mamba_block_size=2304
        )
        == 2304
    )
    # Sub-block max_budget < mamba_block_size preserves sub-block pacing unit.
    assert (
        dpp.default_dp_prefill_pace_chunk_unit(
            2048, rdma_chunk_tokens=0, tp_size=1, mamba_block_size=2304
        )
        == 512
    )


def test_active_subset_escalate_multi_dp_single_busy_node():
    # 4-node DP=8 x EP=32 (2 DP ranks per node): Node 0 (ranks 0, 1) has heavy
    # 9216-token demand while Nodes 1..3 (ranks 2..7) are completely idle with
    # 0 pending KV loads and 0 decodes.
    rows = [
        (9216.0, 0.0, 0.0),
        (9216.0, 0.0, 0.0),
        *[(0.0, 0.0, 0.0) for _ in range(6)],
    ]
    # Default (subset_esc=0): stays capped at min_tokens=2304 forever.
    base = dpp.DPPrefillPacePolicy(9216, chunk_unit=2304)
    for _ in range(5):
        cap, reason = base.update(rows, dp_rank=0)
        assert (cap, reason) == (2304, "peer_skew")

    # Opt-in subset_esc=1: caps first 2 steps at 2304, then escalates 4608 -> uncapped,
    # and snaps back immediately if an idle rank starts a pending KV load or lags.
    cfg = dpp.parse_dp_prefill_pace_config("subset_esc=1,solo_escalate_steps=2")
    assert cfg.active_subset_escalate == 1
    pol0 = dpp.DPPrefillPacePolicy(9216, chunk_unit=2304, config=cfg)
    pol1 = dpp.DPPrefillPacePolicy(9216, chunk_unit=2304, config=cfg)
    for _ in range(2):
        assert pol0.update(rows, dp_rank=0) == (2304, "peer_skew")
        assert pol1.update(rows, dp_rank=1) == (2304, "peer_skew")
    assert pol0.update(rows, dp_rank=0) == (4608, "subset_escalate")
    assert pol1.update(rows, dp_rank=1) == (4608, "subset_escalate")
    assert pol0.update(rows, dp_rank=0) == (None, "uncapped")
    assert pol1.update(rows, dp_rank=1) == (None, "uncapped")

    # Snaps back immediately when an idle peer has a pending async KV load.
    load_rows = [
        (9216.0, 0.0, 0.0),
        (9216.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        *[(0.0, 0.0, 0.0) for _ in range(5)],
    ]
    assert pol0.update(load_rows, dp_rank=0) == (2304, "peer_skew")

    # Also does NOT escalate when active peer is lagging (2304 vs 9216).
    lag_rows = [
        (9216.0, 0.0, 0.0),
        (2304.0, 0.0, 0.0),
        *[(0.0, 0.0, 0.0) for _ in range(6)],
    ]
    pol_lag = dpp.DPPrefillPacePolicy(9216, chunk_unit=2304, config=cfg)
    for _ in range(5):
        assert pol_lag.update(lag_rows, dp_rank=0) == (2304, "peer_skew")


