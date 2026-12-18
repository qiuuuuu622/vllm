# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for equal-completion cohort prefill scheduling and cross-DP
finish pacing (`VLLM_PREFILL_COHORT_SYNC`).

Designed to run both in full vLLM pytest environments and in lightweight
pure-Python environments without torch/CUDA installed.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from collections import deque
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


class _FallbackRequestStatus(Enum):
    WAITING = 0
    WAITING_FOR_REMOTE_KVS = 2
    RUNNING = 4


class _FallbackPauseState(Enum):
    UNPAUSED = 0
    PAUSED_NEW = 1
    PAUSED_ALL = 2


def _import_cohort() -> Any:
    try:
        from vllm.v1.core.sched import prefill_cohort

        return prefill_cohort
    except ModuleNotFoundError:
        for pkg in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
            if pkg not in sys.modules:
                m = types.ModuleType(pkg)
                pkg_dir = _REPO_ROOT / pkg.replace(".", "/")
                m.__path__ = [str(pkg_dir)]
                m.__file__ = str(pkg_dir / "__init__.py")
                sys.modules[pkg] = m
        if "vllm.v1.request" not in sys.modules:
            req_mod = types.ModuleType("vllm.v1.request")
            req_mod.Request = object  # type: ignore[attr-defined]
            req_mod.RequestStatus = _FallbackRequestStatus  # type: ignore[attr-defined]
            sys.modules["vllm.v1.request"] = req_mod
        if "vllm.v1.core.sched.interface" not in sys.modules:
            iface_mod = types.ModuleType("vllm.v1.core.sched.interface")
            iface_mod.PauseState = _FallbackPauseState  # type: ignore[attr-defined]
            sys.modules["vllm.v1.core.sched.interface"] = iface_mod
        return _load_direct("_prefill_cohort", "vllm/v1/core/sched/prefill_cohort.py")


pc = _import_cohort()
RequestStatus = sys.modules["vllm.v1.request"].RequestStatus
PauseState = sys.modules["vllm.v1.core.sched.interface"].PauseState


@dataclass
class _FakeReq:
    request_id: str
    num_tokens: int
    num_computed_tokens: int = 0
    arrival_time: float = 0.0
    is_prefill_chunk: bool = True
    status: Any = field(default_factory=lambda: RequestStatus.WAITING)
    num_stale_output_tokens: int = 0
    drop_stale_output: bool = False
    cached_hit: int = 0


@dataclass
class _FakeParallelConfig:
    data_parallel_size: int = 8
    data_parallel_rank: int = 0


@dataclass
class _FakeKVCacheManager:
    usage: float = 0.05


class _FakeScheduler:
    def __init__(
        self,
        *,
        max_budget: int = 3072,
        block_size: int = 64,
        dp_size: int = 8,
        dp_rank: int = 0,
        max_num_active_reqs: int = 32,
        kv_usage: float = 0.05,
    ) -> None:
        self.max_num_scheduled_tokens = max_budget
        self.block_size = block_size
        self.parallel_config = _FakeParallelConfig(dp_size, dp_rank)
        self.max_num_active_reqs = max_num_active_reqs
        self.num_waiting_for_streaming_input = 0
        self.kv_cache_manager = _FakeKVCacheManager(kv_usage)
        self._pause_state = PauseState.UNPAUSED
        self.running: list[_FakeReq] = []
        self.kv_holding_waiting: deque[_FakeReq] = deque()
        self.waiting: deque[_FakeReq] = deque()
        self.finished_recving_kv_req_ids: set[str] = set()

    def _needs_no_more_steps(self, req: _FakeReq) -> bool:
        return False

    def _blocked_on_input(self, req: _FakeReq) -> bool:
        return False

    def _will_start_async_kv_load(self, req: _FakeReq) -> bool:
        return False

    def _get_residual_sjf_tokens(self, req: _FakeReq) -> int:
        return max(1, req.num_tokens - req.cached_hit)


class TestConfigParsing:
    def test_defaults_and_kv_parsing(self) -> None:
        cfg = pc.parse_prefill_cohort_config("")
        assert cfg == pc.PrefillCohortConfig()
        assert cfg.max_cohort_tokens == 16384
        assert cfg.max_hold_ms == 3000.0
        assert cfg.dp_equalize is True

        cfg2 = pc.parse_prefill_cohort_config(
            "max_cohort_tokens=12288,max_hold_ms=2500,dp_equalize=false,"
            "dp_min_tokens=128,max_kv_usage=0.8,cold_decode_cap=512"
        )
        assert cfg2.max_cohort_tokens == 12288
        assert cfg2.max_hold_ms == 2500.0
        assert cfg2.dp_equalize is False
        assert cfg2.dp_min_tokens == 128
        assert cfg2.max_kv_usage == pytest.approx(0.8)
        assert cfg2.cold_decode_cap == 512

    def test_json_and_validation_errors(self) -> None:
        cfg = pc.parse_prefill_cohort_config(
            '{"max_cohort_tokens": 8192, "dp_equalize": true}'
        )
        assert cfg.max_cohort_tokens == 8192
        assert cfg.dp_equalize is True

        with pytest.raises(ValueError, match="Unknown"):
            pc.parse_prefill_cohort_config("bogus=1")
        with pytest.raises(ValueError, match="max_cohort_tokens"):
            pc.parse_prefill_cohort_config("max_cohort_tokens=0")
        with pytest.raises(ValueError, match="max_kv_usage"):
            pc.parse_prefill_cohort_config("max_kv_usage=1.5")


class TestWaterFillingCohort:
    def test_single_request_is_transparent(self) -> None:
        cands = [pc.CohortCandidate("r0", 5243, 10.0, False)]
        limits = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=3072,
            free_slots=32,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.05,
            config=pc.PrefillCohortConfig(),
        )
        assert limits == {}

    def test_c136_eliminates_wave2_and_holds_early_birds(self) -> None:
        """17 requests/rank (14 long @ 5243 + 3 short @ 1/64/256) with budget
        3072 must share budget across ALL 14 long requests (0 Wave-2 overflow)
        and defer the 3 short early-birds until the final equalized step."""
        cands = [
            pc.CohortCandidate(f"short_{i}", tok, 5.0, False)
            for i, tok in enumerate((1, 64, 256))
        ] + [pc.CohortCandidate(f"long_{i}", 5243, 5.0, False) for i in range(14)]

        limits = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=3072,
            free_slots=32,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.05,
            config=pc.PrefillCohortConfig(),
        )
        assert sum(limits.values()) == 3072
        for i in range(3):
            assert limits[f"short_{i}"] == 0
        # All 14 long requests advance in Wave 1 (each >= 192, multiple of 64).
        for i in range(14):
            assert limits[f"long_{i}"] in (192, 256)
            assert limits[f"long_{i}"] % 64 == 0

    def test_synchronized_final_step_completes_all_together(self) -> None:
        rem = {f"short_{i}": tok for i, tok in enumerate((1, 64, 256))}
        for i in range(14):
            rem[f"long_{i}"] = 5243
        cfg = pc.PrefillCohortConfig()
        finish_step: dict[str, int] = {}
        step = 0
        while any(v > 0 for v in rem.values()):
            step += 1
            cands = [
                pc.CohortCandidate(rid, v, step * 100.0, rid in finish_step)
                for rid, v in rem.items()
                if v > 0
            ]
            limits = pc.plan_cohort_prefill_limits(
                cands,
                prefill_budget=3072,
                free_slots=32,
                block_size=64,
                has_decodes=False,
                long_prefill_threshold=256,
                kv_usage=0.05,
                config=cfg,
            )
            assert sum(limits.values()) <= 3072
            assert sum(limits.values()) > 0
            for rid, take in limits.items():
                if take > 0:
                    rem[rid] -= take
                    if rem[rid] == 0:
                        finish_step[rid] = step
            assert step <= 30

        # Every single request (short AND long) finishes within the exact same
        # final 2 steps — ZERO early-bird slaughter and ZERO Wave-2!
        assert max(finish_step.values()) - min(finish_step.values()) <= 1
        assert max(finish_step.values()) <= 25

    def test_express_age_deadline_prevents_starvation(self) -> None:
        cands = [
            pc.CohortCandidate("aged_short", 128, 3500.0, False),
            pc.CohortCandidate("long_0", 5243, 100.0, True),
            pc.CohortCandidate("long_1", 5243, 100.0, True),
        ]
        limits = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=3072,
            free_slots=16,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.05,
            config=pc.PrefillCohortConfig(max_hold_ms=3000.0),
            dp_cap=512,  # Must be bypassed when an aged request is present.
        )
        assert limits["aged_short"] == 128
        assert sum(limits.values()) == 3072

    def test_cold_prompt_never_blocks_warm_and_respects_decode_cap(self) -> None:
        cands = [
            pc.CohortCandidate("cold_256k", 262144, 50.0, True),
            pc.CohortCandidate("warm_0", 512, 10.0, False),
            pc.CohortCandidate("warm_1", 512, 10.0, False),
        ]
        # With active decodes: warm finishes completely; cold is capped at 256.
        limits = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=3072,
            free_slots=16,
            block_size=64,
            has_decodes=True,
            long_prefill_threshold=256,
            kv_usage=0.05,
            config=pc.PrefillCohortConfig(),
        )
        assert limits["warm_0"] == 512
        assert limits["warm_1"] == 512
        assert limits["cold_256k"] == 256

        # Pure prefill (no decodes): cold gets the entire remaining budget.
        limits_pure = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=3072,
            free_slots=16,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.05,
            config=pc.PrefillCohortConfig(),
        )
        assert limits_pure["warm_0"] == 512
        assert limits_pure["warm_1"] == 512
        assert limits_pure["cold_256k"] == 2048

    def test_kv_pressure_bypasses_cohort_deferral(self) -> None:
        cands = [
            pc.CohortCandidate("short", 64, 0.0, False),
            pc.CohortCandidate("long", 5243, 0.0, False),
        ]
        limits = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=3072,
            free_slots=16,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.90,
            config=pc.PrefillCohortConfig(max_kv_usage=0.85),
        )
        assert limits == {}

    def test_free_slots_bounds_waiting_admissions(self) -> None:
        cands = [
            pc.CohortCandidate(f"w_{i}", 5000 + i * 10, 0.0, False) for i in range(6)
        ]
        limits = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=3072,
            free_slots=2,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.05,
            config=pc.PrefillCohortConfig(),
        )
        admitted = [k for k, v in limits.items() if v > 0]
        assert len(admitted) == 2
        assert set(admitted) == {"w_4", "w_5"}
        assert sum(limits.values()) == 3072


class TestCrossDPEqualFinish:
    def test_busiest_rank_uncapped_and_lighter_rank_paced(self) -> None:
        sched_light = _FakeScheduler(max_budget=3072, dp_size=8, dp_rank=0)
        sched_heavy = _FakeScheduler(max_budget=3072, dp_size=8, dp_rank=7)
        c_light = pc.PrefillCohortCoordinator(sched_light)
        c_heavy = pc.PrefillCohortCoordinator(sched_heavy)

        rows = [[52000.0]] + [[62000.0]] * 6 + [[73000.0]]
        c_light.on_dp_sync(rows, idle=False)
        c_heavy.on_dp_sync(rows, idle=False)

        # Bottleneck rank is NEVER slowed down!
        assert c_heavy.dp_step_token_cap is None
        # Lighter rank scales proportionally (~3072 * 52/73 = 2188 -> 2176).
        assert c_light.dp_step_token_cap == 2176

        # On the final step (max_rem <= max_budget), all ranks uncap together.
        c_light.on_dp_sync([[1800.0]] + [[2000.0]] * 6 + [[2400.0]], idle=False)
        assert c_light.dp_step_token_cap is None

    def test_solo_rank_c1_is_uncapped(self) -> None:
        sched = _FakeScheduler(max_budget=3072, dp_size=8, dp_rank=3)
        coord = pc.PrefillCohortCoordinator(sched)
        rows = [[0.0]] * 3 + [[5243.0]] + [[0.0]] * 4
        coord.on_dp_sync(rows, idle=False)
        assert coord.dp_step_token_cap is None

    def test_livelock_guard_bypasses_next_step(self) -> None:
        sched = _FakeScheduler(max_budget=3072, dp_size=8, dp_rank=0)
        sched.waiting.append(_FakeReq("a", 5000))
        sched.waiting.append(_FakeReq("b", 5000))
        coord = pc.PrefillCohortCoordinator(sched)
        coord.on_dp_sync([[10000.0], [30000.0]] + [[10000.0]] * 6, idle=False)
        assert coord.dp_step_token_cap is not None
        coord.on_scheduled(0, was_dp_capped=True, has_compute_work=True)
        limits, was_capped = coord.plan_step(
            prefill_budget=3072,
            has_decodes=False,
            include_waiting=True,
            long_prefill_threshold=256,
        )
        assert not was_capped
        assert sum(limits.values()) == 3072

    def test_dp8_end_to_end_c136_equal_finish(self) -> None:
        """Full 8-rank DP simulation of C=136 with skewed per-rank mix of short
        cached turns and long 5.2K tails verifies zero Wave-2 overflow and
        synchronized completion across all 8 DP ranks."""
        import time

        now = time.time()
        scheds = [
            _FakeScheduler(max_budget=3072, block_size=64, dp_size=8, dp_rank=r)
            for r in range(8)
        ]
        coords = [pc.PrefillCohortCoordinator(s) for s in scheds]
        # Skewed long-req counts per rank: 11..15 long + remaining short = 17/rank.
        long_counts = [11, 12, 13, 14, 15, 13, 12, 14]
        for r, n_long in enumerate(long_counts):
            for i in range(17 - n_long):
                scheds[r].waiting.append(
                    _FakeReq(
                        f"r{r}_s{i}",
                        num_tokens=262144,
                        cached_hit=262144 - (1 if i == 0 else 128),
                        arrival_time=now,
                    )
                )
            for i in range(n_long):
                scheds[r].waiting.append(
                    _FakeReq(
                        f"r{r}_l{i}",
                        num_tokens=262144,
                        cached_hit=262144 - 5243,
                        arrival_time=now,
                    )
                )

        finish_steps: dict[str, int] = {}
        step = 0
        while any(
            (s.waiting or any(q.is_prefill_chunk for q in s.running)) for s in scheds
        ):
            step += 1
            rows = [list(c.local_row()) for c in coords]
            for c in coords:
                c.on_dp_sync(rows, idle=False)
            for s, c in zip(scheds, coords):
                decodes = sum(1 for q in s.running if not q.is_prefill_chunk)
                pf_budget = 3072 - decodes * 3
                limits, _ = c.plan_step(
                    prefill_budget=pf_budget,
                    has_decodes=decodes > 0,
                    include_waiting=True,
                    long_prefill_threshold=256,
                )
                # Apply limits to running prefills.
                for q in s.running:
                    if not q.is_prefill_chunk:
                        continue
                    take = min(
                        q.num_tokens - q.num_computed_tokens,
                        limits.get(q.request_id, q.num_tokens - q.num_computed_tokens),
                    )
                    if take > 0:
                        q.num_computed_tokens += take
                        if q.num_computed_tokens >= q.num_tokens:
                            q.is_prefill_chunk = False
                            finish_steps[q.request_id] = step
                # Apply limits to waiting queue (skipping limit==0).
                skipped: deque[_FakeReq] = deque()
                while s.waiting:
                    q = s.waiting.popleft()
                    lim = limits.get(q.request_id)
                    if lim == 0:
                        skipped.append(q)
                        continue
                    rem = s._get_residual_sjf_tokens(q)
                    take = min(rem, lim) if lim is not None else rem
                    q.num_computed_tokens = (q.num_tokens - rem) + take
                    q.status = RequestStatus.RUNNING
                    if q.num_computed_tokens >= q.num_tokens:
                        q.is_prefill_chunk = False
                        finish_steps[q.request_id] = step
                    else:
                        q.is_prefill_chunk = True
                    s.running.append(q)
                s.waiting = skipped
            assert step <= 32

        assert len(finish_steps) == 136
        # All 136 requests across all 8 skewed DP ranks finish on the exact same
        # final step (0 early leaks, 26 steps for 15 * 5243 / 3072 = 25.6 steps)!
        assert max(finish_steps.values()) <= 28
        assert max(finish_steps.values()) - min(finish_steps.values()) == 0

    def test_penultimate_step_never_completes_columns_early(self) -> None:
        """Non-finishing cohort steps must retain >= 1 token per request so
        sub-block residuals never dump requests into decode 1 step early."""
        # Exact C=176 penultimate-step shape: 20 reqs x 125 tok = 2500 > 2432.
        cands = [pc.CohortCandidate(f"r{i}", 125, 2500.0, True) for i in range(20)]
        limits = pc.plan_cohort_prefill_limits(
            cands,
            prefill_budget=2432,
            free_slots=12,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.06,
            config=pc.PrefillCohortConfig(max_hold_ms=4600.0),
        )
        assert sum(limits.values()) == 2432
        assert all(125 - limits[f"r{i}"] >= 1 for i in range(20))

        # Tight slack case: total_rem=4104 > budget=4096 across 24 reqs.
        cands_tight = [
            pc.CohortCandidate(f"t{i}", 171, 2500.0, True) for i in range(24)
        ]
        limits_tight = pc.plan_cohort_prefill_limits(
            cands_tight,
            prefill_budget=4096,
            free_slots=8,
            block_size=64,
            has_decodes=False,
            long_prefill_threshold=256,
            kv_usage=0.06,
            config=pc.PrefillCohortConfig(max_hold_ms=4600.0),
        )
        assert sum(limits_tight.values()) == 24 * 170
        assert all(171 - limits_tight[f"t{i}"] == 1 for i in range(24))

    def test_dp8_c192_b4096_zero_early_finishers(self) -> None:
        """DP8 C=192 (22..26 reqs/rank, budget=4096, max_hold_ms=4600) finishes
        all 192 requests on the exact same step across all 8 ranks."""
        import time

        now = time.time()
        cfg = pc.PrefillCohortConfig(max_hold_ms=4600.0)
        scheds = [
            _FakeScheduler(max_budget=4096, block_size=64, dp_size=8, dp_rank=r)
            for r in range(8)
        ]
        coords = [pc.PrefillCohortCoordinator(s, config=cfg) for s in scheds]
        counts = [26, 25, 24, 24, 24, 24, 23, 22]
        assert sum(counts) == 192
        for r, n_req in enumerate(counts):
            for i in range(n_req):
                rem = 2500 + ((r * 31 + i * 17) % 300)
                scheds[r].waiting.append(
                    _FakeReq(
                        f"r{r}_{i}",
                        num_tokens=262144,
                        cached_hit=262144 - rem,
                        arrival_time=now,
                    )
                )

        finish_steps: dict[str, int] = {}
        step = 0
        while any(
            (s.waiting or any(q.is_prefill_chunk for q in s.running)) for s in scheds
        ):
            step += 1
            rows = [list(c.local_row()) for c in coords]
            for c in coords:
                c.on_dp_sync(rows, idle=False)
            for s, c in zip(scheds, coords):
                decodes = sum(1 for q in s.running if not q.is_prefill_chunk)
                pf_budget = 4096 - decodes * 3
                limits, _ = c.plan_step(
                    prefill_budget=pf_budget,
                    has_decodes=decodes > 0,
                    include_waiting=True,
                    long_prefill_threshold=256,
                )
                for q in s.running:
                    if not q.is_prefill_chunk:
                        continue
                    take = min(
                        q.num_tokens - q.num_computed_tokens,
                        limits.get(q.request_id, q.num_tokens - q.num_computed_tokens),
                    )
                    if take > 0:
                        q.num_computed_tokens += take
                        if q.num_computed_tokens >= q.num_tokens:
                            q.is_prefill_chunk = False
                            finish_steps[q.request_id] = step
                skipped: deque[_FakeReq] = deque()
                while s.waiting:
                    q = s.waiting.popleft()
                    lim = limits.get(q.request_id)
                    if lim == 0:
                        skipped.append(q)
                        continue
                    rem = s._get_residual_sjf_tokens(q)
                    take = min(rem, lim) if lim is not None else rem
                    q.num_computed_tokens = (q.num_tokens - rem) + take
                    q.status = RequestStatus.RUNNING
                    if q.num_computed_tokens >= q.num_tokens:
                        q.is_prefill_chunk = False
                        finish_steps[q.request_id] = step
                    else:
                        q.is_prefill_chunk = True
                    s.running.append(q)
                s.waiting = skipped
            assert step <= 25

        assert len(finish_steps) == 192
        assert max(finish_steps.values()) <= 18
        assert max(finish_steps.values()) - min(finish_steps.values()) == 0

    def test_tiny_backlog_lighter_rank_stays_below_rem(self) -> None:
        sched = _FakeScheduler(max_budget=4096, block_size=64, dp_size=8, dp_rank=6)
        coord = pc.PrefillCohortCoordinator(sched)
        rows = [[4200.0]] * 6 + [[60.0], [4200.0]]
        coord.on_dp_sync(rows, idle=False)
        assert coord.dp_step_token_cap == 59


class TestEnvAndWiringAudit:
    def test_env_vars_and_compile_factors_registered(self) -> None:
        envs_src = (_REPO_ROOT / "vllm/envs.py").read_text()
        cf_src = (_REPO_ROOT / "vllm/envs_compile_factors.py").read_text()
        for name in ("VLLM_PREFILL_COHORT_SYNC", "VLLM_PREFILL_COHORT_CONFIG"):
            assert f'"{name}"' in envs_src
            assert f'"{name}"' in cf_src

    def test_scheduler_ast_wiring_present(self) -> None:
        sched_src = (_REPO_ROOT / "vllm/v1/core/sched/scheduler.py").read_text()
        tree = ast.parse(sched_src)
        assert tree is not None
        for token in (
            "VLLM_PREFILL_COHORT_SYNC",
            "self.prefill_cohort",
            "COHORT_ROW_SIZE",
            "cohort_limits_active",
            "cohort_dp_capped",
        ):
            assert token in sched_src
