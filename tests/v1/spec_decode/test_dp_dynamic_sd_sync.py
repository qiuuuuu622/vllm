# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DP-synchronized dynamic speculative depth and
DFlash/DSpark target varlen FULL CUDA graph eligibility.

Runs in both full vLLM pytest environments (with torch) and lightweight
pure-Python environments (without torch/CUDA installed).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace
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


def _import_dynamic_utils() -> Any:
    try:
        from vllm.v1.spec_decode.dynamic import utils as dynamic_utils

        return dynamic_utils
    except ModuleNotFoundError:
        return _load_direct(
            "_dynamic_sd_utils", "vllm/v1/spec_decode/dynamic/utils.py"
        )


dyn_utils = _import_dynamic_utils()


def _parse_module(rel_path: str) -> ast.Module:
    return ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _get_class_node(tree: ast.Module, class_name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise AssertionError(f"Class {class_name!r} not found")


def _extract_method(rel_path: str, class_name: str, method_name: str, ns: dict[str, Any]) -> Any:
    """Compile and return an unbound method from source for torch-free tests."""
    cls_node = _get_class_node(_parse_module(rel_path), class_name)
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == method_name:
            mod = ast.Module(body=[item], type_ignores=[])
            ast.fix_missing_locations(mod)
            code = compile(mod, str(_REPO_ROOT / rel_path), "exec")
            exec(code, ns)
            return ns[method_name]
    raise AssertionError(f"Method {class_name}.{method_name} not found")


class _FakeHoldOrPacer:
    def __init__(self, row: tuple[float, ...]) -> None:
        self._row = row
        self.calls: list[tuple[list[list[float]], bool]] = []

    def local_row(self) -> tuple[float, ...]:
        return self._row

    def on_dp_sync(self, rows: list[list[float]], *, idle: bool) -> None:
        self.calls.append((rows, idle))


def _get_scheduler_dp_methods() -> tuple[Any, Any]:
    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        return Scheduler.collect_dp_state, Scheduler.update_dp_state
    except ModuleNotFoundError:
        ns: dict[str, Any] = {
            "Sequence": Any,
            "PREFILL_HOLD_ROW_SIZE": 3,
            "PACE_ROW_SIZE": 3,
            "DP_DYNAMIC_SD_ROW_SIZE": dyn_utils.DP_DYNAMIC_SD_ROW_SIZE,
            "resolve_dp_synced_dynamic_sd_tokens": (
                dyn_utils.resolve_dp_synced_dynamic_sd_tokens
            ),
        }
        collect = _extract_method(
            "vllm/v1/core/sched/scheduler.py", "Scheduler", "collect_dp_state", ns
        )
        update = _extract_method(
            "vllm/v1/core/sched/scheduler.py", "Scheduler", "update_dp_state", ns
        )
        return collect, update


# ---------------------------------------------------------------------------
# 1. DP-synchronized dynamic SD depth resolution
# ---------------------------------------------------------------------------


def test_resolve_dp_synced_dynamic_sd_matches_c33_drain_profile() -> None:
    """Reproduce the c33 d1cecb34 20<->21 tier straddle: all ranks must agree
    on one uniform K bounded by the widest rank's captured decode graph cap."""
    schedule = [(1, 20, 5), (21, 36, 4), (37, 64, 3)]
    lookup = dyn_utils.build_dynamic_sd_schedule_lookup(
        schedule, vllm_max_batch_size=64, vllm_num_speculative_tokens=5
    )

    # Exact s00 running counts observed across c33-172 dp0..dp7.
    s00_running = [21.0, 19.0, 21.0, 21.0, 23.0, 24.0, 17.0, 20.0]
    k_s00 = dyn_utils.resolve_dp_synced_dynamic_sd_tokens(lookup, s00_running)
    assert k_s00 == 4  # max_running=24 -> K=4 (q=5, captured up to 36 reqs)

    # Steady-state 36<->37 straddle across 24 ranks -> K=3 (q=4, up to 64 reqs).
    steady_straddle = [35.0] * 4 + [36.0] * 6 + [37.0] * 8 + [58.0] * 6
    assert dyn_utils.resolve_dp_synced_dynamic_sd_tokens(lookup, steady_straddle) == 3

    # Once every rank drops <= 20, all ranks switch atomically to K=5 (q=6).
    drained = [18.0, 19.0, 20.0, 17.0, 20.0, 15.0, 12.0, 19.0]
    assert dyn_utils.resolve_dp_synced_dynamic_sd_tokens(lookup, drained) == 5

    # Clamps safely above max_batch_size.
    assert dyn_utils.resolve_dp_synced_dynamic_sd_tokens(lookup, [10.0, 80.0]) == 3


@pytest.mark.parametrize(
    "running_counts",
    [
        [],
        [0.0, 0.0, 0.0],
        [-1.0, 12.0],
        [float("nan"), 12.0],
        [float("inf"), 12.0],
    ],
)
def test_resolve_dp_synced_dynamic_sd_fails_open_on_idle_or_invalid(
    running_counts: list[float],
) -> None:
    lookup = dyn_utils.build_dynamic_sd_schedule_lookup(
        [(1, 20, 5), (21, 64, 3)],
        vllm_max_batch_size=64,
        vllm_num_speculative_tokens=5,
    )
    assert dyn_utils.resolve_dp_synced_dynamic_sd_tokens(lookup, running_counts) is None


def test_resolve_dp_synced_dynamic_sd_invariant_fits_uniform_cg_cap() -> None:
    """For every per-rank batch distribution, the synced K's uniform FULL CG
    request cap is >= max_r(running_r), preventing uniform graph misses."""
    schedule = [(1, 20, 5), (21, 36, 4), (37, 64, 3)]
    lookup = dyn_utils.build_dynamic_sd_schedule_lookup(
        schedule, vllm_max_batch_size=64, vllm_num_speculative_tokens=5
    )
    spec_cfg = SimpleNamespace(
        dynamic_speculative_tokens=False,
        num_speculative_tokens_per_batch_size=schedule,
    )
    max_reqs_by_q = dyn_utils.get_dynamic_sd_cudagraph_query_lens(
        spec_cfg, max_batch_size=64, max_k=5
    )
    for max_b in range(1, 65):
        running_counts = [float(max(1, max_b - i * 3)) for i in range(8)]
        running_counts[0] = float(max_b)
        k = dyn_utils.resolve_dp_synced_dynamic_sd_tokens(lookup, running_counts)
        assert k is not None
        assert max_reqs_by_q[k + 1] >= max_b


# ---------------------------------------------------------------------------
# 2. Scheduler collect_dp_state / update_dp_state composition
# ---------------------------------------------------------------------------


def test_scheduler_dp_state_syncs_dynamic_sd_alone_and_with_hold_pacer() -> None:
    collect_dp_state, update_dp_state = _get_scheduler_dp_methods()
    lookup = dyn_utils.build_dynamic_sd_schedule_lookup(
        [(1, 20, 5), (21, 36, 4), (37, 64, 3)],
        vllm_max_batch_size=64,
        vllm_num_speculative_tokens=5,
    )

    # Case A: dynamic SD sync only (no hold/pacer).
    sched_a = SimpleNamespace(
        prefill_hold=None,
        dp_prefill_pacer=None,
        _dp_sync_dynamic_sd=True,
        _dp_synced_num_spec_tokens=None,
        dynamic_sd_lookup=lookup,
        running=[object()] * 19,
    )
    assert collect_dp_state(sched_a) == (19.0,)
    update_dp_state(sched_a, [[24.0], [19.0], [17.0]], all_idle=False)
    assert sched_a._dp_synced_num_spec_tokens == 4
    update_dp_state(sched_a, [[20.0], [19.0], [17.0]], all_idle=False)
    assert sched_a._dp_synced_num_spec_tokens == 5
    # Idle wave reset clears cached depth.
    update_dp_state(sched_a, [[0.0], [0.0], [0.0]], all_idle=True)
    assert sched_a._dp_synced_num_spec_tokens is None

    # Case B: composed with both prefill_hold and dp_prefill_pacer.
    hold = _FakeHoldOrPacer((1.0, 2.0, 3.0))
    pacer = _FakeHoldOrPacer((4.0, 5.0, 6.0))
    sched_b = SimpleNamespace(
        prefill_hold=hold,
        dp_prefill_pacer=pacer,
        _dp_sync_dynamic_sd=True,
        _dp_synced_num_spec_tokens=None,
        dynamic_sd_lookup=lookup,
        running=[object()] * 18,
    )
    assert collect_dp_state(sched_b) == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 18.0)
    gathered = [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 18.0],
        [7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 40.0],
    ]
    update_dp_state(sched_b, gathered, all_idle=False)
    assert sched_b._dp_synced_num_spec_tokens == 3
    assert hold.calls[-1] == ([[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]], False)
    assert pacer.calls[-1] == ([[4.0, 5.0, 6.0], [10.0, 11.0, 12.0]], False)

    # Malformed row width fails open safely for all three consumers.
    update_dp_state(sched_b, [[1.0, 2.0]], all_idle=False)
    assert sched_b._dp_synced_num_spec_tokens is None
    assert hold.calls[-1] == ([], True)
    assert pacer.calls[-1] == ([], True)

    # Disabled DP sync returns None (preserves default dp_sync_interval cadence).
    sched_off = SimpleNamespace(
        prefill_hold=None,
        dp_prefill_pacer=None,
        _dp_sync_dynamic_sd=False,
        _dp_synced_num_spec_tokens=None,
        dynamic_sd_lookup=lookup,
        running=[object()] * 18,
    )
    assert collect_dp_state(sched_off) is None


# ---------------------------------------------------------------------------
# 3. DFlash / DSpark target varlen FULL CG eligibility & env registration
# ---------------------------------------------------------------------------


def test_dflash_and_dspark_varlen_target_graph_flags() -> None:
    """DFlash/DSpark must allow target varlen FULL decode graphs and check
    only target attention layers (draft layers run their own uniform graphs)."""
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
        from vllm.v1.worker.gpu.spec_decode.speculator import (
            BaseSpeculator,
            DraftModelSpeculator,
        )

        assert BaseSpeculator.supports_varlen_target_graphs is True
        assert BaseSpeculator.uses_target_varlen_graphs is False
        assert DraftModelSpeculator.supports_varlen_target_graphs is False
        assert DraftModelSpeculator.uses_target_varlen_graphs is True
        assert DFlashSpeculator.supports_varlen_target_graphs is True
        assert DFlashSpeculator.uses_target_varlen_graphs is False
        assert DSparkSpeculator.supports_varlen_target_graphs is True
        assert DSparkSpeculator.uses_target_varlen_graphs is False
    except ModuleNotFoundError:
        # Pure-Python AST verification when torch is absent.
        def _bool_attr(rel_path: str, cls_name: str, attr: str) -> bool:
            cls = _get_class_node(_parse_module(rel_path), cls_name)
            for stmt in cls.body:
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == attr
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, bool)
                ):
                    return stmt.value.value
            raise AssertionError(f"{cls_name}.{attr} missing in {rel_path}")

        spec_path = "vllm/v1/worker/gpu/spec_decode/speculator.py"
        dflash_path = "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py"
        assert _bool_attr(spec_path, "BaseSpeculator", "supports_varlen_target_graphs") is True
        assert _bool_attr(spec_path, "BaseSpeculator", "uses_target_varlen_graphs") is False
        assert _bool_attr(spec_path, "DraftModelSpeculator", "supports_varlen_target_graphs") is False
        assert _bool_attr(spec_path, "DraftModelSpeculator", "uses_target_varlen_graphs") is True
        assert _bool_attr(dflash_path, "DFlashSpeculator", "supports_varlen_target_graphs") is True
        assert _bool_attr(dflash_path, "DFlashSpeculator", "uses_target_varlen_graphs") is False


def test_supports_varlen_decode_cudagraphs_respects_checked_layer_names() -> None:
    """Draft-only XQA/non-varlen layers must not veto target varlen graphs when
    checked_layer_names restricts validation to target layers."""
    attn_src = (_REPO_ROOT / "vllm/v1/worker/gpu/attn_utils.py").read_text(
        encoding="utf-8"
    )
    runner_src = (_REPO_ROOT / "vllm/v1/worker/gpu/model_runner.py").read_text(
        encoding="utf-8"
    )
    assert "checked_layer_names: set[str] | None = None" in attn_src
    assert "checked_layer_names=checked_layer_names" in attn_src
    assert "self.speculator.uses_target_varlen_graphs" in runner_src
    assert "else target_attn_layer_names" in runner_src

    try:
        from vllm.v1.attention.backend import AttentionCGSupport
        from vllm.v1.worker.gpu.attn_utils import supports_varlen_decode_cudagraphs
    except ModuleNotFoundError:
        return

    class _TargetBuilder:
        @staticmethod
        def get_cudagraph_support(_cfg: Any, _spec: Any) -> Any:
            return AttentionCGSupport.ALWAYS

    class _DraftXQABuilder:
        @staticmethod
        def get_cudagraph_support(_cfg: Any, _spec: Any) -> Any:
            return AttentionCGSupport.UNIFORM_BATCH

        @staticmethod
        def get_varlen_cudagraph_max_query_len(_cfg: Any, _spec: Any) -> None:
            return None

    target_group = SimpleNamespace(
        layer_names=["model.layers.0.self_attn"],
        kv_cache_spec=None,
        backend=SimpleNamespace(__name__="TargetSparse"),
        metadata_builders=[_TargetBuilder()],
        get_metadata_builder=lambda _i: _TargetBuilder(),
    )
    draft_group = SimpleNamespace(
        layer_names=["draft.layers.0.self_attn"],
        kv_cache_spec=None,
        backend=SimpleNamespace(__name__="DraftXQA"),
        metadata_builders=[_DraftXQABuilder()],
        get_metadata_builder=lambda _i: _DraftXQABuilder(),
    )
    groups = [[target_group, draft_group]]
    additional = (AttentionCGSupport.ALWAYS, None)
    # Without layer filtering (AR drafter), draft XQA vetoes varlen graphs.
    assert (
        supports_varlen_decode_cudagraphs(groups, None, 6, additional)  # type: ignore[arg-type]
        is False
    )
    # With target-only filtering (DFlash/DSpark), target varlen graphs are enabled.
    assert (
        supports_varlen_decode_cudagraphs(
            groups,  # type: ignore[arg-type]
            None,  # type: ignore[arg-type]
            6,
            additional,
            checked_layer_names={"model.layers.0.self_attn"},
        )
        is True
    )


def test_dp_sync_dynamic_spec_depth_env_registered() -> None:
    envs_src = (_REPO_ROOT / "vllm/envs.py").read_text(encoding="utf-8")
    factors_src = (_REPO_ROOT / "vllm/envs_compile_factors.py").read_text(
        encoding="utf-8"
    )
    assert "VLLM_DP_SYNC_DYNAMIC_SPEC_DEPTH: bool = True" in envs_src
    assert '"VLLM_DP_SYNC_DYNAMIC_SPEC_DEPTH": lambda:' in envs_src
    assert '"VLLM_DP_SYNC_DYNAMIC_SPEC_DEPTH":' in factors_src
