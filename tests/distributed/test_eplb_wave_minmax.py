# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Cross-GPU Wave-Level Min-Max EPLB & Reverse-LPT
wave shaping (engine/vllm#33).

Runnable directly under full vLLM pytest OR standalone CPU torch/numpy.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_eplb_modules() -> tuple[Any, Any, Any]:
    """Import envs, envs_compile_factors, and DefaultEplbPolicy with minimal
    deps so CPU-only test environments without full vllm.config extras work."""
    try:
        from vllm import envs as envs_mod
        from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
        from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

        return envs_mod, (COMPILE_FACTORS, NOT_COMPILE_FACTORS), DefaultEplbPolicy
    except ModuleNotFoundError:
        pass

    def _load_file(mod_name: str, rel_path: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    # Lightweight namespace package shells to avoid triggering vllm.config.
    for pkg in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.eplb",
        "vllm.distributed.eplb.policy",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(_REPO_ROOT / pkg.replace(".", "/"))]  # type: ignore[attr-defined]
            sys.modules[pkg] = m

    envs_mod = _load_file("vllm.envs", "vllm/envs.py")
    sys.modules["vllm"].envs = envs_mod  # type: ignore[attr-defined]
    factors_mod = _load_file(
        "vllm.envs_compile_factors", "vllm/envs_compile_factors.py"
    )
    _load_file(
        "vllm.distributed.eplb.policy.abstract",
        "vllm/distributed/eplb/policy/abstract.py",
    )
    default_mod = _load_file(
        "vllm.distributed.eplb.policy.default",
        "vllm/distributed/eplb/policy/default.py",
    )
    return (
        envs_mod,
        (factors_mod.COMPILE_FACTORS, factors_mod.NOT_COMPILE_FACTORS),
        default_mod.DefaultEplbPolicy,
    )


_ENVS, (_COMPILE_FACTORS, _NOT_COMPILE_FACTORS), DefaultEplbPolicy = (
    _load_eplb_modules()
)


def _zipf_weights(
    num_layers: int, num_experts: int, alpha: float, seed: int = 2026
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = 1.0 / (np.arange(1, num_experts + 1, dtype=np.float64) ** alpha)
    rows = [rng.permutation(base) * 10000.0 for _ in range(num_layers)]
    return np.stack(rows)


def _wave_metrics(
    weight: np.ndarray,
    phy2log: np.ndarray,
    num_gpus: int,
    wave_caps: tuple[int, ...],
) -> dict[str, Any]:
    """Compute exact per-GPU and per-wave load metrics from phy2log."""
    num_layers, num_logical = weight.shape
    num_phy = phy2log.shape[1]
    slots_per_gpu = num_phy // num_gpus
    num_waves = len(wave_caps)
    starts = np.cumsum((0,) + wave_caps[:-1])
    ends = starts + np.array(wave_caps)

    gpu_loads = np.zeros((num_layers, num_gpus), dtype=np.float64)
    wave_loads = np.zeros((num_layers, num_gpus, num_waves), dtype=np.float64)
    for layer_idx in range(num_layers):
        counts = np.bincount(phy2log[layer_idx], minlength=num_logical)
        assert np.all(counts >= 1)
        eff_w = weight[layer_idx] / counts
        placed_w = eff_w[phy2log[layer_idx]].reshape(num_gpus, slots_per_gpu)
        gpu_loads[layer_idx] = placed_w.sum(axis=1)
        for wi in range(num_waves):
            wave_loads[layer_idx, :, wi] = placed_w[:, starts[wi] : ends[wi]].sum(
                axis=1
            )

    gpu_mean = gpu_loads.mean(axis=1)
    gpu_max = gpu_loads.max(axis=1)
    w_mean = wave_loads.mean(axis=1)
    w_max = wave_loads.max(axis=1)
    return {
        "gpu_loads": gpu_loads,
        "wave_loads": wave_loads,
        "gpu_max_per_layer": gpu_max,
        "gpu_imb": float((gpu_max / np.maximum(gpu_mean, 1e-12)).mean()),
        "wave_imb": (w_max / np.maximum(w_mean, 1e-12)).mean(axis=0),
        "wave_mean_share": (
            w_mean / np.maximum(w_mean.sum(axis=1, keepdims=True), 1e-12)
        ).mean(axis=0),
        "wave_max_share": (
            w_max / np.maximum(w_mean.sum(axis=1, keepdims=True), 1e-12)
        ).mean(axis=0),
        "crit_sum": float(
            (w_max.sum(axis=1) / np.maximum(gpu_mean, 1e-12)).mean()
        ),
        "w0_gt_w1_layers": int((w_max[:, 0] > w_max[:, 1]).sum()),
    }


def test_wave_minmax_env_registration_and_default_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_EPLB_WAVE_MINMAX", raising=False)
    assert _ENVS.VLLM_EPLB_WAVE_MINMAX is False
    assert "VLLM_EPLB_WAVE_MINMAX" in _NOT_COMPILE_FACTORS
    assert "VLLM_EPLB_WAVE_MINMAX" not in _COMPILE_FACTORS

    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("VLLM_EPLB_WAVE_MINMAX", truthy)
        assert _ENVS.VLLM_EPLB_WAVE_MINMAX is True
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VLLM_EPLB_WAVE_MINMAX", falsy)
        assert _ENVS.VLLM_EPLB_WAVE_MINMAX is False


def test_wave_minmax_default_off_preserves_bit_exact_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "3")
    monkeypatch.delenv("VLLM_EPLB_WAVE_MINMAX", raising=False)
    monkeypatch.delenv("VLLM_EPLB_MIN_MIGRATION_MATCH", raising=False)

    w = _zipf_weights(4, 384, alpha=0.8, seed=7)
    base_a = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w, num_physical_experts=432, num_groups=24, num_nodes=3, num_gpus=24
    )
    monkeypatch.setenv("VLLM_EPLB_WAVE_MINMAX", "0")
    base_b = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w, num_physical_experts=432, num_groups=24, num_nodes=3, num_gpus=24
    )
    assert np.array_equal(base_a, base_b)


@pytest.mark.parametrize("alpha", [0.6, 0.8, 1.0])
def test_wave_minmax_40l_24gpu_invariants_and_gains(
    monkeypatch: pytest.MonkeyPatch, alpha: float
) -> None:
    """Verify 40-layer 24-GPU (3-node, 384->432, 6+6+6) exact conservation,
    zero per-GPU regression, Cold-W0 / Hot-W1 / Cool-W2 shaping, and wave
    straggler reduction."""
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "3")
    monkeypatch.delenv("VLLM_EPLB_MIN_MIGRATION_MATCH", raising=False)

    w = _zipf_weights(40, 384, alpha=alpha, seed=2026)

    monkeypatch.setenv("VLLM_EPLB_WAVE_MINMAX", "0")
    p_base = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w, num_physical_experts=432, num_groups=24, num_nodes=3, num_gpus=24
    )
    monkeypatch.setenv("VLLM_EPLB_WAVE_MINMAX", "1")
    p_opt = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w, num_physical_experts=432, num_groups=24, num_nodes=3, num_gpus=24
    )
    # 100% deterministic across repeated invocations.
    p_opt_repeat = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w, num_physical_experts=432, num_groups=24, num_nodes=3, num_gpus=24
    )
    assert np.array_equal(p_opt, p_opt_repeat)

    # Exact per-node expert multiset & replica count conservation.
    base_nodes = p_base.reshape(40, 3, 144)
    opt_nodes = p_opt.reshape(40, 3, 144)
    for l_idx in range(40):
        assert np.array_equal(
            np.bincount(p_base[l_idx], minlength=384),
            np.bincount(p_opt[l_idx], minlength=384),
        )
        for n_idx in range(3):
            assert np.array_equal(
                np.sort(base_nodes[l_idx, n_idx]),
                np.sort(opt_nodes[l_idx, n_idx]),
            )

    m_base = _wave_metrics(w, p_base, num_gpus=24, wave_caps=(6, 6, 6))
    m_opt = _wave_metrics(w, p_opt, num_gpus=24, wave_caps=(6, 6, 6))

    # Per-GPU max load never regresses on ANY layer.
    assert np.all(
        m_opt["gpu_max_per_layer"] <= m_base["gpu_max_per_layer"] * (1.0 + 1e-6)
    )
    assert m_opt["gpu_imb"] <= m_base["gpu_imb"] + 1e-6

    # Reversed LPT eliminates W0 > W1 across all 40 layers.
    assert m_opt["w0_gt_w1_layers"] == 0
    assert m_base["w0_gt_w1_layers"] >= 20

    # Cold-W0 / Hot-W1 / Cool-W2 profile: W0 peak cut >10%, W2 peak reduced,
    # and cross-GPU critical-path wave peak sum strictly lower than baseline.
    assert m_opt["wave_max_share"][0] < m_base["wave_max_share"][0] * 0.90
    assert m_opt["wave_max_share"][2] < m_base["wave_max_share"][2]
    assert m_opt["crit_sum"] < m_base["crit_sum"]
    assert float(m_opt["wave_imb"].mean()) < float(m_base["wave_imb"].mean())


def test_wave_minmax_compatible_with_min_migration_and_wave_slot_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure match_bins_min_migration and preserve_intragpu_slots_by_wave keep
    all per-GPU and per-wave load sums invariant."""
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", "3")
    monkeypatch.setenv("VLLM_EPLB_WAVE_MINMAX", "1")
    monkeypatch.setenv("VLLM_EPLB_MIN_MIGRATION_MATCH", "1")

    w1 = _zipf_weights(6, 384, alpha=0.8, seed=11)
    w2 = _zipf_weights(6, 384, alpha=0.8, seed=12)

    p1 = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w1, num_physical_experts=432, num_groups=24, num_nodes=3, num_gpus=24
    )
    p2_raw = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w2,
        num_physical_experts=432,
        num_groups=24,
        num_nodes=3,
        num_gpus=24,
        old_phy2log=p1,
    )
    p2_preserved = DefaultEplbPolicy.preserve_intragpu_slots_by_wave(
        p2_raw, num_ranks=24, old_phy2log=p1, wave_caps=(6, 6, 6)
    )

    m_raw = _wave_metrics(w2, p2_raw, num_gpus=24, wave_caps=(6, 6, 6))
    m_pres = _wave_metrics(w2, p2_preserved, num_gpus=24, wave_caps=(6, 6, 6))
    np.testing.assert_allclose(m_raw["wave_loads"], m_pres["wave_loads"], rtol=1e-7)
    assert m_pres["w0_gt_w1_layers"] == 0


@pytest.mark.parametrize(
    "desc,layers,experts,replicas,groups,nodes,gpus,waves,draft,uneven,caps",
    [
        ("zeros_3w", 2, 48, 54, 6, 3, 3, 3, "0", "0", (6, 6, 6)),
        ("uniform_3w", 2, 96, 108, 6, 3, 6, 3, "0", "0", (6, 6, 6)),
        ("single_node_8gpu", 3, 128, 144, 8, 1, 8, 3, "0", "0", (6, 6, 6)),
        ("draft_4_3", 3, 48, 56, 4, 2, 8, 2, "1", "0", (4, 3)),
        ("uneven_9_9_8", 2, 192, 208, 8, 2, 8, 3, "0", "1", (9, 9, 8)),
        ("tiny_1_1_1", 2, 6, 6, 2, 2, 2, 3, "0", "0", (1, 1, 1)),
    ],
)
def test_wave_minmax_edge_cases_and_non_uniform_waves(
    monkeypatch: pytest.MonkeyPatch,
    desc: str,
    layers: int,
    experts: int,
    replicas: int,
    groups: int,
    nodes: int,
    gpus: int,
    waves: int,
    draft: str,
    uneven: str,
    caps: tuple[int, ...],
) -> None:
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE", "1")
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES", str(waves))
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_DRAFT_EXPERT_PIPELINE", draft)
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_ALLOW_UNEVEN", uneven)
    monkeypatch.setenv("VLLM_EPLB_WAVE_MINMAX", "1")
    monkeypatch.delenv("VLLM_EPLB_MIN_MIGRATION_MATCH", raising=False)

    if desc == "zeros_3w":
        w = np.zeros((layers, experts), dtype=np.float64)
    elif desc == "uniform_3w":
        w = np.ones((layers, experts), dtype=np.float64) * 50.0
    else:
        w = _zipf_weights(layers, experts, alpha=0.9, seed=99)

    p_opt = DefaultEplbPolicy.rebalance_experts_hierarchical(
        w,
        num_physical_experts=replicas,
        num_groups=groups,
        num_nodes=nodes,
        num_gpus=gpus,
    )
    assert p_opt.shape == (layers, replicas)
    for l_idx in range(layers):
        counts = np.bincount(p_opt[l_idx], minlength=experts)
        assert np.all(counts >= 1)
        assert int(counts.sum()) == replicas

    if desc != "zeros_3w":
        m = _wave_metrics(w, p_opt, num_gpus=gpus, wave_caps=caps)
        assert np.isfinite(m["gpu_imb"])
        assert np.isfinite(m["crit_sum"])
        if len(caps) == 3 and len(set(caps)) == 1 and caps[0] >= 2:
            assert m["w0_gt_w1_layers"] == 0
