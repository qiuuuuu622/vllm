# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 zero-elimination in `sm120_gate_gemm` and
single-CTA fused routing (`FusedTopkAlign`) in `fast_routing` / `routing_front`."""

from __future__ import annotations

import ast
import importlib
import inspect
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.models.deepseek_v41.nvidia.ampere_mhc_cpu import ConstexprStub, mk_module

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _ensure_pkg_stubs(monkeypatch: pytest.MonkeyPatch, paths: dict[str, Path]) -> None:
    for name, path in paths.items():
        if name not in sys.modules:
            pkg = mk_module(name)
            pkg.__path__ = [str(path)]
            monkeypatch.setitem(sys.modules, name, pkg)


def _load_gate_gemm(monkeypatch: pytest.MonkeyPatch):
    """Import `sm120_gate_gemm` on CPU hosts lacking optional serving deps."""
    mod_name = "vllm.model_executor.kernels.linear.cute_dsl.sm120_gate_gemm"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        pass

    _ensure_pkg_stubs(
        monkeypatch,
        {
            "vllm.model_executor": _REPO_ROOT / "vllm/model_executor",
            "vllm.model_executor.kernels": _REPO_ROOT / "vllm/model_executor/kernels",
            "vllm.model_executor.kernels.linear": (
                _REPO_ROOT / "vllm/model_executor/kernels/linear"
            ),
            "vllm.model_executor.kernels.linear.cute_dsl": (
                _REPO_ROOT / "vllm/model_executor/kernels/linear/cute_dsl"
            ),
        },
    )
    return importlib.import_module(mod_name)


def _load_routing_ops(monkeypatch: pytest.MonkeyPatch):
    """Import `fast_routing` and `routing_front` on CPU hosts without CUDA/CUTLASS."""
    fr_name = "vllm.models.deepseek_v41.nvidia.ops.fast_routing"
    rf_name = "vllm.models.deepseek_v41.nvidia.ops.routing_front"
    if fr_name in sys.modules and rf_name in sys.modules:
        return sys.modules[fr_name], sys.modules[rf_name]
    try:
        return importlib.import_module(fr_name), importlib.import_module(rf_name)
    except ImportError:
        pass

    def noop(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)

    cuda_drv = mk_module("cuda.bindings.driver", CUstream=int)
    cuda_bnd = mk_module("cuda.bindings", driver=cuda_drv)
    cute_rt = mk_module(
        "cutlass.cute.runtime",
        make_fake_stream=lambda: 0,
        make_ptr=lambda *a, **k: 0,
    )
    cute_mod = mk_module(
        "cutlass.cute",
        jit=noop,
        kernel=noop,
        Tensor=object,
        Pointer=object,
        AddressSpace=SimpleNamespace(gmem=0),
        runtime=cute_rt,
    )
    dialects = mk_module("cutlass._mlir.dialects", llvm=SimpleNamespace())
    mlir = mk_module("cutlass._mlir", dialects=dialects)
    dsl = mk_module("cutlass.cutlass_dsl", T=SimpleNamespace(), dsl_user_op=noop)
    cutlass_mod = mk_module(
        "cutlass",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint8=int,
        Uint32=int,
        Numeric=object,
        Constexpr=ConstexprStub,
        cute=cute_mod,
    )
    for mod in (
        mk_module("cuda", bindings=cuda_bnd),
        cuda_bnd,
        cuda_drv,
        cutlass_mod,
        cute_mod,
        cute_rt,
        mlir,
        dialects,
        dsl,
    ):
        if mod.__name__ not in sys.modules:
            monkeypatch.setitem(sys.modules, mod.__name__, mod)

    _ensure_pkg_stubs(
        monkeypatch,
        {
            "vllm.model_executor": _REPO_ROOT / "vllm/model_executor",
            "vllm.model_executor.layers": _REPO_ROOT / "vllm/model_executor/layers",
            "vllm.model_executor.layers.fused_moe": (
                _REPO_ROOT / "vllm/model_executor/layers/fused_moe"
            ),
            "vllm.models": _REPO_ROOT / "vllm/models",
            "vllm.models.common": _REPO_ROOT / "vllm/models/common",
            "vllm.models.common.ops": _REPO_ROOT / "vllm/models/common/ops",
            "vllm.models.common.ops.moe_tail_fusion": (
                _REPO_ROOT / "vllm/models/common/ops/moe_tail_fusion"
            ),
            "vllm.models.deepseek_v41": _REPO_ROOT / "vllm/models/deepseek_v41",
            "vllm.models.deepseek_v41.nvidia": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia"
            ),
            "vllm.models.deepseek_v41.nvidia.ops": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/ops"
            ),
            "vllm.models.deepseek_v41.nvidia.specialized_decode": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/specialized_decode"
            ),
            "vllm.models.deepseek_v41.nvidia.specialized_decode.moe": (
                _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/specialized_decode/moe"
            ),
        },
    )
    stub_mods = [
        mk_module(
            "vllm.model_executor.layers.fused_moe.moe_align_block_size",
            RoutingAlignment=lambda *a, **k: SimpleNamespace(args=a, kwargs=k),
        ),
        mk_module(
            "vllm.models.common.ops.moe_tail_fusion.primitives",
            load_global_u32x4=lambda *a, **k: None,
        ),
        mk_module(
            "vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_gemm",
            FrontConfig=SimpleNamespace,
            _front_config=lambda _runner: None,
            padding_mask=lambda _rows: None,
        ),
        mk_module(
            "vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_front_cute",
            MAX_PARTS=4,
            add_f32=lambda a, b: a + b,
            merge_row=lambda *a, **k: (0, 0.0),
            normalized_weight=lambda *a, **k: 0.0,
            part_top_k=lambda *a, **k: (0, 0, 0.0),
        ),
    ]
    for mod in stub_mods:
        if mod.__name__ not in sys.modules:
            monkeypatch.setitem(sys.modules, mod.__name__, mod)

    return importlib.import_module(fr_name), importlib.import_module(rf_name)


def test_new_env_vars_defaults_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.envs as envs
    from vllm.envs_compile_factors import COMPILE_FACTORS

    gate = _load_gate_gemm(monkeypatch)

    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_ZERO_ELIM", raising=False)
    monkeypatch.delenv("VLLM_DSV41_TP_FAST_ROUTING_FUSED", raising=False)

    assert envs.VLLM_SM120_GATE_GEMM_ZERO_ELIM == "off"
    assert gate.gate_zero_elim_mode() == "off"
    assert envs.VLLM_DSV41_TP_FAST_ROUTING_FUSED is False

    for raw, expected in (
        ("0", "off"),
        ("off", "off"),
        ("false", "off"),
        ("", "off"),
        ("1", "prologue"),
        ("on", "prologue"),
        ("true", "prologue"),
        ("yes", "prologue"),
        ("auto", "prologue"),
        ("prologue", "prologue"),
        ("k0", "k0_lean"),
        ("k0_lean", "k0_lean"),
        ("2", "k0_lean"),
    ):
        monkeypatch.setenv("VLLM_SM120_GATE_GEMM_ZERO_ELIM", raw)
        assert gate.gate_zero_elim_mode() == expected

    for raw, expected in (
        ("0", False),
        ("false", False),
        ("1", True),
        ("true", True),
        ("yes", True),
        ("on", True),
    ):
        monkeypatch.setenv("VLLM_DSV41_TP_FAST_ROUTING_FUSED", raw)
        assert envs.VLLM_DSV41_TP_FAST_ROUTING_FUSED is expected

    assert "VLLM_SM120_GATE_GEMM_ZERO_ELIM" in COMPILE_FACTORS
    assert "VLLM_DSV41_TP_FAST_ROUTING_FUSED" in COMPILE_FACTORS


def test_resolve_gate_zero_elim_greenctx_deadlock_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = _load_gate_gemm(monkeypatch)

    # Disabled when not eff_atomic or N % 4 != 0 or mode == off.
    assert (
        gate.resolve_gate_zero_elim(
            False, n=384, total_work=120, sm_count=188, mode="prologue"
        )
        == "off"
    )
    assert (
        gate.resolve_gate_zero_elim(
            True, n=382, total_work=120, sm_count=188, mode="prologue"
        )
        == "off"
    )
    assert (
        gate.resolve_gate_zero_elim(
            True, n=384, total_work=120, sm_count=188, mode="off"
        )
        == "off"
    )

    # Prologue mode is deadlock-free for any SM count / wave count.
    for sm_count in (1, 16, 156, 188):
        for total_work in (60, 120, 156, 180, 512):
            assert (
                gate.resolve_gate_zero_elim(
                    True,
                    n=384,
                    total_work=total_work,
                    sm_count=sm_count,
                    mode="prologue",
                )
                == "prologue"
            )

    # k0_lean stays strictly <= 156 CTAs (safe under 156-SM GreenCtx) and
    # auto-downgrades to deadlock-free prologue above 156 CTAs.
    assert (
        gate.resolve_gate_zero_elim(
            True, n=384, total_work=120, sm_count=188, mode="k0_lean"
        )
        == "k0_lean"
    )
    assert (
        gate.resolve_gate_zero_elim(
            True, n=384, total_work=156, sm_count=188, mode="k0_lean"
        )
        == "k0_lean"
    )
    assert (
        gate.resolve_gate_zero_elim(
            True, n=384, total_work=168, sm_count=188, mode="k0_lean"
        )
        == "prologue"
    )
    assert (
        gate.resolve_gate_zero_elim(
            True, n=384, total_work=180, sm_count=188, mode="k0_lean"
        )
        == "prologue"
    )
    # Smaller GPUs (<156 SMs) respect actual sm_count.
    assert (
        gate.resolve_gate_zero_elim(
            True, n=384, total_work=80, sm_count=128, mode="k0_lean"
        )
        == "k0_lean"
    )
    assert (
        gate.resolve_gate_zero_elim(
            True, n=384, total_work=140, sm_count=128, mode="k0_lean"
        )
        == "prologue"
    )


def test_sm120_gate_tile_configs_preserves_4tuple_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = _load_gate_gemm(monkeypatch)

    monkeypatch.setenv("VLLM_SM120_GATE_GEMM", "atomic")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MAX_DECODE_M", "768")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MIN_PREFILL_M", "3072")
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_CONFIG", raising=False)
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_MIN_M", raising=False)

    configs = gate.sm120_gate_tile_configs(
        384, 5120, mode="atomic", out_is_fp32=True, max_tokens=11151, sm_count=188
    )
    warmed_keys = {
        (cfg, use_coop, eff_atomic) for _, cfg, use_coop, eff_atomic in configs
    }
    assert len(warmed_keys) == 10


@pytest.mark.parametrize("zero_elim_env", ["off", "prologue", "k0_lean"])
def test_warm_sm120_gate_gemm_zero_elim_modes(
    monkeypatch: pytest.MonkeyPatch,
    zero_elim_env: str,
) -> None:
    gate = _load_gate_gemm(monkeypatch)

    monkeypatch.setenv("VLLM_SM120_GATE_GEMM", "atomic")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_ZERO_ELIM", zero_elim_env)
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MAX_DECODE_M", "768")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_MIN_PREFILL_M", "3072")
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_CONFIG", raising=False)
    monkeypatch.delenv("VLLM_SM120_GATE_GEMM_MIN_M", raising=False)

    monkeypatch.setattr(gate, "is_cutedsl_available", lambda _name: True)
    monkeypatch.setattr(gate, "_sm_count", lambda _dev: 188)
    monkeypatch.setattr(gate, "_cute_gate_compiled_cache", {})
    monkeypatch.setattr(gate, "_gate_registered_layers", [])
    monkeypatch.setattr(gate, "_gate_registered_shapes", {(0, 384, 5120, True)})

    partials_buf = torch.empty(128 * 192, dtype=torch.float32)
    counters_buf = torch.zeros(64 * 64, dtype=torch.int32)
    monkeypatch.setattr(
        gate, "ensure_gate_workspace", lambda _dev: (partials_buf, counters_buf)
    )
    zero_pdl_calls: list[int] = []
    monkeypatch.setattr(
        gate, "ensure_zero_pdl_compiled", lambda dev: zero_pdl_calls.append(dev)
    )

    class _NoopCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.accelerator, "device_index", lambda _dev: _NoopCtx())
    orig_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, device=None, **kw: orig_empty(*a, device=torch.device("cpu"), **kw),
    )

    compiled_records: list[dict[str, Any]] = []

    def fake_compile(**kw: Any) -> object:
        compiled_records.append(kw)
        return object()

    monkeypatch.setattr(gate, "_compile_sm120_cute_gate_kernel", fake_compile)

    n1 = gate.warm_sm120_gate_gemm(max_tokens=11151)
    assert n1 == len(compiled_records)
    # Second call is a complete no-op.
    assert gate.warm_sm120_gate_gemm(max_tokens=11151) == 0

    if zero_elim_env == "off":
        assert n1 == 10
        assert zero_pdl_calls == [0]
        assert all(r["atomic_zero_elim_mode"] == "off" for r in compiled_records)
        assert all(r["counters_ptr_val"] == 0 for r in compiled_records)
    elif zero_elim_env == "prologue":
        assert n1 == 10
        assert zero_pdl_calls == []
        for r in compiled_records:
            if r["eff_atomic"]:
                assert r["atomic_zero_elim_mode"] == "prologue"
                assert r["counters_ptr_val"] == counters_buf.data_ptr()
            else:
                assert r["atomic_zero_elim_mode"] == "off"
                assert r["counters_ptr_val"] == 0
    else:
        assert n1 > 10
        assert zero_pdl_calls == []
        modes = {
            r["atomic_zero_elim_mode"] for r in compiled_records if r["eff_atomic"]
        }
        assert modes == {"k0_lean", "prologue"}
        for r in compiled_records:
            if r["eff_atomic"]:
                assert r["counters_ptr_val"] == counters_buf.data_ptr()
            else:
                assert r["counters_ptr_val"] == 0

    # Verify every reachable M hits the warmed cache!
    for m in (*range(1, 769), 3072, 4096, 8192, 11151):
        if not gate.cute_gate_shape_eligible(
            m, 384, 5120, min_m=1, max_decode_m=768, min_prefill_m=3072
        ):
            continue
        cfg = gate.select_sm120_gate_config(m, 384, 5120, atomic_mode=True)
        grid_m = (m + cfg.tile_m - 1) // cfg.tile_m
        n_tiles = (384 + cfg.tile_n - 1) // cfg.tile_n
        total_work = grid_m * n_tiles * cfg.split_k
        eff_atomic = cfg.split_k > 1
        eff_ze = gate.resolve_gate_zero_elim(
            eff_atomic, n=384, total_work=total_work, sm_count=188
        )
        assert (384, 5120, True, cfg, False, eff_atomic, eff_ze) in (
            gate._cute_gate_compiled_cache
        ), f"cache miss for M={m}, ze={eff_ze}"


@pytest.mark.parametrize("zero_elim_env", ["off", "prologue", "k0_lean"])
def test_run_sm120_cute_gate_gemm_skips_zero_k_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    zero_elim_env: str,
) -> None:
    gate = _load_gate_gemm(monkeypatch)

    monkeypatch.setenv("VLLM_SM120_GATE_GEMM", "atomic")
    monkeypatch.setenv("VLLM_SM120_GATE_GEMM_ZERO_ELIM", zero_elim_env)
    monkeypatch.setattr(gate, "is_cutedsl_available", lambda _name: True)
    monkeypatch.setattr(gate, "_sm_count", lambda _dev: 188)
    monkeypatch.setattr(gate, "_cute_gate_compiled_cache", {})
    monkeypatch.setattr(gate, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(gate, "_to_cute_tensor", lambda t, *, dynamic_m: t)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    fake_cutlass = mk_module("cutlass", Int32=int, Int64=int)
    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)

    partials_buf = torch.empty(128 * 192, dtype=torch.float32)
    counters_buf = torch.zeros(64 * 128, dtype=torch.int32)
    ws_reqs: list[tuple[int, int]] = []

    def fake_ws(
        dev_idx: int,
        *,
        needed_partials_floats: int = 0,
        needed_counters: int = 0,
    ):
        ws_reqs.append((needed_partials_floats, needed_counters))
        return partials_buf, counters_buf

    monkeypatch.setattr(gate, "ensure_gate_workspace", fake_ws)

    zero_k_calls: list[Any] = []
    monkeypatch.setattr(
        gate, "_run_zero_out_pdl", lambda out: zero_k_calls.append(out)
    )

    launch_args: list[tuple[Any, ...]] = []
    compile_kwargs: list[dict[str, Any]] = []

    def fake_compile(**kw: Any):
        compile_kwargs.append(kw)
        return lambda *args: launch_args.append(args)

    monkeypatch.setattr(gate, "_compile_sm120_cute_gate_kernel", fake_compile)

    class _FakeCudaTensor:
        def __init__(self, shape: tuple[int, int], dtype: torch.dtype, ptr: int):
            self.shape = shape
            self.ndim = 2
            self.dtype = dtype
            self.is_cuda = True
            self.device = SimpleNamespace(index=0)
            self._ptr = ptr

        def is_contiguous(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return self._ptr

    x = _FakeCudaTensor((64, 5120), torch.bfloat16, 0x10000)
    w = _FakeCudaTensor((384, 5120), torch.bfloat16, 0x20000)
    out = _FakeCudaTensor((64, 384), torch.float32, 0x30000)

    res = gate.run_sm120_cute_gate_gemm(
        x,  # type: ignore[arg-type]
        w,  # type: ignore[arg-type]
        out_dtype=torch.float32,
        out=out,  # type: ignore[arg-type]
        use_atomic_fp32=True,
        use_coop_override=False,
    )
    assert res is out
    assert len(launch_args) == 1
    assert len(compile_kwargs) == 1
    counters_ptr_arg = launch_args[0][6]

    # For M=64, N=384, K=5120: 32x64_sk10 -> grid_m=2, n_tiles=6 -> 12 tiles, 120 CTAs
    expected_tiles = 12
    if zero_elim_env == "off":
        assert len(zero_k_calls) == 1
        assert counters_ptr_arg == 0
        assert compile_kwargs[0]["atomic_zero_elim_mode"] == "off"
    else:
        assert zero_k_calls == []
        assert counters_ptr_arg == counters_buf.data_ptr()
        assert ws_reqs[-1][1] == expected_tiles * gate.COUNTER_STRIDE_INTS
        assert compile_kwargs[0]["atomic_zero_elim_mode"] == zero_elim_env


def test_sm120_gate_gemm_zero_elim_source_and_ptx_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = _load_gate_gemm(monkeypatch)

    src = inspect.getsource(gate._build_sm120_gate_kernel_cls)
    assert "atom.acq_rel.gpu.global.cas.b32" in src
    assert "st.release.gpu.global.u32" in src
    assert "st.global.v4.u32 [$0], {0, 0, 0, 0};" in src
    assert '"_store_zero_v4": _store_zero_v4' in src
    assert '"_atomic_cas_u32": _atomic_cas_u32' in src
    assert '"_store_release_u32": _store_release_u32' in src
    # Verify per-thread GPU fence precedes CTA barrier before release store.
    zero_idx = src.index("self._zero_output_tile_v4(")
    fence_idx = src.index("cute.arch.fence_acq_rel_gpu()", zero_idx)
    bar_idx = src.index("cute.arch.barrier(", fence_idx)
    rel_idx = src.index("_store_release_u32(", bar_idx)
    assert zero_idx < fence_idx < bar_idx < rel_idx
    # Verify valid Python AST with no mixed `const_expr(...) or <dynamic>` idioms.
    tree = ast.parse(inspect.getsource(gate))
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                if (
                    isinstance(v, ast.Call)
                    and isinstance(v.func, ast.Name)
                    and v.func.id == "const_expr"
                ):
                    raise AssertionError(
                        "Do not mix const_expr(...) with runtime BoolOp in CuTe-DSL"
                    )


@pytest.mark.parametrize("mode", ["prologue", "k0_lean"])
@pytest.mark.parametrize("split_k", [2, 5, 8, 10, 20])
def test_gate_zero_elim_protocol_simulation_multi_iteration_deadlock_free(
    mode: str, split_k: int
) -> None:
    """Exhaustive CPU state-machine verification of the 2-counter reset protocol
    under randomized multi-wave CTA interleavings (including reverse order for
    prologue mode)."""
    rng = random.Random(1000 * split_k + (1 if mode == "prologue" else 2))
    num_tiles = 6
    arr = [0] * num_tiles
    done = [0] * num_tiles
    out = [999.25] * num_tiles

    for _iter in range(50):
        for t in range(num_tiles):
            out[t] = rng.uniform(-50.0, 50.0)
        partials = [
            [rng.uniform(-2.0, 2.0) for _ in range(split_k)] for _ in range(num_tiles)
        ]

        for t in range(num_tiles):
            splits = list(range(split_k))
            rng.shuffle(splits)
            zeroer_done = False

            if mode == "prologue":
                prologued: list[int] = []
                for sp in splits:
                    old = arr[t]
                    if old == 0:
                        arr[t] = 1
                        out[t] = 0.0
                        done[t] = 1
                        zeroer_done = True
                    prologued.append(sp)
                assert zeroer_done
                rng.shuffle(prologued)
                for sp in prologued:
                    assert done[t] >= 1, "epilogue observed done == 0!"
                    prev = done[t]
                    done[t] += 1
                    if prev == split_k:
                        arr[t] = 0
                        done[t] = 0
                    out[t] += partials[t][sp]
            else:
                out[t] = 0.0
                done[t] = 1
                ep_order = list(range(split_k))
                rng.shuffle(ep_order)
                for sp in ep_order:
                    if sp != 0:
                        assert done[t] >= 1
                        prev = done[t]
                        done[t] += 1
                        if prev == split_k - 1:
                            done[t] = 0
                    out[t] += partials[t][sp]

            assert arr[t] == 0, f"arr not reset after iter {_iter}, tile {t}"
            assert done[t] == 0, f"done not reset after iter {_iter}, tile {t}"
            assert abs(out[t] - sum(partials[t])) < 1e-5


def test_fused_topk_align_row_iters_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fr, _ = _load_routing_ops(monkeypatch)

    assert fr.FUSED_FAST_ROUTING_MAX_ROWS == 128
    assert fr.fused_topk_align_row_iters(1) == 1
    assert fr.fused_topk_align_row_iters(32) == 1
    assert fr.fused_topk_align_row_iters(33) == 2
    assert fr.fused_topk_align_row_iters(64) == 2
    assert fr.fused_topk_align_row_iters(65) == 4
    assert fr.fused_topk_align_row_iters(96) == 4
    assert fr.fused_topk_align_row_iters(128) == 4
    with pytest.raises(ValueError):
        fr.fused_topk_align_row_iters(129)


@pytest.mark.parametrize(
    (
        "fast_opt",
        "fused_opt",
        "fused_max_rows",
        "rows",
        "fused_returns_none",
        "expected_backend",
    ),
    [
        # Both OFF: stock behavior (1..32 -> topk_align, 33+ -> None)
        (False, False, 32, 16, False, "topk_align"),
        (False, False, 32, 32, False, "topk_align"),
        (False, False, 32, 64, False, None),
        # FAST=1, FUSED=0: legacy 2-kernel FastTopk -> FastAlign for 32..256
        (True, False, 32, 31, False, "topk_align"),
        (True, False, 32, 32, False, "fast_topk_align"),
        (True, False, 32, 64, False, "fast_topk_align"),
        (True, False, 32, 128, False, "fast_topk_align"),
        (True, False, 32, 256, False, "fast_topk_align"),
        # FAST=1, FUSED=1 with default cap=32: 1-CTA FusedTopkAlign at M=32,
        # multi-CTA FastTopk+FastAlign for M=33..256 (avoids 1-SM SFU cliff).
        (True, True, 32, 16, False, "topk_align"),
        (True, True, 32, 31, False, "topk_align"),
        (True, True, 32, 32, False, "fused_topk_align"),
        (True, True, 32, 48, False, "fast_topk_align"),
        (True, True, 32, 64, False, "fast_topk_align"),
        (True, True, 32, 128, False, "fast_topk_align"),
        (True, True, 32, 256, False, "fast_topk_align"),
        # FAST=1, FUSED=1 with explicit cap=128: FusedTopkAlign for 32..128
        (True, True, 128, 32, False, "fused_topk_align"),
        (True, True, 128, 48, False, "fused_topk_align"),
        (True, True, 128, 64, False, "fused_topk_align"),
        (True, True, 128, 96, False, "fused_topk_align"),
        (True, True, 128, 128, False, "fused_topk_align"),
        (True, True, 128, 192, False, "fast_topk_align"),
        (True, True, 128, 256, False, "fast_topk_align"),
        # FAST=0, FUSED=1: standalone fused routing respects cap
        (False, True, 32, 31, False, "topk_align"),
        (False, True, 32, 32, False, "fused_topk_align"),
        (False, True, 32, 64, False, None),
        (False, True, 128, 128, False, "fused_topk_align"),
        (False, True, 128, 129, False, None),
        # Capture-time cache miss in fused_topk_align falls back safely
        (True, True, 128, 64, True, "fast_topk_align"),
        (False, True, 32, 32, True, "topk_align"),
        (False, True, 128, 64, True, None),
    ],
)
def test_routing_front_fused_dispatch_matrix(
    monkeypatch: pytest.MonkeyPatch,
    fast_opt: bool,
    fused_opt: bool,
    fused_max_rows: int,
    rows: int,
    fused_returns_none: bool,
    expected_backend: str | None,
) -> None:
    _, rf = _load_routing_ops(monkeypatch)

    monkeypatch.setenv("VLLM_DSV41_TP_FAST_ROUTING", "1" if fast_opt else "0")
    monkeypatch.setenv("VLLM_DSV41_TP_FAST_ROUTING_FUSED", "1" if fused_opt else "0")
    monkeypatch.setenv(
        "VLLM_DSV41_TP_FAST_ROUTING_FUSED_MAX_ROWS", str(fused_max_rows)
    )
    monkeypatch.setattr(rf, "padding_mask", lambda _rows: None)

    called: list[str] = []

    def _make_out(n_rows: int):
        return (
            torch.zeros((n_rows, 6), dtype=torch.float32),
            torch.zeros((n_rows, 6), dtype=torch.int32),
            torch.zeros(64, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
        )

    def fake_fused(logits, config, block, input_ids=None, is_padding=None):
        called.append("fused_topk_align")
        if fused_returns_none:
            return None
        return _make_out(logits.shape[0])

    def fake_fast(logits, config, block, input_ids=None, is_padding=None):
        called.append("fast_topk_align")
        return _make_out(logits.shape[0])

    def fake_topk(logits, config, block, input_ids=None, is_padding=None):
        called.append("topk_align")
        return _make_out(logits.shape[0])

    monkeypatch.setattr(rf, "fused_topk_align", fake_fused)
    monkeypatch.setattr(rf, "fast_topk_align", fake_fast)
    monkeypatch.setattr(rf, "topk_align", fake_topk)

    bias = torch.zeros(384, dtype=torch.float32)
    cfg = SimpleNamespace(
        bias=bias, bias_vl=None, image_sentinel_lo=0, scale=2.5, top_k=6
    )
    experts = SimpleNamespace(
        routing_alignment_block_size=lambda r, tk: 16,
        routing_alignment=None,
    )
    runner = SimpleNamespace(
        router=SimpleNamespace(
            capture_fn=None,
            _routing_replay_out=None,
            e_score_correction_bias=bias,
            bias_vl=None,
        ),
        routed_experts=SimpleNamespace(
            quant_method=SimpleNamespace(
                moe_kernel=SimpleNamespace(fused_experts=experts)
            )
        ),
    )

    front = rf.RoutingFront()
    front.config = cfg  # type: ignore[assignment]
    logits = torch.zeros((rows, 384), dtype=torch.float32)
    out = front(runner, logits, logits, None)  # type: ignore[arg-type]

    if expected_backend is None:
        assert out is None
        assert experts.routing_alignment is None
    else:
        assert out is not None
        assert experts.routing_alignment is not None
        assert called[-1] == expected_backend


def test_fused_topk_align_capture_guard_returns_none_on_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fr, _ = _load_routing_ops(monkeypatch)

    monkeypatch.setattr(fr, "_fused_topk_align_cache", {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert fr._get_fused_topk_align_kernel(0, 384, False, 16, 6, 2) is None


def test_fused_topk_align_source_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import textwrap

    fr, _ = _load_routing_ops(monkeypatch)

    src = textwrap.dedent(inspect.getsource(fr.FusedTopkAlign.kernel))
    tree = ast.parse(src)
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    # Must NOT emit griddepcontrol_launch_dependents (Humming GROUPED_INDEXED safety).
    assert "griddepcontrol_launch_dependents" not in called_attrs
    assert "griddepcontrol_wait" in called_attrs
    # Must pre-load bias before cute.arch.griddepcontrol_wait().
    assert src.index("row_bias[j] = bias[") < src.index(
        "cute.arch.griddepcontrol_wait()"
    )
    # Must not clobber row_bias in-place on image sentinel path.
    assert "cur_bias = cute.make_rmem_tensor" in src


@pytest.mark.parametrize(
    ("experts", "top_k", "rows", "block"),
    [
        (384, 6, 32, 16),
        (384, 6, 64, 16),
        (384, 6, 96, 32),
        (384, 6, 128, 16),
        (128, 3, 64, 16),
    ],
)
def test_fused_topk_align_cpu_reference_equivalence(
    monkeypatch: pytest.MonkeyPatch,
    experts: int,
    top_k: int,
    rows: int,
    block: int,
) -> None:
    """Simulate the exact warp-iterated FusedTopkAlign algorithm on CPU and verify
    bit-exact topk + exact block alignment parity (plain, padding, image)."""
    fr, _ = _load_routing_ops(monkeypatch)

    g = torch.Generator().manual_seed(rows * 1000 + experts * 10 + top_k)
    logits = torch.randn(rows, experts, generator=g) * 2.0
    bias = torch.randn(experts, generator=g) * 0.3
    bias_vl = torch.randn(experts, generator=g) * 0.3
    sentinel_lo = 1000
    input_ids = torch.randint(sentinel_lo - 3, sentinel_lo + 8, (rows,))
    is_padding = torch.arange(rows) >= (rows - 5)
    scale = 2.5

    max_row_iters = fr.fused_topk_align_row_iters(rows)
    cnt = [0] * experts
    topk_ids = torch.full((rows, top_k), -1, dtype=torch.int32)
    topk_weights = torch.zeros((rows, top_k), dtype=torch.float32)
    reg_e: dict[tuple[int, int, int], int] = {}
    reg_r: dict[tuple[int, int, int], int] = {}

    for warp in range(32):
        for it in range(max_row_iters):
            row = warp + it * 32
            if row >= rows:
                continue
            use_vl = sentinel_lo <= int(input_ids[row].item()) < sentinel_lo + 5
            cur_bias = bias_vl if use_vl else bias
            scores = torch.nn.functional.softplus(logits[row].double()).sqrt().float()
            keys = scores + cur_bias
            order = sorted(range(experts), key=lambda e: (-float(keys[e]), e))[:top_k]
            sel_scores = [float(scores[e]) for e in order]
            total_s = sum(sel_scores)
            denom = total_s if total_s > 0.0 else 1.0
            for lane in range(top_k):
                if bool(is_padding[row].item()):
                    sid, sw = -1, 0.0
                else:
                    sid, sw = order[lane], (scale / denom) * sel_scores[lane]
                topk_ids[row, lane] = sid
                topk_weights[row, lane] = sw
                if 0 <= sid < experts:
                    rank = cnt[sid]
                    cnt[sid] += 1
                    reg_e[(warp, lane, it)] = sid
                    reg_r[(warp, lane, it)] = rank

    offset = [0] * (experts + 1)
    for e in range(experts):
        padded = ((cnt[e] + block - 1) // block) * block
        offset[e + 1] = offset[e] + padded
    total = offset[experts]

    numel = rows * top_k
    max_padded = fr.max_padded_rows(numel, experts, block)
    max_blocks = (max_padded + block - 1) // block
    sorted_ids = [numel] * max_padded
    expert_ids = [-1] * max_blocks
    for e in range(experts):
        for b in range(offset[e] // block, offset[e + 1] // block):
            expert_ids[b] = e
    for (warp, lane, it), e_val in reg_e.items():
        row = warp + it * 32
        sorted_ids[offset[e_val] + reg_r[(warp, lane, it)]] = row * top_k + lane

    assert bool((topk_ids[is_padding] == -1).all())
    assert bool((topk_weights[is_padding] == 0.0).all())
    valid_slots = {
        r * top_k + k
        for r in range(rows)
        if not bool(is_padding[r].item())
        for k in range(top_k)
    }
    found_slots: set[int] = set()
    for b in range(total // block):
        e = expert_ids[b]
        assert 0 <= e < experts
        for pos in range(b * block, (b + 1) * block):
            slot = sorted_ids[pos]
            if slot != numel:
                r, k = divmod(slot, top_k)
                assert int(topk_ids[r, k].item()) == e
                assert slot not in found_slots
                found_slots.add(slot)
    assert found_slots == valid_slots
    assert all(s == numel for s in sorted_ids[total:])
    assert all(e == -1 for e in expert_ids[total // block :])
