# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Kimi-K3 SM120 comm-overlap & PCIe collective routing fixes.

Covers:
1. New opt-in env vars (`VLLM_PCIE_IPC_EAGER_MAX_ROWS`,
   `VLLM_PCIE_DMA_SHARDED_CG_CALIB`,
   `VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP`): defaults,
   `NOT_COMPILE_FACTORS` declarations, and weight-snapshot orthogonality.
2. Zero CuTe AOT cache bust across all modified files.
3. DCP KV gather callsites routing through `dcp_group.all_gather_into`
   (instead of raw `dist.all_gather_single` / `dist.all_gather_into_tensor`).
4. `CudaCommunicator.all_gather` passing `allow_subfloor=True` for DCP groups.
5. `warmup_flashinfer_pcie_ipc` eager row-bucket synthesis when
   `--enforce-eager` leaves `cudagraph_capture_sizes` empty.
6. `PcieDmaRing.calibrate` & `_calibrate_collective_envelope` CUDA Graph timing
   for sharded AG/RS when `VLLM_PCIE_DMA_SHARDED_CG_CALIB=1`.
7. `FlashInferRdmaPrepareAndFinalize` SM-headroom safety guards for opt-in
   SP-sharded `shared_experts` overlap inside N-wave RDMA expert pipeline.

Runnable directly under full vLLM pytest OR standalone CPU pytest without torch.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

_NEW_ENVS = (
    "VLLM_PCIE_IPC_EAGER_MAX_ROWS",
    "VLLM_PCIE_DMA_SHARDED_CG_CALIB",
    "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP",
)

_MODIFIED_VLLM_FILES = (
    "vllm/distributed/device_communicators/cuda_communicator.py",
    "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py",
    "vllm/distributed/device_communicators/pcie_dma_ring.py",
    "vllm/envs.py",
    "vllm/envs_compile_factors.py",
    "vllm/model_executor/layers/fused_moe/all2all_utils.py",
    "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
    "vllm/model_executor/layers/sparse_attn_indexer.py",
    "vllm/model_executor/layers/sparse_indexer/prefill_gather.py",
    "vllm/model_executor/model_loader/weight_snapshot_key.py",
    "vllm/v1/attention/backends/mla/flashmla_sparse.py",
    "vllm/v1/attention/ops/dcp.py",
)


def _load_file_module(mod_name: str, rel_path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, _REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_envs_and_factors() -> tuple[Any, dict[str, str], dict[str, str]]:
    try:
        from vllm import envs as envs_mod
        from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

        return envs_mod, COMPILE_FACTORS, NOT_COMPILE_FACTORS
    except ModuleNotFoundError:
        if "vllm" not in sys.modules:
            pkg = types.ModuleType("vllm")
            pkg.__path__ = [str(_REPO_ROOT / "vllm")]  # type: ignore[attr-defined]
            sys.modules["vllm"] = pkg
        envs_mod = sys.modules.get("vllm.envs")
        if envs_mod is None:
            envs_mod = _load_file_module("vllm.envs", "vllm/envs.py")
            sys.modules["vllm.envs"] = envs_mod
            sys.modules["vllm"].envs = envs_mod  # type: ignore[attr-defined]
        factors_mod = sys.modules.get("vllm.envs_compile_factors")
        if factors_mod is None:
            factors_mod = _load_file_module(
                "vllm.envs_compile_factors",
                "vllm/envs_compile_factors.py",
            )
            sys.modules["vllm.envs_compile_factors"] = factors_mod
        return (
            envs_mod,
            factors_mod.COMPILE_FACTORS,
            factors_mod.NOT_COMPILE_FACTORS,
        )


def _exec_ast_defs(
    rel_path: str,
    *,
    names: set[str],
    initial_ns: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute selected top-level assignments/functions/classes from a source
    file without importing heavyweight runtime dependencies (e.g. torch)."""
    src = (_REPO_ROOT / rel_path).read_text()
    tree = ast.parse(src)
    ns: dict[str, Any] = dict(initial_ns or {})
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in names:
                exec(
                    compile(ast.Module(body=[node], type_ignores=[]), rel_path, "exec"),
                    ns,
                )
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                exec(
                    compile(ast.Module(body=[node], type_ignores=[]), rel_path, "exec"),
                    ns,
                )
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in names
        ):
            exec(
                compile(ast.Module(body=[node], type_ignores=[]), rel_path, "exec"),
                ns,
            )
    return ns


def _exec_class_methods(
    rel_path: str,
    class_name: str,
    method_names: set[str],
    initial_ns: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract and compile selected methods from a class definition."""
    src = (_REPO_ROOT / rel_path).read_text()
    tree = ast.parse(src)
    ns: dict[str, Any] = dict(initial_ns or {})
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in method_names:
                    exec(
                        compile(
                            ast.Module(body=[item], type_ignores=[]),
                            f"{rel_path}:{class_name}.{item.name}",
                            "exec",
                        ),
                        ns,
                    )
            return ns
    raise AssertionError(f"Class {class_name} not found in {rel_path}")


class _FakeTensor:
    """Minimal tensor stand-in supporting `.shape`, `.contiguous()`, `.size()`."""

    def __init__(self, shape: tuple[int, ...], *, contiguous: bool = True) -> None:
        self.shape = shape
        self._contiguous = contiguous
        self.contiguous_calls = 0

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> _FakeTensor:
        self.contiguous_calls += 1
        return _FakeTensor(self.shape, contiguous=True)

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def __getitem__(self, item: slice) -> _FakeTensor:
        assert isinstance(item, slice)
        stop = self.shape[0] if item.stop is None else item.stop
        start = 0 if item.start is None else item.start
        return _FakeTensor((stop - start, *self.shape[1:]))


def test_new_envs_default_off_not_compile_factors_and_weight_snapshot_orthogonal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_mod, compile_factors, not_compile_factors = _load_envs_and_factors()

    for name in _NEW_ENVS:
        monkeypatch.delenv(name, raising=False)
        assert name in envs_mod.environment_variables
        assert name in not_compile_factors
        assert name not in compile_factors

    assert not (compile_factors.keys() & not_compile_factors.keys())

    # Defaults are safe/off.
    assert envs_mod.VLLM_PCIE_IPC_EAGER_MAX_ROWS == 0
    assert envs_mod.VLLM_PCIE_DMA_SHARDED_CG_CALIB is False
    assert envs_mod.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP is False

    # Parsing behavior.
    monkeypatch.setenv("VLLM_PCIE_IPC_EAGER_MAX_ROWS", "256")
    assert envs_mod.VLLM_PCIE_IPC_EAGER_MAX_ROWS == 256
    monkeypatch.setenv("VLLM_PCIE_IPC_EAGER_MAX_ROWS", "-10")
    assert envs_mod.VLLM_PCIE_IPC_EAGER_MAX_ROWS == 0
    monkeypatch.setenv("VLLM_PCIE_DMA_SHARDED_CG_CALIB", "1")
    assert envs_mod.VLLM_PCIE_DMA_SHARDED_CG_CALIB is True
    monkeypatch.setenv("VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP", "true")
    assert envs_mod.VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_SP_SHARED_OVERLAP is True

    # All new envs + comm transport prefixes are excluded from weight snapshots.
    wsk_ns = _exec_ast_defs(
        "vllm/model_executor/model_loader/weight_snapshot_key.py",
        names={
            "_LOCATION_ENV",
            "_TRANSPORT_ENV",
            "_RUNTIME_PROBE_ENV",
            "_is_orthogonal_runtime_env",
        },
        initial_ns={"re": re},
    )
    is_orthogonal = wsk_ns["_is_orthogonal_runtime_env"]
    for name in (
        *_NEW_ENVS,
        "VLLM_AG_RS_PCIE_DMA_MIN_KB",
        "VLLM_TP_AG_RS_USE_FLASHINFER_PCIE_IPC",
        "VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX",
        "VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE",
    ):
        assert is_orthogonal(name), f"{name} must be orthogonal to weight snapshots"


def test_modified_files_have_no_undeclared_env_reads() -> None:
    _, compile_factors, not_compile_factors = _load_envs_and_factors()
    declared = compile_factors.keys() | not_compile_factors.keys()
    upstream = frozenset(
        line.strip()
        for line in (_REPO_ROOT / "tests/upstream_env_names.txt")
        .read_text()
        .splitlines()
        if line.strip() and not line.startswith("#")
    )
    known = declared | upstream

    for rel in _MODIFIED_VLLM_FILES:
        if rel in ("vllm/envs.py", "vllm/envs_compile_factors.py"):
            continue
        tree = ast.parse((_REPO_ROOT / rel).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.isupper()
                and isinstance(node.value, ast.Name)
                and node.value.id in ("envs", "_envs", "vllm_envs")
            ):
                assert node.attr in known, f"Undeclared env {node.attr} in {rel}"


def test_zero_cute_aot_cache_bust_for_comm_overlap_files() -> None:
    ns = _exec_ast_defs(
        "vllm/utils/cute_dsl_aot_cache.py",
        names={
            "_VLLM_CUTE_SUBTREE_PREFIXES",
            "_VLLM_CUTE_EXACT_FILES",
            "_is_vllm_cute_relpath",
        },
        initial_ns={"os": os},
    )
    is_cute = ns["_is_vllm_cute_relpath"]
    for rel in _MODIFIED_VLLM_FILES:
        assert rel.endswith(".py")
        subpath = rel[len("vllm/") :]
        assert not is_cute(subpath), f"{rel} unexpectedly busts CuTe AOT cache"


@pytest.mark.parametrize(
    ("rel_path", "fallback_attr"),
    [
        (
            "vllm/model_executor/layers/sparse_indexer/prefill_gather.py",
            "all_gather_single",
        ),
        (
            "vllm/model_executor/layers/sparse_attn_indexer.py",
            "all_gather_into_tensor",
        ),
    ],
)
def test_dcp_gather_kv_rows_routes_through_group_all_gather_into(
    rel_path: str,
    fallback_attr: str,
) -> None:
    calls: list[tuple[str, Any, Any]] = []

    class _FakeGroup:
        world_size = 4
        device_group = "fake_pg"

        def all_gather_into(self, out: Any, inp: Any) -> None:
            calls.append(("group.all_gather_into", out.shape, inp.shape))

    class _FallbackGroup:
        world_size = 4
        device_group = "fake_pg"

    fake_dist = SimpleNamespace(
        all_gather_single=lambda out, inp, group=None: calls.append(
            ("dist.all_gather_single", out.shape, inp.shape)
        ),
        all_gather_into_tensor=lambda out, inp, group=None: calls.append(
            ("dist.all_gather_into_tensor", out.shape, inp.shape)
        ),
    )
    fake_torch = SimpleNamespace(
        Tensor=Any,
        index_select=lambda gathered, dim, idx, out=None: (
            calls.append(("index_select", gathered.shape, out.shape)) or out
        ),
    )

    active_group: list[Any] = [_FakeGroup()]
    ns = _exec_ast_defs(
        rel_path,
        names={"dcp_gather_kv_rows"},
        initial_ns={
            "torch": fake_torch,
            "dist": fake_dist,
            "get_dcp_group": lambda: active_group[0],
        },
    )
    fn = ns["dcp_gather_kv_rows"]

    local = _FakeTensor((8, 128), contiguous=False)
    gathered_buf = _FakeTensor((64, 128))
    deinterleave_idx = _FakeTensor((24,))
    out_buf = _FakeTensor((64, 128))

    out = fn(local, deinterleave_idx, gathered_buf, out_buf)
    assert out.shape == (24, 128)
    assert calls[0] == ("group.all_gather_into", (32, 128), (8, 128))
    assert not any(c[0].startswith("dist.") for c in calls)

    # Fallback when group has no all_gather_into method.
    calls.clear()
    active_group[0] = _FallbackGroup()
    fn(local, deinterleave_idx, gathered_buf, out_buf)
    assert calls[0] == (f"dist.{fallback_attr}", (32, 128), (8, 128))


def test_mla_dcp_manager_init_kv_gather_prefers_group_all_gather_into() -> None:
    import functools

    fake_torch = SimpleNamespace(
        distributed=SimpleNamespace(all_gather_single=lambda *a, **kw: None),
        Tensor=Any,
        dtype=Any,
        device=Any,
    )
    ns = _exec_class_methods(
        "vllm/v1/attention/ops/dcp.py",
        "MLADCPManager",
        {"init_kv_gather"},
        initial_ns={
            "functools": functools,
            "torch": fake_torch,
            "logger": SimpleNamespace(info_once=lambda *a, **kw: None),
            "get_direct_dcp_kv_gather_workspace": lambda *a, **kw: None,
        },
    )
    init_kv_gather = ns["init_kv_gather"]

    def _group_all_gather_into(out: Any, inp: Any) -> None:
        return None

    ws = SimpleNamespace(
        ndim=2,
        shape=(80, 576),
        device="cuda",
        dtype="bf16",
        is_contiguous=lambda: True,
    )
    mgr = SimpleNamespace(
        _kv_gather=None,
        num_ubatches=1,
        group=SimpleNamespace(
            world_size=4,
            device_group="pg",
            all_gather_into=_group_all_gather_into,
        ),
    )
    init_kv_gather(mgr, ws, max_gathered_tokens=64)
    assert mgr._kv_gather is _group_all_gather_into

    # Fallback to torch.distributed.all_gather_single when group lacks all_gather_into.
    mgr_fb = SimpleNamespace(
        _kv_gather=None,
        num_ubatches=1,
        group=SimpleNamespace(world_size=4, device_group="pg"),
    )
    init_kv_gather(mgr_fb, ws, max_gathered_tokens=64)
    assert isinstance(mgr_fb._kv_gather, functools.partial)
    assert mgr_fb._kv_gather.func is fake_torch.distributed.all_gather_single


def test_flashmla_sparse_gather_prefill_chunk_routes_through_dcp_group() -> None:
    # Verify AST confirms `dcp_group.all_gather_into` is invoked inside
    # `_gather_prefill_chunk` with fallback to `dist.all_gather_single`.
    src = (_REPO_ROOT / "vllm/v1/attention/backends/mla/flashmla_sparse.py").read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "FlashMLASparseImpl":
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and item.name == "_gather_prefill_chunk"
                ):
                    text = ast.unparse(item)
                    expected = (
                        "dcp_group.all_gather_into(gathered_kv, shard.contiguous())"
                    )
                    assert expected in text
                    assert "dist.all_gather_single" in text
                    return
    raise AssertionError("_gather_prefill_chunk not found")


def test_cuda_communicator_all_gather_sets_allow_subfloor_for_dcp() -> None:
    recorded: list[dict[str, Any]] = []

    class _FakePcie:
        enabled = True

        def all_gather(
            self,
            inp: Any,
            context: Any,
            *,
            allow_subfloor: bool = False,
        ) -> Any:
            recorded.append({"allow_subfloor": allow_subfloor, "shape": inp.shape})
            return _FakeTensor((inp.shape[0] * 4, *inp.shape[1:]))

    ns = _exec_class_methods(
        "vllm/distributed/device_communicators/cuda_communicator.py",
        "CudaCommunicator",
        {"all_gather"},
        initial_ns={
            "torch": SimpleNamespace(Tensor=Any),
            "TransportContext": SimpleNamespace(current=lambda: "SM_FREE"),
            "current_platform": SimpleNamespace(is_rocm=lambda: False),
        },
    )
    all_gather = ns["all_gather"]

    inp = _FakeTensor((8, 64))
    dcp_comm = SimpleNamespace(
        world_size=4,
        unique_name="dcp:0",
        _is_dcp=None,
        pcie=_FakePcie(),
        use_all2all=False,
    )
    out = all_gather(dcp_comm, inp, dim=0)
    assert out.shape == (32, 64)
    assert dcp_comm._is_dcp is True
    assert recorded[-1]["allow_subfloor"] is True

    tp_comm = SimpleNamespace(
        world_size=8,
        unique_name="tp:0",
        _is_dcp=None,
        pcie=_FakePcie(),
        use_all2all=False,
    )
    all_gather(tp_comm, inp, dim=0)
    assert tp_comm._is_dcp is False
    assert recorded[-1]["allow_subfloor"] is False


def test_warmup_flashinfer_pcie_ipc_eager_synthesizes_buckets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    envs_mod, _, _ = _load_envs_and_factors()
    fake_time_cuda_op = object()
    setup_calls: list[dict[str, Any]] = []
    dp_calls: list[dict[str, Any]] = []

    class _FakeCudaCommunicator:
        def __init__(self) -> None:
            self.fi_pcie_ipc_ar_comm = SimpleNamespace(
                disabled=False,
                world_size=8,
                setup=lambda **kw: setup_calls.append({"kind": "ar", **kw}),
            )
            self.fi_pcie_ipc_ag_comm = SimpleNamespace(
                disabled=False,
                world_size=8,
                setup=lambda **kw: setup_calls.append({"kind": "ag", **kw}),
            )
            self.pynccl_comm = object()
            self.pcie_dma_ring = None
            self._owns_pcie_dma_ring = True

    comm = _FakeCudaCommunicator()
    tp_group = SimpleNamespace(
        world_size=8,
        ranks=list(range(8)),
        device_communicator=comm,
    )

    fake_vllm_config_mod = types.ModuleType("vllm.config")
    fake_vllm_config_mod.CUDAGraphMode = SimpleNamespace(  # type: ignore[attr-defined]
        FULL_DECODE_ONLY="FULL_DECODE_ONLY", NONE="NONE"
    )
    fake_parallel_state = types.ModuleType("vllm.distributed.parallel_state")
    fake_parallel_state._DP = None  # type: ignore[attr-defined]
    fake_parallel_state.get_tp_group = lambda: tp_group  # type: ignore[attr-defined]
    fake_cuda_comm_mod = types.ModuleType(
        "vllm.distributed.device_communicators.cuda_communicator"
    )
    fake_cuda_comm_mod.CudaCommunicator = _FakeCudaCommunicator  # type: ignore[attr-defined]
    fake_cache_mod = types.ModuleType(
        "vllm.model_executor.warmup.flashinfer_autotune_cache"
    )
    fake_cache_mod.flashinfer_autotune_root = lambda: tmp_path  # type: ignore[attr-defined]

    fake_vllm_dist = types.ModuleType("vllm.distributed")
    fake_vllm_dist.__path__ = []  # type: ignore[attr-defined]
    fake_vllm_dev_comm = types.ModuleType("vllm.distributed.device_communicators")
    fake_vllm_dev_comm.__path__ = []  # type: ignore[attr-defined]
    fake_vocab_mod = types.ModuleType(
        "vllm.distributed.device_communicators.pcie_ipc_vocab_all_to_all"
    )
    fake_vocab_mod.warmup_pcie_ipc_vocab_all_to_all = lambda _g: None  # type: ignore[attr-defined]
    fake_me_mod = types.ModuleType("vllm.model_executor")
    fake_me_mod.__path__ = []  # type: ignore[attr-defined]
    fake_warmup_mod = types.ModuleType("vllm.model_executor.warmup")
    fake_warmup_mod.__path__ = []  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm.config", fake_vllm_config_mod),
        ("vllm.distributed", fake_vllm_dist),
        ("vllm.distributed.device_communicators", fake_vllm_dev_comm),
        ("vllm.distributed.parallel_state", fake_parallel_state),
        (
            "vllm.distributed.device_communicators.cuda_communicator",
            fake_cuda_comm_mod,
        ),
        (
            "vllm.distributed.device_communicators.pcie_ipc_vocab_all_to_all",
            fake_vocab_mod,
        ),
        ("vllm.model_executor", fake_me_mod),
        ("vllm.model_executor.warmup", fake_warmup_mod),
        (
            "vllm.model_executor.warmup.flashinfer_autotune_cache",
            fake_cache_mod,
        ),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    fake_vllm_dist.parallel_state = fake_parallel_state  # type: ignore[attr-defined]

    ns = _exec_ast_defs(
        "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py",
        names={"_tune_batches", "warmup_flashinfer_pcie_ipc"},
        initial_ns={
            "Sequence": Any,
            "envs": envs_mod,
            "torch": SimpleNamespace(nn=SimpleNamespace(Module=type("M", (), {}))),
            "time_cuda_op": fake_time_cuda_op,
            "logger": SimpleNamespace(info_once=lambda *a, **kw: None),
            "_log_spaced_anchors": lambda limit: tuple(
                b for b in (2, 4, 8, 16, 32, 64, 128, 256) if b <= limit
            ),
            "_dcp_shares_tp_pcie_ipc": lambda _g: True,
            "_tpc_shares_tp_pcie_ipc": lambda _g: False,
            "dcp_reduce_scatter_widths": lambda _m, _d: {7168},
            "all_reduce_widths": lambda _m: {7168},
            "all_gather_widths": lambda *a, **kw: {6912, 8192},
            "_all_gather_workspace_max_shard_bytes": lambda **kw: 1 << 20,
            "_warmup_dp_flashinfer_pcie_ipc": lambda _w, **kw: dp_calls.append(kw),
        },
    )
    warmup = ns["warmup_flashinfer_pcie_ipc"]

    def _make_worker(max_batched: int) -> Any:
        return SimpleNamespace(
            vllm_config=SimpleNamespace(
                compilation_config=SimpleNamespace(
                    cudagraph_capture_sizes=[],
                    cudagraph_mode="NONE",
                ),
                scheduler_config=SimpleNamespace(max_num_batched_tokens=max_batched),
            ),
            model_config=SimpleNamespace(
                dtype="bf16", get_hidden_size=lambda: 7168
            ),
            model_runner=SimpleNamespace(model=object(), speculator=None),
        )

    # Default 0: eager mode skips warmup entirely.
    monkeypatch.delenv("VLLM_PCIE_IPC_EAGER_MAX_ROWS", raising=False)
    warmup(_make_worker(16384))
    assert not setup_calls

    # Opt-in 256: synthesizes buckets up to 256 and forces eager time_cuda_op.
    monkeypatch.setenv("VLLM_PCIE_IPC_EAGER_MAX_ROWS", "256")
    warmup(_make_worker(16384))
    assert len(setup_calls) == 2
    for call in setup_calls:
        assert call["envelope_timer"] is fake_time_cuda_op
        assert call["capture_sizes"][0] == 1
        assert call["capture_sizes"][-1] == 256

    # Capped by max_num_batched_tokens when smaller than env cap.
    setup_calls.clear()
    warmup(_make_worker(64))
    assert len(setup_calls) == 2
    assert setup_calls[0]["capture_sizes"][-1] == 64


def test_pcie_dma_ring_sharded_cudagraph_calibration_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs_mod, _, _ = _load_envs_and_factors()
    recorded_curves: list[dict[str, Any]] = []
    fake_eager_timer = object()
    fake_cg_timer = lambda fn, dev, capture_stream=None: 1.0  # noqa: E731

    def _fake_calibrate_strategy_curve(**kw: Any) -> Any:
        recorded_curves.append(kw)
        return SimpleNamespace(**kw)

    ns = _exec_class_methods(
        "vllm/distributed/device_communicators/pcie_dma_ring.py",
        "PcieDmaRing",
        {"calibrate"},
        initial_ns={
            "Any": Any,
            "Callable": Any,
            "ExitStack": contextlib.ExitStack,
            "Path": Path,
            "ProcessGroup": Any,
            "StrategyCurve": Any,
            "TimerFn": Any,
            "SHARDED_OPS": ("reduce_scatter", "all_gather"),
            "envs": envs_mod,
            "torch": SimpleNamespace(
                device=Any,
                bfloat16="bf16",
                empty=lambda *a, **kw: _FakeTensor((1,)),
                cuda=SimpleNamespace(is_available=lambda: False),
            ),
            "time_cuda_op": fake_eager_timer,
            "time_cuda_op_cudagraph": fake_cg_timer,
            "calibrate_strategy_curve": _fake_calibrate_strategy_curve,
            "make_calibration_input": lambda n, *_a, **_kw: _FakeTensor((n,)),
            "build_env_signature": lambda *_a: {"gpu": "PRO6000"},
            "logger": SimpleNamespace(info=lambda *a, **kw: None),
        },
    )
    calibrate = ns["calibrate"]

    def _make_ring() -> Any:
        return SimpleNamespace(
            disabled=False,
            sharded_min_bytes=256 << 10,
            all_reduce_min_bytes=0,
            max_numel=1 << 20,
            world_size=8,
            rank=0,
            device=SimpleNamespace(type="cpu"),
            rs_codec="",
            ag_codec="",
            ar_codec="",
            _curves={},
            _transport_key_fields=lambda: {"transport": "b12x"},
            calibration_points=lambda row_numel, max_rows: [row_numel * 8],
            all_reduce_calibration_points=lambda row_numel, max_rows: [],
            reduce_scatter=lambda *a, **kw: None,
            all_gather=lambda *a, **kw: None,
            all_reduce=lambda *a, **kw: None,
        )

    # Default OFF: sharded ops use eager timer and omit timing_mode.
    monkeypatch.delenv("VLLM_PCIE_DMA_SHARDED_CG_CALIB", raising=False)
    ring_eager = _make_ring()
    calibrate(
        ring_eager,
        object(),
        "pg",
        0,
        Path("/tmp/fake.json"),
        row_numel=4096,
        max_rows=128,
    )
    assert len(recorded_curves) == 2
    for entry in recorded_curves:
        assert entry["timer"] is fake_eager_timer
        assert "timing_mode" not in entry["key_fields"]

    # Opt-in ON: sharded ops use CUDA Graph timer and tag timing_mode="cudagraph".
    recorded_curves.clear()
    monkeypatch.setenv("VLLM_PCIE_DMA_SHARDED_CG_CALIB", "1")
    ring_cg = _make_ring()
    calibrate(
        ring_cg,
        object(),
        "pg",
        0,
        Path("/tmp/fake.json"),
        row_numel=4096,
        max_rows=128,
    )
    assert len(recorded_curves) == 2
    for entry in recorded_curves:
        assert entry["timer"] is not fake_eager_timer
        assert entry["key_fields"].get("timing_mode") == "cudagraph"
        assert entry["timer"](lambda: None, ring_cg.device) == 1.0

    # Verify _calibrate_collective_envelope also toggles use_cudagraph for
    # sharded ops under VLLM_PCIE_DMA_SHARDED_CG_CALIB.
    src = (
        _REPO_ROOT
        / "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
    ).read_text()
    assert "sharded_cg_calib = bool(envs.VLLM_PCIE_DMA_SHARDED_CG_CALIB)" in src
    assert (
        'op_kind == "reduce_scatter" and sharded_dma_active and sharded_cg_calib'
        in src
    )


def test_expert_pipeline_sp_sharded_shared_overlap_sm_guards() -> None:
    warnings: list[str] = []
    dbo_state = [False]

    class _FakeDevice:
        def __init__(self, dev_type: str) -> None:
            self.type = dev_type

    fake_torch = SimpleNamespace(
        device=_FakeDevice,
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    ns = _exec_class_methods(
        "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py",
        "FlashInferRdmaPrepareAndFinalize",
        {
            "_expert_pipeline_sp_shared_safe",
            "supports_sp_sharded_shared_overlap",
            "_comm_op_safe_for_sp_collective_overlap",
        },
        initial_ns={
            "torch": fake_torch,
            "dbo_enabled": lambda: dbo_state[0],
            "_PCIE_IPC_MAX_BLOCKS": 64,
            "_NVFP4_LOCAL_PARTIAL_REDUCTIONS": (
                "nvfp4_local_partial",
                "nvfp4_local_partial_planned",
            ),
            "logger": SimpleNamespace(
                warning_once=lambda msg, *a: warnings.append(msg % a if a else msg)
            ),
        },
    )

    class _FakePF:
        def __init__(
            self,
            *,
            allow_sp: bool,
            disp_sms: int,
            comb_sms: int = 24,
            green_sms: int | None = 32,
            device_sms: int = 188,
            chunk_pipeline: bool = False,
        ) -> None:
            self._one_wave_split_shared = False
            self._one_wave_allow_sp_sharded_shared = False
            self._expert_pipeline = True
            self._expert_pipeline_allow_sp_sharded_shared = allow_sp
            self._chunk_pipeline = chunk_pipeline
            self._pipeline_comm_stream = object()
            self._pipeline_comm_green_sms = green_sms
            self._device_sms = device_sms
            self.buffers = [
                SimpleNamespace(
                    device=_FakeDevice("cuda"),
                    config=SimpleNamespace(
                        dispatch_num_sms=disp_sms,
                        combine_num_sms=comb_sms,
                    ),
                ),
                SimpleNamespace(
                    device=_FakeDevice("cuda"),
                    config=SimpleNamespace(
                        dispatch_num_sms=disp_sms,
                        combine_num_sms=comb_sms,
                    ),
                ),
            ]

        def _resolve_device_num_sms(self, _device: Any) -> int:
            return self._device_sms

        def _is_planned_reduction(self, _buf: Any) -> bool:
            return False

        _expert_pipeline_sp_shared_safe = ns["_expert_pipeline_sp_shared_safe"]
        supports_sp_sharded_shared_overlap = ns["supports_sp_sharded_shared_overlap"]
        _comm_op_safe_for_sp_collective_overlap = ns[
            "_comm_op_safe_for_sp_collective_overlap"
        ]

    # Default OFF -> False.
    pf_off = _FakePF(allow_sp=False, disp_sms=24, green_sms=32)
    assert pf_off.supports_sp_sharded_shared_overlap() is False

    # Opt-in ON + GreenCtx 32 SMs on 188-SM SM120 -> 32 + 64 = 96 <= 188 -> True.
    pf_green = _FakePF(allow_sp=True, disp_sms=64, green_sms=32)
    assert pf_green.supports_sp_sharded_shared_overlap() is True

    # Opt-in ON + no GreenCtx + 24 dispatch SMs -> 4*24 + 64 = 160 <= 188 -> True.
    pf_capped = _FakePF(allow_sp=True, disp_sms=24, green_sms=None)
    assert pf_capped.supports_sp_sharded_shared_overlap() is True

    # Opt-in ON + no GreenCtx + 31 dispatch SMs -> 4*31 + 64 = 188 <= 188 -> True.
    pf_edge_safe = _FakePF(allow_sp=True, disp_sms=31, green_sms=None)
    assert pf_edge_safe.supports_sp_sharded_shared_overlap() is True

    # Opt-in ON + no GreenCtx + 32 dispatch SMs -> 4*32 + 64 = 192 > 188 -> False!
    pf_edge_unsafe = _FakePF(allow_sp=True, disp_sms=32, green_sms=None)
    assert pf_edge_unsafe.supports_sp_sharded_shared_overlap() is False

    # Opt-in ON + no GreenCtx + 64 dispatch SMs -> min(188, 4*64) + 64 > 188 -> False!
    pf_unsafe = _FakePF(allow_sp=True, disp_sms=64, green_sms=None)
    assert pf_unsafe.supports_sp_sharded_shared_overlap() is False
    assert warnings, "Unsafe SM budget should emit a warning_once diagnostic"

    # Blocked when DBO or chunk pipeline is active.
    dbo_state[0] = True
    assert pf_green.supports_sp_sharded_shared_overlap() is False
    dbo_state[0] = False
    pf_chunk = _FakePF(allow_sp=True, disp_sms=24, green_sms=32, chunk_pipeline=True)
    assert pf_chunk.supports_sp_sharded_shared_overlap() is False
