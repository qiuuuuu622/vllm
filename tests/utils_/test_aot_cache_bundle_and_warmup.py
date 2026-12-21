# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for scoped CuTe AOT cache, KeepCUBIN, rank-disjoint 2-pass warmup,
SM120 gate warmup, high-concurrency worker budget, and portable AOT bundle CLI."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib
import os
import sys
import tarfile
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_USING_TORCH_STUB = False


class _FakeNumeric:
    def __init__(self, val: int) -> None:
        self.val = val


class _FakeInt64(_FakeNumeric):
    pass


def _ensure_minimal_vllm_stubs() -> None:
    """Install lightweight CPU stubs only when `torch` is absent in local CI."""
    global _USING_TORCH_STUB
    if "torch" in sys.modules:
        return
    if importlib.util.find_spec("torch") is not None:
        return
    _USING_TORCH_STUB = True

    torch_mod = ModuleType("torch")
    torch_mod.__version__ = "2.11.0+stub"  # type: ignore[attr-defined]
    torch_mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    torch_mod.float16 = "float16"  # type: ignore[attr-defined]
    torch_mod.float32 = "float32"  # type: ignore[attr-defined]
    torch_mod.int32 = "int32"  # type: ignore[attr-defined]
    torch_mod.int64 = "int64"  # type: ignore[attr-defined]
    torch_mod.uint8 = "uint8"  # type: ignore[attr-defined]
    torch_mod.uint32 = "uint32"  # type: ignore[attr-defined]
    torch_mod.dtype = str  # type: ignore[attr-defined]

    class _Device:
        def __init__(self, dev_type: str = "cpu", index: int | None = None) -> None:
            if ":" in str(dev_type) and index is None:
                dev_type, idx_s = str(dev_type).split(":", 1)
                index = int(idx_s)
            self.type = str(dev_type)
            self.index = index

        def __repr__(self) -> str:
            return f"device({self.type!r}, {self.index!r})"

    class _Tensor:
        def __init__(
            self,
            shape: tuple[int, ...] = (1,),
            *,
            dtype: Any = "bfloat16",
            device: Any = "cpu",
            ptr: int = 0x1000,
        ) -> None:
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.dtype = dtype
            self.device = (
                device if isinstance(device, _Device) else _Device(str(device))
            )
            self.is_cuda = self.device.type == "cuda"
            self._ptr = ptr

        def is_contiguous(self) -> bool:
            return True

        def data_ptr(self) -> int:
            return self._ptr

        def numel(self) -> int:
            out = 1
            for d in self.shape:
                out *= d
            return out

        def detach(self) -> _Tensor:
            return self

        def __getitem__(self, item: Any) -> _Tensor:
            return self

        def view(self, *shape: int) -> _Tensor:
            return _Tensor(shape, dtype=self.dtype, device=self.device, ptr=self._ptr)

    def _empty(shape: Any, *, dtype: Any = "bfloat16", device: Any = "cpu") -> _Tensor:
        dims = (shape,) if isinstance(shape, int) else tuple(shape)
        return _Tensor(dims, dtype=dtype, device=device)

    torch_mod.device = _Device  # type: ignore[attr-defined]
    torch_mod.Tensor = _Tensor  # type: ignore[attr-defined]
    torch_mod.empty = _empty  # type: ignore[attr-defined]
    torch_mod.zeros = _empty  # type: ignore[attr-defined]
    torch_mod.inference_mode = lambda *_a, **_kw: contextlib.nullcontext()  # type: ignore[attr-defined]

    nn_mod = ModuleType("torch.nn")

    class _Module:
        pass

    nn_mod.Module = _Module  # type: ignore[attr-defined]
    nn_mod.functional = SimpleNamespace(linear=lambda x, w: x)  # type: ignore[attr-defined]
    torch_mod.nn = nn_mod  # type: ignore[attr-defined]
    torch_mod.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        is_initialized=lambda: False,
        is_current_stream_capturing=lambda: False,
        device=lambda _d: contextlib.nullcontext(),
        current_stream=lambda _d=None: SimpleNamespace(cuda_stream=0),
        get_device_properties=lambda _d=0: SimpleNamespace(
            name="StubGPU", major=12, minor=0, multi_processor_count=188
        ),
    )
    torch_mod.accelerator = SimpleNamespace(  # type: ignore[attr-defined]
        current_device_index=lambda: 0,
        device_index=lambda _d: contextlib.nullcontext(),
        synchronize=lambda: None,
    )
    torch_mod.distributed = SimpleNamespace(  # type: ignore[attr-defined]
        is_initialized=lambda: False,
        get_world_size=lambda: 1,
        get_rank=lambda: 0,
    )
    torch_mod.compiler = SimpleNamespace(  # type: ignore[attr-defined]
        save_cache_artifacts=None,
        load_cache_artifacts=None,
    )
    torch_mod.version = SimpleNamespace(cuda="13.2")  # type: ignore[attr-defined]
    sys.modules["torch"] = torch_mod
    sys.modules["torch.nn"] = nn_mod

    # Minimal top-level `vllm` package without `vllm/__init__.py` C-ext imports.
    if "vllm" not in sys.modules:
        vllm_pkg = ModuleType("vllm")
        vllm_pkg.__path__ = [str(_REPO_ROOT / "vllm")]  # type: ignore[attr-defined]
        sys.modules["vllm"] = vllm_pkg
    if "tqdm" not in sys.modules and importlib.util.find_spec("tqdm") is None:
        tqdm_mod = ModuleType("tqdm")
        tqdm_mod.tqdm = lambda it, **_kw: it  # type: ignore[attr-defined]
        sys.modules["tqdm"] = tqdm_mod
    if "filelock" not in sys.modules and importlib.util.find_spec("filelock") is None:
        fl_mod = ModuleType("filelock")

        class _Timeout(Exception):
            pass

        class _FileLock:
            _locks: dict[str, threading.Lock] = {}
            _guard = threading.Lock()

            def __init__(self, lock_file: str) -> None:
                with self._guard:
                    self._lk = self._locks.setdefault(lock_file, threading.Lock())

            def acquire(self, timeout: float = -1, poll_interval: float = 0.01):
                del poll_interval
                wait = max(timeout, 0) if timeout > 0 else -1
                ok = self._lk.acquire(blocking=timeout != 0, timeout=wait)
                if not ok:
                    raise _Timeout()
                return contextlib.ExitStack()

            def __enter__(self):
                return self

            def __exit__(self, *args: Any):
                if self._lk.locked():
                    self._lk.release()
                return False

        fl_mod.FileLock = _FileLock  # type: ignore[attr-defined]
        fl_mod.Timeout = _Timeout  # type: ignore[attr-defined]
        sys.modules["filelock"] = fl_mod
    for subpkg, rel in (
        ("vllm.distributed", "vllm/distributed"),
        ("vllm.model_executor", "vllm/model_executor"),
        ("vllm.model_executor.warmup", "vllm/model_executor/warmup"),
        ("vllm.model_executor.kernels", "vllm/model_executor/kernels"),
        ("vllm.model_executor.kernels.linear", "vllm/model_executor/kernels/linear"),
        (
            "vllm.model_executor.kernels.linear.cute_dsl",
            "vllm/model_executor/kernels/linear/cute_dsl",
        ),
        ("vllm.platforms", "vllm/platforms"),
    ):
        if subpkg not in sys.modules:
            mod = ModuleType(subpkg)
            mod.__path__ = [str(_REPO_ROOT / rel)]  # type: ignore[attr-defined]
            sys.modules[subpkg] = mod
    dist_pkg = sys.modules["vllm.distributed"]
    if not hasattr(dist_pkg, "is_global_first_rank"):
        ps_mod = ModuleType("vllm.distributed.parallel_state")
        ps_mod._WORLD = None  # type: ignore[attr-defined]
        ps_mod._NODE_COUNT = 1  # type: ignore[attr-defined]
        ps_mod.get_world_group = lambda: ps_mod._WORLD  # type: ignore[attr-defined]
        ps_mod.get_node_count = lambda: ps_mod._NODE_COUNT  # type: ignore[attr-defined]
        ps_mod.get_local_node_rank_and_size = lambda _w: None  # type: ignore[attr-defined]
        ps_mod.is_local_first_rank = lambda: True  # type: ignore[attr-defined]
        ps_mod.is_global_first_rank = lambda: True  # type: ignore[attr-defined]
        sys.modules["vllm.distributed.parallel_state"] = ps_mod
        dist_pkg.parallel_state = ps_mod  # type: ignore[attr-defined]
        dist_pkg.is_global_first_rank = lambda: False  # type: ignore[attr-defined]
        dist_pkg.is_local_first_rank = lambda: True  # type: ignore[attr-defined]
    plat_pkg = sys.modules["vllm.platforms"]
    if not hasattr(plat_pkg, "current_platform"):
        plat_pkg.current_platform = SimpleNamespace(  # type: ignore[attr-defined]
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: f == 120,
        )


_ensure_minimal_vllm_stubs()

import torch  # noqa: E402

import vllm.utils.aot_cache_bundle as bundle  # noqa: E402
import vllm.utils.cute_dsl_aot_cache as aot  # noqa: E402
from vllm.model_executor.warmup import cutedsl_warmup as cw  # noqa: E402
from vllm.model_executor.warmup import scheduler as sched  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers for out-of-process precompile test & env isolation
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_aot_env():
    """Restore `os.environ` and CuTe cache globals identically after each test."""
    orig_env = dict(os.environ)
    saved_auto = dict(bundle._AUTO_COMPILE_ENV)
    saved_aot = (aot._installed, aot._cache_dir, aot._writable)
    cc_mod = sys.modules.get("vllm.utils.cute_dsl_compile_cache")
    saved_cc = getattr(cc_mod, "_installed", False) if cc_mod is not None else False
    yield
    os.environ.clear()
    os.environ.update(orig_env)
    bundle._AUTO_COMPILE_ENV.clear()
    bundle._AUTO_COMPILE_ENV.update(saved_auto)
    aot._installed, aot._cache_dir, aot._writable = saved_aot
    if cc_mod is not None:
        cc_mod._installed = saved_cc  # type: ignore[attr-defined]


def _touch_precompiled_marker(marker_dir: str, idx: int) -> None:
    Path(marker_dir, f"job_{idx}.done").write_text(str(os.getpid()), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Scoped CuTe-Only `_code_identity()` & Stat-Validated Manifest
# ---------------------------------------------------------------------------


def test_scoped_code_identity_ignores_non_cute_patches_and_busts_on_cute_edits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_vllm = tmp_path / "site" / "vllm"
    non_cute_files = (
        "config/compilation.py",
        "v1/worker/gpu/model_runner.py",
        "model_executor/model_loader/weight_snapshot.py",
        "parser/kimi_k3.py",
        "models/kimi_k3/nvidia/model.py",
        "models/kimi_k3/nvidia/kda.py",
        "models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py",
        "models/kimi_k3/nvidia/specialized_decode/runtime/decode.py",
        "models/kimi_k3/nvidia/specialized_decode/recoverssm/state.py",
        "models/deepseek_v41/nvidia/specialized_decode/runtime/metadata_graphs.py",
        "model_executor/layers/fused_moe/router/gate_linear.py",
        "model_executor/warmup/cutedsl_warmup.py",
    )
    cute_files = (
        "cute_utils/mbarrier.py",
        "utils/cute_dsl_aot_cache.py",
        "model_executor/kernels/linear/cute_dsl/sm120_gate_gemm.py",
        "models/kimi_k3/nvidia/specialized_decode/cutedsl/mla/prepared.py",
        "models/minimax_m3/nvidia/specialized_decode/kernels/sparse_decode.py",
    )
    past = 1_000_000
    for rel in (*non_cute_files, *cute_files):
        fp = fake_vllm / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text("VALUE = 1\n", encoding="utf-8")
        os.utime(fp, (past, past))

    cache_dir = tmp_path / "custom_aot_dir"
    monkeypatch.setenv("VLLM_CUTE_DSL_AOT_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("VLLM_CUTE_AOT_HASH_FULL_VLLM", raising=False)
    monkeypatch.setattr(aot, "_cache_dir", None)
    monkeypatch.setattr(aot, "_SOURCE_PACKAGES", ("vllm",))
    monkeypatch.setattr(aot, "_BINARY_PACKAGES", ())
    monkeypatch.setattr(aot, "_KEY_DISTRIBUTIONS", ())
    monkeypatch.setattr(aot, "_runtime_libraries", lambda: [])
    monkeypatch.setattr(
        aot, "_hashed_roots", lambda pkg: [str(fake_vllm)] if pkg == "vllm" else []
    )

    hashed: list[str] = []
    real_digest = aot._file_digest

    def _counting_digest(p: str) -> str:
        hashed.append(os.path.abspath(p))
        return real_digest(p)

    monkeypatch.setattr(aot, "_file_digest", _counting_digest)

    baseline = aot._code_identity()
    assert len(hashed) == len(cute_files)
    manifest_file = cache_dir / aot._CODE_IDENTITY_MANIFEST
    assert manifest_file.is_file()

    # Warm stat-manifest hit: zero file reads.
    hashed.clear()
    assert aot._code_identity() == baseline
    assert hashed == []

    # Editing ALL 12 non-CuTe production files leaves _code_identity() unchanged.
    for idx, rel in enumerate(non_cute_files, start=1):
        assert not aot._is_vllm_cute_relpath(rel), rel
        fp = fake_vllm / rel
        fp.write_text(f"VALUE = {100 + idx}\n", encoding="utf-8")
        os.utime(fp, (past + idx * 10, past + idx * 10))
    hashed.clear()
    assert aot._code_identity() == baseline
    assert hashed == []

    # Editing each actual CuTe file re-hashes ONLY that file and busts identity.
    prev = baseline
    for idx, rel in enumerate(cute_files, start=50):
        assert aot._is_vllm_cute_relpath(rel), rel
        fp = fake_vllm / rel
        fp.write_text(f"VALUE = {9000 + idx}  # edited\n", encoding="utf-8")
        os.utime(fp, (past + idx * 10, past + idx * 10))
        hashed.clear()
        cur = aot._code_identity()
        assert cur != prev, f"Failed to invalidate on CuTe edit: {rel}"
        assert hashed == [os.path.abspath(str(fp))]
        prev = cur


def test_repo_cutlass_imports_are_all_covered_by_scoped_relpath() -> None:
    vllm_root = _REPO_ROOT / "vllm"
    missed: list[str] = []
    for path in sorted(vllm_root.rglob("*.py")):
        rel = path.relative_to(vllm_root).as_posix()
        if rel == "utils/jit_monitor.py" or aot._is_vllm_cute_relpath(rel):
            continue
        src = path.read_text(errors="replace")
        if "cutlass" not in src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Import)
                and any(a.name.split(".")[0] == "cutlass" for a in node.names)
            ) or (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and node.module.split(".")[0] == "cutlass"
            ):
                missed.append(rel)
                break
    assert not missed, f"Unlisted cutlass-importing files: {missed}"


# ---------------------------------------------------------------------------
# 2. KeepCUBIN Export/Load, Dynamic Numeric Pointer Normalization & Lock Safety
# ---------------------------------------------------------------------------


def test_keep_cubin_export_reload_and_missing_cubin_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_a = hashlib.sha256(b"keep-cubin-ok").hexdigest()
    key_b = hashlib.sha256(b"keep-cubin-missing").hexdigest()
    cubin_blob = b"\x7fELF-fake-sm103a-cubin-payload"

    class KeepCUBIN:
        pass

    class Compiled:
        def __init__(self, with_cubin: bool) -> None:
            if with_cubin:
                self.__cubin__ = cubin_blob
                self.artifacts = SimpleNamespace(CUBIN=cubin_blob)
                self.kernel_info = ("post_route_sm103",)

        def dump_to_object(self, prefix: str) -> bytes:
            return f"obj:{prefix}".encode()

    class CompileCallable:
        def _compile(self, func: Any, *args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

    for name in (
        "cutlass",
        "cutlass.cute",
        "cutlass.base_dsl.compiler",
        "cutlass.base_dsl.jit_executor",
        "cutlass.cutlass_dsl.tvm_ffi_provider",
        "tvm_ffi",
        "tvm_ffi.utils",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["cutlass"].cute = sys.modules["cutlass.cute"]  # type: ignore[attr-defined]
    sys.modules["cutlass.cute"].runtime = SimpleNamespace(  # type: ignore[attr-defined]
        load_module=lambda path, enable_tvm_ffi=False: {
            f"vllm_aot_{key_a[:24]}": lambda: "ran-from-aot"
        }
    )
    sys.modules["cutlass.base_dsl.jit_executor"].JitCompiledFunction = Compiled  # type: ignore[attr-defined]
    prov = sys.modules["cutlass.cutlass_dsl.tvm_ffi_provider"]
    prov.TVMFFIJitCompiledFunction = type("TVMFn", (), {})  # type: ignore[attr-defined]
    prov.TVMFFIJitCompiledFunctionWithKwargs = type("TVMFnKw", (), {})  # type: ignore[attr-defined]
    sys.modules["tvm_ffi.utils"].kwargs_wrapper = None  # type: ignore[attr-defined]
    comp_mod = sys.modules["cutlass.base_dsl.compiler"]
    comp_mod.CompileCallable = CompileCallable  # type: ignore[attr-defined]
    comp_mod._parse_compile_options_from_str = lambda s: (  # type: ignore[attr-defined]
        SimpleNamespace(options={KeepCUBIN: SimpleNamespace(value=True)})
        if "--keep-cubin" in s
        else SimpleNamespace(options={})
    )

    monkeypatch.setattr(aot, "_installed", False)
    monkeypatch.setattr(aot, "_cache_dir", None)
    monkeypatch.setattr(aot, "_writable", False)
    monkeypatch.setattr(aot, "_stats", {})
    monkeypatch.setenv("VLLM_CUTE_DSL_AOT_CACHE", "1")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.delenv("VLLM_CUTE_DSL_AOT_CACHE_DIR", raising=False)

    current_key = key_a
    monkeypatch.setattr(aot, "_cache_key", lambda *a, **kw: current_key)
    assert aot.maybe_enable_cute_dsl_aot_cache()

    calls = 0

    def build_with_cubin(*_a: Any, **_kw: Any) -> Compiled:
        nonlocal calls
        calls += 1
        return Compiled(with_cubin=True)

    cold = CompileCallable()._compile(build_with_cubin, options="--keep-cubin")
    assert isinstance(cold, Compiled) and calls == 1
    assert aot.get_aot_cache_stats().get("exports") == 1

    warm = CompileCallable()._compile(build_with_cubin, options="--keep-cubin")
    assert isinstance(warm, aot._LoadedKernel)
    assert calls == 1
    assert warm() == "ran-from-aot"
    assert warm.__cubin__ == cubin_blob
    restored_cubin = warm.artifacts.CUBIN
    assert restored_cubin == cubin_blob
    assert warm.kernel_info == ("post_route_sm103",)
    assert aot.get_aot_cache_stats().get("deferred_compiles", 0) == 0

    # If KeepCUBIN is requested but compiler produces no cubin, refuse export cleanly.
    current_key = key_b
    CompileCallable()._compile(
        lambda *_a, **_kw: Compiled(with_cubin=False), options="--keep-cubin"
    )
    assert aot.get_aot_cache_stats().get("export_unsupported") == 1


def test_normalize_args_normalizes_cutlass_numeric_pointer_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapters_mod = ModuleType("cutlass.base_dsl.runtime.jit_arg_adapters")
    typing_mod = ModuleType("cutlass.base_dsl.typing")
    adapters_mod.is_arg_annotation_constexpr = lambda *_a: False  # type: ignore[attr-defined]
    typing_mod.Numeric = _FakeNumeric  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, adapters_mod.__name__, adapters_mod)
    monkeypatch.setitem(sys.modules, typing_mod.__name__, typing_mod)

    def gate_entry(out_ptr: _FakeInt64, tile_m: int) -> None:
        del out_ptr, tile_m

    aot._dynamic_numeric_params.cache_clear()
    a1, _ = aot._normalize_args(gate_entry, (_FakeInt64(0x7F10_0000), 64), {})
    a2, _ = aot._normalize_args(gate_entry, (_FakeInt64(0x7F99_BEEF), 64), {})
    assert aot._Describer()(a1) == aot._Describer()(a2)


# ---------------------------------------------------------------------------
# 3. Rank-Disjoint Two-Pass Warmup, DP/LOCAL_RANK & High-Concurrency Execution
# ---------------------------------------------------------------------------


def test_rank_disjoint_two_pass_warmup_ordering_and_dp_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = [f"job_{i:03d}" for i in range(67)]
    world_size = 8
    pass1_by_rank: list[list[str]] = []
    full_by_rank: list[list[str]] = []
    for r in range(world_size):
        p1, p2 = sched.split_two_pass_warmup_for_rank(
            jobs, weight_fn=None, local_rank=r, local_world_size=world_size
        )
        assert p1 == [j for idx, j in enumerate(jobs) if idx % world_size == r]
        # Pass 2 starts on ((r + 1) % world_size)'s shard.
        expected_next_first = jobs[(r + 1) % world_size]
        assert p2[0] == expected_next_first
        pass1_by_rank.append(p1)
        full_by_rank.append(p1 + p2)
        assert len(p1 + p2) == len(jobs) and set(p1 + p2) == set(jobs)

    # Disjoint Pass-1 shards across all 8 ranks cover 100% of jobs with 0 collisions.
    all_p1 = [j for shard in pass1_by_rank for j in shard]
    assert len(all_p1) == len(jobs) and set(all_p1) == set(jobs)

    # Verify LOCAL_RANK / LOCAL_WORLD_SIZE fallback when distributed group is absent.
    from vllm.distributed import parallel_state as ps

    monkeypatch.setattr(ps, "_WORLD", None, raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "5")
    assert sched.get_local_rank_and_world_size() == (5, 8)

    # Verify DP4 x TP2 local node rank/world multiplier -> (0..7, 8).
    cfg_mod = ModuleType("vllm.config")
    cfg_mod.get_current_vllm_config_or_none = lambda: SimpleNamespace(  # type: ignore[attr-defined]
        parallel_config=SimpleNamespace(
            data_parallel_size_local=4, data_parallel_rank_local=3
        )
    )
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)
    monkeypatch.setattr(
        ps,
        "_WORLD",
        SimpleNamespace(local_rank=1, local_world_size=2, world_size=2),
        raising=False,
    )
    assert sched.get_local_rank_and_world_size() == (7, 8)


def test_parallel_cutedsl_warmup_and_spawn_precompile_safety(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cw, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    lock = threading.Lock()
    executed: list[int] = []

    def _make_fn(idx: int):
        def _run() -> None:
            with lock:
                executed.append(idx)

        return _run

    units = [cw.CuTeDSLCompileUnit(f"u{i}", i, _make_fn(i)) for i in range(24)]
    count = cw._compile_cutedsl_warmup_units(
        units, local_rank=2, local_world_size=8, max_workers=4
    )
    assert count == 24
    assert sorted(executed) == list(range(24))

    # When CUDA is initialized, precompile_cute_specs must NEVER fork; it uses spawn.
    seen_methods: list[str] = []
    real_get_ctx = cw.mp.get_context

    class _FakePool:
        def __enter__(self):
            return self

        def __exit__(self, *args: Any):
            return False

        def starmap(self, fn: Any, items: Any) -> list[int]:
            return [fn(*it) for it in items]

    def _spy_get_context(method: str):
        seen_methods.append(method)
        return SimpleNamespace(Pool=lambda processes: _FakePool())

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(cw.mp, "get_context", _spy_get_context)
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    specs = [
        cw.CuTePrecompileSpec(
            f"{__name__}._touch_precompiled_marker",
            args=(str(marker_dir), i),
            name=f"m{i}",
        )
        for i in range(6)
    ]
    res = cw.precompile_cute_specs(
        specs, cache_root=tmp_path / "cache", arch="sm120a", workers=3
    )
    assert res["compiled"] == 6 and res["workers"] == 3
    assert seen_methods == ["spawn"]
    assert len(list(marker_dir.glob("job_*.done"))) == 6
    monkeypatch.setattr(cw.mp, "get_context", real_get_ctx)


# ---------------------------------------------------------------------------
# 4. Sm120Bf16GateKernel CuTe Warmup Provider & Fast-Tune Warmup Coverage
# ---------------------------------------------------------------------------


def test_sm120_gate_gemm_registers_cutedsl_warmup_and_canonicalizes_ptrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel = "vllm/model_executor/kernels/linear/cute_dsl/sm120_gate_gemm.py"
    gate_path = _REPO_ROOT / rel
    src = gate_path.read_text(encoding="utf-8")
    # Verify _compile_sm120_cute_gate_kernel passes canonical Int64(0)/Int32(1)
    compile_body = src.split("def _compile_sm120_cute_gate_kernel", 1)[1].split(
        "def _warm_single_sm120_gate_spec", 1
    )[0]
    assert "Int64(out.data_ptr())" not in compile_body
    assert "register_cutedsl_warmup_provider(_SM120_GATE_WARMUP_PROVIDER)" in src

    warmup_path = _REPO_ROOT / "vllm/v1/worker/gpu/warmup.py"
    warmup_src = warmup_path.read_text(encoding="utf-8")
    assert "_warmup_sm120_gate_kernels(model_runner) if jit_warmup else 0" in warmup_src


# ---------------------------------------------------------------------------
# 5. Portable `aot_cache_bundle` (`env`, `pack`, `unpack`, budget, Inductor dir)
# ---------------------------------------------------------------------------


def test_worker_budget_scales_with_sched_getaffinity_and_local_world_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_AOT_COMPILE_WORKERS", raising=False)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(240)))
    else:
        monkeypatch.setattr(os, "cpu_count", lambda: 240)

    # 240-core Turin standalone (lws=1) -> 64; 8-rank node -> 30/rank (240 total).
    assert bundle.compute_compile_worker_budget(1) == 64
    assert bundle.compute_per_process_compile_jobs(1) == 64
    assert bundle.compute_compile_worker_budget(8) == 30
    assert bundle.compute_per_process_compile_jobs(8) == 30
    assert bundle.compute_per_process_compile_jobs(8, cpu_count=8) == 4
    assert bundle.compute_compile_worker_budget(8, cpu_count=4) == 1

    monkeypatch.setenv("VLLM_AOT_COMPILE_WORKERS", "48")
    assert bundle.compute_compile_worker_budget(8) == 48


def test_aot_cache_bundle_env_pack_unpack_isa_guard_and_lock_exclusion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src_root = tmp_path / "node_a_cache"
    res_root = src_root.resolve()
    monkeypatch.delenv("VLLM_AOT_COMPILE_WORKERS", raising=False)
    env_map = bundle.configure_aot_cache_env(
        src_root, local_world_size=8, overwrite=True
    )
    assert env_map["VLLM_CACHE_ROOT"] == str(res_root)
    assert env_map["VLLM_CUTE_DSL_AOT_CACHE_DIR"] == str(res_root / "cute_dsl_aot")
    assert env_map["TORCHINDUCTOR_CACHE_DIR"] == str(res_root / "torchinductor")
    assert env_map["TRITON_CACHE_DIR"] == str(res_root / "triton")
    assert env_map["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"
    assert env_map["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "1"
    assert env_map["FLASHINFER_WORKSPACE_BASE"] == str(res_root / "flashinfer")
    assert int(env_map["TORCHINDUCTOR_COMPILE_THREADS"]) >= 4
    assert env_map["MAX_JOBS"] == env_map["CMAKE_BUILD_PARALLEL_LEVEL"]

    # Populate real cache entries AND transient `.lock` / `.tmp` files to skip.
    (src_root / "cute_dsl_aot" / "ab12.cuteaot").write_bytes(b"cute-binary")
    (src_root / "cute_dsl_aot" / "ab12.cuteaot.lock").write_bytes(b"lock")
    (src_root / "cute_dsl_aot" / ".ab12.99.tmp").write_bytes(b"partial")
    fx_graph = src_root / "torchinductor" / "fx" / "graph.py"
    fx_graph.parent.mkdir(parents=True)
    fx_graph.write_text("G = 1\n", encoding="utf-8")
    (src_root / "triton" / "k.cubin").write_bytes(b"triton-cubin")
    (src_root / "triton" / "__pycache__").mkdir()
    (src_root / "triton" / "__pycache__" / "x.pyc").write_bytes(b"pyc")

    # Mock PyTorch 2.6+ save_cache_artifacts / load_cache_artifacts round-trip.
    loaded_portable: list[bytes] = []
    monkeypatch.setattr(
        torch.compiler,
        "save_cache_artifacts",
        lambda: (b"portable-inductor-blob", None),
        raising=False,
    )
    monkeypatch.setattr(
        torch.compiler,
        "load_cache_artifacts",
        loaded_portable.append,
        raising=False,
    )

    tar_path = tmp_path / "bundle.tar.gz"
    manifest = bundle.pack_aot_cache_bundle(
        src_root, tar_path, gpu_arch="sm_120a", tp=8, ep=8
    )
    assert manifest["gpu_arch"] == "sm120a"
    assert manifest["tp"] == 8 and manifest["ep"] == 8
    assert manifest["total_files"] == 3
    assert manifest["torch_portable_artifacts_bytes"] == len(b"portable-inductor-blob")

    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "cute_dsl_aot/ab12.cuteaot" in names
    assert "cute_dsl_aot/ab12.cuteaot.lock" not in names
    assert "cute_dsl_aot/.ab12.99.tmp" not in names
    assert "triton/__pycache__/x.pyc" not in names

    # Cross-ISA (`aarch64` vs `x86_64`) and cross-GPU (`sm120a` vs `sm103a`) MUST fail.
    other_isa = "x86_64" if manifest["cpu_arch"] == "aarch64" else "aarch64"
    dst_bad = tmp_path / "bad_target"
    with pytest.raises(ValueError, match="CPU arch"):
        bundle.unpack_aot_cache_bundle(tar_path, dst_bad, expect_cpu_arch=other_isa)
    assert not dst_bad.exists()

    with pytest.raises(ValueError, match="GPU arch"):
        bundle.unpack_aot_cache_bundle(tar_path, dst_bad, expect_gpu_arch="sm_103a")
    assert not dst_bad.exists()

    # Matching ISA + GPU arch extracts atomically and loads portable torch artifacts.
    dst_ok = tmp_path / "node_b_cache"
    unpacked = bundle.unpack_aot_cache_bundle(
        tar_path,
        dst_ok,
        expect_cpu_arch=manifest["cpu_arch"],
        expect_gpu_arch="sm120a",
        load_in_process_torch_artifacts=True,
    )
    assert unpacked["total_files"] == 3
    assert (dst_ok / "cute_dsl_aot" / "ab12.cuteaot").read_bytes() == b"cute-binary"
    assert (dst_ok / "triton" / "k.cubin").read_bytes() == b"triton-cubin"
    dst_fx = dst_ok / "torchinductor" / "fx" / "graph.py"
    assert dst_fx.read_text(encoding="utf-8") == "G = 1\n"
    assert loaded_portable == [b"portable-inductor-blob"]

    # CLI smoke test (`env`, `pack`, `unpack`).
    cli_tar = tmp_path / "cli.tar.gz"
    cli_dst = tmp_path / "cli_dst"
    assert bundle.main(["env", "--cache-root", str(src_root), "--format", "json"]) == 0
    assert (
        bundle.main(
            [
                "pack",
                "--cache-root",
                str(src_root),
                "--output",
                str(cli_tar),
                "--arch",
                "sm120a",
            ]
        )
        == 0
    )
    assert (
        bundle.main(
            [
                "unpack",
                "--bundle",
                str(cli_tar),
                "--cache-root",
                str(cli_dst),
                "--expect-gpu-arch",
                "sm_120a",
            ]
        )
        == 0
    )
    assert (cli_dst / "cute_dsl_aot" / "ab12.cuteaot").is_file()


def test_default_compile_cache_dirs_redirect_ephemeral_tmp_inductor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_root = tmp_path / "persistent_vllm_cache"
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(cache_root))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_root")
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)

    ind_dir, tri_dir = bundle.ensure_default_compile_cache_dirs()
    assert ind_dir == str(cache_root / "torchinductor")
    assert tri_dir == str(cache_root / "triton")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == ind_dir
    assert os.environ["TRITON_CACHE_DIR"] == tri_dir
    assert Path(ind_dir).is_dir() and Path(tri_dir).is_dir()

    # Explicit non-ephemeral caller paths are preserved.
    custom_ind = str(tmp_path / "custom_inductor")
    custom_tri = str(tmp_path / "custom_triton")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", custom_ind)
    monkeypatch.setenv("TRITON_CACHE_DIR", custom_tri)
    assert bundle.ensure_default_compile_cache_dirs() == (custom_ind, custom_tri)
