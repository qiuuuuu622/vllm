# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for on-demand AOT operator hot-reload (`.cuteaot`, Triton, `.so`)."""

from __future__ import annotations

import ctypes
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import vllm.utils.cute_dsl_aot_cache as aot
from vllm.v1.worker.aot_hot_reload import (
    apply_aot_hot_reload,
    snapshot_triton_cache_baseline,
)
from vllm.v1.worker.worker_base import WorkerBase


def _install_fake_cute_runtime(monkeypatch, tmp_path: Path):
    """Install minimal CPU-only CuTe-DSL AOT cache stubs storing tagged payloads."""
    loaded_versions: list[str] = []

    class FakeFn:
        def __init__(self, payload: bytes):
            self.payload = payload

        def __call__(self, x: int = 1) -> str:
            return f"{self.payload.decode()}:{x}"

        def dump_to_object(self, prefix: str) -> bytes:
            return self.payload

    class FakeCompileCallable:
        _compile_options = None

        def _compile(self, func, *args, **kwargs):
            return func(*args, **kwargs)

    class _FakeLoadedModule:
        def __init__(self, raw: bytes):
            self._fn = FakeFn(raw)

        def __getitem__(self, _key: str):
            return self._fn

    def _fake_load_module(obj_path: str, enable_tvm_ffi: bool = False):
        raw = Path(obj_path).read_bytes()
        loaded_versions.append(raw.decode())
        return _FakeLoadedModule(raw)

    def _mod(name: str, **attrs) -> ModuleType:
        m = ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    _mod("cutlass")
    _mod("cutlass.base_dsl")
    _mod(
        "cutlass.base_dsl.compiler",
        CompileCallable=FakeCompileCallable,
        _parse_compile_options_from_str=lambda _s: None,
    )
    _mod("cutlass.base_dsl.jit_executor", JitCompiledFunction=FakeFn)
    _mod("cutlass.cutlass_dsl")
    _mod(
        "cutlass.cutlass_dsl.tvm_ffi_provider",
        TVMFFIJitCompiledFunction=type("_TVM", (), {}),
        TVMFFIJitCompiledFunctionWithKwargs=type("_TVMKw", (), {}),
    )
    _mod("cutlass.cute", runtime=SimpleNamespace(load_module=_fake_load_module))
    _mod("tvm_ffi")
    _mod("tvm_ffi.utils", kwargs_wrapper=None)

    monkeypatch.setattr(aot, "_installed", False)
    monkeypatch.setattr(aot, "_cache_dir", None)
    monkeypatch.setattr(aot, "_writable", False)
    monkeypatch.setattr(aot, "_loaded_entries", {})
    monkeypatch.setenv("VLLM_CUTE_DSL_AOT_CACHE", "1")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    return FakeCompileCallable, FakeFn, loaded_versions


def _write_cuteaot_file(cache_dir: Path, key: str, payload: bytes) -> Path:
    meta = pickle.dumps(
        {
            "prefix": f"vllm_aot_{key[:24]}",
            "tvm_ffi": False,
            "kwargs_spec": None,
            "restore": {},
            "trace_only": [],
            "deleted": [],
        }
    )
    out = cache_dir / f"{key}.cuteaot"
    out.write_bytes(aot._pack_entry(key, meta, payload))
    return out


def test_cuteaot_auto_and_pattern_eviction_reloads_updated_binary(
    monkeypatch, tmp_path: Path
):
    """Updating a `.cuteaot` binary on disk evicts only that kernel (plus upper
    wrapper dict entries) under `'auto'` and explicit `aot_patterns`."""
    CompileCallable, FakeFn, loaded_versions = _install_fake_cute_runtime(
        monkeypatch, tmp_path
    )
    key_a, key_b = "aa" * 32, "bb" * 32
    cache_dir = tmp_path / "cute_dsl_aot"
    cache_dir.mkdir(parents=True)
    _write_cuteaot_file(cache_dir, key_a, b"cute_lmhead_v1")
    _write_cuteaot_file(cache_dir, key_b, b"cute_gate_v1")

    def lmhead_kernel():
        return FakeFn(b"compiled_lmhead")

    def gate_kernel():
        return FakeFn(b"compiled_gate")

    lmhead_kernel.__module__ = "vllm.kernels.sm120_lmhead"
    lmhead_kernel.__qualname__ = "Sm120Lmhead"
    gate_kernel.__module__ = "vllm.kernels.sm120_gate"
    gate_kernel.__qualname__ = "Sm120Gate"
    monkeypatch.setattr(
        aot,
        "_cache_key",
        lambda _cc, fn, _a, _kw: key_a if fn is lmhead_kernel else key_b,
    )
    assert aot.maybe_enable_cute_dsl_aot_cache()

    direct_ref = CompileCallable()._compile(lmhead_kernel)
    wrapper_cache: dict[str, object] = {
        "lmhead": direct_ref,
        "gate": CompileCallable()._compile(gate_kernel),
    }
    assert wrapper_cache["lmhead"](2) == "cute_lmhead_v1:2"  # type: ignore[operator]
    assert wrapper_cache["gate"](2) == "cute_gate_v1:2"  # type: ignore[operator]

    # Same-size overwrite on disk tests header digest detection as well as mtime.
    _write_cuteaot_file(cache_dir, key_a, b"cute_lmhead_v2")
    res_auto = apply_aot_hot_reload(aot_patterns=["auto"])
    assert len(res_auto["cute_evicted"]) == 1
    assert "Sm120Lmhead" in res_auto["cute_evicted"][0]
    assert "lmhead" not in wrapper_cache
    assert "gate" in wrapper_cache

    # Both direct reference refresh and fresh wrapper dict lookup serve v2!
    assert direct_ref(9) == "cute_lmhead_v2:9"
    wrapper_cache["lmhead"] = CompileCallable()._compile(lmhead_kernel)
    assert wrapper_cache["lmhead"](3) == "cute_lmhead_v2:3"  # type: ignore[operator]
    assert loaded_versions[-1] == "cute_lmhead_v2"

    res_pat = apply_aot_hot_reload(aot_patterns=["*Sm120Gate*"])
    assert len(res_pat["cute_evicted"]) == 1
    assert "gate" not in wrapper_cache


def test_triton_jit_and_autotuner_selective_hot_reload(monkeypatch, tmp_path: Path):
    """Triton `JITFunction` & `Autotuner` caches evict only modified `.cubin`/`.hsaco`
    under `'auto'` and matching names under explicit `aot_patterns`."""
    triton_dir = tmp_path / "triton"
    (triton_dir / "hash_a").mkdir(parents=True)
    (triton_dir / "hash_b").mkdir(parents=True)
    cubin_a = triton_dir / "hash_a" / "fused_kda_fwd.cubin"
    hsaco_b = triton_dir / "hash_b" / "mla_decode_stage1.hsaco"
    cubin_a.write_bytes(b"cubin-v1")
    hsaco_b.write_bytes(b"hsaco-v1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(triton_dir))

    class JITFunction:
        def __init__(self, fn, h: str, raw: bytes):
            self.fn = fn
            ck = SimpleNamespace(hash=h, asm={"cubin": raw})
            self.cache = {0: {"k0": ck}}
            self.device_caches = {0: ({"k0": ck}, {"s0": "k0"}, None, None, "binder")}

    class Autotuner:
        def __init__(self, jit_fn):
            self.fn = jit_fn
            self.cache = {("cfg",): "best_cfg"}

    def fused_kda_fwd():
        pass

    def mla_decode_stage1():
        pass

    fused_kda_fwd.__module__ = "vllm.kernels._test_triton_mod"
    mla_decode_stage1.__module__ = "vllm.kernels._test_triton_mod"
    jit_a = JITFunction(fused_kda_fwd, "hash_a", b"cubin-v1")
    auto_a = Autotuner(jit_a)
    jit_b = JITFunction(mla_decode_stage1, "hash_b", b"hsaco-v1")

    fake_mod = ModuleType("vllm.kernels._test_triton_mod")
    fake_mod.kda_autotuned = auto_a  # type: ignore[attr-defined]
    fake_mod.mla_kernel = jit_b  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm.kernels._test_triton_mod", fake_mod)

    snapshot_triton_cache_baseline()
    cubin_a.write_bytes(b"cubin-v2-updated")
    res = apply_aot_hot_reload(aot_patterns=["auto"])
    assert res["triton_evicted"] == ["vllm.kernels._test_triton_mod:fused_kda_fwd"]
    assert jit_a.cache == {0: {}}
    assert jit_a.device_caches[0][0] == {}
    assert jit_a.device_caches[0][4] == "binder"
    assert auto_a.cache == {}
    assert len(jit_b.cache[0]) == 1

    res2 = apply_aot_hot_reload(aot_patterns=["*mla_decode*"])
    assert res2["triton_evicted"] == ["vllm.kernels._test_triton_mod:mla_decode_stage1"]
    assert jit_b.cache == {0: {}}


@pytest.mark.skipif(shutil.which("cc") is None, reason="C compiler unavailable")
def test_versioned_so_hot_swap_and_inplace_overwrite_rejection(
    monkeypatch, tmp_path: Path
):
    """Compile two real versioned C shared libraries, hot-swap symbol bindings
    via `WorkerBase.hot_reload_tune(so_swaps=...)`, and reject unsafe in-place
    `.so` overwrite."""
    ext = ".dylib" if sys.platform == "darwin" else ".so"

    def _build_lib(tag: str, factor: int) -> Path:
        c_src = tmp_path / f"kern_{tag}.c"
        out_so = tmp_path / f"libkern_{tag}{ext}"
        c_src.write_text(f"int fast_op(int x) {{ return x * {factor} + 1; }}\n")
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-O2", str(c_src), "-o", str(out_so)],
            check=True,
        )
        return out_so

    so_v1 = _build_lib("a11111111111", 3)
    so_v2 = _build_lib("b22222222222", 10)
    target_mod = ModuleType("humming._test_so_target")

    def _py_stub(x: int) -> int:
        return x

    _py_stub.argtypes = [ctypes.c_int]  # type: ignore[attr-defined]
    _py_stub.restype = ctypes.c_int  # type: ignore[attr-defined]
    target_mod.fast_op = _py_stub  # type: ignore[attr-defined]
    consumer_mod = ModuleType("vllm._test_so_consumer")
    consumer_mod.imported_fast_op = target_mod.fast_op  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "humming._test_so_target", target_mod)
    monkeypatch.setitem(sys.modules, "vllm._test_so_consumer", consumer_mod)

    worker = object.__new__(WorkerBase)
    worker.rank, worker.local_rank = 0, 0
    r1 = worker.hot_reload_tune(
        so_swaps={"humming._test_so_target:fast_op": f"{so_v1}:fast_op"}
    )
    assert r1["ok"] and len(r1["aot_reload"]["so_swapped"]) == 1
    assert target_mod.fast_op(4) == consumer_mod.imported_fast_op(4) == 13

    r2 = worker.hot_reload_tune(
        so_swaps={"humming._test_so_target:fast_op": f"{so_v2}:fast_op"}
    )
    assert r2["ok"] and target_mod.fast_op(4) == consumer_mod.imported_fast_op(4) == 41

    so_v2.write_bytes(so_v1.read_bytes())
    with pytest.raises(ValueError, match="Refusing in-place overwritten library"):
        worker.hot_reload_tune(
            so_swaps={"humming._test_so_target:fast_op": f"{so_v2}:fast_op"}
        )
