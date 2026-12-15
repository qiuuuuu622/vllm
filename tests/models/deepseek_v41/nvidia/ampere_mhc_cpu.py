# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU import of the `ampere.mhc` package for tests, stubbing CUDA/CUTLASS packages when absent."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
MHC = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc"
SUBMODULES = (
    "ptx",
    "common",
    "post",
    "coefficients",
    "coefficients_mma",
    "stats",
    "coefficients_p2",
    "prefill_fused",
    "kernels",
    "packing",
    "prefill_ops",
    "ops",
)


class ConstexprStub:
    def __class_getitem__(cls, item: Any) -> Any:
        return item


def mk_module(mod_name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(mod_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


class MhcPackage:
    """The `ampere.mhc` package as one namespace: a read resolves the name in the
    submodule that binds it, and setting a name rebinds it in every submodule that
    binds it, so `monkeypatch.setattr` reaches each call site. Deleting a name puts
    the original bindings back, which is how `monkeypatch.undo()` restores it."""

    def __init__(self, modules: list[types.ModuleType]) -> None:
        object.__setattr__(self, "_modules", modules)
        object.__setattr__(self, "_saved", {})

    def __getattr__(self, name: str) -> Any:
        for mod in self._modules:
            if name in vars(mod):
                return vars(mod)[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        bound = [mod for mod in self._modules if name in vars(mod)]
        if not bound:
            raise AttributeError(name)
        for mod in bound:
            self._saved.setdefault((mod, name), vars(mod)[name])
            setattr(mod, name, value)

    def __delattr__(self, name: str) -> None:
        for (mod, saved_name), value in list(self._saved.items()):
            if saved_name == name:
                setattr(mod, name, value)
                del self._saved[(mod, saved_name)]


def _import_package() -> MhcPackage:
    return MhcPackage([importlib.import_module(f"{MHC}.{sub}") for sub in SUBMODULES])


def load_ampere_mhc(monkeypatch: pytest.MonkeyPatch) -> MhcPackage:
    """Import `ampere.mhc`, stubbing CUDA/CUTLASS packages on CPU-only hosts."""
    name = MHC
    try:
        return _import_package()
    except ModuleNotFoundError:
        pass

    def noop(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)

    cuda_drv = mk_module("cuda.bindings.driver", CUstream=int)
    cuda_bnd = mk_module("cuda.bindings", driver=cuda_drv)
    cute_rt = mk_module("cutlass.cute.runtime", make_fake_stream=lambda: 0)
    cute_mod = mk_module(
        "cutlass.cute", jit=noop, kernel=noop, Tensor=object, runtime=cute_rt
    )
    dialects = mk_module("cutlass._mlir.dialects", llvm=SimpleNamespace())
    mlir = mk_module("cutlass._mlir", dialects=dialects)
    dsl = mk_module("cutlass.cutlass_dsl", T=SimpleNamespace(), dsl_user_op=noop)
    cutlass_mod = mk_module(
        "cutlass",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint32=int,
        Uint64=int,
        Constexpr=ConstexprStub,
        cute=cute_mod,
    )
    codecs = mk_module(
        "vllm.cute_utils.codecs",
        bits_from_f32=lambda *a, **k: 0,
        f32_from_bits=lambda *a, **k: 0.0,
        store_u8=lambda *a, **k: None,
        store_u32=lambda *a, **k: None,
        ticket=lambda *a, **k: 0,
    )
    prims = mk_module(
        "vllm.models.common.ops.moe_tail_fusion.primitives",
        current_cu_stream=lambda: 0,
    )
    ampere_pkg = mk_module(
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere",
        is_ampere=lambda: False,
    )
    ampere_pkg.__path__ = [
        str(REPO_ROOT / "vllm/models/deepseek_v41/nvidia/specialized_decode/ampere")
    ]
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
        codecs,
        prims,
    ):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    if ampere_pkg.__name__ not in sys.modules:
        monkeypatch.setitem(sys.modules, ampere_pkg.__name__, ampere_pkg)
    for mod_name in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        sys.modules.pop(mod_name, None)
    return _import_package()
