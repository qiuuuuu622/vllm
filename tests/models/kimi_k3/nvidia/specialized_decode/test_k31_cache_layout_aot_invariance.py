# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for KV/indexer/SSM cache-extent invariance in K3.1 CuTeDSL."""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _install_fake_cutlass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lightweight cutlass/cuda stubs so CuTeDSL modules import on CPU."""
    if "cutlass" in sys.modules and getattr(
        sys.modules["cutlass"], "_vllm_fake_stub", False
    ):
        return

    def _identity_decorator(fn=None, **_kwargs):
        return fn if fn is not None else (lambda f: f)

    class _Scalar:
        def __init__(self, value=0):
            self.value = value

        def __repr__(self) -> str:
            return f"{type(self).__name__}({self.value!r})"

        def __eq__(self, other: object) -> bool:
            return type(self) is type(other) and self.value == getattr(
                other, "value", None
            )

    class _Constexpr:
        def __class_getitem__(cls, item):
            return item

    cutlass_mod = types.ModuleType("cutlass")
    cutlass_mod._vllm_fake_stub = True  # type: ignore[attr-defined]
    for name in (
        "BFloat16",
        "Float32",
        "Float8E4M3FN",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
        "Int16",
        "Int32",
        "Int64",
    ):
        setattr(cutlass_mod, name, type(name, (_Scalar,), {}))
    cutlass_mod.Constexpr = _Constexpr  # type: ignore[attr-defined]
    cutlass_mod.const_expr = lambda x: x  # type: ignore[attr-defined]
    cutlass_mod.range = range  # type: ignore[attr-defined]
    cutlass_mod.range_constexpr = range  # type: ignore[attr-defined]

    cute_mod = types.ModuleType("cutlass.cute")
    cute_mod.jit = _identity_decorator  # type: ignore[attr-defined]
    cute_mod.kernel = _identity_decorator  # type: ignore[attr-defined]
    cute_mod.Tensor = object  # type: ignore[attr-defined]
    cute_mod.CopyAtom = object  # type: ignore[attr-defined]
    cute_mod.TiledMma = object  # type: ignore[attr-defined]
    cute_mod.ComposedLayout = object  # type: ignore[attr-defined]
    cute_mod.Pointer = object  # type: ignore[attr-defined]
    cute_mod.sym_int = lambda *a, **kw: ("sym_int", a, kw)  # type: ignore[attr-defined]
    cute_mod.sym_int32 = lambda *a, **kw: ("sym_int32", a, kw)  # type: ignore[attr-defined]
    cute_mod.compile = lambda *a, **kw: (a, kw)  # type: ignore[attr-defined]
    cute_mod.runtime = types.ModuleType("cutlass.cute.runtime")  # type: ignore[attr-defined]
    cute_mod.runtime.from_dlpack = lambda t, **kw: ("dlpack", t, kw)
    cute_mod.runtime.make_fake_tensor = lambda dtype, shape, stride, **kw: (
        "fake",
        dtype,
        shape,
        stride,
        kw,
    )
    cute_mod.runtime.make_fake_compact_tensor = lambda *a, **kw: (
        "fake_compact",
        a,
        kw,
    )
    cute_mod.runtime.make_fake_stream = lambda *a, **kw: "fake_stream"
    cute_mod.nvgpu = types.ModuleType("cutlass.cute.nvgpu")  # type: ignore[attr-defined]
    cute_mod.nvgpu.cpasync = types.SimpleNamespace()
    cute_mod.nvgpu.tcgen05 = types.SimpleNamespace()
    cute_mod.nvgpu.warp = types.SimpleNamespace()
    cute_mod.nvgpu.warpgroup = types.SimpleNamespace()
    cute_mod.arch = types.SimpleNamespace()
    cute_mod.math = types.SimpleNamespace()

    cutlass_mod.cute = cute_mod  # type: ignore[attr-defined]
    cutlass_mod.pipeline = types.ModuleType("cutlass.pipeline")  # type: ignore[attr-defined]
    cutlass_mod.utils = types.ModuleType("cutlass.utils")  # type: ignore[attr-defined]
    cutlass_mod.utils.blackwell_helpers = types.ModuleType(  # type: ignore[attr-defined]
        "cutlass.utils.blackwell_helpers"
    )
    cutlass_mod.cutlass_dsl = types.ModuleType("cutlass.cutlass_dsl")  # type: ignore[attr-defined]
    cutlass_mod.cutlass_dsl.T = types.SimpleNamespace()
    cutlass_mod.cutlass_dsl.dsl_user_op = _identity_decorator
    cutlass_mod._mlir = types.ModuleType("cutlass._mlir")  # type: ignore[attr-defined]
    cutlass_mod._mlir.ir = types.SimpleNamespace()
    cutlass_mod._mlir.dialects = types.ModuleType("cutlass._mlir.dialects")
    cutlass_mod._mlir.dialects.llvm = types.SimpleNamespace()
    cutlass_mod._mlir.dialects.vector = types.SimpleNamespace()
    cutlass_mod.experimental = types.ModuleType("cutlass.experimental")  # type: ignore[attr-defined]
    cutlass_mod.experimental.primitives = types.SimpleNamespace()

    cuda_mod = types.ModuleType("cuda")
    cuda_bindings = types.ModuleType("cuda.bindings")
    cuda_driver = types.ModuleType("cuda.bindings.driver")
    cuda_driver.CUstream = lambda s: ("CUstream", s)  # type: ignore[attr-defined]
    cuda_bindings.driver = cuda_driver  # type: ignore[attr-defined]
    cuda_mod.bindings = cuda_bindings  # type: ignore[attr-defined]

    for mod_name, mod in (
        ("cutlass", cutlass_mod),
        ("cutlass.cute", cute_mod),
        ("cutlass.cute.runtime", cute_mod.runtime),
        ("cutlass.cute.nvgpu", cute_mod.nvgpu),
        ("cutlass.pipeline", cutlass_mod.pipeline),
        ("cutlass.utils", cutlass_mod.utils),
        ("cutlass.utils.blackwell_helpers", cutlass_mod.utils.blackwell_helpers),
        ("cutlass.cutlass_dsl", cutlass_mod.cutlass_dsl),
        ("cutlass._mlir", cutlass_mod._mlir),
        ("cutlass._mlir.dialects", cutlass_mod._mlir.dialects),
        ("cutlass.experimental", cutlass_mod.experimental),
        ("cuda", cuda_mod),
        ("cuda.bindings", cuda_bindings),
        ("cuda.bindings.driver", cuda_driver),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)


def test_canonical_cache_shape_and_cache_layout_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass(monkeypatch)
    host = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )

    kv_a = torch.empty((1627, 1152, 656), dtype=torch.uint8, device="meta")
    kv_b = torch.empty((2581, 1152, 656), dtype=torch.uint8, device="meta")
    kv_c = torch.empty((4654, 1152, 656), dtype=torch.uint8, device="meta")

    la = host.cache_layout(kv_a)
    lb = host.cache_layout(kv_b)
    lc = host.cache_layout(kv_c)
    assert la == lb == lc
    assert la == (
        (host.CANONICAL_CACHE_BLOCKS, 1152, 656),
        (1152 * 656, 656, 1),
        torch.uint8,
    )

    # Non-0 axis (e.g. transposed FP8 indexer keys [64, 128, blocks]) and fallback
    # when extent exceeds CANONICAL_CACHE_BLOCKS.
    assert host.canonical_cache_shape((64, 128, 1627), axis=2) == (
        64,
        128,
        host.CANONICAL_CACHE_BLOCKS,
    )
    assert host.canonical_cache_shape((64, 128, 4654), axis=-1) == (
        64,
        128,
        host.CANONICAL_CACHE_BLOCKS,
    )
    huge = host.CANONICAL_CACHE_BLOCKS + 7
    assert host.canonical_cache_shape((huge, 64), axis=0) == (huge, 64)


def test_fused_indexer_compile_specs_invariant_and_score_passes_real_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass(monkeypatch)
    host = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )
    idx = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer"
    )

    def _make_fi(blocks: int, scratch_len: int):
        fi = object.__new__(idx.FusedIndexer)
        fi.logits = SimpleNamespace(shape=(scratch_len,))
        fi.keys = SimpleNamespace(
            shape=(64, 128, blocks), stride=lambda: (128, 1, 8448)
        )
        fi.scales = SimpleNamespace(shape=(blocks, 64), stride=lambda: (2112, 1))
        fi.tops = SimpleNamespace(shape=(scratch_len // 8,))
        fi.topk = 512
        fi.ctas = 148
        fi.device = SimpleNamespace(index=0)
        fi.ids = None
        fi.pitch = 131072
        fi.packed = True
        fi.hold = frozenset()
        fi.page = 1152
        fi.fp4 = False
        fi.interleave = 1152
        return fi

    recorded: list[tuple] = []
    monkeypatch.setattr(
        idx, "compile_indexer", lambda *args, **kwargs: (recorded.append(args), None)
    )

    fi_a = _make_fi(blocks=29286, scratch_len=50_331_648)
    fi_b = _make_fi(blocks=46458, scratch_len=83_886_080)
    fi_a.compile(384, 5)
    fi_b.compile(384, 5)

    assert len(recorded) == 2
    assert recorded[0] == recorded[1]
    keys_spec, scales_spec, logits_spec, tops_spec = recorded[0][4:8]
    assert keys_spec == ((64, 128, host.CANONICAL_CACHE_BLOCKS), (128, 1, 8448))
    assert scales_spec == ((host.CANONICAL_CACHE_BLOCKS, 64), (2112, 1))
    assert logits_spec == (host.CANONICAL_SCRATCH_ELEMS,)
    assert tops_spec == (host.CANONICAL_SCRATCH_ELEMS,)

    # Runtime score() must pass the real block count (NOT CANONICAL_CACHE_BLOCKS)
    # as the dynamic `blocks` Int32 argument so p1 clamping stays in bounds.
    captured_score_args: list[tuple] = []
    fi_live = object.__new__(idx.FusedIndexer)
    fi_live.fp4 = False
    fi_live.device = torch.device("cpu")
    fi_live.keys = torch.empty((64, 128, 2581), dtype=torch.uint8)
    fi_live.scales = torch.empty((2581, 64), dtype=torch.int32)
    fi_live.logits = torch.empty((64,), dtype=torch.int16)
    fi_live.tops = torch.empty((8,), dtype=torch.int16)
    fi_live.ends = torch.zeros((4,), dtype=torch.int32)
    fi_live.kernels = {(2, 1): (lambda *args: captured_score_args.append(args), None)}

    monkeypatch.setattr(idx, "to_cute", lambda t, align=16: ("cute", tuple(t.shape)))
    monkeypatch.setattr(idx, "stream", lambda dev: "stream")

    q_fp8 = torch.empty((2, 32, 128), dtype=torch.uint8)
    head_w = torch.empty((2, 32), dtype=torch.bfloat16)
    index_decode = SimpleNamespace(
        seq_lens=torch.tensor([64, 128], dtype=torch.int32),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
    )
    fi_live.score(q_fp8, head_w, index_decode, rows=2, q=1)
    assert len(captured_score_args) == 1
    # Args: (query, head_w, keys, scales, tbl_addr, tbl_pitch, tbl_width, blocks, ...)
    blocks_arg = captured_score_args[0][7]
    assert blocks_arg == idx.Int32(2581)


def test_prepared_kda_cache_specs_invariant_across_ssm_pool_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass(monkeypatch)
    host = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )
    kda_prep = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.prepared"
    )

    recorded_specs: list[tuple] = []
    monkeypatch.setattr(
        kda_prep,
        "executable",
        lambda specs, *args, **kwargs: recorded_specs.append(specs),
    )

    def _run_prepare(ssm_blocks: int) -> None:
        pk = object.__new__(kda_prep.PreparedKda)
        pk.heads = 12
        pk.dim = 12 * 128
        pk.has_bias = False
        pk.device = SimpleNamespace(index=0)
        pk.policies = {4: (8192, 0)}
        pk.state_slots = None
        pk.conv_dim_first = True
        pk.kernels = {}
        pk.records = ()
        pk.backend = None
        pk.lower_bound = -5.0
        pk.fused = False
        pk.flushes = set()
        meta = dict(device="meta")
        pk.weights = (
            torch.empty((3, 4, pk.dim), dtype=torch.bfloat16, **meta),
            torch.empty((pk.heads,), dtype=torch.float32, **meta),
            torch.empty((pk.heads, 128), dtype=torch.bfloat16, **meta),
            torch.empty((pk.heads,), dtype=torch.float32, **meta),
            torch.empty((pk.heads,), dtype=torch.float32, **meta),
            torch.empty((128,), dtype=torch.float32, **meta),
        )
        conv = torch.empty((ssm_blocks, 3 * pk.dim, 4), dtype=torch.bfloat16, **meta)
        state = torch.empty(
            (ssm_blocks, pk.heads, 128, 128), dtype=torch.float32, **meta
        )
        pk.prepare_caches((conv, state))

    _run_prepare(1627)
    _run_prepare(4654)
    assert len(recorded_specs) == 2
    assert recorded_specs[0] == recorded_specs[1]
    # Index 3 = conv, index 9 = state: both carry CANONICAL_CACHE_BLOCKS.
    assert recorded_specs[0][3][0][0] == host.CANONICAL_CACHE_BLOCKS
    assert recorded_specs[0][9][0][0] == host.CANONICAL_CACHE_BLOCKS


def test_indexer_score_ast_uses_dynamic_blocks_arg_not_scales_shape0() -> None:
    """Verify IndexerScore takes `blocks` dynamically and never reads
    `scales.shape[0]` inside `kernel()` (which would read CANONICAL_CACHE_BLOCKS)."""
    src_path = (
        Path(__file__).resolve().parents[5]
        / "vllm"
        / "models"
        / "kimi_k3"
        / "nvidia"
        / "specialized_decode"
        / "cutedsl"
        / "dsa"
        / "indexer.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    score_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "IndexerScore"
    )
    methods = {
        n.name: n for n in score_cls.body if isinstance(n, ast.FunctionDef)
    }
    call_args = [a.arg for a in methods["__call__"].args.args]
    kernel_args = [a.arg for a in methods["kernel"].args.args]
    assert "blocks" in call_args
    assert "blocks" in kernel_args
    kernel_src = ast.get_source_segment(
        src_path.read_text(encoding="utf-8"), methods["kernel"]
    )
    assert kernel_src is not None
    assert "scales.shape[0]" not in kernel_src
