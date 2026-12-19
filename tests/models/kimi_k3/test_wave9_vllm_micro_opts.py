# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Wave 9 Kimi-K3.1 SM120 vLLM micro-optimizations:
1. DSA 24L L2-striped `wkv_index` + shared MXFP8 `fused_qkv_a_proj`/`g_proj`
2. KDA 68L strided `f_a` zero-copy in `b12x` + fused `o_norm -> o_proj` MXFP8
3. Opt-in `VLLM_KIMI_K3_MLA_BMM_MXFP8` SM120 grouped MXFP8 `W_UK_T` / `W_UV` BMM
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

_VLLM_ROOT = Path(__file__).resolve().parents[3]


def _load_envs_and_compile_factors():
    envs_path = _VLLM_ROOT / "vllm/envs.py"
    spec_e = importlib.util.spec_from_file_location("vllm_envs_wave9_test", envs_path)
    assert spec_e is not None and spec_e.loader is not None
    envs_mod = importlib.util.module_from_spec(spec_e)
    spec_e.loader.exec_module(envs_mod)

    cf_path = _VLLM_ROOT / "vllm/envs_compile_factors.py"
    spec_c = importlib.util.spec_from_file_location("vllm_cf_wave9_test", cf_path)
    assert spec_c is not None and spec_c.loader is not None
    cf_mod = importlib.util.module_from_spec(spec_c)

    saved: dict[str, types.ModuleType | None] = {}
    if "vllm.envs" not in sys.modules:
        for key in ("vllm", "vllm.envs"):
            saved[key] = sys.modules.get(key)
        pkg = types.ModuleType("vllm")
        pkg.__path__ = [str(_VLLM_ROOT / "vllm")]
        pkg.envs = envs_mod  # type: ignore[attr-defined]
        sys.modules["vllm"] = pkg
        sys.modules["vllm.envs"] = envs_mod
    try:
        spec_c.loader.exec_module(cf_mod)
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev
    return envs_mod, cf_mod


def _extract_method(
    rel_path: str, class_name: str, method_name: str, ns: dict[str, Any]
):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == class_name
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    lines = snippet.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    dedented = "\n".join(line[indent:] for line in lines)
    exec(compile(dedented, str(src_path), "exec"), ns)
    return ns[method_name]


def _extract_function(rel_path: str, fn_name: str, ns: dict[str, Any]):
    src_path = _VLLM_ROOT / rel_path
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == fn_name
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    exec(compile(snippet, str(src_path), "exec"), ns)
    return ns[fn_name]


# ---------------------------------------------------------------------------
# 1. Env registration & AST compile-factor completeness across touched files
# ---------------------------------------------------------------------------


def test_wave9_env_registration_and_compile_factors(monkeypatch):
    envs_mod, cf_mod = _load_envs_and_compile_factors()
    var = "VLLM_KIMI_K3_MLA_BMM_MXFP8"
    monkeypatch.delenv(var, raising=False)
    assert var in envs_mod.environment_variables
    assert var in cf_mod.COMPILE_FACTORS
    assert var not in cf_mod.NOT_COMPILE_FACTORS
    assert envs_mod.VLLM_KIMI_K3_MLA_BMM_MXFP8 is False

    monkeypatch.setenv(var, "1")
    assert envs_mod.VLLM_KIMI_K3_MLA_BMM_MXFP8 is True
    monkeypatch.setenv(var, "0")
    assert envs_mod.VLLM_KIMI_K3_MLA_BMM_MXFP8 is False

    declared = cf_mod.COMPILE_FACTORS.keys() | cf_mod.NOT_COMPILE_FACTORS.keys()
    upstream = frozenset(
        line.strip()
        for line in (_VLLM_ROOT / "tests/upstream_env_names.txt")
        .read_text()
        .splitlines()
        if line.strip() and not line.startswith("#")
    )
    allowed_env_vars = declared | upstream
    touched = (
        "vllm/model_executor/layers/mla.py",
        "vllm/models/kimi_k3/nvidia/dsa.py",
        "vllm/models/kimi_k3/nvidia/kda.py",
        "vllm/model_executor/kernels/linear/mxfp8/b12x.py",
        "vllm/model_executor/kernels/linear/mxfp8/b12x_bmm.py",
        "vllm/model_executor/layers/attention/mla_projection/sm120_mxfp8.py",
        "vllm/model_executor/layers/quantization/utils/mxfp8_activation.py",
    )
    for rel in touched:
        tree = ast.parse((_VLLM_ROOT / rel).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr.isupper()
                and isinstance(node.value, ast.Name)
                and node.value.id in ("envs", "_envs", "vllm_envs")
            ):
                assert node.attr in envs_mod.environment_variables, (
                    f"{rel}: {node.attr} missing from vllm/envs.py"
                )
                assert node.attr in allowed_env_vars, (
                    f"{rel}: {node.attr} missing from vllm/envs_compile_factors.py"
                )


# ---------------------------------------------------------------------------
# 2. b12x.py strided 2D zero-copy path (KDA 68L f_a -> f_b_proj)
# ---------------------------------------------------------------------------


def test_b12x_packed_linear_preserves_strided_2d_for_cublas_swizzled():
    """Row-strided 2D views (e.g. KDA f_a with stride=(6288, 1)) must NOT call
    .contiguous() before `_try_cublas_mxfp8_packed`, while still calling
    .contiguous() before falling back to `mxfp8.mm`."""

    class _FakeTensor:
        def __init__(self, shape, strides, ptr: int = 0x1000):
            self.shape = shape
            self._strides = strides
            self._ptr = ptr
            self.ndim = len(shape)
            self.contiguous_calls = 0

        def data_ptr(self):
            return self._ptr

        def stride(self, dim):
            return self._strides[dim]

        def is_contiguous(self):
            return self._strides == (self.shape[1], 1)

        def reshape(self, *s):
            return self

        def contiguous(self):
            self.contiguous_calls += 1
            return _FakeTensor(self.shape, (self.shape[1], 1), ptr=0x2000)

        def view(self, *s):
            return ("viewed", s)

    seen_cublas_inputs: list[_FakeTensor] = []
    seen_b12x_inputs: list[_FakeTensor] = []

    def fake_cublas(layer, inp, pw, bias):
        seen_cublas_inputs.append(inp)
        if layer.hit_cublas:
            return _FakeTensor((inp.shape[0], pw.out_features), (pw.out_features, 1))
        return None

    fake_mxfp8 = types.SimpleNamespace(
        mm=lambda inp, pw, **kw: (
            seen_b12x_inputs.append(inp)
            or _FakeTensor((inp.shape[0], pw.out_features), (pw.out_features, 1))
        )
    )
    fn = _extract_function(
        "vllm/model_executor/kernels/linear/mxfp8/b12x.py",
        "_apply_b12x_mxfp8_packed_linear",
        {
            "torch": types.SimpleNamespace(nn=types.SimpleNamespace(Module=object)),
            "Any": Any,
            "_try_cublas_mxfp8_packed": fake_cublas,
            "_import_b12x_mxfp8": lambda: fake_mxfp8,
        },
    )

    pw = types.SimpleNamespace(in_features=128, out_features=1536)
    # Case A: cuBLAS swizzled fast path hits -> ZERO .contiguous() copy on f_a!
    f_a = _FakeTensor((16384, 128), (6288, 1))
    layer_hit = types.SimpleNamespace(b12x_mxfp8_packed_weight=pw, hit_cublas=True)
    out = fn(layer_hit, f_a, None)
    assert out == ("viewed", (16384, 1536))
    assert f_a.contiguous_calls == 0
    assert seen_cublas_inputs[-1] is f_a

    # Case B: unaligned data_ptr (ptr % 16 != 0) materializes contiguous upfront.
    f_a_unaligned = _FakeTensor((16384, 128), (6288, 1), ptr=0x1002)
    fn(layer_hit, f_a_unaligned, None)
    assert f_a_unaligned.contiguous_calls == 1
    assert seen_cublas_inputs[-1].is_contiguous()

    # Case C: cuBLAS returns None -> fallback to mxfp8.mm materializes contiguous!
    f_a_fb = _FakeTensor((64, 128), (6288, 1))
    layer_miss = types.SimpleNamespace(b12x_mxfp8_packed_weight=pw, hit_cublas=False)
    fn(layer_miss, f_a_fb, None)
    assert f_a_fb.contiguous_calls == 1
    assert seen_b12x_inputs[-1].is_contiguous()


# ---------------------------------------------------------------------------
# 3. DSA 24L shared MXFP8 input (fused_qkv_a_proj + g_proj) & L2-striped wkv_index
# ---------------------------------------------------------------------------


def test_mla_wrapper_process_weights_enables_shared_qkv_g_and_wkv_fusion(monkeypatch):
    class _FakeKernel:
        pass

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _FakeKernel  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )

    class _FakeWeight:
        def __init__(self, is_cuda: bool = True, dtype: str = "bf16"):
            self.ndim = 2
            self.shape = (160, 7168)
            self.is_cuda = is_cuda
            self.dtype = dtype

    fake_torch = types.SimpleNamespace(
        Tensor=_FakeWeight,
        bfloat16="bf16",
        nn=types.SimpleNamespace(Module=object),
    )
    envs_ns = types.SimpleNamespace(VLLM_PREFILL_QUANT_FUSION=True)
    platform_ns = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )
    fn = _extract_method(
        "vllm/model_executor/layers/mla.py",
        "MultiHeadLatentAttentionWrapper",
        "process_weights_after_loading",
        {"torch": fake_torch, "envs": envs_ns, "current_platform": platform_ns},
    )

    def _make_mxfp8_linear(in_feat: int, padded_in: int | None = None):
        return types.SimpleNamespace(
            bias=None,
            input_is_parallel=True,
            requires_unquantized_input=False,
            prequantized_input=False,
            b12x_mxfp8_packed_weight=types.SimpleNamespace(
                in_features=in_feat,
                padded_in_features=in_feat if padded_in is None else padded_in,
            ),
            quant_method=types.SimpleNamespace(kernel=_FakeKernel()),
        )

    wrapper = types.SimpleNamespace(
        q_lora_rank=1536,
        is_sparse=True,
        skip_topk=False,
        fused_qkv_a_proj=_make_mxfp8_linear(7168),
        g_proj=_make_mxfp8_linear(7168),
        o_proj=_make_mxfp8_linear(1536),
        indexer=types.SimpleNamespace(
            supports_precomputed_wkv=True,
            wkv_index=types.SimpleNamespace(weight=_FakeWeight()),
        ),
        _can_fuse_gate_o_proj_mxfp8=False,
        _can_share_qkv_g_mxfp8_input=False,
        _can_fuse_wkv_index_mxfp8_input=False,
    )
    fn(wrapper)
    assert wrapper._can_fuse_gate_o_proj_mxfp8 is True
    assert wrapper._can_share_qkv_g_mxfp8_input is True
    assert wrapper._can_fuse_wkv_index_mxfp8_input is True
    assert wrapper.fused_qkv_a_proj.prequantized_input is True
    assert wrapper.g_proj.prequantized_input is True
    assert wrapper.o_proj.prequantized_input is True

    # Non-supporting indexer keeps qkv+g sharing and disables wkv fusion.
    wrapper_dense = types.SimpleNamespace(
        q_lora_rank=1536,
        is_sparse=True,
        skip_topk=False,
        fused_qkv_a_proj=_make_mxfp8_linear(7168),
        g_proj=_make_mxfp8_linear(7168),
        o_proj=_make_mxfp8_linear(1536),
        indexer=types.SimpleNamespace(supports_precomputed_wkv=False),
        _can_fuse_gate_o_proj_mxfp8=False,
        _can_share_qkv_g_mxfp8_input=False,
        _can_fuse_wkv_index_mxfp8_input=False,
    )
    fn(wrapper_dense)
    assert wrapper_dense._can_share_qkv_g_mxfp8_input is True
    assert wrapper_dense._can_fuse_wkv_index_mxfp8_input is False

    # Non-CUDA or non-BF16 wkv_index weight must also disable wkv fusion.
    for bad_w in (_FakeWeight(is_cuda=False), _FakeWeight(dtype="fp16")):
        wrapper_bad_wkv = types.SimpleNamespace(
            q_lora_rank=1536,
            is_sparse=True,
            skip_topk=False,
            fused_qkv_a_proj=_make_mxfp8_linear(7168),
            g_proj=_make_mxfp8_linear(7168),
            o_proj=_make_mxfp8_linear(1536),
            indexer=types.SimpleNamespace(
                supports_precomputed_wkv=True,
                wkv_index=types.SimpleNamespace(weight=bad_w),
            ),
            _can_fuse_gate_o_proj_mxfp8=False,
            _can_share_qkv_g_mxfp8_input=False,
            _can_fuse_wkv_index_mxfp8_input=False,
        )
        fn(wrapper_bad_wkv)
        assert wrapper_bad_wkv._can_share_qkv_g_mxfp8_input is True
        assert wrapper_bad_wkv._can_fuse_wkv_index_mxfp8_input is False


def test_dsa_indexer_precomputed_wkv_contract():
    """Verify KimiK3DSAIndexer exposes supports_precomputed_wkv and accepts
    optional precomputed_wkv in forward() without breaking positional callers."""
    src = (_VLLM_ROOT / "vllm/models/kimi_k3/nvidia/dsa.py").read_text()
    tree = ast.parse(src)
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiK3DSAIndexer"
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert "supports_precomputed_wkv" in methods
    fwd = methods["forward"]
    arg_names = [a.arg for a in fwd.args.args]
    assert arg_names == [
        "self",
        "hidden_states",
        "index_q_input",
        "positions",
        "rotary_emb",
        "precomputed_wkv",
    ]
    # precomputed_wkv defaults to None (positions, rotary_emb, precomputed_wkv).
    assert len(fwd.args.defaults) == 3
    assert isinstance(fwd.args.defaults[-1], ast.Constant)
    assert fwd.args.defaults[-1].value is None


# ---------------------------------------------------------------------------
# 4. KDA 68L fused o_norm -> o_proj MXFP8 gating & CUDA-graph capture safety
# ---------------------------------------------------------------------------


def test_kda_process_weights_and_capture_safety(monkeypatch):
    class _FakeKernel:
        pass

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _FakeKernel  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )

    envs_ns = types.SimpleNamespace(VLLM_PREFILL_QUANT_FUSION=True)
    platform_ns = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )
    fn = _extract_method(
        "vllm/models/kimi_k3/nvidia/kda.py",
        "KimiK3DeltaAttention",
        "process_weights_after_loading",
        {"envs": envs_ns, "current_platform": platform_ns},
    )

    kda = types.SimpleNamespace(
        gemm_rs_ar=None,
        head_dim=128,
        local_num_heads=12,
        o_norm=types.SimpleNamespace(bias=None, weight=object(), activation="sigmoid"),
        o_proj=types.SimpleNamespace(
            bias=None,
            input_is_parallel=True,
            requires_unquantized_input=False,
            prequantized_input=False,
            b12x_mxfp8_packed_weight=types.SimpleNamespace(
                in_features=1536, padded_in_features=1536
            ),
            quant_method=types.SimpleNamespace(kernel=_FakeKernel()),
        ),
        _can_fuse_o_norm_o_proj_mxfp8=False,
    )
    fn(kda)
    assert kda._can_fuse_o_norm_o_proj_mxfp8 is True
    assert kda.o_proj.prequantized_input is True

    # gemm_rs_ar active or non-128 head_dim disables fusion cleanly
    kda_rs = types.SimpleNamespace(**{**kda.__dict__, "gemm_rs_ar": object()})
    fn(kda_rs)
    assert kda_rs._can_fuse_o_norm_o_proj_mxfp8 is False

    # Confirm forward() explicitly guards against CUDA graph capture, passes
    # num_valid_tokens to zero padded tail rows, and dead warmed cache is gone.
    kda_src = (_VLLM_ROOT / "vllm/models/kimi_k3/nvidia/kda.py").read_text()
    assert "not torch.cuda.is_current_stream_capturing()" in kda_src
    assert "skip_o_norm=fuse_o_norm_mxfp8" in kda_src
    assert "num_valid_tokens=skipped_o_norm_tokens" in kda_src
    act_src = (
        _VLLM_ROOT / "vllm/model_executor/layers/quantization/utils/mxfp8_activation.py"
    ).read_text()
    assert "_RMS_NORM_GATED_SWIZZLED_WARMED_KEYS" not in act_src
    assert "num_valid_tokens: int | None = None" in act_src


# ---------------------------------------------------------------------------
# 5. Opt-in Sm120Mxfp8Projection (VLLM_KIMI_K3_MLA_BMM_MXFP8)
# ---------------------------------------------------------------------------


def test_sm120_mxfp8_mla_projection_gating_and_registration(monkeypatch):
    # Verify registration order: RocmBf16 -> Sm120Mxfp8 -> MLAProjection.
    init_src = (
        _VLLM_ROOT / "vllm/model_executor/layers/attention/mla_projection/__init__.py"
    ).read_text()
    expected_order = (
        "RocmBf16Projection,\n    Sm120Mxfp8Projection,\n    MLAProjection,"
    )
    assert expected_order in init_src

    b12x_bmm_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x_bmm")
    b12x_bmm_mod.is_grouped_b12x_mxfp8_supported = lambda: True  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.mxfp8.b12x_bmm",
        b12x_bmm_mod,
    )

    envs_ns = types.SimpleNamespace(VLLM_KIMI_K3_MLA_BMM_MXFP8=False)
    platform_ns = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )
    applies = _extract_method(
        "vllm/model_executor/layers/attention/mla_projection/sm120_mxfp8.py",
        "Sm120Mxfp8Projection",
        "applies",
        {
            "envs": envs_ns,
            "current_platform": platform_ns,
            "_GROUPED_ALIGN": 128,
        },
    )
    layer_ok = types.SimpleNamespace(
        num_heads=12, qk_nope_head_dim=128, kv_lora_rank=512, v_head_dim=128
    )
    # Default OFF -> False
    assert applies(layer_ok) is False
    # Opt-in ON with K3.1 dims (H=12, P=128, L=512, V=128) -> True
    envs_ns.VLLM_KIMI_K3_MLA_BMM_MXFP8 = True
    assert applies(layer_ok) is True
    # Unaligned dim (e.g. P=64) or single head -> False
    layer_bad = types.SimpleNamespace(
        num_heads=12, qk_nope_head_dim=64, kv_lora_rank=512, v_head_dim=128
    )
    assert applies(layer_bad) is False
    layer_h1 = types.SimpleNamespace(
        num_heads=1, qk_nope_head_dim=128, kv_lora_rank=512, v_head_dim=128
    )
    assert applies(layer_h1) is False

    # Verify MIN_M == 1024 alignment and strict cuBLAS-only fallback (no CuTe JIT).
    sm120_path = (
        _VLLM_ROOT
        / "vllm/model_executor/layers/attention/mla_projection/sm120_mxfp8.py"
    )
    sm120_src = sm120_path.read_text()
    assert "_SM120_MLA_BMM_MXFP8_MIN_M = 1024" in sm120_src
    assert "try_cublas_grouped_mxfp8_bmm" in sm120_src
    assert "apply_grouped_mxfp8_bmm" not in sm120_src

    # Verify try_cublas_grouped_mxfp8_bmm short-circuits BEFORE quantization on
    # dbo_enabled() or tokens < 1024.
    quant_called = False

    def _forbid_wo():
        nonlocal quant_called
        quant_called = True
        raise AssertionError("must not quantize activations when pre-guard fails")

    fake_bmm_ns: dict[str, Any] = {
        "PackedGroupedMxfp8Weight": Any,
        "Any": Any,
        "_CUBLAS_MXFP8_MIN_M": 1024,
        "_CUBLAS_MXFP8_AVAILABLE": True,
        "_E8M0_DTYPE": object(),
        "_SCALING_TYPE": object(),
        "_SWIZZLE_TYPE": object(),
        "_ATEN_SCALED_MM_V2_OUT": object(),
        "_cublas_unaligned_m_enabled": lambda: False,
        "envs": types.SimpleNamespace(VLLM_BATCH_INVARIANT=False),
        "dbo_enabled": lambda: True,
        "get_b12x_wo_mxfp8": _forbid_wo,
        "torch": types.SimpleNamespace(
            Tensor=object,
            bfloat16="bf16",
            compiler=types.SimpleNamespace(is_compiling=lambda: False),
            cuda=types.SimpleNamespace(is_current_stream_capturing=lambda: False),
        ),
    }
    try_fn = _extract_function(
        "vllm/model_executor/kernels/linear/mxfp8/b12x_bmm.py",
        "try_cublas_grouped_mxfp8_bmm",
        fake_bmm_ns,
    )
    packed = types.SimpleNamespace(num_groups=12, in_features=128, out_features=512)
    x_ok = types.SimpleNamespace(
        ndim=3, shape=(1024, 12, 128), is_cuda=True, dtype="bf16"
    )
    assert try_fn(packed, x_ok) is None
    assert quant_called is False
    # Also verify tokens < 1024 short-circuits before quantization with dbo=False.
    fake_bmm_ns["dbo_enabled"] = lambda: False
    x_small = types.SimpleNamespace(
        ndim=3, shape=(512, 12, 128), is_cuda=True, dtype="bf16"
    )
    assert try_fn(packed, x_small) is None
    assert quant_called is False
