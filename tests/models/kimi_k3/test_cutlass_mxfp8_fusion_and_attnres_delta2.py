# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for:
1. Patch 4A-1: `VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE` (opt-in default OFF)
   unlocking all 7 SM120 swizzled F8_128x4 MXFP8 fusion sites for
   `FlashInferCutlassMxfp8LinearKernel` + zero-copy `out=` projection writes
   without modifying `B12xMxfp8LinearKernel` or `can_fuse_query_quant` (VETO).
2. Patch 4A-2: `VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD` (opt-in default OFF)
   fusing `delta2` into `_attn_res_kernel` / `_attn_res_7168_kernel` to
   eliminate `moe_runner.py` `torch.add` with 0-ULP BF16 bit parity and safe
   boundary fallbacks.
3. `#67` Rule #3 AST guard (`in_cudagraph_capture_or_warmup()`, no bare
   `is_current_stream_capturing()`).
"""

from __future__ import annotations

import ast
import os
import sys
import threading
import types
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_VLLM_ROOT = Path(__file__).resolve().parents[3]
_ENVS_PY = _VLLM_ROOT / "vllm/envs.py"
_CF_PY = _VLLM_ROOT / "vllm/envs_compile_factors.py"
_MXFP8_SWIZZLED_PY = _VLLM_ROOT / "vllm/model_executor/layers/fusion/mxfp8_swizzled.py"
_FLASHINFER_LIN_PY = (
    _VLLM_ROOT / "vllm/model_executor/kernels/linear/mxfp8/flashinfer.py"
)
_MODEL_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/model.py"
_KDA_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/kda.py"
_MLA_PY = _VLLM_ROOT / "vllm/model_executor/layers/mla.py"
_RING_HOP_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ring_hop_overlap.py"
_ATTN_RES_PY = _VLLM_ROOT / "vllm/models/kimi_k3/nvidia/ops/attn_res.py"
_MOE_RUNNER_PY = (
    _VLLM_ROOT / "vllm/model_executor/layers/fused_moe/runner/moe_runner.py"
)
_RDMA_PY = (
    _VLLM_ROOT
    / "vllm/model_executor/layers/fused_moe/prepare_finalize/flashinfer_rdma.py"
)
_QUERY_QUANT_PY = _VLLM_ROOT / "vllm/models/deepseek_v41/common/ops/query_quant.py"

pytestmark = pytest.mark.cpu_test


class _FakeCompilationMode(Enum):
    NONE = 0
    VLLM_COMPILE = 3


class _FakeCUDAGraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3


def _extract_top_level(path: Path, names: tuple[str, ...], ns: dict[str, Any]):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
    wanted = set(names)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            snippet = ast.get_source_segment(src, node)
            assert snippet is not None
            exec(compile(snippet, str(path), "exec"), ns)
    return {name: ns[name] for name in names}


def _extract_method(
    path: Path, class_name: str, method_name: str, ns: dict[str, Any]
):
    src = path.read_text()
    tree = ast.parse(src, filename=str(path))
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
    exec(compile(dedented, str(path), "exec"), ns)
    return ns[method_name]


def _make_flashinfer_cutlass_linear(
    n_logical: int,
    k: int,
    *,
    n_padded: int | None = None,
    bias: torch.Tensor | None = None,
    requires_unquantized_input: bool = False,
    input_is_parallel: bool = True,
    reduce_results: bool = False,
    gather_output: bool = False,
    weight_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_2d: bool = False,
    bad_scale_len: bool = False,
    bad_quant_key: bool = False,
    bad_cfg_k: bool = False,
    linear_cls: type = torch.nn.Module,
):
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutlassMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
    )

    eff_n_pad = n_logical if n_padded is None else n_padded
    kernel = FlashInferCutlassMxfp8LinearKernel.__new__(
        FlashInferCutlassMxfp8LinearKernel
    )
    kernel._mm_backend = "cutlass"
    kernel.config = Mxfp8LinearLayerConfig(
        weight_shape=(n_logical, k + 128 if bad_cfg_k else k)
    )
    if bad_quant_key:
        kernel.input_quant_key = lambda: kFp8DynamicTokenSym  # type: ignore[method-assign]

    layer = linear_cls()
    layer.bias = bias
    layer.requires_unquantized_input = requires_unquantized_input
    layer.input_is_parallel = input_is_parallel
    layer.reduce_results = reduce_results
    layer.gather_output = gather_output
    layer.params_dtype = torch.bfloat16
    layer.output_size_per_partition = n_logical
    layer.quant_method = SimpleNamespace(kernel=kernel, fmt=None)
    layer.weight = torch.zeros((eff_n_pad, k), dtype=weight_dtype)
    m_tiles = (eff_n_pad + 127) // 128
    k_tiles = max(1, k // 128)
    if scale_2d:
        layer.weight_scale = torch.zeros((eff_n_pad, k // 32), dtype=torch.uint8)
    else:
        scale_len = m_tiles * k_tiles * 512 + (16 if bad_scale_len else 0)
        layer.weight_scale = torch.zeros((scale_len,), dtype=torch.uint8)
    return layer


def _make_b12x_linear(
    k: int,
    *,
    padded_k: int | None = None,
    bias: torch.Tensor | None = None,
    requires_unquantized_input: bool = False,
    input_is_parallel: bool = True,
):
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel

    kernel = B12xMxfp8LinearKernel.__new__(B12xMxfp8LinearKernel)
    return SimpleNamespace(
        bias=bias,
        requires_unquantized_input=requires_unquantized_input,
        input_is_parallel=input_is_parallel,
        quant_method=SimpleNamespace(kernel=kernel),
        b12x_mxfp8_packed_weight=SimpleNamespace(
            in_features=k,
            padded_in_features=k if padded_k is None else padded_k,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Opt-in env vars registration (default OFF) & compile factors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "env_name",
    [
        "VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE",
        "VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD",
    ],
)
def test_new_env_flags_registered_default_off_and_in_compile_factors(
    env_name: str, monkeypatch: pytest.MonkeyPatch
):
    envs_src = _ENVS_PY.read_text()
    cf_src = _CF_PY.read_text()
    assert f"{env_name}: bool = False" in envs_src
    assert f'"{env_name}":' in cf_src

    tree = ast.parse(envs_src)
    env_dict_node = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "environment_variables"
    )
    assert isinstance(env_dict_node, ast.Dict)
    val_node = next(
        v
        for k, v in zip(env_dict_node.keys, env_dict_node.values)
        if isinstance(k, ast.Constant) and k.value == env_name
    )
    fn = eval(compile(ast.Expression(val_node), "envs.py", "eval"), {"os": os})
    monkeypatch.delenv(env_name, raising=False)
    assert fn() is False
    for falsy in ("", "0", "false", "no", "off"):
        monkeypatch.setenv(env_name, falsy)
        assert fn() is False
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv(env_name, truthy)
        assert fn() is True


# ---------------------------------------------------------------------------
# 2. Shared helper swizzled_mxfp8_in_features + VETO check
# ---------------------------------------------------------------------------


def test_swizzled_mxfp8_in_features_b12x_and_flashinfer_cutlass_guards(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
        swizzled_mxfp8_in_features,
    )

    # B12xMxfp8LinearKernel: unchanged regardless of new env var.
    b12x_ok = _make_b12x_linear(7168)
    b12x_padded = _make_b12x_linear(7168, padded_k=7296)
    b12x_unaligned = _make_b12x_linear(160)
    b12x_bias = _make_b12x_linear(7168, bias=torch.zeros(128))
    b12x_unquant = _make_b12x_linear(7168, requires_unquantized_input=True)

    monkeypatch.delenv("VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", raising=False)
    assert swizzled_mxfp8_in_features(b12x_ok) == 7168
    assert swizzled_mxfp8_in_features(b12x_padded) is None
    assert swizzled_mxfp8_in_features(b12x_unaligned) is None
    assert swizzled_mxfp8_in_features(b12x_bias) is None
    assert swizzled_mxfp8_in_features(b12x_unquant) is None
    assert swizzled_mxfp8_in_features(None) is None

    # FlashInferCutlassMxfp8LinearKernel: strictly OFF by default.
    fi_ok = _make_flashinfer_cutlass_linear(7168, 7168)
    fi_padded_n = _make_flashinfer_cutlass_linear(6288, 7168, n_padded=6304)
    assert swizzled_mxfp8_in_features(fi_ok) is None
    assert swizzled_mxfp8_in_features(fi_padded_n) is None

    # Opt-in ON: accepts valid aligned & N-padded FlashInferCutlass layers.
    monkeypatch.setenv("VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", "1")
    assert swizzled_mxfp8_in_features(b12x_ok) == 7168
    assert swizzled_mxfp8_in_features(fi_ok) == 7168
    assert swizzled_mxfp8_in_features(fi_padded_n) == 7168

    # Rejects every invalid FlashInferCutlass configuration.
    assert (
        swizzled_mxfp8_in_features(
            _make_flashinfer_cutlass_linear(7168, 7168, bias=torch.zeros(7168))
        )
        is None
    )
    assert (
        swizzled_mxfp8_in_features(
            _make_flashinfer_cutlass_linear(7168, 7168, requires_unquantized_input=True)
        )
        is None
    )
    assert (
        swizzled_mxfp8_in_features(_make_flashinfer_cutlass_linear(256, 160)) is None
    )
    assert (
        swizzled_mxfp8_in_features(
            _make_flashinfer_cutlass_linear(256, 256, weight_dtype=torch.bfloat16)
        )
        is None
    )
    assert (
        swizzled_mxfp8_in_features(
            _make_flashinfer_cutlass_linear(256, 256, scale_2d=True)
        )
        is None
    )
    assert (
        swizzled_mxfp8_in_features(
            _make_flashinfer_cutlass_linear(256, 256, bad_scale_len=True)
        )
        is None
    )
    assert (
        swizzled_mxfp8_in_features(
            _make_flashinfer_cutlass_linear(256, 256, bad_quant_key=True)
        )
        is None
    )
    assert (
        swizzled_mxfp8_in_features(
            _make_flashinfer_cutlass_linear(256, 256, bad_cfg_k=True)
        )
        is None
    )


def test_veto_can_fuse_query_quant_excludes_b12x():
    """Guard against VETO `veto-sm120-b12x-fuse-query-quant-and-run-mega-and-opt6`:
    `can_fuse_query_quant` must NOT include `B12xMxfp8LinearKernel`."""
    src = _QUERY_QUANT_PY.read_text()
    tree = ast.parse(src, filename=str(_QUERY_QUANT_PY))
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "can_fuse_query_quant"
    )
    snippet = ast.get_source_segment(src, fn)
    assert snippet is not None
    assert "B12xMxfp8LinearKernel" not in snippet


# ---------------------------------------------------------------------------
# 3. All 7 model/KDA/MLA fusion sites: OFF vs ON for FlashInferCutlass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cutlass_fuse", [False, True])
def test_all_7_sites_flashinfer_cutlass_mxfp8_fusion_opt_in(
    cutlass_fuse: bool, monkeypatch: pytest.MonkeyPatch
):
    """Verify all 7 SM120 MXFP8 fusion sites stay OFF when
    VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=0 and activate cleanly when =1."""
    if cutlass_fuse:
        monkeypatch.setenv("VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", "1")
    else:
        monkeypatch.delenv("VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", raising=False)

    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
        is_device_capability=lambda cap: cap == 120,
    )
    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_SHARED_EXPERTS_SILU_MXFP8=True,
        VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K=False,
        VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=True,
        VLLM_KIMI_K3_RING_HOP_OVERLAP=True,
        VLLM_KIMI_K3_DEFER_LAST_COMBINE=3,
        VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=cutlass_fuse,
        VLLM_BATCH_INVARIANT=False,
    )

    # Sites 1 & 2: KimiMLP.process_weights_after_loading (gate_up_proj + down_proj).
    class _RowParallelLinear(torch.nn.Module):
        pass

    class _SiluAndMul:
        pass

    class _SituAndMul:
        beta = 1.0
        linear_beta = None

    mlp_pwal = _extract_method(
        _MODEL_PY,
        "KimiMLP",
        "process_weights_after_loading",
        {
            "envs": envs_stub,
            "current_platform": platform_stub,
            "RowParallelLinear": _RowParallelLinear,
            "SiluAndMul": _SiluAndMul,
            "SituAndMul": _SituAndMul,
        },
    )
    mlp = SimpleNamespace(
        shard_sequence_parallel=False,
        gemm_rs_ar=None,
        act_fn=_SituAndMul(),
        gate_up_proj=_make_flashinfer_cutlass_linear(4096, 7168),
        down_proj=_make_flashinfer_cutlass_linear(
            7168, 2048, linear_cls=_RowParallelLinear
        ),
    )
    mlp_pwal(mlp)
    assert mlp._can_fuse_gate_up_mxfp8_input is cutlass_fuse
    assert getattr(mlp.gate_up_proj, "prequantized_input", False) is cutlass_fuse
    assert mlp._can_fuse_down_proj_mxfp8 is cutlass_fuse
    assert getattr(mlp.down_proj, "prequantized_input", False) is cutlass_fuse

    # Site 3: KimiRoutedOutputTransform.process_weights_after_loading (up_proj).
    class _RMSNorm:
        def __init__(self, k: int):
            self.has_weight = True
            self.weight = torch.ones((k,), dtype=torch.bfloat16)
            self.variance_size_override = None

    xform_pwal = _extract_method(
        _MODEL_PY,
        "KimiRoutedOutputTransform",
        "process_weights_after_loading",
        {
            "envs": envs_stub,
            "current_platform": platform_stub,
            "RMSNorm": _RMSNorm,
        },
    )
    xform = SimpleNamespace(
        norm=_RMSNorm(3584),
        up_proj=_make_flashinfer_cutlass_linear(7168, 3584),
    )
    xform_pwal(xform)
    assert xform._can_fuse_norm_mxfp8 is cutlass_fuse
    assert xform._fused_norm_in_features == (3584 if cutlass_fuse else 0)
    assert getattr(xform.up_proj, "prequantized_input", False) is cutlass_fuse

    # Site 4: KimiMoE.process_weights_after_loading
    # (routed_expert_down_proj + shared_experts.gate_up_proj).
    class _LatentMoERunner:
        pass

    moe_pwal = _extract_method(
        _MODEL_PY,
        "KimiMoE",
        "process_weights_after_loading",
        {
            "envs": envs_stub,
            "current_platform": platform_stub,
            "LatentMoERunner": _LatentMoERunner,
            "nn": torch.nn,
        },
    )
    moe = SimpleNamespace(
        routed_output_transform=None,
        use_mega_moe=False,
        experts=SimpleNamespace(),
        routed_expert_down_proj=_make_flashinfer_cutlass_linear(2048, 7168),
        shared_experts=SimpleNamespace(
            shard_sequence_parallel=False,
            gate_up_proj=_make_flashinfer_cutlass_linear(4096, 7168),
        ),
    )
    moe_pwal(moe)
    assert moe._can_down_proj_mxfp8_input is cutlass_fuse
    assert moe._can_share_mxfp8_input is cutlass_fuse
    assert (
        getattr(moe.routed_expert_down_proj, "prequantized_input", False)
        is cutlass_fuse
    )
    assert (
        getattr(moe.shared_experts.gate_up_proj, "prequantized_input", False)
        is cutlass_fuse
    )

    # Site 4b: FlashInferCutlass routed_expert_down_proj + HummingMxFp4 shared_experts.
    class _FakeHummingKernel:
        def __init__(self, shape_k: int):
            self.layer_config = SimpleNamespace(shape_k=shape_k)

        def supports_prequantized_humming_mxfp8(self, layer) -> bool:
            return True

    humming_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp4.humming")
    humming_mod.HummingMxFp4LinearKernel = _FakeHummingKernel  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp4.humming", humming_mod
    )
    moe_hybrid = SimpleNamespace(
        routed_output_transform=None,
        use_mega_moe=False,
        experts=SimpleNamespace(),
        routed_expert_down_proj=_make_flashinfer_cutlass_linear(2048, 7168),
        shared_experts=SimpleNamespace(
            shard_sequence_parallel=False,
            gate_up_proj=SimpleNamespace(
                bias=None,
                requires_unquantized_input=False,
                quant_method=SimpleNamespace(kernel=_FakeHummingKernel(7168)),
            ),
        ),
    )
    moe_pwal(moe_hybrid)
    assert moe_hybrid._can_down_proj_mxfp8_input is cutlass_fuse
    assert moe_hybrid._can_share_mxfp8_input is False
    assert moe_hybrid._can_share_humming_mxfp8_input is cutlass_fuse
    assert not getattr(
        moe_hybrid.shared_experts.gate_up_proj, "prequantized_input", False
    )

    # Sites 5 & 6: KimiK3DeltaAttention.process_weights_after_loading
    # (in_proj_qkvgfab with N=6288->6304 padded_n + o_proj).
    kda_pwal = _extract_method(
        _KDA_PY,
        "KimiK3DeltaAttention",
        "process_weights_after_loading",
        {"envs": envs_stub, "current_platform": platform_stub},
    )
    kda = SimpleNamespace(
        hidden_size=7168,
        head_dim=128,
        local_num_heads=16,
        gemm_rs_ar=None,
        o_norm=SimpleNamespace(
            bias=None, weight=torch.ones(128), activation="sigmoid"
        ),
        in_proj_qkvgfab=_make_flashinfer_cutlass_linear(6288, 7168, n_padded=6304),
        o_proj=_make_flashinfer_cutlass_linear(7168, 16 * 128),
    )
    kda_pwal(kda)
    assert kda._can_fuse_in_proj_mxfp8 is cutlass_fuse
    assert getattr(kda.in_proj_qkvgfab, "prequantized_input", False) is cutlass_fuse
    assert kda._can_fuse_o_norm_o_proj_mxfp8 is cutlass_fuse
    assert getattr(kda.o_proj, "prequantized_input", False) is cutlass_fuse

    # Site 7: MultiHeadLatentAttentionWrapper.process_weights_after_loading
    # (o_proj + fused_qkv_a_proj + g_proj + wkv_index).
    class _FakeCudaWeight(torch.Tensor):
        pass

    class _FakeWkvWeight:
        ndim = 2
        shape = (160, 7168)
        is_cuda = True
        dtype = torch.bfloat16

    mla_torch = SimpleNamespace(
        Tensor=_FakeWkvWeight,
        bfloat16=torch.bfloat16,
        nn=torch.nn,
    )
    mla_pwal = _extract_method(
        _MLA_PY,
        "MultiHeadLatentAttentionWrapper",
        "process_weights_after_loading",
        {"envs": envs_stub, "current_platform": platform_stub, "torch": mla_torch},
    )
    mla = SimpleNamespace(
        q_lora_rank=1536,
        is_sparse=True,
        skip_topk=False,
        o_proj=_make_flashinfer_cutlass_linear(7168, 2048),
        fused_qkv_a_proj=_make_flashinfer_cutlass_linear(2112, 7168),
        g_proj=_make_flashinfer_cutlass_linear(2048, 7168),
        indexer=SimpleNamespace(
            supports_precomputed_wkv=True,
            wkv_index=SimpleNamespace(weight=_FakeWkvWeight()),
        ),
    )
    mla_pwal(mla)
    assert mla._can_fuse_gate_o_proj_mxfp8 is cutlass_fuse
    assert mla._can_fuse_qkv_a_mxfp8_input is cutlass_fuse
    assert mla._can_share_qkv_g_mxfp8_input is cutlass_fuse
    assert mla._can_fuse_wkv_index_mxfp8_input is cutlass_fuse
    assert getattr(mla.o_proj, "prequantized_input", False) is cutlass_fuse
    assert getattr(mla.fused_qkv_a_proj, "prequantized_input", False) is cutlass_fuse
    assert getattr(mla.g_proj, "prequantized_input", False) is cutlass_fuse


# ---------------------------------------------------------------------------
# 4. Zero-copy run_flashinfer_cutlass_mxfp8_out & ring_hop_overlap integration
# ---------------------------------------------------------------------------


def test_run_flashinfer_cutlass_mxfp8_out_and_ring_hop_zero_copy(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.model_executor.layers.fusion.mxfp8_swizzled import (
        run_flashinfer_cutlass_mxfp8_out,
    )
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    qa = QuantizedActivation(
        data=torch.zeros((16, 256), dtype=torch.float8_e4m3fn),
        scale=torch.zeros((1 * 2 * 512,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((16, 256)),
        quant_key=kMxfp8Dynamic,
    )
    layer_aligned = _make_flashinfer_cutlass_linear(128, 256)
    direct_calls: list[tuple[int, int]] = []

    def _fake_apply_weights(layer, x, bias=None, out=None):
        assert out is not None
        direct_calls.append(tuple(out.shape))
        out.fill_(3.5)
        return out

    layer_aligned.quant_method.kernel.apply_weights = _fake_apply_weights  # type: ignore[method-assign]

    dst = torch.zeros((16, 128), dtype=torch.bfloat16)

    # OFF -> returns False, leaves dst untouched.
    monkeypatch.delenv("VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", raising=False)
    assert run_flashinfer_cutlass_mxfp8_out(layer_aligned, qa, dst) is False
    assert direct_calls == []
    assert float(dst.abs().max()) == 0.0

    # ON -> zero-copy direct write into dst.
    monkeypatch.setenv("VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE", "1")
    assert run_flashinfer_cutlass_mxfp8_out(layer_aligned, qa, dst) is True
    assert direct_calls == [(16, 128)]
    assert torch.equal(dst, torch.full_like(dst, 3.5))

    # padded_n != N (e.g. KDA in_proj N=144 -> 160) returns False safely.
    layer_padded = _make_flashinfer_cutlass_linear(144, 256, n_padded=160)
    assert (
        run_flashinfer_cutlass_mxfp8_out(
            layer_padded, qa, torch.empty((16, 144), dtype=torch.bfloat16)
        )
        is False
    )

    # reduce_results=True / gather_output=True / non-contiguous out return False.
    assert (
        run_flashinfer_cutlass_mxfp8_out(
            _make_flashinfer_cutlass_linear(128, 256, reduce_results=True), qa, dst
        )
        is False
    )
    assert (
        run_flashinfer_cutlass_mxfp8_out(
            _make_flashinfer_cutlass_linear(128, 256, gather_output=True), qa, dst
        )
        is False
    )
    nc = torch.empty((16, 256), dtype=torch.bfloat16)[:, :128]
    assert run_flashinfer_cutlass_mxfp8_out(layer_aligned, qa, nc) is False

    # Verify ring_hop_overlap._linear_prequant_or_copy invokes direct path when ON
    # and falls back to linear(x)[0] copy when padded_n != N.
    ring_ns: dict[str, Any] = {
        "torch": torch,
        "envs": SimpleNamespace(VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=True),
        "QuantizedActivation": QuantizedActivation,
        "run_b12x_mxfp8_prequantized_out": lambda *args: False,
        "_try_cublas_mxfp8_packed_linear_out": lambda *args: False,
    }
    _extract_top_level(
        _RING_HOP_PY,
        ("_try_flashinfer_cutlass_mxfp8_out", "_linear_prequant_or_copy"),
        ring_ns,
    )
    fallback_calls: list[int] = []
    layer_aligned.forward = lambda x: (  # type: ignore[method-assign]
        fallback_calls.append(1) or torch.zeros((16, 128), dtype=torch.bfloat16),
        None,
    )
    dst2 = torch.zeros((16, 128), dtype=torch.bfloat16)
    ring_ns["_linear_prequant_or_copy"](layer_aligned, qa, dst2)
    assert fallback_calls == []
    assert torch.equal(dst2, torch.full_like(dst2, 3.5))

    layer_padded.forward = lambda x: (  # type: ignore[method-assign]
        fallback_calls.append(2) or torch.full((16, 144), 2.25, dtype=torch.bfloat16),
        None,
    )
    dst_pad = torch.zeros((16, 144), dtype=torch.bfloat16)
    ring_ns["_linear_prequant_or_copy"](layer_padded, qa, dst_pad)
    assert fallback_calls == [2]
    assert torch.equal(dst_pad, torch.full_like(dst_pad, 2.25))

    # KimiRoutedOutputTransform.forward(..., out=dst): direct write via
    # run_flashinfer_cutlass_mxfp8_out (BF16 path) & torch.mm (unquantized).
    class _UnquantMethod:
        pass

    xform_fwd = _extract_method(
        _MODEL_PY,
        "KimiRoutedOutputTransform",
        "forward",
        {
            "envs": SimpleNamespace(
                VLLM_PREFILL_QUANT_FUSION=False,
                VLLM_SM120_FLASHINFER_CUTLASS_MXFP8_FUSE=True,
                VLLM_BATCH_INVARIANT=False,
            ),
            "torch": torch,
            "in_cudagraph_capture_or_warmup": lambda: False,
            "UnquantizedLinearMethod": _UnquantMethod,
        },
    )
    direct_calls.clear()
    xform_fi = SimpleNamespace(
        _can_fuse_norm_mxfp8=False,
        norm=None,
        up_proj=layer_aligned,
    )
    dst_xform = torch.zeros((16, 128), dtype=torch.bfloat16)
    ret_xform = xform_fwd(
        xform_fi, torch.ones((16, 256), dtype=torch.bfloat16), out=dst_xform
    )
    assert ret_xform is dst_xform
    assert direct_calls == [(16, 128)]
    assert torch.equal(dst_xform, torch.full_like(dst_xform, 3.5))

    w_unq = torch.randn((128, 256), dtype=torch.bfloat16)
    x_unq = torch.randn((16, 256), dtype=torch.bfloat16)
    xform_unq = SimpleNamespace(
        _can_fuse_norm_mxfp8=False,
        norm=None,
        up_proj=SimpleNamespace(
            quant_method=_UnquantMethod(),
            bias=None,
            weight=w_unq,
        ),
    )
    dst_unq = torch.zeros((16, 128), dtype=torch.bfloat16)
    ret_unq = xform_fwd(xform_unq, x_unq, out=dst_unq)
    assert ret_unq is dst_unq
    assert torch.equal(dst_unq, torch.mm(x_unq, w_unq.t()))


# ---------------------------------------------------------------------------
# 5. Task 2: 0-ULP BF16 equivalence of delta2 in _attn_res_kernel & _7168
# ---------------------------------------------------------------------------


def _mxfp8_b12x_128_cpu(vals_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows = vals_f32.shape[0]
    vals_g = vals_f32.reshape(n_rows, 4, 32)
    amax = vals_g.abs().amax(dim=-1)
    scaled = amax * (1.0 / 448.0)
    bits = scaled.view(torch.int32)
    mant = bits & 0x7FFFFF
    bits = torch.where(mant != 0, (bits + 0x800000) & 0x7F800000, bits)
    sf = ((bits >> 23) & 0xFF).to(torch.int32)
    sf = torch.where(amax == 0.0, torch.full_like(sf, 127), sf)
    inv_bits = torch.where(
        (sf == 0) | (sf >= 255), torch.zeros_like(sf), (254 - sf) << 23
    ).to(torch.int32)
    inv_scale = inv_bits.view(torch.float32)
    codes_g = (vals_g * inv_scale[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes_g.reshape(n_rows, 128), sf.to(torch.uint8)


def _cpu_mirror_attn_res_generic(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    delta2: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    fuse_mxfp8: bool = False,
):
    """Exact CPU mirror of `_attn_res_kernel` including `HAS_DELTA2`."""
    num_tokens, hidden = prefix.shape
    out = torch.empty_like(prefix)
    codes_out = None
    scales_out = None
    if fuse_mxfp8:
        k_tiles = hidden // 128
        m_tiles = (num_tokens + 127) // 128
        codes_out = torch.zeros((num_tokens, hidden), dtype=torch.uint8)
        scales_out = torch.full((m_tiles * k_tiles * 512,), 127, dtype=torch.uint8)

    q_w = norm_weight.float() * qk_weight.float()
    for r in range(num_tokens):
        p = prefix[r].float()
        if delta is not None:
            d = delta[r].float()
            if delta2 is not None:
                d = (d + delta2[r].float()).to(prefix.dtype).float()
            p = (p + d).to(prefix.dtype).float()
            prefix[r].copy_(p.to(prefix.dtype))
        if block_write_idx >= 0:
            blocks[r, block_write_idx].copy_(p.to(blocks.dtype))
        if num_blocks == 0:
            mixed = p
        else:
            sources = [blocks[r, s].float() for s in range(num_blocks)] + [p]
            logits = [
                (v * q_w).sum() * torch.rsqrt((v * v).sum() * (1.0 / hidden) + eps)
                for v in sources
            ]
            max_l = max(logits)
            exps = [torch.exp(lg - max_l) for lg in logits]
            denom = sum(exps)
            mixed = sum(e * v for e, v in zip(exps, sources)) / denom
        if output_norm_weight is not None:
            rstd = torch.rsqrt(
                (mixed * mixed).sum() * (1.0 / hidden) + output_norm_eps
            )
            mixed = mixed * rstd * output_norm_weight.float()
        out_bf16 = mixed.to(prefix.dtype)
        out[r].copy_(out_bf16)
        if fuse_mxfp8:
            assert codes_out is not None and scales_out is not None
            k_tiles = hidden // 128
            codes, sf = _mxfp8_b12x_128_cpu(out_bf16.float().view(k_tiles, 128))
            codes_out[r] = codes.reshape(hidden)
            m_tile = r // 128
            r4 = (r % 128) // 32
            r32 = r % 32
            for kt in range(k_tiles):
                base = (m_tile * k_tiles + kt) * 512 + r32 * 16 + r4 * 4
                scales_out[base : base + 4] = sf[kt]
    return out, codes_out, scales_out


def _cpu_mirror_attn_res_7168(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    delta2: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    *,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    fuse_mxfp8: bool = False,
):
    """Exact CPU mirror of `_attn_res_7168_kernel` (7x1024 chunks + HAS_DELTA2)."""
    num_tokens, hidden = prefix.shape
    assert hidden == 7168
    out = torch.empty_like(prefix)
    codes_out = None
    scales_out = None
    if fuse_mxfp8:
        m_tiles = (num_tokens + 127) // 128
        codes_out = torch.zeros((num_tokens, hidden), dtype=torch.uint8)
        scales_out = torch.full((m_tiles * 56 * 512,), 127, dtype=torch.uint8)

    q_chunks = [
        norm_weight[t * 1024 : (t + 1) * 1024].float()
        * qk_weight[t * 1024 : (t + 1) * 1024].float()
        for t in range(7)
    ]
    for r in range(num_tokens):
        p = [prefix[r, t * 1024 : (t + 1) * 1024].float() for t in range(7)]
        if delta is not None:
            d = [delta[r, t * 1024 : (t + 1) * 1024].float() for t in range(7)]
            if delta2 is not None:
                d = [
                    (d[t] + delta2[r, t * 1024 : (t + 1) * 1024].float())
                    .to(prefix.dtype)
                    .float()
                    for t in range(7)
                ]
            p = [(p[t] + d[t]).to(prefix.dtype).float() for t in range(7)]
            for t in range(7):
                prefix[r, t * 1024 : (t + 1) * 1024].copy_(p[t].to(prefix.dtype))
        if block_write_idx >= 0:
            for t in range(7):
                blocks[r, block_write_idx, t * 1024 : (t + 1) * 1024].copy_(
                    p[t].to(blocks.dtype)
                )
        m = list(p)
        if num_blocks > 0:
            sq_p = sum(m[t] * m[t] for t in range(7))
            dot_p = sum(m[t] * q_chunks[t] for t in range(7))
            max_l = dot_p.sum() * torch.rsqrt(sq_p.sum() * (1.0 / 7168.0) + eps)
            denom = torch.tensor(1.0, dtype=torch.float32)
            for s in range(num_blocks):
                v = [blocks[r, s, t * 1024 : (t + 1) * 1024].float() for t in range(7)]
                sq_s = sum(v[t] * v[t] for t in range(7))
                dot_s = sum(v[t] * q_chunks[t] for t in range(7))
                lg_s = dot_s.sum() * torch.rsqrt(sq_s.sum() * (1.0 / 7168.0) + eps)
                new_max = torch.maximum(max_l, lg_s)
                old_sc = torch.exp(max_l - new_max)
                s_sc = torch.exp(lg_s - new_max)
                denom = denom * old_sc + s_sc
                m = [m[t] * old_sc + s_sc * v[t] for t in range(7)]
                max_l = new_max
            inv_d = 1.0 / denom
            m = [m[t] * inv_d for t in range(7)]
        if output_norm_weight is not None:
            out_sq = sum(m[t] * m[t] for t in range(7))
            out_rstd = torch.rsqrt(out_sq.sum() * (1.0 / 7168.0) + output_norm_eps)
        else:
            out_rstd = torch.tensor(1.0, dtype=torch.float32)
        m_tile = r // 128
        r4 = (r % 128) // 32
        r32 = r % 32
        for t in range(7):
            if output_norm_weight is not None:
                w = output_norm_weight[t * 1024 : (t + 1) * 1024].float()
                out_f32 = m[t] * out_rstd * w
            else:
                out_f32 = m[t]
            out_bf16 = out_f32.to(prefix.dtype)
            out[r, t * 1024 : (t + 1) * 1024].copy_(out_bf16)
            if fuse_mxfp8:
                assert codes_out is not None and scales_out is not None
                codes, sf = _mxfp8_b12x_128_cpu(out_bf16.float().view(8, 128))
                codes_out[r, t * 1024 : (t + 1) * 1024] = codes.reshape(1024)
                for kt_l in range(8):
                    base = (m_tile * 56 + t * 8 + kt_l) * 512 + r32 * 16 + r4 * 4
                    scales_out[base : base + 4] = sf[kt_l]
    return out, codes_out, scales_out


@pytest.mark.parametrize("hidden", [2048, 7168])
@pytest.mark.parametrize("num_blocks", [0, 1, 4])
@pytest.mark.parametrize("write_block", [False, True])
@pytest.mark.parametrize("apply_norm", [True, False])
@pytest.mark.parametrize("fuse_mxfp8", [False, True])
def test_attn_res_delta2_zero_ulp_bf16_bit_exact(
    hidden: int,
    num_blocks: int,
    write_block: bool,
    apply_norm: bool,
    fuse_mxfp8: bool,
):
    """Fused `delta2` in both `_attn_res_kernel` (generic H) and
    `_attn_res_7168_kernel` (H=7168) is 0-ULP bit-identical to standalone
    `torch.add(shared, transformed)` followed by single-delta `attn_res`."""
    torch.manual_seed(1234 + hidden + num_blocks)
    num_tokens = 12
    max_blocks = max(num_blocks + 1, 2)
    block_write_idx = num_blocks if write_block else -1

    prefix_base = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    transformed = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    shared = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    # Inject adversarial BF16 rounding cases (tie-to-even, cancellation, tiny).
    transformed[0, :4] = torch.tensor([1.0, 1e-3, 128.0, -3.5], dtype=torch.bfloat16)
    shared[0, :4] = torch.tensor([2**-8, -1e-3, 0.5, 3.5], dtype=torch.bfloat16)
    prefix_base[0, :4] = torch.tensor([0.25, 0.5, -128.0, 1.0], dtype=torch.bfloat16)

    blocks_base = torch.randn((num_tokens, max_blocks, hidden), dtype=torch.bfloat16)
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16)
    qk_w = torch.randn((hidden,), dtype=torch.bfloat16)
    out_norm_w = (
        torch.randn((hidden,), dtype=torch.bfloat16) if apply_norm else None
    )

    summed = torch.add(shared, transformed)

    # Generic `_attn_res_kernel` parity.
    p_ref = prefix_base.clone()
    b_ref = blocks_base.clone()
    out_ref, codes_ref, scales_ref = _cpu_mirror_attn_res_generic(
        p_ref,
        summed,
        None,
        b_ref,
        norm_w,
        qk_w,
        out_norm_w,
        num_blocks=num_blocks,
        block_write_idx=block_write_idx,
        eps=1e-6,
        output_norm_eps=1e-6,
        fuse_mxfp8=fuse_mxfp8,
    )
    p_fused = prefix_base.clone()
    b_fused = blocks_base.clone()
    out_fused, codes_fused, scales_fused = _cpu_mirror_attn_res_generic(
        p_fused,
        transformed,
        shared,
        b_fused,
        norm_w,
        qk_w,
        out_norm_w,
        num_blocks=num_blocks,
        block_write_idx=block_write_idx,
        eps=1e-6,
        output_norm_eps=1e-6,
        fuse_mxfp8=fuse_mxfp8,
    )
    assert torch.equal(p_fused, p_ref)
    assert torch.equal(b_fused, b_ref)
    assert torch.equal(out_fused, out_ref)
    if fuse_mxfp8:
        assert codes_fused is not None and codes_ref is not None
        assert scales_fused is not None and scales_ref is not None
        assert torch.equal(codes_fused, codes_ref)
        assert torch.equal(scales_fused, scales_ref)

    # H=7168 `_attn_res_7168_kernel` parity.
    if hidden == 7168:
        p7_ref = prefix_base.clone()
        b7_ref = blocks_base.clone()
        o7_ref, c7_ref, s7_ref = _cpu_mirror_attn_res_7168(
            p7_ref,
            summed,
            None,
            b7_ref,
            norm_w,
            qk_w,
            out_norm_w,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=1e-6,
            output_norm_eps=1e-6,
            fuse_mxfp8=fuse_mxfp8,
        )
        p7_fused = prefix_base.clone()
        b7_fused = blocks_base.clone()
        o7_fused, c7_fused, s7_fused = _cpu_mirror_attn_res_7168(
            p7_fused,
            transformed,
            shared,
            b7_fused,
            norm_w,
            qk_w,
            out_norm_w,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=1e-6,
            output_norm_eps=1e-6,
            fuse_mxfp8=fuse_mxfp8,
        )
        assert torch.equal(p7_fused, p7_ref)
        assert torch.equal(b7_fused, b7_ref)
        assert torch.equal(o7_fused, o7_ref)
        if fuse_mxfp8:
            assert c7_fused is not None and c7_ref is not None
            assert s7_fused is not None and s7_ref is not None
            assert torch.equal(c7_fused, c7_ref)
            assert torch.equal(s7_fused, s7_ref)


def test_attn_res_delta2_validation_and_decode_guard():
    """`_validate_attn_res_shapes` enforces delta2 invariants and
    `_sm120_decode_fuse_eligible` disables Split-D decode when delta2 is set."""
    ns: dict[str, Any] = {
        "torch": torch,
        "envs": SimpleNamespace(
            VLLM_KIMI_K3_SM120_DECODE_ATTN_RES_FUSE=True,
            VLLM_BATCH_INVARIANT=False,
        ),
        "current_platform": SimpleNamespace(
            is_cuda=lambda: True, is_device_capability=lambda c: c == 120
        ),
        "in_cudagraph_capture_or_warmup": lambda: False,
        "_ATTN_RES_SM120_MIN_TOKENS": 256,
        "_ATTN_RES_SM120_DECODE_MAX_TOKENS": 256,
        "_ATTN_RES_SM120_DECODE_MAX_BLOCKS": 8,
        "_ATTN_RES_7168_HIDDEN": 7168,
    }
    _extract_top_level(
        _ATTN_RES_PY,
        ("_validate_attn_res_shapes", "_sm120_decode_fuse_eligible"),
        ns,
    )
    validate = ns["_validate_attn_res_shapes"]
    decode_ok = ns["_sm120_decode_fuse_eligible"]

    prefix = torch.zeros((8, 7168), dtype=torch.bfloat16)
    delta = torch.zeros_like(prefix)
    delta2 = torch.zeros_like(prefix)
    blocks = torch.zeros((8, 4, 7168), dtype=torch.bfloat16)

    validate(prefix, delta, blocks, 2, -1, delta2=delta2)
    validate(prefix, None, blocks, 2, -1, delta2=None)
    assert decode_ok(prefix, delta, blocks, 2, -1, delta2=None) is True
    assert decode_ok(prefix, delta, blocks, 2, -1, delta2=delta2) is False

    # delta2 without delta must fail.
    with pytest.raises(AssertionError, match="delta2"):
        validate(prefix, None, blocks, 2, -1, delta2=delta2)
    # Wrong dtype must fail.
    with pytest.raises(AssertionError, match="delta2"):
        validate(prefix, delta, blocks, 2, -1, delta2=delta2.float())
    # Wrong shape must fail.
    with pytest.raises(AssertionError, match="delta2"):
        validate(prefix, delta, blocks, 2, -1, delta2=delta2[:4])


# ---------------------------------------------------------------------------
# 6. Task 2 End-to-End moe_runner + PendingChunkCombine + model.py (Mode 2/3)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PendingChunkCombine:
    tensor_data_ptr: int
    ready_rows: int
    done_event: Any
    keepalive: tuple[Any, ...]
    delta2: torch.Tensor | None = None


def _make_pending_runtime():
    tls = threading.local()

    def has_pending() -> bool:
        return getattr(tls, "pending", None) is not None

    def wait_pending(pending: _PendingChunkCombine) -> None:
        ev = pending.done_event
        if ev is None:
            return
        wait_fn = getattr(ev, "wait", None)
        if callable(wait_fn):
            wait_fn()

    def flush_pending() -> None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return
        tls.pending = None
        wait_pending(pending)

    def abort_pending() -> None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return
        tls.pending = None
        ev = pending.done_event
        abort_fn = getattr(ev, "abort_wait", None)
        if callable(abort_fn):
            abort_fn()
        else:
            wait_pending(pending)

    def register_pending(pending: _PendingChunkCombine) -> None:
        flush_pending()
        tls.pending = pending

    def pop_pending(tensor: torch.Tensor) -> _PendingChunkCombine | None:
        pending = getattr(tls, "pending", None)
        if pending is None:
            return None
        tls.pending = None
        if tensor.data_ptr() == pending.tensor_data_ptr:
            return pending
        wait_pending(pending)
        return None

    return SimpleNamespace(
        tls=tls,
        PendingChunkCombine=_PendingChunkCombine,
        has_pending_chunk_combine=has_pending,
        wait_pending_chunk_combine=wait_pending,
        flush_pending_chunk_combine=flush_pending,
        abort_pending_chunk_combine=abort_pending,
        register_pending_chunk_combine=register_pending,
        pop_pending_chunk_combine=pop_pending,
    )


def _build_delta2_pipeline_helpers(
    rt: SimpleNamespace,
    *,
    cg_or_warmup: bool = False,
    piecewise_cg: bool = False,
    sm100_native: bool = False,
    torch_add_counter: list[int] | None = None,
    attn_res_delta2_log: list[bool] | None = None,
):
    class _RoutedScaleMode:
        OUTPUT_FP16_GUARD = "fp16_guard"
        DEFAULT = "default"

    class _ZeroExpertRouter:
        pass

    orig_add = torch.add

    def _counting_add(*args, **kwargs):
        if torch_add_counter is not None:
            torch_add_counter.append(1)
        return orig_add(*args, **kwargs)

    wrapped_torch = SimpleNamespace(
        Tensor=torch.Tensor,
        bfloat16=torch.bfloat16,
        float16=torch.float16,
        empty_like=torch.empty_like,
        add=_counting_add,
        compiler=torch.compiler,
        cuda=torch.cuda,
        ops=(
            SimpleNamespace(_C=SimpleNamespace(kimi_k3_attn_res=object()))
            if sm100_native
            else torch.ops
        ),
    )

    moe_ns: dict[str, Any] = {
        "Any": Any,
        "Callable": Any,
        "torch": wrapped_torch,
        "QuantizedActivation": type("QuantizedActivation", (), {}),
        "RoutedScaleMode": _RoutedScaleMode,
        "ZeroExpertRouter": _ZeroExpertRouter,
        "in_piecewise_cudagraph": lambda: piecewise_cg,
        "in_cudagraph_capture_or_warmup": lambda: cg_or_warmup,
        "PendingChunkCombine": rt.PendingChunkCombine,
        "has_pending_chunk_combine": rt.has_pending_chunk_combine,
        "pop_pending_chunk_combine": rt.pop_pending_chunk_combine,
        "register_pending_chunk_combine": rt.register_pending_chunk_combine,
        "wait_pending_chunk_combine": rt.wait_pending_chunk_combine,
        "flush_pending_chunk_combine": rt.flush_pending_chunk_combine,
    }
    _extract_top_level(_MOE_RUNNER_PY, ("_DeferredRoutedTailEvent",), moe_ns)
    apply_xform = _extract_method(
        _MOE_RUNNER_PY, "MoERunner", "apply_routed_output_transform", moe_ns
    )
    maybe_scale = _extract_method(
        _MOE_RUNNER_PY, "MoERunner", "_maybe_apply_routed_scale_to_output", moe_ns
    )
    can_defer = _extract_method(
        _MOE_RUNNER_PY,
        "MoERunner",
        "_can_defer_chunk_combine_separate_shared",
        moe_ns,
    )
    try_apply = _extract_method(
        _MOE_RUNNER_PY, "MoERunner", "_try_apply_deferred_post_combine", moe_ns
    )

    def _ref_attn_res(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        *,
        num_blocks,
        block_write_idx,
        eps,
        output_norm_eps,
        out=None,
        delta2=None,
    ):
        if attn_res_delta2_log is not None:
            attn_res_delta2_log.append(delta2 is not None)
        res, _, _ = _cpu_mirror_attn_res_generic(
            prefix,
            delta,
            delta2,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
            fuse_mxfp8=False,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _ref_attn_res_mxfp8(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        *,
        num_blocks,
        block_write_idx,
        eps,
        output_norm_eps,
        out=None,
        delta2=None,
    ):
        out_t = _ref_attn_res(
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            num_blocks=num_blocks,
            block_write_idx=block_write_idx,
            eps=eps,
            output_norm_eps=output_norm_eps,
            out=out,
            delta2=delta2,
        )
        return out_t, SimpleNamespace(data=out_t)

    fake_platform = SimpleNamespace(
        is_device_capability_family=lambda fam: bool(sm100_native and fam == 100)
    )
    attn_res_ns: dict[str, Any] = {
        "torch": wrapped_torch,
        "current_platform": fake_platform,
    }
    _extract_top_level(_ATTN_RES_PY, ("uses_native_sm100_attn_res",), attn_res_ns)

    fake_moe_runner_cls = type("MoERunner", (), {})
    model_ns: dict[str, Any] = {
        "Any": Any,
        "Iterable": Any,
        "nn": torch.nn,
        "torch": wrapped_torch,
        "QuantizedActivation": object,
        "envs": SimpleNamespace(
            VLLM_KIMI_K3_DEFER_LAST_COMBINE=2,
            VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD=True,
            VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=True,
            VLLM_PREFILL_QUANT_FUSION=True,
            VLLM_BATCH_INVARIANT=False,
        ),
        "CompilationMode": _FakeCompilationMode,
        "CUDAGraphMode": _FakeCUDAGraphMode,
        "current_platform": fake_platform,
        "MoERunner": fake_moe_runner_cls,
        "attn_res": _ref_attn_res,
        "attn_res_with_mxfp8": _ref_attn_res_mxfp8,
        "uses_native_sm100_attn_res": attn_res_ns["uses_native_sm100_attn_res"],
        "has_pending_chunk_combine": rt.has_pending_chunk_combine,
        "in_piecewise_cudagraph": lambda: piecewise_cg,
        "in_cudagraph_capture_or_warmup": lambda: cg_or_warmup,
        "abort_pending_chunk_combine": rt.abort_pending_chunk_combine,
        "flush_pending_chunk_combine": rt.flush_pending_chunk_combine,
        "pop_pending_chunk_combine": rt.pop_pending_chunk_combine,
        "wait_pending_chunk_combine": rt.wait_pending_chunk_combine,
        "try_run_ring_hop_attention_with_deferred_combine": lambda *a, **kw: None,
        "try_run_eager_attention_with_deferred_combine": lambda *a, **kw: None,
        "sp_all_gather": lambda x: x,
        "sp_reduce_scatter": lambda x: x,
    }
    _extract_top_level(
        _MODEL_PY,
        (
            "_abort_pending_combine_comm_only",
            "_attn_res_with_pending_combine",
            "_enable_kimi_defer_last_combine",
        ),
        model_ns,
    )
    defer3 = _extract_method(
        _MODEL_PY,
        "KimiDecoderLayer",
        "_try_pre_attn_and_attention_defer3",
        model_ns,
    )
    return SimpleNamespace(
        RoutedScaleMode=_RoutedScaleMode,
        ZeroExpertRouter=_ZeroExpertRouter,
        DeferredRoutedTailEvent=moe_ns["_DeferredRoutedTailEvent"],
        apply_xform=apply_xform,
        maybe_scale=maybe_scale,
        can_defer=can_defer,
        try_apply=try_apply,
        attn_res_with_pending=model_ns["_attn_res_with_pending_combine"],
        enable_defer=model_ns["_enable_kimi_defer_last_combine"],
        defer3=defer3,
        MoERunner=fake_moe_runner_cls,
        model_ns=model_ns,
    )


def _make_fake_runner(h, *, mode: int, fuse_moe_add: bool, xform_w: torch.Tensor):
    class _DirectOutTransform:
        supports_direct_out = True
        accumulates_residual = False

        def __init__(self, w: torch.Tensor):
            self.w = w
            self.direct_out_calls = 0

        def __call__(self, x: torch.Tensor, *, out: torch.Tensor | None = None):
            res = torch.mm(x.float(), self.w.float().t()).to(x.dtype)
            if out is not None:
                self.direct_out_calls += 1
                out.copy_(res)
                return out
            return res

    xform = _DirectOutTransform(xform_w)
    runner = SimpleNamespace(
        _defer_chunk_combine_separate_shared_mode=mode,
        _defer_chunk_combine_fuse_moe_add=fuse_moe_add,
        routed_output_transform=xform,
        routed_scaling_factor=1.0,
        routed_scale_mode=h.RoutedScaleMode.DEFAULT,
        router=object(),
        do_naive_dispatch_combine=False,
        _fused_output_is_reduced=True,
        moe_config=SimpleNamespace(
            is_sequence_parallel=True,
            skip_final_all_reduce=True,
            tp_size=8,
            ep_size=8,
            pcp_size=1,
            is_lora_enabled=False,
        ),
        _maybe_reduce_shared_expert_output=lambda s, _: s,
    )
    runner.apply_routed_output_transform = lambda fused, residual=None, *, out=None: (
        h.apply_xform(runner, fused, residual, out=out)
    )
    runner._maybe_apply_routed_scale_to_output = lambda s, f: h.maybe_scale(
        runner, s, f
    )
    return runner, xform


@pytest.mark.parametrize("apply_output_norm", [True, False])
@pytest.mark.parametrize("defer_mode", [2, 3])
def test_moe_runner_to_attn_res_delta2_zero_add_zero_ulp(
    apply_output_norm: bool, defer_mode: int
):
    """End-to-end Mode 2 (`_attn_res_with_pending_combine`, both intermediate
    and last-layer `output_attn_res`) & Mode 3 (`_try_pre_attn_and_attention_defer3`):
    - 0 calls to `torch.add` when `VLLM_KIMI_K3_ATTN_RES_FUSE_MOE_ADD=1`
    - Direct `out=` write into `out[:ready]` and `out[ready:]`
    - NaN-poisoned tail proves `[0:ready]` finishes before RDMA combine completes
    - 0-ULP bit-exact `torch.equal` vs baseline (`fuse_moe_add=False`)."""
    torch.manual_seed(777 + defer_mode)
    num_tokens, latent_dim, hidden = 640, 128, 256
    ready_rows = 320
    num_blocks = 3
    fused_true = torch.randn((num_tokens, latent_dim), dtype=torch.bfloat16)
    shared = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    xform_w = torch.randn((hidden, latent_dim), dtype=torch.bfloat16) * 0.1
    prefix0 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    blocks0 = torch.randn((num_tokens, 4, hidden), dtype=torch.bfloat16)
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16)
    qk_w = torch.randn((hidden,), dtype=torch.bfloat16)
    out_norm_w = (
        torch.randn((hidden,), dtype=torch.bfloat16) if apply_output_norm else None
    )

    def _run(fuse_add: bool):
        rt = _make_pending_runtime()
        add_calls: list[int] = []
        d2_log: list[bool] = []
        h = _build_delta2_pipeline_helpers(
            rt, torch_add_counter=add_calls, attn_res_delta2_log=d2_log
        )
        runner, xform = _make_fake_runner(
            h, mode=defer_mode, fuse_moe_add=fuse_add, xform_w=xform_w
        )
        # Poison tail rows with NaN until RDMA combine event finishes.
        fused_live = fused_true.clone()
        fused_live[ready_rows:] = float("nan")
        rt.register_pending_chunk_combine(
            rt.PendingChunkCombine(
                tensor_data_ptr=fused_live.data_ptr(),
                ready_rows=ready_rows,
                done_event=SimpleNamespace(
                    wait=lambda: fused_live[ready_rows:].copy_(fused_true[ready_rows:])
                ),
                keepalive=(fused_live,),
            )
        )
        delta_out = h.try_apply(
            runner,
            fused_live,
            shared,
            og_hidden_dim_pre_xform=None,
            og_hidden_dim_post_xform=hidden,
            fused_output_is_reduced=True,
        )
        assert delta_out is not None
        assert rt.has_pending_chunk_combine()
        if fuse_add:
            assert rt.tls.pending.delta2 is shared
        else:
            assert rt.tls.pending.delta2 is None

        prefix = prefix0.clone()
        blocks = blocks0.clone()
        if defer_mode == 2 or not apply_output_norm:
            res = h.attn_res_with_pending(
                prefix,
                delta_out,
                blocks,
                norm_w,
                qk_w,
                out_norm_w,
                num_blocks=num_blocks,
                block_write_idx=num_blocks,
                eps=1e-6,
                output_norm_eps=1e-6,
            )
        else:
            layer = SimpleNamespace(
                _defer_last_combine_mode=3,
                use_attn_res=True,
                use_sequence_parallel=False,
                prev_valid_blocks=num_blocks,
                block_write_idx=num_blocks,
                is_block_write_layer=True,
                self_attention_res_norm=SimpleNamespace(
                    weight=norm_w, variance_epsilon=1e-6
                ),
                self_attention_res_proj=SimpleNamespace(weight=qk_w.unsqueeze(0)),
                input_layernorm=SimpleNamespace(
                    weight=out_norm_w, variance_epsilon=1e-6
                ),
            )
            defer3_res = h.defer3(
                layer,
                torch.arange(num_tokens),
                delta_out,
                blocks,
                prefix,
            )
            assert defer3_res is not None
            res, attn_done = defer3_res
            assert attn_done is False
        assert not rt.has_pending_chunk_combine()
        assert not torch.isnan(res).any()
        return res, prefix, blocks, add_calls, d2_log, xform.direct_out_calls

    ref_res, ref_p, ref_b, ref_adds, ref_d2, ref_direct = _run(False)
    fus_res, fus_p, fus_b, fus_adds, fus_d2, fus_direct = _run(True)

    assert len(ref_adds) == 2  # head + tail torch.add
    assert len(fus_adds) == 0  # ZERO torch.add!
    assert ref_d2 == [False, False]
    assert fus_d2 == [True, True]
    assert ref_direct == 0
    assert fus_direct == 2  # head + tail direct-out up_proj
    assert torch.equal(fus_res, ref_res)
    assert torch.equal(fus_p, ref_p)
    assert torch.equal(fus_b, ref_b)


def test_delta2_all_boundary_fallbacks_safe_and_bit_exact():
    """Verify every boundary condition safely falls back without corruption:
    1. Non-defer mode (mode=1) skips delta2 fusion.
    2. Last layer without downstream attn_res (PP boundary / aux capture /
       non-AttnRes) calling flush_pending_chunk_combine() materializes
       exact torch.add(shared, transformed).
    3. SM100 native kimi_k3_attn_res fallback materializes delta2 before call.
    4. Short-head (<256) fallback materializes delta2 before full attn_res.
    5. CUDA Graph capture/warmup (`in_cudagraph_capture_or_warmup()`) bypasses.
    6. Exception/OOM abort_pending_chunk_combine runs comm-only abort without
       tail GEMM or materialize_delta2.
    7. `_enable_kimi_defer_last_combine` disables fuse_moe_add on mode<2,
       use_attn_res=False, or VLLM_BATCH_INVARIANT=1."""
    torch.manual_seed(99)
    num_tokens, latent_dim, hidden = 640, 128, 256
    ready_rows = 320
    fused_true = torch.randn((num_tokens, latent_dim), dtype=torch.bfloat16)
    shared = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    xform_w = torch.randn((hidden, latent_dim), dtype=torch.bfloat16) * 0.1
    expected_sum = torch.add(
        shared, torch.mm(fused_true.float(), xform_w.float().t()).to(torch.bfloat16)
    )

    # 1. Mode 1 (non-deferred phase 2): runs standard torch.add, no pending left.
    rt1 = _make_pending_runtime()
    adds1: list[int] = []
    h1 = _build_delta2_pipeline_helpers(rt1, torch_add_counter=adds1)
    runner1, _ = _make_fake_runner(h1, mode=1, fuse_moe_add=True, xform_w=xform_w)
    rt1.register_pending_chunk_combine(
        rt1.PendingChunkCombine(
            fused_true.data_ptr(), ready_rows, SimpleNamespace(wait=lambda: None), ()
        )
    )
    out1 = h1.try_apply(
        runner1,
        fused_true,
        shared,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=hidden,
        fused_output_is_reduced=True,
    )
    assert out1 is not None
    assert not rt1.has_pending_chunk_combine()
    assert len(adds1) == 2
    assert torch.equal(out1, expected_sum)

    # 2. Non-AttnRes / PP boundary / aux_hidden flush materializes exact sum.
    rt2 = _make_pending_runtime()
    adds2: list[int] = []
    h2 = _build_delta2_pipeline_helpers(rt2, torch_add_counter=adds2)
    runner2, _ = _make_fake_runner(h2, mode=2, fuse_moe_add=True, xform_w=xform_w)
    rt2.register_pending_chunk_combine(
        rt2.PendingChunkCombine(
            fused_true.data_ptr(), ready_rows, SimpleNamespace(wait=lambda: None), ()
        )
    )
    out2 = h2.try_apply(
        runner2,
        fused_true,
        shared,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=hidden,
        fused_output_is_reduced=True,
    )
    assert out2 is not None and len(adds2) == 0
    rt2.flush_pending_chunk_combine()
    assert len(adds2) == 1  # materialize_delta2 ran!
    assert torch.equal(out2, expected_sum)

    # 3. SM100 native attn_res fallback materializes delta2 before single-call attn_res.
    rt3 = _make_pending_runtime()
    d2_log3: list[bool] = []
    adds3: list[int] = []
    h3 = _build_delta2_pipeline_helpers(
        rt3, sm100_native=True, torch_add_counter=adds3, attn_res_delta2_log=d2_log3
    )
    runner3, _ = _make_fake_runner(h3, mode=2, fuse_moe_add=True, xform_w=xform_w)
    rt3.register_pending_chunk_combine(
        rt3.PendingChunkCombine(
            fused_true.data_ptr(), ready_rows, SimpleNamespace(wait=lambda: None), ()
        )
    )
    out3 = h3.try_apply(
        runner3,
        fused_true,
        shared,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=hidden,
        fused_output_is_reduced=True,
    )
    assert out3 is not None
    # Make prefix/blocks shape H=7168? Use short-head too; here sm100_native checks
    # H==7168, so test short-head (<256) fallback directly on H=256 and sm100 on H=7168.
    rt3.tls.pending.ready_rows = 128  # triggers <256 fallback
    prefix = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    blocks = torch.randn((num_tokens, 2, hidden), dtype=torch.bfloat16)
    norm_w = torch.ones((hidden,), dtype=torch.bfloat16)
    qk_w = torch.ones((hidden,), dtype=torch.bfloat16)
    p_ref = prefix.clone()
    b_ref = blocks.clone()
    ref_out, _, _ = _cpu_mirror_attn_res_generic(
        p_ref,
        expected_sum,
        None,
        b_ref,
        norm_w,
        qk_w,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    got_out = h3.attn_res_with_pending(
        prefix,
        out3,
        blocks,
        norm_w,
        qk_w,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    assert d2_log3 == [False]  # single fallback call, delta2 materialized
    assert len(adds3) == 1
    assert torch.equal(got_out, ref_out)
    assert torch.equal(prefix, p_ref)

    # 3b. SM100 native H=7168 fallback (ready_rows >= 256) materializes delta2.
    rt3b = _make_pending_runtime()
    d2_log3b: list[bool] = []
    adds3b: list[int] = []
    h3b = _build_delta2_pipeline_helpers(
        rt3b, sm100_native=True, torch_add_counter=adds3b, attn_res_delta2_log=d2_log3b
    )
    h7 = 7168
    shared7 = torch.randn((num_tokens, h7), dtype=torch.bfloat16)
    w7 = torch.randn((h7, latent_dim), dtype=torch.bfloat16) * 0.01
    runner3b, _ = _make_fake_runner(h3b, mode=2, fuse_moe_add=True, xform_w=w7)
    rt3b.register_pending_chunk_combine(
        rt3b.PendingChunkCombine(
            fused_true.data_ptr(), ready_rows, SimpleNamespace(wait=lambda: None), ()
        )
    )
    out3b = h3b.try_apply(
        runner3b,
        fused_true,
        shared7,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=h7,
        fused_output_is_reduced=True,
    )
    assert out3b is not None and len(adds3b) == 0
    prefix7 = torch.randn((num_tokens, h7), dtype=torch.bfloat16)
    blocks7 = torch.randn((num_tokens, 2, h7), dtype=torch.bfloat16)
    norm7 = torch.ones((h7,), dtype=torch.bfloat16)
    qk7 = torch.ones((h7,), dtype=torch.bfloat16)
    expected7 = torch.add(
        shared7, torch.mm(fused_true.float(), w7.float().t()).to(torch.bfloat16)
    )
    p7_ref = prefix7.clone()
    b7_ref = blocks7.clone()
    ref7, _, _ = _cpu_mirror_attn_res_generic(
        p7_ref,
        expected7,
        None,
        b7_ref,
        norm7,
        qk7,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    got7 = h3b.attn_res_with_pending(
        prefix7,
        out3b,
        blocks7,
        norm7,
        qk7,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    assert d2_log3b == [False]
    assert len(adds3b) == 1
    assert torch.equal(got7, ref7)
    assert torch.equal(prefix7, p7_ref)

    # 3c. Defensive invalid-delta2 fallback materializes before whole attn_res.
    rt3c = _make_pending_runtime()
    d2_log3c: list[bool] = []
    adds3c: list[int] = []
    h3c = _build_delta2_pipeline_helpers(
        rt3c, torch_add_counter=adds3c, attn_res_delta2_log=d2_log3c
    )
    runner3c, _ = _make_fake_runner(h3c, mode=2, fuse_moe_add=True, xform_w=xform_w)
    rt3c.register_pending_chunk_combine(
        rt3c.PendingChunkCombine(
            fused_true.data_ptr(), ready_rows, SimpleNamespace(wait=lambda: None), ()
        )
    )
    out3c = h3c.try_apply(
        runner3c,
        fused_true,
        shared,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=hidden,
        fused_output_is_reduced=True,
    )
    assert out3c is not None
    # Corrupt pending.delta2 shape -> must NOT run head slice without delta2!
    rt3c.tls.pending.delta2 = shared[:16]
    prefix_c = prefix.clone()
    blocks_c = blocks.clone()
    p_c_ref = prefix_c.clone()
    b_c_ref = blocks_c.clone()
    ref_c, _, _ = _cpu_mirror_attn_res_generic(
        p_c_ref,
        expected_sum,
        None,
        b_c_ref,
        norm_w,
        qk_w,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    got_c = h3c.attn_res_with_pending(
        prefix_c,
        out3c,
        blocks_c,
        norm_w,
        qk_w,
        None,
        num_blocks=1,
        block_write_idx=-1,
        eps=1e-6,
        output_norm_eps=0.0,
    )
    assert d2_log3c == [False]
    assert len(adds3c) == 1
    assert torch.equal(got_c, ref_c)

    # 4. CUDA Graph warmup/capture bypasses deferred combine cleanly.
    rt4 = _make_pending_runtime()
    h4 = _build_delta2_pipeline_helpers(rt4, cg_or_warmup=True)
    runner4, _ = _make_fake_runner(h4, mode=2, fuse_moe_add=True, xform_w=xform_w)
    assert h4.can_defer(runner4, accumulated_shared=False) is False
    waited = [False]
    rt4.register_pending_chunk_combine(
        rt4.PendingChunkCombine(
            fused_true.data_ptr(),
            ready_rows,
            SimpleNamespace(wait=lambda: waited.__setitem__(0, True)),
            (),
        )
    )
    assert (
        h4.try_apply(
            runner4,
            fused_true,
            shared,
            og_hidden_dim_pre_xform=None,
            og_hidden_dim_post_xform=hidden,
            fused_output_is_reduced=True,
        )
        is None
    )
    assert waited == [True]

    # 5. Exception/OOM abort_pending_chunk_combine runs comm-only abort (no tail/add).
    rt5 = _make_pending_runtime()
    adds5: list[int] = []
    h5 = _build_delta2_pipeline_helpers(rt5, torch_add_counter=adds5)
    runner5, xform5 = _make_fake_runner(h5, mode=2, fuse_moe_add=True, xform_w=xform_w)
    comm_waited = [0]
    rt5.register_pending_chunk_combine(
        rt5.PendingChunkCombine(
            fused_true.data_ptr(),
            ready_rows,
            SimpleNamespace(
                wait=lambda: comm_waited.__setitem__(0, comm_waited[0] + 1)
            ),
            (),
        )
    )
    h5.try_apply(
        runner5,
        fused_true,
        shared,
        og_hidden_dim_pre_xform=None,
        og_hidden_dim_post_xform=hidden,
        fused_output_is_reduced=True,
    )
    assert xform5.direct_out_calls == 1  # head only
    rt5.abort_pending_chunk_combine()
    assert comm_waited == [1]
    assert xform5.direct_out_calls == 1  # tail GEMM skipped!
    assert adds5 == []  # materialize_delta2 skipped!

    # 6. `_enable_kimi_defer_last_combine` gating for fuse_moe_add.
    def _mk_layer(use_attn_res: bool):
        exp = h2.MoERunner()
        exp._defer_chunk_combine_separate_shared_mode = 0
        exp._defer_chunk_combine_fuse_moe_add = False
        return (
            SimpleNamespace(
                use_attn_res=use_attn_res,
                block_sparse_moe=SimpleNamespace(experts=exp),
            ),
            exp,
        )

    l_m1, e_m1 = _mk_layer(True)
    h2.enable_defer(
        [l_m1],
        use_sequence_parallel=True,
        tp_size=8,
        compilation_mode=_FakeCompilationMode.NONE,
        cudagraph_mode=_FakeCUDAGraphMode.NONE,
        defer_mode=1,
        fuse_moe_add=True,
    )
    assert e_m1._defer_chunk_combine_fuse_moe_add is False

    l_noar, e_noar = _mk_layer(False)
    h2.enable_defer(
        [l_noar],
        use_sequence_parallel=True,
        tp_size=8,
        compilation_mode=_FakeCompilationMode.NONE,
        cudagraph_mode=_FakeCUDAGraphMode.NONE,
        defer_mode=2,
        fuse_moe_add=True,
    )
    assert e_noar._defer_chunk_combine_fuse_moe_add is False

    l_ok, e_ok = _mk_layer(True)
    h2.enable_defer(
        [l_ok],
        use_sequence_parallel=True,
        tp_size=8,
        compilation_mode=_FakeCompilationMode.NONE,
        cudagraph_mode=_FakeCUDAGraphMode.NONE,
        defer_mode=2,
        fuse_moe_add=True,
    )
    assert e_ok._defer_chunk_combine_fuse_moe_add is True


# ---------------------------------------------------------------------------
# 7. #67 Rule #3 AST guard across all new and modified functions
# ---------------------------------------------------------------------------


def test_rule67_no_bare_stream_capturing_in_all_touched_functions():
    """#67 Rule #3: none of the newly added or modified functions may call
    bare `torch.cuda.is_current_stream_capturing()`; eager-only CUDA Graph
    guards must use `in_cudagraph_capture_or_warmup()`."""
    targets: list[tuple[Path, str, bool]] = [
        (_MXFP8_SWIZZLED_PY, "swizzled_mxfp8_in_features", False),
        (_MXFP8_SWIZZLED_PY, "run_flashinfer_cutlass_mxfp8_out", False),
        (_FLASHINFER_LIN_PY, "apply_weights", False),
        (_ATTN_RES_PY, "_sm120_eager_eligible", True),
        (_ATTN_RES_PY, "_attn_res_7168_kernel", False),
        (_ATTN_RES_PY, "_attn_res_kernel", False),
        (_ATTN_RES_PY, "attn_res", False),
        (_ATTN_RES_PY, "attn_res_with_mxfp8", False),
        (_MOE_RUNNER_PY, "_can_defer_chunk_combine_separate_shared", True),
        (_MOE_RUNNER_PY, "_try_apply_deferred_post_combine", True),
        (_MODEL_PY, "_attn_res_with_pending_combine", True),
        (_MODEL_PY, "_try_pre_attn_and_attention_defer3", True),
        (_MODEL_PY, "_enable_kimi_defer_last_combine", False),
        (_RING_HOP_PY, "_try_flashinfer_cutlass_mxfp8_out", False),
        (_RING_HOP_PY, "_linear_prequant_or_copy", False),
        (_RING_HOP_PY, "_linear_bf16_or_cublas_out", False),
        (_MLA_PY, "_mla_linear_direct_out", False),
    ]
    for path, fn_name, must_have_cg_or_warmup in targets:
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        matches = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        ]
        assert matches, f"Function {fn_name} not found in {path}"
        for node in matches:
            snippet = ast.get_source_segment(src, node)
            assert snippet is not None
            assert "is_current_stream_capturing" not in snippet, (
                f"{path.name}:{fn_name} calls bare is_current_stream_capturing()"
            )
            if must_have_cg_or_warmup:
                assert "in_cudagraph_capture_or_warmup()" in snippet, (
                    f"{path.name}:{fn_name} missing in_cudagraph_capture_or_warmup()"
                )
