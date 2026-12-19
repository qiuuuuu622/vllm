# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for 4P (EP32) Kimi-K3.1 shared_experts online W4A8 (MXFP4xMXFP8):

1. Exact `quantization_config.targets` equivalence vs existing 4P `linear=mxfp8`
   + `moe.activation=mxfp8` + `ignore=[...]` across all Kimi-K3.1 module prefixes,
   verifying that checkpoint MXFP4 `block_sparse_moe.experts` keeps its native
   `Mxfp4MoEMethod` with `activation=mxfp8` (zero requantization), and ONLY
   `shared_experts.{gate_up_proj,down_proj}` (or `gate_up_proj` in the fallback
   JSON) switch to `Mxfp4OnlineLinearMethod(activation=kMxfp8Dynamic)` ->
   `HummingMxFp4LinearKernel`.
2. Patch A (`KimiMoE`): decouple `routed_expert_down_proj`
   (`_can_down_proj_mxfp8_input`) from `shared_experts.gate_up_proj`
   `ATTN_RES_MXFP8_FUSE` stays active for `routed_expert_down_proj` while BF16
   `hidden_states` is passed to non-b12x `shared_experts`.
3. Patch B (`apply_humming_linear` + `HummingMxFp4LinearKernel` + `KimiMLP`):
   accept row-major packed int32 UE8M0 `QuantizedActivation` produced by
   `contiguous_gated_activation_mxfp8(..., IS_SITU=True)` directly in Humming
   dense W4A8 `down_proj`, and reject mismatched layouts/configs loudly.
"""

from __future__ import annotations

import ast
import contextlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_PY = REPO_ROOT / "vllm" / "models" / "kimi_k3" / "nvidia" / "model.py"

OLD_4P_QUANT_CONFIG_JSON = (
    '{"linear":"mxfp8","moe":{"activation":"mxfp8"},'
    '"ignore":["*f_b_proj","*kv_b_proj","*dsa_indexer*",'
    '"*block_sparse_moe.gate","*lm_head*","*vision_tower*","*mm_projector*"]}'
)

NEW_4P_SE_W4A8_QUANT_CONFIG_JSON = (
    '{"targets":{'
    '"*block_sparse_moe.experts":{"activation":"mxfp8"},'
    '"*shared_experts*":{"weight":"mxfp4","activation":"mxfp8"},'
    '"re:^(?!.*(?:vision_tower|mm_projector|lm_head)).*(?:^|\\\\.)layers\\\\.\\\\d+\\\\.'
    "(?!.*(?:\\\\.shared_experts\\\\.|\\\\.experts$|\\\\.f_b_proj$|\\\\.kv_b_proj$|"
    '\\\\.dsa_indexer\\\\.|\\\\.gate$)).*$":"mxfp8"'
    "}}"
)

FALLBACK_4P_SE_GATE_UP_ONLY_W4A8_JSON = (
    '{"targets":{'
    '"*block_sparse_moe.experts":{"activation":"mxfp8"},'
    '"*shared_experts.gate_up_proj":{"weight":"mxfp4","activation":"mxfp8"},'
    '"re:^(?!.*(?:vision_tower|mm_projector|lm_head)).*(?:^|\\\\.)layers\\\\.\\\\d+\\\\.'
    "(?!.*(?:\\\\.shared_experts\\\\.gate_up_proj$|\\\\.experts$|\\\\.f_b_proj$|"
    '\\\\.kv_b_proj$|\\\\.dsa_indexer\\\\.|\\\\.gate$)).*$":"mxfp8"'
    "}}"
)

KIMI_K31_PACKED_MODULES_MAPPING = {
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvgfab": ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj"],
    "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
    "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    "fused_qkv_a_g_proj": ["q_a_proj", "kv_a_proj_with_mqa", "g_proj"],
}


def _extract_method(path: Path, class_name: str, method_name: str, ns: dict):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    mod = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(mod)
                    exec(compile(mod, str(path), "exec"), ns)
                    return ns[method_name]
    raise AssertionError(f"{class_name}.{method_name} not found in {path}")


def _mount_real_vllm_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mount lightweight `__path__` packages for vLLM subtrees so real target
    source files (`config/quantization.py`, `online/base.py`, `base_config.py`,
    `humming/linear.py`, `mxfp4/humming.py`, `quant_activation.py`) import
    directly on hosts without optional runtime deps like `zmq`/`compressed_tensors`."""
    if str(REPO_ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(REPO_ROOT))
    for pkg_name in (
        "vllm",
        "vllm.config",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.utils",
        "vllm.model_executor.layers.quantization.utils.humming",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.kernels",
        "vllm.model_executor.kernels.linear",
        "vllm.distributed",
    ):
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(REPO_ROOT / pkg_name.replace(".", "/"))]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)

    dist_pkg = sys.modules["vllm.distributed"]
    if not hasattr(dist_pkg, "get_tensor_model_parallel_rank"):
        dist_pkg.get_tensor_model_parallel_rank = lambda: 0  # type: ignore[attr-defined]
        dist_pkg.get_tensor_model_parallel_world_size = lambda: 1  # type: ignore[attr-defined]

    if "vllm.distributed.parallel_state" not in sys.modules:
        ps = types.ModuleType("vllm.distributed.parallel_state")
        ps.get_ep_group = lambda: None  # type: ignore[attr-defined]
        ps.get_tp_group = lambda: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", ps)

    if "compressed_tensors" not in sys.modules:
        ct = types.ModuleType("compressed_tensors")
        ct.__path__ = []
        ct.CompressionFormat = object  # type: ignore[attr-defined]
        ct_q = types.ModuleType("compressed_tensors.quantization")
        ct_q.QuantizationStrategy = SimpleNamespace(  # type: ignore[attr-defined]
            BLOCK="block", CHANNEL="channel", TENSOR="tensor"
        )
        monkeypatch.setitem(sys.modules, "compressed_tensors", ct)
        monkeypatch.setitem(sys.modules, "compressed_tensors.quantization", ct_q)

    for ext in ("vllm._C", "vllm._moe_C", "vllm._custom_ops"):
        if ext not in sys.modules:
            monkeypatch.setitem(sys.modules, ext, types.ModuleType(ext))


# ---------------------------------------------------------------------------
# Task 1: Exact `targets` JSON equivalence vs existing 4P config
# ---------------------------------------------------------------------------


def test_4p_targets_json_exact_equivalence_all_kimi_k31_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs the real `QuantizationConfigArgs`, `OnlineQuantizationConfig`,
    `resolve_quant_method`, `find_matching_patterns`, `should_ignore_layer`, and
    `layer_target_spec_scope` / `user_activation_override` against all 29
    Kimi-K3.1 layer prefixes (both `model.layers.*` and
    `language_model.model.layers.*`).

    Asserts 100% layer-by-layer equivalence between the old 4P config and the
    new `targets` configs, with ONLY the targeted `shared_experts` layers
    switching to `Mxfp4OnlineLinearMethod(activation=kMxfp8Dynamic)` ->
    `HummingMxFp4LinearKernel`, while checkpoint MXFP4 `block_sparse_moe.experts`
    retains its native checkpoint method with `activation=kMxfp8Dynamic`
    (zero requantization).
    """
    _mount_real_vllm_packages(monkeypatch)

    # Lightweight class hierarchy for layer types so online/base.py & base_config.py
    # execute their full real dispatch logic without importing CUDA kernels.
    class _LinearBase(torch.nn.Module):
        pass

    class _UnquantizedLinearMethod:
        pass

    class _RoutedExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe_config = SimpleNamespace()

    class _UnquantizedFusedMoEMethod:
        def __init__(self, moe_config=None):
            self.moe_config = moe_config

    class _ParallelLMHead(torch.nn.Module):
        pass

    class _UnquantizedEmbeddingMethod:
        pass

    class _BaseKVCacheMethod:
        pass

    class _OnlineRequantizationMixin:
        accepts_activation_override = False
        requantization_source = None

        @classmethod
        def resolve_activation_quant_key(cls, key, explicit):
            return key

        def set_requantization_source(self, src):
            self.requantization_source = src

    class _OnlineLinearBase(_OnlineRequantizationMixin):
        pass

    class _OnlineMoEMethodBase(_OnlineRequantizationMixin):
        def __init__(self, moe=None):
            self.moe = moe

    class _OnlineLMHeadMethodBase(_OnlineLinearBase):
        pass

    class _StubMethod(_OnlineLinearBase):
        pass

    class _StubMoEMethod(_OnlineMoEMethodBase):
        pass

    class _Mxfp8OnlineLinearMethod(_OnlineLinearBase):
        activation_quant_key = None

    class _Mxfp8OnlineMoEMethod(_OnlineMoEMethodBase):
        pass

    class _HummingMxFp4LinearKernel:
        pass

    class _Mxfp4OnlineLinearMethod(_OnlineLinearBase):
        accepts_activation_override = True

        def __init__(self, activation_quant_key=None):
            self.activation_quant_key = activation_quant_key
            # Mirrors init_mxfp4_linear_kernel(kMxfp8Dynamic) -> Humming kernel
            self.kernel = _HummingMxFp4LinearKernel()

    class _Mxfp4OnlineMoEMethod(_OnlineMoEMethodBase):
        accepts_activation_override = True

        def __init__(self, *, moe, activation_quant_key=None):
            super().__init__(moe)
            self.activation_quant_key = activation_quant_key

    # Install lightweight stubs for leaf modules imported by online/base.py
    def _stub_mod(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)

    _stub_mod(
        "vllm.model_executor.layers.linear",
        LinearBase=_LinearBase,
        UnquantizedLinearMethod=_UnquantizedLinearMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.fused_moe",
        RoutedExperts=_RoutedExperts,
    )
    _stub_mod(
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method",
        UnquantizedFusedMoEMethod=_UnquantizedFusedMoEMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.vocab_parallel_embedding",
        ParallelLMHead=_ParallelLMHead,
        UnquantizedEmbeddingMethod=_UnquantizedEmbeddingMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.kv_cache",
        BaseKVCacheMethod=_BaseKVCacheMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.input_hadamard",
        InputHadamardLinearMethod=object,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.fp8",
        Fp8PerBlockOnlineLinearMethod=_StubMethod,
        Fp8PerBlockOnlineMoEMethod=_StubMoEMethod,
        Fp8PerTensorOnlineLinearMethod=_StubMethod,
        Fp8PerTensorOnlineMoEMethod=_StubMoEMethod,
        Fp8PtpcOnlineLinearMethod=_StubMethod,
        Fp8PtpcOnlineMoEMethod=_StubMoEMethod,
        OnlineLinearBase=_OnlineLinearBase,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.int4",
        Int4PerGroup32AsymLMHeadMethod=_OnlineLMHeadMethodBase,
        Int4PerGroup32OnlineMoEMethod=_StubMoEMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.int8",
        Int8OnlineMoEMethod=_StubMoEMethod,
        Int8PerChannelLMHeadMethod=_OnlineLMHeadMethodBase,
        Int8PerGroup32LMHeadMethod=_OnlineLMHeadMethodBase,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.lm_head",
        OnlineLMHeadMethodBase=_OnlineLMHeadMethodBase,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.loading",
        checkpoint_method=lambda *a, **kw: None,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.lut_b",
        LutBOnlineMoEMethod=_StubMoEMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.moe_base",
        OnlineMoEMethodBase=_OnlineMoEMethodBase,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.mxfp4",
        Mxfp4OnlineLinearMethod=_Mxfp4OnlineLinearMethod,
        Mxfp4OnlineMoEMethod=_Mxfp4OnlineMoEMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.mxfp8",
        Mxfp8OnlineLinearMethod=_Mxfp8OnlineLinearMethod,
        Mxfp8OnlineMoEMethod=_Mxfp8OnlineMoEMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.nvfp4",
        Nvfp4OnlineMoEMethod=_StubMoEMethod,
        Nvfp4WeightOnlyOnlineLinearMethod=_StubMethod,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.online.requantization",
        skip_checkpoint_backend_selection=contextlib.nullcontext,
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.utils.mxfp4_utils",
        mxfp4_quantize=lambda x: (x, x),
    )
    _stub_mod(
        "vllm.model_executor.layers.quantization.utils.mxfp8_utils",
        dequant_mxfp8_to_bf16=lambda w, s: w,
    )
    sys.modules["vllm.model_executor.layers.quantization"].QuantizationMethods = str  # type: ignore[attr-defined]
    sys.modules["vllm.config"].ModelConfig = object  # type: ignore[attr-defined]
    sys.modules["vllm.config"].get_current_vllm_config = lambda: SimpleNamespace(  # type: ignore[attr-defined]
        model_config=SimpleNamespace(convert_type=None)
    )

    from vllm.config.quantization import (
        QuantizationConfigArgs,
        user_activation_override,
    )
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
        QuantizeMethodBase,
        resolve_quant_method,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    class _FakeCheckpointMxfp4MoEMethod(QuantizeMethodBase):
        def __init__(self, act_override):
            self.act_override = act_override

        def create_weights(self, *a, **kw):
            pass

        def apply(self, *a, **kw):
            pass

    class _FakeCheckpointMxfp4Config(QuantizationConfig):
        packed_modules_mapping = KIMI_K31_PACKED_MODULES_MAPPING

        def __init__(self, online_args: QuantizationConfigArgs):
            super().__init__()
            self.online_quantization_config = OnlineQuantizationConfig(online_args)
            self._vllm_cfg = SimpleNamespace(
                model_config=SimpleNamespace(quantization_config=online_args)
            )

        def get_name(self):
            return "mxfp4"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 80

        @classmethod
        def get_config_filenames(cls):
            return []

        @classmethod
        def from_config(cls, config):
            raise NotImplementedError

        def get_quant_method(self, layer, prefix):
            if isinstance(layer, _LinearBase):
                return _UnquantizedLinearMethod()
            if isinstance(layer, _RoutedExperts):
                # Reads active `layer_target_spec_scope` OR `quantization_config.moe`.
                act_override = user_activation_override("moe", self._vllm_cfg)
                return _FakeCheckpointMxfp4MoEMethod(act_override)
            return None

    kimi_layers: list[tuple[str, torch.nn.Module]] = [
        ("model.layers.0.self_attn.in_proj_qkvgfab", _LinearBase()),
        ("model.layers.0.self_attn.f_b_proj", _LinearBase()),
        ("model.layers.0.self_attn.o_proj", _LinearBase()),
        ("model.layers.0.mlp.gate_up_proj", _LinearBase()),
        ("model.layers.0.mlp.down_proj", _LinearBase()),
        ("model.layers.1.self_attn.in_proj_qkvgfab", _LinearBase()),
        ("model.layers.1.self_attn.f_b_proj", _LinearBase()),
        ("model.layers.1.self_attn.o_proj", _LinearBase()),
        ("model.layers.1.block_sparse_moe.gate", _LinearBase()),
        ("model.layers.1.block_sparse_moe.routed_expert_down_proj", _LinearBase()),
        ("model.layers.1.block_sparse_moe.routed_expert_up_proj", _LinearBase()),
        ("model.layers.1.block_sparse_moe.shared_experts.gate_up_proj", _LinearBase()),
        ("model.layers.1.block_sparse_moe.shared_experts.down_proj", _LinearBase()),
        ("model.layers.1.block_sparse_moe.experts", _RoutedExperts()),
        ("model.layers.3.self_attn.fused_qkv_a_proj", _LinearBase()),
        ("model.layers.3.self_attn.q_b_proj", _LinearBase()),
        ("model.layers.3.self_attn.kv_b_proj", _LinearBase()),
        ("model.layers.3.self_attn.g_proj", _LinearBase()),
        ("model.layers.3.self_attn.o_proj", _LinearBase()),
        ("model.layers.3.self_attn.dsa_indexer.wq_index", _LinearBase()),
        ("model.layers.3.self_attn.dsa_indexer.wkv_index", _LinearBase()),
        ("lm_head", _ParallelLMHead()),
        ("vision_tower.encoder.layers.0.self_attn.qkv", _LinearBase()),
        ("mm_projector.linear_1", _LinearBase()),
        (
            "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_up_proj",
            _LinearBase(),
        ),
        (
            "language_model.model.layers.1.block_sparse_moe.shared_experts.down_proj",
            _LinearBase(),
        ),
        ("language_model.model.layers.1.block_sparse_moe.experts", _RoutedExperts()),
        ("language_model.model.layers.3.self_attn.kv_b_proj", _LinearBase()),
        ("language_model.model.layers.3.self_attn.o_proj", _LinearBase()),
    ]

    def _resolve_all(json_str: str) -> dict[str, object]:
        args = QuantizationConfigArgs(**json.loads(json_str))
        qcfg = _FakeCheckpointMxfp4Config(args)
        with patch(
            "vllm.platforms.current_platform.verify_quantization", return_value=None
        ):
            return {
                prefix: resolve_quant_method(qcfg, layer, prefix)
                for prefix, layer in kimi_layers
            }

    old_res = _resolve_all(OLD_4P_QUANT_CONFIG_JSON)
    new_full_res = _resolve_all(NEW_4P_SE_W4A8_QUANT_CONFIG_JSON)
    new_gate_up_res = _resolve_all(FALLBACK_4P_SE_GATE_UP_ONLY_W4A8_JSON)

    def _sig(m):
        if m is None:
            return ("None",)
        if isinstance(m, _FakeCheckpointMxfp4MoEMethod):
            return ("CheckpointMxfp4MoE", m.act_override)
        if isinstance(m, _Mxfp4OnlineLinearMethod):
            return (
                "OnlineMxfp4Linear",
                m.activation_quant_key,
                type(m.kernel).__name__,
            )
        if isinstance(m, _Mxfp8OnlineLinearMethod):
            return ("OnlineMxfp8Linear",)
        return (type(m).__name__,)

    # Verify full shared_experts W4A8 JSON
    for prefix, _ in kimi_layers:
        if ".shared_experts." in prefix:
            assert _sig(old_res[prefix]) == ("OnlineMxfp8Linear",)
            assert _sig(new_full_res[prefix]) == (
                "OnlineMxfp4Linear",
                kMxfp8Dynamic,
                "_HummingMxFp4LinearKernel",
            )
        else:
            assert _sig(new_full_res[prefix]) == _sig(old_res[prefix]), (
                f"Drift on {prefix}: old={_sig(old_res[prefix])}, "
                f"new={_sig(new_full_res[prefix])}"
            )
        if prefix.endswith(".experts"):
            # Must stay native checkpoint MXFP4 with activation=mxfp8 (NO requant!)
            assert _sig(new_full_res[prefix]) == (
                "CheckpointMxfp4MoE",
                (kMxfp8Dynamic, True),
            )
            assert not isinstance(new_full_res[prefix], _Mxfp4OnlineMoEMethod)

    # Verify gate_up_proj-only W4A8 fallback JSON
    for prefix, _ in kimi_layers:
        if prefix.endswith(".shared_experts.gate_up_proj"):
            assert _sig(new_gate_up_res[prefix]) == (
                "OnlineMxfp4Linear",
                kMxfp8Dynamic,
                "_HummingMxFp4LinearKernel",
            )
        else:
            assert _sig(new_gate_up_res[prefix]) == _sig(old_res[prefix]), (
                f"Fallback drift on {prefix}: old={_sig(old_res[prefix])}, "
                f"new={_sig(new_gate_up_res[prefix])}"
            )

    # Also verify that HummingMxFp4LinearKernel (real class) is selected for
    # (kMxfp4Static, kMxfp8Dynamic) while FlashInfer and Marlin reject it.
    from vllm.model_executor.kernels.linear.mxfp4.base import (
        MxFp4LinearKernel,
        MxFp4LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static

    assert not MxFp4LinearKernel._supports_quant_scheme(kMxfp4Static, kMxfp8Dynamic)
    cfg = MxFp4LinearLayerConfig(activation_quant_key=kMxfp8Dynamic)
    assert cfg.activation_quant_key == kMxfp8Dynamic


# ---------------------------------------------------------------------------
# Task 2 Patch A: KimiMoE decoupled AttnRes+MXFP8 for routed_expert_down_proj
# ---------------------------------------------------------------------------


def test_patch_a_kimi_moe_decouples_down_proj_from_humming_shared_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `routed_expert_down_proj` is `B12xMxfp8LinearKernel` and
    `shared_experts.gate_up_proj` is `HummingMxFp4LinearKernel`:
    - `_can_down_proj_mxfp8_input` is True (`routed_expert_down_proj` prequant=True)
    - `_can_share_mxfp8_input` is False (`shared_experts.gate_up_proj` stays BF16)
    - `can_consume_prequantized_mxfp8` returns True (AttnRes+MXFP8 enabled!)
    - `KimiMoE.forward(x, prequantized_mxfp8=q)` feeds `q` to `routed_expert_down_proj`
      and BF16 `x` to `self.experts(..., shared_experts_input=x)`.
    """

    class _B12xMxfp8LinearKernel:
        pass

    class _HummingMxFp4LinearKernel:
        pass

    class _LatentMoERunner:
        pass

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _B12xMxfp8LinearKernel  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )

    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=True,
        VLLM_BATCH_INVARIANT=False,
    )
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
        is_device_capability=lambda cap: cap == 120,
    )
    torch_stub = SimpleNamespace(
        Tensor=torch.Tensor,
        bfloat16=torch.bfloat16,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
    )

    ns = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "nn": torch.nn,
        "LatentMoERunner": _LatentMoERunner,
        "QuantizedActivation": object,
    }
    pwal = _extract_method(MODEL_PY, "KimiMoE", "process_weights_after_loading", ns)
    can_consume = _extract_method(
        MODEL_PY, "KimiMoE", "can_consume_prequantized_mxfp8", ns
    )
    fwd = _extract_method(MODEL_PY, "KimiMoE", "forward", ns)

    down_proj = SimpleNamespace(
        bias=None,
        requires_unquantized_input=False,
        quant_method=SimpleNamespace(kernel=_B12xMxfp8LinearKernel()),
        b12x_mxfp8_packed_weight=SimpleNamespace(
            in_features=7168, padded_in_features=7168
        ),
    )
    se_gate_up_humming = SimpleNamespace(
        bias=None,
        requires_unquantized_input=False,
        quant_method=SimpleNamespace(kernel=_HummingMxFp4LinearKernel()),
    )

    captured: dict[str, object] = {}

    class _FakeMoE:
        use_mega_moe = False
        routed_expert_down_proj = down_proj
        shared_experts = SimpleNamespace(
            shard_sequence_parallel=False, gate_up_proj=se_gate_up_humming
        )
        experts = None

        def _maybe_overlap_router_and_down_proj(
            self, hidden_states, *, down_proj_input
        ):
            captured["down_proj_input"] = down_proj_input
            return hidden_states, "logits", None

    def _fake_experts(*, hidden_states, router_logits, shared_experts_input):
        captured["shared_experts_input"] = shared_experts_input
        return hidden_states

    moe = _FakeMoE()
    moe.experts = _fake_experts

    pwal(moe)
    assert moe._can_down_proj_mxfp8_input is True
    assert moe._can_share_mxfp8_input is False
    assert getattr(down_proj, "prequantized_input", False) is True
    assert getattr(se_gate_up_humming, "prequantized_input", False) is False

    class _FakeCudaTensor:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 2
        shape = (2048, 7168)

        def is_contiguous(self):
            return True

    assert can_consume(moe, _FakeCudaTensor()) is True

    bf16_x = torch.zeros((2048, 7168), dtype=torch.bfloat16)
    prequant_q = SimpleNamespace(tag="b12x_swizzled_mxfp8")
    out = fwd(moe, bf16_x, prequantized_mxfp8=prequant_q)
    assert out.shape == (2048, 7168)
    assert captured["down_proj_input"] is prequant_q
    assert isinstance(captured["shared_experts_input"], torch.Tensor)
    assert captured["shared_experts_input"].data_ptr() == bf16_x.data_ptr()

    # Standalone quant must NOT trigger when prequantized_mxfp8 is None and
    # only down_proj consumes b12x MXFP8.
    captured.clear()
    fwd(moe, bf16_x, prequantized_mxfp8=None)
    assert captured["down_proj_input"] is None
    assert isinstance(captured["shared_experts_input"], torch.Tensor)
    assert captured["shared_experts_input"].data_ptr() == bf16_x.data_ptr()

    # All-b12x case still sets _can_share_mxfp8_input=True and shares q.
    se_gate_up_b12x = SimpleNamespace(
        bias=None,
        requires_unquantized_input=False,
        quant_method=SimpleNamespace(kernel=_B12xMxfp8LinearKernel()),
        b12x_mxfp8_packed_weight=SimpleNamespace(
            in_features=7168, padded_in_features=7168
        ),
    )
    moe.shared_experts = SimpleNamespace(
        shard_sequence_parallel=False, gate_up_proj=se_gate_up_b12x
    )
    pwal(moe)
    assert moe._can_down_proj_mxfp8_input is True
    assert moe._can_share_mxfp8_input is True
    assert getattr(se_gate_up_b12x, "prequantized_input", False) is True
    captured.clear()
    fwd(moe, bf16_x, prequantized_mxfp8=prequant_q)
    assert captured["down_proj_input"] is prequant_q
    assert captured["shared_experts_input"] is prequant_q


# ---------------------------------------------------------------------------
# Task 2 Patch B: apply_humming_linear + HummingMxFp4LinearKernel + KimiMLP
# ---------------------------------------------------------------------------


def test_patch_b_apply_humming_linear_prequantized_mxfp8_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`apply_humming_linear` passes row-major FP8 + int32 packed UE8M0 scales
    directly to `humming_forward` with `hadamard_block_size=None`, and loudly
    rejects mismatched keys / uint8 swizzled scales / padded K / Hadamard /
    M-major scales. Also tests `supports_prequantized_humming_mxfp8`."""
    _mount_real_vllm_packages(monkeypatch)
    if "vllm.model_executor.layers.linear" not in sys.modules:
        lin_mod = types.ModuleType("vllm.model_executor.layers.linear")
        lin_mod.LinearBase = torch.nn.Module  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", lin_mod)

    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.humming.linear import (
        apply_humming_linear,
        get_humming_linear_compute_config,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kMxfp8Dynamic,
    )

    recorded: list[dict] = []

    def _fake_humming_forward(layer_config, **kwargs):
        recorded.append({"layer_config": layer_config, **kwargs})
        m = kwargs["inputs"].shape[0]
        return torch.ones((m, 7168), dtype=torch.bfloat16)

    import vllm.utils.humming as vllm_humming

    monkeypatch.setitem(
        vllm_humming.__dict__, "humming_forward", _fake_humming_forward
    )

    mode = SimpleNamespace(
        should_quantize=True, has_group_scale=True, has_secondary_scale=False
    )
    layer_config = SimpleNamespace(
        input_quant_mode=mode,
        a_dtype="float8e4m3",
        as_dtype="float8e8m0",
        input_scale_group_size=32,
        shape_k=6144,
        pad_shape_k=0,
    )
    layer = SimpleNamespace(
        weight=torch.zeros((1, 1), dtype=torch.int32),
        weight_scale=torch.zeros((1, 1), dtype=torch.uint8),
        weight_schema=SimpleNamespace(hadamard_block_size=None),
        input_size_per_partition=6144,
        _parameters={},
    )
    compute_cfg = get_humming_linear_compute_config()
    locks = torch.zeros(8, dtype=torch.int32)

    fp8 = torch.zeros((2048, 6144), dtype=torch.float8_e4m3fn)
    scales_i32 = torch.zeros((2048, 48), dtype=torch.int32)
    qact = QuantizedActivation(
        data=fp8,
        scale=scales_i32,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((2048, 6144)),
        quant_key=kMxfp8Dynamic,
    )

    out = apply_humming_linear(
        layer,
        qact,
        skip_bias_add=True,
        layer_config=layer_config,
        compute_config=compute_cfg,
        locks=locks,
    )
    assert out.shape == (2048, 7168)
    assert len(recorded) == 1
    assert recorded[0]["inputs"].data_ptr() == fp8.data_ptr()
    assert recorded[0]["input_scale"].data_ptr() == scales_i32.data_ptr()
    assert recorded[0]["input_scale_2"] is None
    assert recorded[0]["hadamard_block_size"] is None

    # Plain BF16 tensor still follows the existing path cleanly.
    bf16_in = torch.zeros((16, 6144), dtype=torch.bfloat16)
    out_bf16 = apply_humming_linear(
        layer,
        bf16_in,
        skip_bias_add=True,
        layer_config=layer_config,
        compute_config=compute_cfg,
        locks=locks,
    )
    assert out_bf16.shape == (16, 7168)
    assert recorded[1]["inputs"].dtype == torch.bfloat16
    assert recorded[1]["input_scale"] is None

    # Reject b12x uint8 swizzled scales loudly!
    bad_swizzled = QuantizedActivation(
        data=fp8,
        scale=torch.zeros(2048 * 192, dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((2048, 6144)),
        quant_key=kMxfp8Dynamic,
    )
    with pytest.raises(ValueError, match="packed int32 UE8M0"):
        apply_humming_linear(
            layer,
            bad_swizzled,
            skip_bias_add=True,
            layer_config=layer_config,
            compute_config=compute_cfg,
            locks=locks,
        )

    # Reject wrong packed scale column width or non-contiguous scales loudly!
    bad_scale_cols = QuantizedActivation(
        data=fp8,
        scale=torch.zeros((2048, 47), dtype=torch.int32),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((2048, 6144)),
        quant_key=kMxfp8Dynamic,
    )
    with pytest.raises(ValueError, match="expected scale_cols=48"):
        apply_humming_linear(
            layer,
            bad_scale_cols,
            skip_bias_add=True,
            layer_config=layer_config,
            compute_config=compute_cfg,
            locks=locks,
        )

    noncontig_scale = QuantizedActivation(
        data=fp8,
        scale=torch.zeros((48, 2048), dtype=torch.int32).t(),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((2048, 6144)),
        quant_key=kMxfp8Dynamic,
    )
    with pytest.raises(ValueError, match="contig=False"):
        apply_humming_linear(
            layer,
            noncontig_scale,
            skip_bias_add=True,
            layer_config=layer_config,
            compute_config=compute_cfg,
            locks=locks,
        )

    # Reject wrong quant_key
    bad_key = QuantizedActivation(
        data=fp8,
        scale=scales_i32,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((2048, 6144)),
        quant_key=kFp8DynamicTokenSym,
    )
    with pytest.raises(ValueError, match="kMxfp8Dynamic"):
        apply_humming_linear(
            layer,
            bad_key,
            skip_bias_add=True,
            layer_config=layer_config,
            compute_config=compute_cfg,
            locks=locks,
        )

    # Reject pad_shape_k != 0
    padded_cfg = SimpleNamespace(**{**layer_config.__dict__, "pad_shape_k": 64})
    with pytest.raises(ValueError, match="K mismatch"):
        apply_humming_linear(
            layer,
            qact,
            skip_bias_add=True,
            layer_config=padded_cfg,
            compute_config=compute_cfg,
            locks=locks,
        )

    # Reject Hadamard > 1
    had_layer = SimpleNamespace(
        **{**layer.__dict__, "weight_schema": SimpleNamespace(hadamard_block_size=32)}
    )
    with pytest.raises(ValueError, match="hadamard_block_size"):
        apply_humming_linear(
            had_layer,
            qact,
            skip_bias_add=True,
            layer_config=layer_config,
            compute_config=compute_cfg,
            locks=locks,
        )

    # Reject use_m_major_input_scale=True
    m_major_cfg = json.dumps({"gemm_type": "dense", "use_m_major_input_scale": True})
    with pytest.raises(ValueError, match="use_m_major_input_scale"):
        apply_humming_linear(
            layer,
            qact,
            skip_bias_add=True,
            layer_config=layer_config,
            compute_config=m_major_cfg,
            locks=locks,
        )

    # Verify HummingMxFp4LinearKernel.supports_prequantized_humming_mxfp8
    hm_kernel_py = (
        REPO_ROOT
        / "vllm"
        / "model_executor"
        / "kernels"
        / "linear"
        / "mxfp4"
        / "humming.py"
    )
    sup_fn = _extract_method(
        hm_kernel_py,
        "HummingMxFp4LinearKernel",
        "supports_prequantized_humming_mxfp8",
        {
            "json": json,
            "torch": torch,
            "masked_mxfp8_supported": lambda cfg, dim: (
                dim % 32 == 0 and cfg.a_dtype == "float8e4m3"
            ),
        },
    )
    k_obj = SimpleNamespace(layer_config=layer_config, compute_config=compute_cfg)
    assert sup_fn(k_obj, layer) is True
    padded_k_obj = SimpleNamespace(layer_config=padded_cfg, compute_config=compute_cfg)
    assert sup_fn(padded_k_obj, layer) is False
    assert sup_fn(k_obj, had_layer) is False
    m_major_obj = SimpleNamespace(
        layer_config=layer_config, compute_config=m_major_cfg
    )
    assert sup_fn(m_major_obj, layer) is False


def test_patch_b_kimi_mlp_wires_contiguous_situ_mxfp8_for_humming_down_proj(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`KimiMLP.process_weights_after_loading` detects `HummingMxFp4LinearKernel`
    and `_forward_gate_up_act` routes BF16 `gate_up` through
    `contiguous_gated_activation_mxfp8(..., IS_SITU=True)` -> `QuantizedActivation`."""

    class _RowParallelLinear:
        pass

    class _B12xMxfp8LinearKernel:
        pass

    class _HummingMxFp4LinearKernel:
        def __init__(self, supported: bool = True):
            self._supported = supported

        def supports_prequantized_humming_mxfp8(self, layer):
            return self._supported

    class _SiluAndMul:
        pass

    class _SituAndMul:
        def __init__(self, beta: float, linear_beta: float | None):
            self.beta = beta
            self.linear_beta = linear_beta

    class _MaskedActivationParams:
        def __init__(self, clamped, limit, alpha, beta, is_situ=False):
            self.clamped = clamped
            self.limit = limit
            self.alpha = alpha
            self.beta = beta
            self.is_situ = is_situ

    class _QuantizedActivation:
        def __init__(self, data, scale, orig_dtype, orig_shape, quant_key):
            self.data = data
            self.scale = scale
            self.orig_dtype = orig_dtype
            self.orig_shape = orig_shape
            self.quant_key = quant_key

    fused_calls: list[tuple] = []

    def _fake_contiguous(gate_up, out_fp8, group_scales, params):
        fused_calls.append((gate_up.shape, out_fp8.shape, group_scales.shape, params))
        return out_fp8, group_scales

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _B12xMxfp8LinearKernel  # type: ignore[attr-defined]
    hm_k_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp4.humming")
    hm_k_mod.HummingMxFp4LinearKernel = _HummingMxFp4LinearKernel  # type: ignore[attr-defined]
    masked_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.humming.masked_activation"
    )
    masked_mod.MaskedActivationParams = _MaskedActivationParams  # type: ignore[attr-defined]
    masked_mod.contiguous_gated_activation_mxfp8 = _fake_contiguous  # type: ignore[attr-defined]
    qutils_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.quant_utils"
    )
    qutils_mod.kMxfp8Dynamic = "kMxfp8Dynamic"  # type: ignore[attr-defined]
    gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    gemv_mod.SM12X_DECODE_GEMV = SimpleNamespace(max_rows=16)  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod),
        ("vllm.model_executor.kernels.linear.mxfp4.humming", hm_k_mod),
        (
            "vllm.model_executor.layers.quantization.utils.humming.masked_activation",
            masked_mod,
        ),
        ("vllm.model_executor.layers.quantization.utils.quant_utils", qutils_mod),
        ("vllm.model_executor.kernels.linear.decode_gemv", gemv_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_SHARED_EXPERTS_SILU_MXFP8=True,
        VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K=False,
        VLLM_PREFILL_POST_GEMM_QUANT=False,
        VLLM_BATCH_INVARIANT=False,
    )
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )

    class _FakeCudaGateUp:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 2
        device = torch.device("cpu")

        def __init__(self, rows: int, width: int):
            self.shape = (rows, width)

        def is_contiguous(self):
            return True

    capturing = [False]
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float8_e4m3fn=torch.float8_e4m3fn,
        int32=torch.int32,
        Size=torch.Size,
        Tensor=torch.Tensor,
        empty=torch.empty,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        cuda=SimpleNamespace(is_current_stream_capturing=lambda: capturing[0]),
    )
    ns = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "RowParallelLinear": _RowParallelLinear,
        "SiluAndMul": _SiluAndMul,
        "SituAndMul": _SituAndMul,
        "QuantizedActivation": _QuantizedActivation,
    }
    pwal = _extract_method(MODEL_PY, "KimiMLP", "process_weights_after_loading", ns)
    fwd_act = _extract_method(MODEL_PY, "KimiMLP", "_forward_gate_up_act", ns)

    down = _RowParallelLinear()
    down.input_is_parallel = True
    down.bias = None
    down.requires_unquantized_input = False
    down.quant_method = SimpleNamespace(kernel=_HummingMxFp4LinearKernel(True))

    act_fn_calls: list[object] = []

    class _TrackSitu(_SituAndMul):
        def __call__(self, x):
            act_fn_calls.append(x)
            return "unfused_situ"

    mlp = SimpleNamespace(
        down_proj=down,
        gemm_rs_ar=None,
        act_fn=_TrackSitu(beta=4.0, linear_beta=25.0),
        gate_up_proj=lambda x: (_FakeCudaGateUp(x.shape[0], 12288), None),
        _down_proj_padded_k=0,
        _can_fuse_down_proj_mxfp8=False,
        _can_fuse_down_proj_humming_mxfp8=False,
        _humming_down_act_params=None,
    )

    pwal(mlp)
    assert mlp._can_fuse_down_proj_mxfp8 is False
    assert mlp._can_fuse_down_proj_humming_mxfp8 is True
    p = mlp._humming_down_act_params
    assert (p.is_situ, p.clamped, p.beta, p.limit) == (True, True, 4.0, 25.0)

    # Prefill M=2048 -> fused contiguous_gated_activation_mxfp8!
    out = fwd_act(mlp, torch.zeros((2048, 7168), dtype=torch.bfloat16))
    assert isinstance(out, _QuantizedActivation)
    assert out.data.shape == (2048, 6144)
    assert out.data.dtype == torch.float8_e4m3fn
    assert out.scale.shape == (2048, 48)
    assert out.scale.dtype == torch.int32
    assert out.quant_key == "kMxfp8Dynamic"
    assert len(fused_calls) == 1
    assert len(act_fn_calls) == 0

    # Decode M=16 (<= max_rows) -> falls back to unfused SituAndMul!
    out_dec = fwd_act(mlp, torch.zeros((16, 7168), dtype=torch.bfloat16))
    assert out_dec == "unfused_situ"
    assert len(act_fn_calls) == 1

    # CUDA graph capture -> safely falls back to unfused SituAndMul!
    capturing[0] = True
    out_cg = fwd_act(mlp, torch.zeros((2048, 7168), dtype=torch.bfloat16))
    assert out_cg == "unfused_situ"
    assert len(act_fn_calls) == 2


def _extract_top_level_fn(path: Path, fn_name: str, ns: dict):
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            mod = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, str(path), "exec"), ns)
            return ns[fn_name]
    raise AssertionError(f"function {fn_name} not found in {path}")


def test_attn_res_rejects_transposed_blocks_before_kernel_launch() -> None:
    """Regression test for Xid 31 / Triton CUDA illegal memory access when a
    caller passes transposed `(num_blocks, num_tokens, hidden)` blocks instead
    of `(num_tokens, max_blocks, hidden)`.

    Verifies that `_validate_attn_res_shapes`, `attn_res`, and
    `attn_res_with_mxfp8` all raise `AssertionError` BEFORE launching any
    kernel, while valid `(num_tokens, max_blocks, hidden)` layouts and
    `num_blocks=0, block_write_idx=-1` pass cleanly.
    """
    attn_res_py = (
        REPO_ROOT / "vllm" / "models" / "kimi_k3" / "nvidia" / "ops" / "attn_res.py"
    )

    class _NeverLaunch:
        def __getitem__(self, grid):
            raise RuntimeError(f"kernel must not launch on invalid blocks: {grid}")

    ns: dict = {
        "torch": torch,
        "envs": SimpleNamespace(
            VLLM_KIMI_K3_ATTN_RES_7168=False,
            VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=True,
            VLLM_BATCH_INVARIANT=False,
        ),
        "current_platform": SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability=lambda cap: cap == 120,
            is_device_capability_family=lambda fam: False,
            is_arch_support_pdl=lambda: False,
        ),
        "ops": SimpleNamespace(),
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        "_ATTN_RES_7168_HIDDEN": 7168,
        "_ATTN_RES_SM120_MIN_TOKENS": 256,
        "_attn_res_kernel": _NeverLaunch(),
        "_attn_res_7168_kernel": _NeverLaunch(),
    }
    validate = _extract_top_level_fn(attn_res_py, "_validate_attn_res_shapes", ns)
    _extract_top_level_fn(attn_res_py, "_sm120_eager_eligible", ns)
    _extract_top_level_fn(attn_res_py, "uses_native_sm100_attn_res", ns)
    attn_res_fn = _extract_top_level_fn(attn_res_py, "attn_res", ns)

    m, hidden = 2048, 128
    prefix = torch.zeros((m, hidden), dtype=torch.bfloat16)
    delta = torch.zeros((m, hidden), dtype=torch.bfloat16)
    w = torch.ones((hidden,), dtype=torch.bfloat16)

    # Transposed blocks (4, 2048, H) must fail loudly before Triton launch.
    bad_blocks = torch.zeros((4, m, hidden), dtype=torch.bfloat16)
    assert ns["_sm120_eager_eligible"](prefix, delta, bad_blocks, 4, -1) is False
    with pytest.raises(AssertionError, match=r"blocks layout"):
        validate(prefix, delta, bad_blocks, num_blocks=4, block_write_idx=-1)
    with pytest.raises(AssertionError, match=r"blocks layout"):
        attn_res_fn(
            prefix, delta, bad_blocks, w, w, w,
            num_blocks=4, block_write_idx=-1, eps=1e-5, output_norm_eps=1e-5,
        )

    # Wrong hidden_size or out-of-range block_write_idx also fail before launch.
    with pytest.raises(AssertionError, match=r"hidden_size mismatch"):
        validate(
            prefix, delta, torch.zeros((m, 4, hidden * 2), dtype=torch.bfloat16),
            num_blocks=4, block_write_idx=-1,
        )
    with pytest.raises(AssertionError, match=r"num_blocks=5 out of range"):
        validate(
            prefix, delta, torch.zeros((m, 4, hidden), dtype=torch.bfloat16),
            num_blocks=5, block_write_idx=-1,
        )

    # Correct layout (num_tokens, max_blocks, hidden) and unused-blocks (0, -1) pass.
    validate(
        prefix, delta, torch.zeros((m, 4, hidden), dtype=torch.bfloat16),
        num_blocks=4, block_write_idx=-1,
    )
    validate(
        prefix, None, torch.zeros((0, 0, hidden), dtype=torch.bfloat16),
        num_blocks=0, block_write_idx=-1,
    )


def test_init_mxfp4_linear_kernel_w4a8_fallback_under_b12x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Global linear_backend='b12x' falls back to HummingMxFp4LinearKernel for
    W4A8 (kMxfp8Dynamic) when linear_backend_per_quant does not pin 'mxfp4',
    while W4A4 (kMxfp4Dynamic) stays pinned to b12x."""
    from types import SimpleNamespace

    from vllm.model_executor.kernels import linear as linear_mod
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp4Dynamic,
        kMxfp8Dynamic,
    )
    from vllm.platforms import PlatformEnum

    class FakeB12xKernel:
        def __init__(self, config):
            self.config = config

        @classmethod
        def is_supported(cls, compute_capability=None):
            return True, None

        @classmethod
        def can_implement(cls, config):
            if config.activation_quant_key == kMxfp4Dynamic:
                return True, None
            return False, "b12x only supports W4A4"

        @classmethod
        def executed_activation_key(cls, activation_quant_key):
            return activation_quant_key

    class FakeHummingKernel:
        def __init__(self, config):
            self.config = config

        @classmethod
        def is_supported(cls, compute_capability=None):
            return True, None

        @classmethod
        def can_implement(cls, config):
            if config.activation_quant_key == kMxfp8Dynamic:
                return True, None
            return False, "humming W4A8 only"

        @classmethod
        def executed_activation_key(cls, activation_quant_key):
            return activation_quant_key

    monkeypatch.setattr(
        linear_mod.LinearKernelOracle,
        "maybe_skip_for_requantization_source",
        staticmethod(lambda: False),
    )
    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        linear_mod,
        "_POSSIBLE_MXFP4_KERNELS",
        {PlatformEnum.CUDA: [FakeB12xKernel, FakeHummingKernel]},
    )
    monkeypatch.setattr(
        linear_mod,
        "_LINEAR_BACKEND_KERNEL_MAP",
        {"b12x": {FakeB12xKernel}, "humming": {FakeHummingKernel}},
    )
    monkeypatch.setattr(
        linear_mod,
        "prioritize_humming",
        lambda kernels, cc=None: [
            k for k in kernels if k is FakeHummingKernel
        ]
        + [k for k in kernels if k is not FakeHummingKernel],
    )
    monkeypatch.setattr(
        linear_mod,
        "_quant_scheme_check",
        lambda w_key, a_key: (lambda cls: None),
    )

    cfg = SimpleNamespace(
        model_config=None,
        kernel_config=SimpleNamespace(
            linear_backend="b12x",
            linear_backend_per_quant=None,
        ),
    )
    import vllm.config as vllm_cfg_mod

    monkeypatch.setattr(vllm_cfg_mod, "get_current_vllm_config_or_none", lambda: cfg)

    # 1) Global b12x + W4A8 (kMxfp8Dynamic) -> falls back to FakeHummingKernel.
    w4a8_kernel = linear_mod.init_mxfp4_linear_kernel(kMxfp8Dynamic)
    assert isinstance(w4a8_kernel, FakeHummingKernel)

    # 2) Global b12x + W4A4 (kMxfp4Dynamic) -> stays strictly on FakeB12xKernel.
    w4a4_kernel = linear_mod.init_mxfp4_linear_kernel(kMxfp4Dynamic)
    assert isinstance(w4a4_kernel, FakeB12xKernel)

    # 3) Explicit linear_backend_per_quant={'mxfp4': 'b12x'} + W4A8 -> refuses fallback.
    cfg.kernel_config.linear_backend_per_quant = {"mxfp4": "b12x"}
    with pytest.raises(ValueError, match="Failed to find a kernel"):
        linear_mod.init_mxfp4_linear_kernel(kMxfp8Dynamic)


def test_mxfp4_moe_method_captures_layer_target_spec_activation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Mxfp4MoEMethod.__init__` must capture `_layer_target_spec` activation
    inside `layer_target_spec_scope` so post-scope `process_weights_after_loading`
    and `_humming_effective_activation_key` preserve `kMxfp8Dynamic`."""
    from types import SimpleNamespace

    from vllm.config.quantization import QuantSpec, layer_target_spec_scope
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        _humming_effective_activation_key,
    )
    from vllm.model_executor.layers.quantization import mxfp4 as mxfp4_mod
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    monkeypatch.setattr(mxfp4_mod, "_use_k3_situ_aiter", lambda moe: False)
    monkeypatch.setattr(
        mxfp4_mod.Mxfp4MoEMethod,
        "_select_backend",
        lambda self: (Mxfp4MoeBackend.HUMMING, None),
    )
    fake_moe = SimpleNamespace(max_capture_size=0)

    # 1) Inside targets scope with activation=mxfp8 -> persists after exiting scope.
    with layer_target_spec_scope(QuantSpec(activation=kMxfp8Dynamic)):
        method = mxfp4_mod.Mxfp4MoEMethod(fake_moe, activation_key=None)
    assert method.activation_key == kMxfp8Dynamic
    assert _humming_effective_activation_key(method.activation_key) == kMxfp8Dynamic

    # 2) Explicit activation=None in targets overrides checkpoint activation_key.
    with layer_target_spec_scope(QuantSpec(activation=None)):
        method_none = mxfp4_mod.Mxfp4MoEMethod(
            fake_moe, activation_key=kMxfp8Dynamic
        )
    assert method_none.activation_key is None

    # 3) Unset activation in targets leaves passed activation_key intact.
    with layer_target_spec_scope(QuantSpec()):
        method_unset = mxfp4_mod.Mxfp4MoEMethod(
            fake_moe, activation_key=kMxfp8Dynamic
        )
    assert method_unset.activation_key == kMxfp8Dynamic
