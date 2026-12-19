# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for Humming fused W13 SiTU+MXFP8 gating & config."""

from __future__ import annotations

import ast
import dataclasses
import enum
import struct
import sys
import types
from pathlib import Path
from typing import Any, NamedTuple

import pytest

_VLLM_ROOT = Path(__file__).resolve().parents[3]


def _f32_bits(value: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(value)))[0])


class _FakeActivation(enum.Enum):
    SILU = "silu"
    SITU = "situ"

    @property
    def is_gated(self) -> bool:
        return True


class _FakeMaskedParams(NamedTuple):
    clamped: bool
    limit: float
    alpha: float
    beta: float
    is_situ: bool = False


@dataclasses.dataclass(frozen=True)
class _FakeApplyMoEActivationConfig:
    clamp_limit: float | None = None
    alpha: float = 1.0
    beta: float = 0.0
    activation_situ_beta: float | None = None
    activation_situ_linear_beta: float | None = None

    @classmethod
    def from_configs(
        cls, moe_config: Any, quant_config: Any
    ) -> _FakeApplyMoEActivationConfig:
        return cls(
            clamp_limit=getattr(quant_config, "gemm1_clamp_limit", None)
            or getattr(moe_config, "swiglu_limit", None),
            alpha=getattr(moe_config, "swiglu_alpha", None) or 1.0,
            beta=getattr(moe_config, "swiglu_beta", None) or 0.0,
            activation_situ_beta=getattr(moe_config, "activation_situ_beta", None),
            activation_situ_linear_beta=getattr(
                moe_config, "activation_situ_linear_beta", None
            ),
        )


def _fake_masked_activation_params(
    activation: _FakeActivation, config: _FakeApplyMoEActivationConfig | None
) -> _FakeMaskedParams | None:
    config = config or _FakeApplyMoEActivationConfig()
    if activation == _FakeActivation.SILU:
        if config.clamp_limit is None:
            return _FakeMaskedParams(False, 0.0, 1.0, 0.0, False)
        return _FakeMaskedParams(True, float(config.clamp_limit), 1.0, 0.0, False)
    if (
        activation == _FakeActivation.SITU
        and config.activation_situ_beta is not None
        and float(config.activation_situ_beta) > 0.0
    ):
        linear_beta = config.activation_situ_linear_beta
        clamped = linear_beta is not None and float(linear_beta) > 0.0
        return _FakeMaskedParams(
            clamped=clamped,
            limit=float(linear_beta) if clamped else 0.0,
            alpha=0.0,
            beta=float(config.activation_situ_beta),
            is_situ=True,
        )
    return None


@dataclasses.dataclass(kw_only=True)
class _UnpatchedComputeConfig:
    epilogue_fused_silu_mxfp8: bool = False


@dataclasses.dataclass(kw_only=True)
class _PatchedComputeConfig:
    epilogue_fused_silu_mxfp8: bool = False
    epilogue_silu_is_situ: bool = False


def _install_fake_modules(
    monkeypatch, compute_config_cls: type
) -> types.SimpleNamespace:
    fake_dtypes = types.SimpleNamespace(
        float4e2m1="float4e2m1",
        float8e8m0="float8e8m0",
        float8e4m3="float8e4m3",
    )

    class _FakeInputQuantizationMode(enum.Enum):
        DynamicGroup = "dynamic_group"

    class _FakeWeightScaleType(enum.Enum):
        GROUP = "group"

    class _FakeWeightScale2Type(enum.Enum):
        NONE = "none"

    class _FakeGemmType(enum.Enum):
        INDEXED = "indexed"
        GROUPED_CONTIGUOUS = "grouped_contiguous"

    hm_mod = types.ModuleType("vllm.utils.humming")
    hm_mod.ComputeConfig = compute_config_cls  # type: ignore[attr-defined]
    hm_mod.InputQuantizationMode = _FakeInputQuantizationMode  # type: ignore[attr-defined]
    hm_mod.WeightScaleType = _FakeWeightScaleType  # type: ignore[attr-defined]
    hm_mod.WeightScale2Type = _FakeWeightScale2Type  # type: ignore[attr-defined]
    hm_mod.GemmType = _FakeGemmType  # type: ignore[attr-defined]
    hm_mod.dtypes = fake_dtypes  # type: ignore[attr-defined]

    act_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.activation")
    act_mod.ApplyMoEActivationConfig = _FakeApplyMoEActivationConfig  # type: ignore[attr-defined]

    masked_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.humming.masked_activation"
    )
    masked_mod.masked_activation_params = _fake_masked_activation_params  # type: ignore[attr-defined]
    masked_mod.masked_mxfp8_supported = lambda w2_cfg, dim: True  # type: ignore[attr-defined]

    for name, mod in (
        ("vllm.utils.humming", hm_mod),
        ("vllm.model_executor.layers.fused_moe.activation", act_mod),
        (
            "vllm.model_executor.layers.quantization.utils.humming.masked_activation",
            masked_mod,
        ),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return types.SimpleNamespace(
        hm=hm_mod,
        dtypes=fake_dtypes,
        InputQuantizationMode=_FakeInputQuantizationMode,
        WeightScaleType=_FakeWeightScaleType,
        WeightScale2Type=_FakeWeightScale2Type,
        GemmType=_FakeGemmType,
    )


def _extract_should_pair_fn(envs_ns: Any):
    src_path = (
        _VLLM_ROOT / "vllm/model_executor/layers/quantization/utils/humming/moe.py"
    )
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_should_pair_interleave_humming_w13"
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    fake_platform = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
    )
    ns: dict[str, Any] = {
        "envs": envs_ns,
        "current_platform": fake_platform,
        "Any": Any,
    }
    exec(compile(snippet, str(src_path), "exec"), ns)
    return ns["_should_pair_interleave_humming_w13"]


def _extract_init_fused_w13_fn(envs_ns: Any, hm_mod: Any):
    src_path = (
        _VLLM_ROOT / "vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py"
    )
    src = src_path.read_text()
    tree = ast.parse(src, filename=str(src_path))
    fn_node = next(
        n
        for cls in tree.body
        if isinstance(cls, ast.ClassDef)
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_init_w13_fused_silu_mxfp8"
    )
    snippet = ast.get_source_segment(src, fn_node)
    assert snippet is not None
    # Dedent method body so it can be compiled standalone.
    lines = snippet.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    dedented = "\n".join(line[indent:] for line in lines)
    logs: list[str] = []

    class _FakeLogger:
        def info_once(self, msg: str, *args: Any) -> None:
            logs.append(msg % args if args else msg)

    ns: dict[str, Any] = {
        "envs": envs_ns,
        "_hm": hm_mod,
        "ApplyMoEActivationConfig": _FakeApplyMoEActivationConfig,
        "_float_to_u32_bits": _f32_bits,
        "logger": _FakeLogger(),
        "FusedMoEConfig": Any,
        "Any": Any,
    }
    exec(compile(dedented, str(src_path), "exec"), ns)
    return ns["_init_w13_fused_silu_mxfp8"], logs


def test_humming_utils_exports_compute_config():
    path = _VLLM_ROOT / "vllm/utils/humming.py"
    src = path.read_text()
    assert '"ComputeConfig": "humming.config:ComputeConfig"' in src
    assert "from humming.config import ComputeConfig as ComputeConfig" in src


@pytest.mark.parametrize(
    "activation,situ_beta,situ_linear_beta,compute_cls,expected",
    [
        # Patched Humming supports clamped K3.1 SiTU and unclamped SiTU.
        (_FakeActivation.SITU, 4.0, 25.0, _PatchedComputeConfig, True),
        (_FakeActivation.SITU, 6.0, None, _PatchedComputeConfig, True),
        # Unpatched Humming cleanly refuses SiTU (falls back to unfused path).
        (_FakeActivation.SITU, 4.0, 25.0, _UnpatchedComputeConfig, False),
        # Invalid/missing situ_beta rejected even with patched Humming.
        (_FakeActivation.SITU, None, 25.0, _PatchedComputeConfig, False),
        (_FakeActivation.SITU, 0.0, 25.0, _PatchedComputeConfig, False),
        # Non-SITU SiLU remains unaffected on both unpatched and patched Humming.
        (_FakeActivation.SILU, None, None, _UnpatchedComputeConfig, True),
        (_FakeActivation.SILU, None, None, _PatchedComputeConfig, True),
    ],
)
def test_should_pair_interleave_humming_w13_situ_gating(
    monkeypatch, activation, situ_beta, situ_linear_beta, compute_cls, expected
):
    fakes = _install_fake_modules(monkeypatch, compute_cls)
    envs_ns = types.SimpleNamespace(
        VLLM_HUMMING_FUSED_W13_SILU_MXFP8=True,
        VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8=False,
        VLLM_HUMMING_USE_F16_ACCUM=False,
    )
    fn = _extract_should_pair_fn(envs_ns)

    moe_config = types.SimpleNamespace(
        activation=activation,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=situ_beta,
        activation_situ_linear_beta=situ_linear_beta,
    )
    layer = types.SimpleNamespace(moe_config=moe_config)
    weight_schema = types.SimpleNamespace(
        has_zero_point=False,
        hadamard_block_size=0,
        b_dtype=fakes.dtypes.float4e2m1,
        bs_dtype=fakes.dtypes.float8e8m0,
        weight_scale_group_size=32,
        weight_scale_type=fakes.WeightScaleType.GROUP,
        weight_scale_2_type=fakes.WeightScale2Type.NONE,
    )
    input_schema = types.SimpleNamespace(
        input_quant_mode=fakes.InputQuantizationMode.DynamicGroup,
        a_dtype=fakes.dtypes.float8e4m3,
        input_scale_dtype=fakes.dtypes.float8e8m0,
        input_scale_group_size=32,
        static_tensor_scale_name=None,
    )
    assert fn(layer, "w13", 6144, weight_schema, input_schema, False) is expected


def _make_fake_expert_holder(gemm_type: Any, ep_size: int = 48):
    w13_cfg = types.SimpleNamespace(
        shape_n=6144,
        pad_shape_n=0,
        has_bias=False,
        has_zero_point=False,
        has_channel_weight_scale=False,
    )
    w2_cfg = types.SimpleNamespace(shape_k=3072, pad_shape_k=0)

    class _Holder:
        def __init__(self) -> None:
            self.humming_configs = {"w13": w13_cfg, "w2": w2_cfg}
            self._ep_size = ep_size
            self._w13_fused_silu_mxfp8 = False
            self._w13_fused_epilogue_fields: dict[str, Any] = {}

        def humming_gemm_type(self) -> Any:
            return gemm_type

    return _Holder()


def test_init_w13_fused_silu_mxfp8_situ_fields_and_fallback(monkeypatch):
    envs_ns = types.SimpleNamespace(
        VLLM_HUMMING_USE_F16_ACCUM=False,
        VLLM_HUMMING_FUSED_W13_SILU_MXFP8=True,
        VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8=False,
        VLLM_HUMMING_FUSED_W13_AUTO_GATE=False,
        VLLM_HUMMING_FUSED_W13_SILU_MXFP8_MAX_M=288,
        VLLM_HUMMING_FUSED_W13_ROUND_BF16=True,
    )
    quant_cfg = types.SimpleNamespace(
        w13_paired_gate_up=True,
        w2_hadamard_block_size=1,
        w2_input_scale=None,
    )

    # 1) Patched Humming + K3.1 clamped SiTU (beta=4.0, linear_beta=25.0)
    fakes = _install_fake_modules(monkeypatch, _PatchedComputeConfig)
    init_fn, logs = _extract_init_fused_w13_fn(envs_ns, fakes.hm)
    holder = _make_fake_expert_holder(fakes.GemmType.GROUPED_CONTIGUOUS)
    moe_cfg = types.SimpleNamespace(
        activation=_FakeActivation.SITU,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    init_fn(holder, moe_cfg, quant_cfg)
    assert holder._w13_fused_silu_mxfp8 is True
    assert holder._w13_fused_can_bypass is False
    assert holder._w13_fused_epilogue_fields == {
        "epilogue_fused_silu_mxfp8": True,
        "epilogue_silu_clamped": True,
        "epilogue_silu_limit_bits": _f32_bits(25.0),
        "epilogue_silu_alpha_bits": _f32_bits(0.0),
        "epilogue_silu_beta_bits": _f32_bits(4.0),
        "epilogue_silu_round_bf16": True,
        "epilogue_silu_is_situ": True,
    }
    assert logs and "SiTU" in logs[-1]

    # 2) Patched Humming + unclamped SiTU (beta=6.0, linear_beta=None)
    holder_unclamped = _make_fake_expert_holder(fakes.GemmType.GROUPED_CONTIGUOUS)
    moe_cfg_unclamped = types.SimpleNamespace(
        activation=_FakeActivation.SITU,
        activation_situ_beta=6.0,
        activation_situ_linear_beta=None,
    )
    init_fn(holder_unclamped, moe_cfg_unclamped, quant_cfg)
    assert holder_unclamped._w13_fused_epilogue_fields["epilogue_silu_is_situ"] is True
    assert holder_unclamped._w13_fused_epilogue_fields["epilogue_silu_clamped"] is False
    assert holder_unclamped._w13_fused_epilogue_fields["epilogue_silu_limit_bits"] == 0
    assert holder_unclamped._w13_fused_epilogue_fields["epilogue_silu_beta_bits"] == (
        _f32_bits(6.0)
    )

    # 3) Non-SITU SiLU omits epilogue_silu_is_situ (zero cache churn / unpatched safe)
    holder_silu = _make_fake_expert_holder(fakes.GemmType.GROUPED_CONTIGUOUS)
    moe_cfg_silu = types.SimpleNamespace(activation=_FakeActivation.SILU)
    init_fn(holder_silu, moe_cfg_silu, quant_cfg)
    assert "epilogue_silu_is_situ" not in holder_silu._w13_fused_epilogue_fields

    # 4) Unpatched Humming + SiTU raises if weights were paired at load time
    fakes_old = _install_fake_modules(monkeypatch, _UnpatchedComputeConfig)
    init_fn_old, _ = _extract_init_fused_w13_fn(envs_ns, fakes_old.hm)
    holder_old = _make_fake_expert_holder(fakes_old.GemmType.GROUPED_CONTIGUOUS)
    with pytest.raises(RuntimeError, match="preconditions were not met"):
        init_fn_old(holder_old, moe_cfg, quant_cfg)
    # Unpatched Humming + non-SITU SiLU still succeeds
    holder_old_silu = _make_fake_expert_holder(fakes_old.GemmType.GROUPED_CONTIGUOUS)
    init_fn_old(holder_old_silu, moe_cfg_silu, quant_cfg)
    assert holder_old_silu._w13_fused_silu_mxfp8 is True
    assert "epilogue_silu_is_situ" not in holder_old_silu._w13_fused_epilogue_fields
