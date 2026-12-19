# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/mock unit tests for Item 1 (Humming input processing & MXFP8 handoff)."""

from __future__ import annotations

from contextlib import nullcontext
from enum import Enum
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    BatchedHummingGroupedExperts,
    HummingGroupedExperts,
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.humming.indexed_activation_quant import (  # noqa: E501
    IndexedActivationQuantPlan,
    resolve_indexed_activation_quant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic


class _FakeGemmType(Enum):
    INDEXED = "indexed"
    GROUPED_CONTIGUOUS = "grouped_contiguous"
    GROUPED_MASKED = "grouped_masked"


class _FakeQuantMode(Enum):
    Disabled = "none"
    DynamicGroup = "dynamic_group"
    DynamicToken = "dynamic_token"

    @property
    def should_quantize(self) -> bool:
        return self is not _FakeQuantMode.Disabled

    @property
    def has_group_scale(self) -> bool:
        return self is _FakeQuantMode.DynamicGroup

    @property
    def has_secondary_scale(self) -> bool:
        return False


class _FakeDtype:
    def __init__(self, name: str, num_bits: int):
        self.name = name
        self.num_bits = num_bits

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FakeDtype) and self.name == other.name


_FAKE_DTYPES = SimpleNamespace(
    float16=_FakeDtype("fp16", 16),
    bfloat16=_FakeDtype("bf16", 16),
    float32=_FakeDtype("fp32", 32),
    float8e3m4=_FakeDtype("fp8e3m4", 8),
    float8e4m3=_FakeDtype("fp8e4m3", 8),
    float8e5m2=_FakeDtype("fp8e5m2", 8),
    float8e8m0=_FakeDtype("fp8e8m0", 8),
    int8=_FakeDtype("i8", 8),
    int4=_FakeDtype("i4", 4),
    float4e0m3=_FakeDtype("fp4e0m3", 4),
    float4e2m1=_FakeDtype("fp4e2m1", 4),
)


def _install_fake_humming(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.utils.humming as humming_utils

    monkeypatch.setitem(humming_utils.__dict__, "GemmType", _FakeGemmType)
    monkeypatch.setitem(humming_utils.__dict__, "InputQuantizationMode", _FakeQuantMode)
    monkeypatch.setitem(humming_utils.__dict__, "dtypes", _FAKE_DTYPES)


def _make_experts(
    cls,
    *,
    w13_mode: _FakeQuantMode = _FakeQuantMode.DynamicGroup,
    w2_mode: _FakeQuantMode = _FakeQuantMode.DynamicGroup,
    hidden_dim: int = 5120,
    intermediate_dim: int = 288,
    num_experts: int = 8,
):
    obj = object.__new__(cls)
    obj.num_experts = num_experts
    obj.global_num_experts = num_experts
    obj.max_num_tokens = 4 if cls is BatchedHummingGroupedExperts else None
    obj.num_dispatchers = 1 if cls is BatchedHummingGroupedExperts else None
    obj.use_pdl = True
    obj.activation_config = ApplyMoEActivationConfig()
    obj.moe_config = SimpleNamespace(in_dtype=torch.bfloat16)
    obj.quant_config = SimpleNamespace(
        w1_input_scale=None,
        w1_input_scale_2=None,
        w2_input_scale=None,
        w2_input_scale_2=None,
        w1_hadamard_block_size=None,
        w2_hadamard_block_size=None,
    )
    w13_a = (
        _FAKE_DTYPES.float8e4m3 if w13_mode.should_quantize else _FAKE_DTYPES.bfloat16
    )
    w2_a = _FAKE_DTYPES.float8e4m3 if w2_mode.should_quantize else _FAKE_DTYPES.bfloat16
    obj.humming_configs = {
        "w13": SimpleNamespace(
            num_experts=num_experts,
            shape_n=2 * intermediate_dim,
            pad_shape_n=0,
            shape_k=hidden_dim,
            pad_shape_k=0,
            a_dtype=w13_a,
            c_dtype=_FAKE_DTYPES.bfloat16,
            as_dtype=_FAKE_DTYPES.float8e8m0,
            input_quant_mode=w13_mode,
            input_scale_group_size=32,
        ),
        "w2": SimpleNamespace(
            num_experts=num_experts,
            shape_n=hidden_dim,
            pad_shape_n=0,
            shape_k=intermediate_dim,
            pad_shape_k=0,
            a_dtype=w2_a,
            c_dtype=_FAKE_DTYPES.bfloat16,
            as_dtype=_FAKE_DTYPES.float8e8m0,
            input_quant_mode=w2_mode,
            input_scale_group_size=32,
        ),
    }
    return obj


@pytest.mark.parametrize(
    "experts_cls",
    [HummingIndexedExperts, HummingGroupedExperts, BatchedHummingGroupedExperts],
)
def test_workspace_backed_group_scales_layout_and_non_aliasing(
    monkeypatch: pytest.MonkeyPatch, experts_cls
) -> None:
    """w13/w2 group_scales live in the same workspace as their quantized input
    with 16-byte alignment and zero byte overlap."""
    _install_fake_humming(monkeypatch)
    experts = _make_experts(experts_cls, hidden_dim=5120, intermediate_dim=288)
    M, topk = 16, 6
    ws1_shape, ws2_shape, _ = experts._workspace_shapes(M, topk, MoEActivation.SILU)
    ws1 = torch.empty(ws1_shape, dtype=torch.bfloat16)
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16)
    buffers = experts.prepare_buffers(ws1, ws2, M, topk, MoEActivation.SILU)

    expected_w13_rows = (
        8 * 4
        if experts_cls is BatchedHummingGroupedExperts
        else (M if experts_cls is HummingIndexedExperts else M * topk)
    )
    expected_w2_rows = (
        8 * 4 if experts_cls is BatchedHummingGroupedExperts else M * topk
    )
    # K=5120 -> 160 groups -> 40 int32s; I=288 -> 9 groups -> ceil(9/4)=3 int32s.
    assert buffers["w13_group_scales"].shape == (expected_w13_rows, 40)
    assert buffers["w13_group_scales"].dtype == torch.int32
    assert buffers["w2_group_scales"].shape == (expected_w2_rows, 3)
    assert buffers["w2_group_scales"].dtype == torch.int32

    for q_name, s_name, out_name in (
        ("quanted_gate_up_input", "w13_group_scales", "gate_up_output"),
        ("quanted_down_input", "w2_group_scales", "down_output"),
    ):
        q_buf = buffers[q_name]
        s_buf = buffers[s_name]
        o_buf = buffers[out_name]
        # Same backing storage, disjoint byte intervals, 16-byte aligned start.
        assert q_buf.untyped_storage().data_ptr() == s_buf.untyped_storage().data_ptr()
        assert q_buf.untyped_storage().data_ptr() != o_buf.untyped_storage().data_ptr()
        q_end = q_buf.data_ptr() + q_buf.nbytes
        assert s_buf.data_ptr() >= q_end
        assert (s_buf.data_ptr() - q_buf.data_ptr()) % 16 == 0


def test_process_input_fast_skips_noop_and_forwards_workspace_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No-op w13 (`ignore: ['experts']`) skips `may_process_input` entirely;
    quantized calls forward the preallocated workspace `group_scales`."""
    _install_fake_humming(monkeypatch)
    called: list[dict] = []

    def _fake_may_process_input(config, **kwargs):
        called.append(kwargs)
        return kwargs["outputs"], kwargs["group_scales"], kwargs["token_scales"]

    import vllm.utils.humming as humming_utils

    monkeypatch.setitem(
        humming_utils.__dict__, "may_process_input", _fake_may_process_input
    )

    # Disabled w13 (W4A16 ignore=["experts"]): zero calls to may_process_input.
    experts_noop = _make_experts(
        HummingIndexedExperts, w13_mode=_FakeQuantMode.Disabled
    )
    x = torch.randn((8, 5120), dtype=torch.bfloat16)
    out, scale, scale2 = experts_noop.process_input("w13", x, quanted_input=None)
    assert out is x and scale is None and scale2 is None
    assert not called

    # DynamicGroup w13: forwards workspace group_scales without GPU alloc.
    experts_mx = _make_experts(
        HummingIndexedExperts, w13_mode=_FakeQuantMode.DynamicGroup
    )
    q_buf = torch.empty((8, 5120), dtype=torch.float8_e4m3fn)
    s_buf = torch.empty((8, 40), dtype=torch.int32)
    out, scale, scale2 = experts_mx.process_input(
        "w13", x, quanted_input=q_buf, group_scales=s_buf
    )
    assert len(called) == 1
    assert called[0]["group_scales"] is s_buf
    assert out is q_buf and scale is s_buf and scale2 is None


def test_resolve_indexed_activation_quant_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_humming(monkeypatch)
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "indexed_activation_quant.current_platform.is_cuda",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "indexed_activation_quant.current_platform.is_device_capability_family",
        lambda fam: fam == 120,
    )

    mx_cfg = _make_experts(HummingIndexedExperts).humming_configs["w2"]
    plan = resolve_indexed_activation_quant(
        mx_cfg,
        MoEActivation.SILU,
        ApplyMoEActivationConfig(clamp_limit=7.0),
        hadamard_block_size=None,
        scatter_idx=None,
        num_valid_tokens=None,
        hidden_dim=288,
    )
    assert plan == IndexedActivationQuantPlan(
        params=(True, 7.0, 1.0, 0.0), quantize_mxfp8=True
    )

    # W4A16 BF16 mode (`ignore=["experts"]`) resolves with quantize_mxfp8=False.
    bf16_cfg = _make_experts(
        HummingIndexedExperts, w2_mode=_FakeQuantMode.Disabled
    ).humming_configs["w2"]
    plan_bf16 = resolve_indexed_activation_quant(
        bf16_cfg,
        MoEActivation.SILU,
        ApplyMoEActivationConfig(),
        hadamard_block_size=None,
        scatter_idx=None,
        num_valid_tokens=None,
        hidden_dim=288,
    )
    assert plan_bf16 == IndexedActivationQuantPlan(
        params=(False, 0.0, 1.0, 0.0), quantize_mxfp8=False
    )

    assert (
        resolve_indexed_activation_quant(
            mx_cfg,
            MoEActivation.SITU,
            ApplyMoEActivationConfig(activation_situ_beta=1.5),
            hadamard_block_size=None,
            scatter_idx=None,
            num_valid_tokens=None,
            hidden_dim=288,
        )
        is None
    )

    # Disqualified by Hadamard, non-multiple-of-32 width, or a non-SM120 GPU.
    assert (
        resolve_indexed_activation_quant(
            mx_cfg,
            MoEActivation.SILU,
            ApplyMoEActivationConfig(),
            hadamard_block_size=64,
            scatter_idx=None,
            num_valid_tokens=None,
            hidden_dim=288,
        )
        is None
    )
    assert (
        resolve_indexed_activation_quant(
            mx_cfg,
            MoEActivation.SILU,
            ApplyMoEActivationConfig(),
            hadamard_block_size=None,
            scatter_idx=None,
            num_valid_tokens=None,
            hidden_dim=300,
        )
        is None
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "indexed_activation_quant.current_platform.is_device_capability_family",
        lambda fam: fam == 100,
    )
    assert (
        resolve_indexed_activation_quant(
            mx_cfg,
            MoEActivation.SILU,
            ApplyMoEActivationConfig(),
            hadamard_block_size=None,
            scatter_idx=None,
            num_valid_tokens=None,
            hidden_dim=288,
        )
        is None
    )


def test_deepseek_v41_moe_prequantizes_once_above_decode_gemv_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-token-parallel layers quantize `[M, H]` BF16 rows once when M > 24
    for both shared and routed experts while keeping M <= 24 on BF16."""
    from vllm.models.deepseek_v41.nvidia import model

    quant_calls: list[torch.Tensor] = []

    def _fake_quant(x: torch.Tensor):
        quant_calls.append(x)
        return (
            torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
            torch.zeros((x.shape[0], x.shape[1] // 32), dtype=torch.uint8),
        )

    monkeypatch.setattr(model, "quantize_mxfp8_rows", _fake_quant)

    moe = object.__new__(model.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.takes_mxfp8_rows = True
    moe.gate_outside_runner = False
    recorded: list[tuple[object, object, object]] = []

    def _fake_forward_impl(hidden_states, router_logits, shared_input, input_ids):
        recorded.append((hidden_states, router_logits, shared_input))
        return (
            torch.zeros((1, 1)),
            model.UnfinalizedMoEOutput(
                gemm2_permuted=torch.zeros((1, 1)),
                expert_weights=torch.zeros((1, 1)),
                expanded_idx_to_permuted_idx=torch.zeros((1, 1), dtype=torch.int32),
            ),
        )

    moe.experts = SimpleNamespace(
        _forward_impl=_fake_forward_impl,
        do_naive_dispatch_combine=False,
        moe_config=SimpleNamespace(pcp_size=1),
    )

    # M=24 (<= SM12X_DECODE_GEMV.max_rows): stays BF16 so decode_gemv runs.
    x_small = torch.randn((24, 128), dtype=torch.bfloat16)
    moe.forward_unfinalized(x_small, None)
    assert not quant_calls
    assert recorded[-1][0] is x_small and recorded[-1][2] is x_small

    # M=96 (> 24): quantized once; BF16 passed as router_logits for runner gate.
    x_large = torch.randn((96, 128), dtype=torch.bfloat16)
    moe.forward_unfinalized(x_large, None)
    assert len(quant_calls) == 1 and quant_calls[0] is x_large
    hidden_arg, gate_arg, shared_arg = recorded[-1]
    assert isinstance(hidden_arg, QuantizedActivation)
    assert hidden_arg is shared_arg
    assert hidden_arg.quant_key == kMxfp8Dynamic
    assert gate_arg is x_large


def test_moe_runner_gate_reads_bf16_tensor_when_hidden_is_prequantized() -> None:
    """When `MoERunner._forward_impl` owns the gate and receives prequantized
    `QuantizedActivation` rows, `self.gate` runs on the BF16 `router_logits`."""
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    runner = object.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.routed_experts = SimpleNamespace(
        _ensure_moe_quant_config_init=lambda: None,
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(input_quant_key=lambda: kMxfp8Dynamic)
        ),
    )
    runner.routed_input_transform = None
    runner.moe_config = SimpleNamespace(
        dp_size=1, is_sequence_parallel=False, pcp_size=1
    )
    runner._shared_experts = None
    runner._fse_fuse_gate = False
    gate_seen: list[torch.Tensor] = []

    def _gate(inp: torch.Tensor):
        gate_seen.append(inp)
        return torch.ones((inp.shape[0], 4), dtype=torch.float32), None

    runner.gate = _gate
    assert runner.routed_input_quant_key == kMxfp8Dynamic
    runner._sequence_parallel_context = nullcontext  # type: ignore[method-assign]
    runner._maybe_dispatch = lambda h, r: (h, r, None)  # type: ignore[method-assign]
    runner._apply_quant_method = Mock(  # type: ignore[method-assign]
        return_value=(None, torch.zeros((4, 128)))
    )
    runner._maybe_combine = lambda s, h: h  # type: ignore[method-assign]

    bf16_x = torch.randn((4, 128), dtype=torch.bfloat16)
    q_x = QuantizedActivation(
        torch.zeros((4, 128), dtype=torch.float8_e4m3fn),
        torch.zeros((4, 4), dtype=torch.uint8),
        torch.bfloat16,
        (4, 128),
        kMxfp8Dynamic,
    )
    runner._forward_impl(q_x, bf16_x, q_x, None)

    assert len(gate_seen) == 1 and gate_seen[0] is bf16_x
    assert runner._apply_quant_method.call_args.kwargs["hidden_states"] is q_x


def test_humming_indexed_routes_uses_fused_w2_and_workspace_scales(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`HummingIndexedExperts.routes` invokes `indexed_gated_activation_quant`
    with workspace `w2_group_scales` when eligible, and falls back to
    `process_input` off SM120."""
    _install_fake_humming(monkeypatch)
    experts = _make_experts(HummingIndexedExperts, hidden_dim=128, intermediate_dim=64)
    experts.prepare_humming_moe_kwargs = lambda **kw: ({}, {}, None)
    fwd_calls: list[tuple[str, torch.Tensor | None]] = []
    experts.humming_forward = lambda name, **kw: fwd_calls.append(
        (name, kw["input_scale"])
    )
    proc_calls: list[str] = []
    orig_process_input = experts.process_input

    def _spy_process_input(name, **kw):
        proc_calls.append(name)
        if name == "w13":
            return kw["inputs"], kw["input_scale"], None
        return kw["quanted_input"], kw["group_scales"], None

    experts.process_input = _spy_process_input
    del orig_process_input

    fused_calls: list[dict] = []

    def _fake_fused(x, out, topk_ids, plan, *, group_scales=None, expert_map=None):
        fused_calls.append({"out": out, "group_scales": group_scales, "plan": plan})
        return out, group_scales

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "indexed_activation_quant.indexed_gated_activation_quant",
        _fake_fused,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "indexed_activation_quant.current_platform.is_cuda",
        lambda: True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "indexed_activation_quant.current_platform.is_device_capability_family",
        lambda fam: fam == 120,
    )

    M, topk = 4, 2
    ws1_s, ws2_s, _ = experts._workspace_shapes(M, topk, MoEActivation.SILU)
    ws1 = torch.empty(ws1_s, dtype=torch.bfloat16)
    ws2 = torch.empty(ws2_s, dtype=torch.bfloat16)
    a1 = torch.zeros((M, 128), dtype=torch.float8_e4m3fn)
    a1_scale = torch.zeros((M, 4), dtype=torch.uint8)
    topk_ids = torch.zeros((M, topk), dtype=torch.int32)

    out = experts.routes(
        a1,
        torch.empty(0),
        torch.empty(0),
        topk_ids,
        MoEActivation.SILU,
        None,
        a1_scale,
        ws1,
        ws2,
        None,
        False,
    )
    assert out.shape == (M, topk, 128)
    assert len(fused_calls) == 1
    assert fused_calls[0]["group_scales"] is not None
    assert proc_calls == ["w13"]
    assert fwd_calls[1][0] == "w2"
    assert fwd_calls[1][1] is fused_calls[0]["group_scales"]

    # Off SM120 -> falls back cleanly to process_input("w2").
    fused_calls.clear()
    proc_calls.clear()
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.humming."
        "indexed_activation_quant.current_platform.is_device_capability_family",
        lambda fam: fam == 100,
    )
    experts.routes(
        a1,
        torch.empty(0),
        torch.empty(0),
        topk_ids,
        MoEActivation.SILU,
        None,
        a1_scale,
        ws1,
        ws2,
        None,
        False,
    )
    assert not fused_calls
    assert proc_calls == ["w13", "w2"]
