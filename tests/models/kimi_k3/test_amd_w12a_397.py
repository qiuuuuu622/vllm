# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Wave 12A (0rz/vllm#397):
- Live-probed prequantized `bf16_latent_down_mxfp4_quant` (up to M=320) on
  KimiMoE / ROCmLatentMoERunner stock-experts path
- `akr_sampling` widened `top_p_mask` live capability probing (`rows > 64`)
- `akr_draft` spec-ladder max-rows calculation (`CTXPROJ` / `DMLP` at
  `max_num_seqs=128` with batch-size spec ladders) and runtime clamping/chunking.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.config import MoEActivation
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
from vllm.models.kimi_k3.amd import akr_draft, akr_moe, akr_sampling


@pytest.fixture(autouse=True)
def _cpu_only_rocm_import_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow importing `vllm.platforms.rocm` on CPU-only runners where
    `torch.cuda.get_device_properties` fails without a GPU driver."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda *a, **kw: SimpleNamespace(gcnArchName=""),
        )


class _FakeRoutes:
    def __init__(self, hosts: dict[tuple[Any, ...], Any]) -> None:
        self._hosts = hosts

    def host(self, key: tuple[Any, ...]) -> Any:
        if key not in self._hosts:
            raise KeyError(key)
        return self._hosts[key]


# ---------------------------------------------------------------------------
# 1. bf16_latent_down_mxfp4_quant live cap probing & stock-experts dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wrapper_api", ["routes", "routes_pkg", "legacy", "mt_max"])
@pytest.mark.parametrize("kernel_cap", [192, 320])
def test_akr_moe_down_quant_live_cap_introspection(
    monkeypatch: pytest.MonkeyPatch, wrapper_api: str, kernel_cap: int
) -> None:
    assert akr_moe.DOWN_QUANT_MAX_M == 320
    assert akr_moe.STOCK_DOWN_QUANT_MIN_M == 129

    key = (3584, 7168)
    host_mod = (
        SimpleNamespace(MT_MAX=kernel_cap // 16)
        if wrapper_api == "mt_max"
        else SimpleNamespace(MAX_M=kernel_cap)
    )
    if wrapper_api == "routes":
        ld_mod: object = SimpleNamespace(_ROUTES=_FakeRoutes({key: host_mod}))
    elif wrapper_api == "routes_pkg":
        ld_mod = SimpleNamespace(
            _ROUTES=_FakeRoutes({key: SimpleNamespace(host=host_mod)})
        )
    else:
        ld_mod = SimpleNamespace(_shape_host=lambda k: host_mod if k == key else None)

    fake_gemm = SimpleNamespace(latent_down=ld_mod)
    monkeypatch.setattr(akr_moe, "_gemm", lambda: fake_gemm)
    monkeypatch.delenv("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M", raising=False)

    assert akr_moe._down_quant_max_rows() == kernel_cap
    assert akr_moe.down_quant_max_rows() == kernel_cap

    # Env override: 0 disables, smaller value caps, larger value clamps to live cap.
    monkeypatch.setenv("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M", "0")
    assert akr_moe.down_quant_max_rows() == 0
    monkeypatch.setenv("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M", "192")
    assert akr_moe.down_quant_max_rows() == 192
    monkeypatch.setenv("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M", "512")
    assert akr_moe.down_quant_max_rows() == kernel_cap

    # Unknown wrapper or ImportError fails safe to 192 (never 320).
    monkeypatch.delenv("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M", raising=False)
    monkeypatch.setattr(akr_moe, "_gemm", lambda: SimpleNamespace())
    assert akr_moe._down_quant_max_rows() == 192
    assert (
        akr_moe._down_quant_max_rows(
            reason="bf16_latent_down_mxfp4_quant: 320 rows (the kernel takes 1..320)"
        )
        == 320
    )

    def _raise_import_error() -> object:
        raise ImportError("no amd_kernels")

    monkeypatch.setattr(akr_moe, "_gemm", _raise_import_error)
    assert akr_moe._down_quant_max_rows() == 192


def test_aiter_mxfp4_experts_input_quant_key_and_problem_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterMxfp4Experts,
    )
    from vllm.models.kimi_k3.amd.latent_moe_runner import (
        KimiLatentAiterExperts,
        KimiLatentPrepare,
    )

    def _make_experts(
        *,
        cls: type[AiterMxfp4Experts] = AiterMxfp4Experts,
        activation: MoEActivation = MoEActivation.SITU,
        use_mxfp4_w4a4: bool = False,
        use_mxfp4_w4a16: bool = True,
        use_mori: bool = False,
        post_gemm2_hook: object = None,
    ) -> AiterMxfp4Experts:
        inst = object.__new__(cls)
        inst.moe_config = SimpleNamespace(  # type: ignore[assignment]
            activation=activation,
            use_mori_epv1_kernels=use_mori,
            num_local_experts=16,
            intermediate_size_per_partition=256,
        )
        inst.quant_config = SimpleNamespace(  # type: ignore[assignment]
            use_mxfp4_w4a4=use_mxfp4_w4a4,
            use_mxfp4_w4a16=use_mxfp4_w4a16,
        )
        inst.post_gemm2_hook = post_gemm2_hook  # type: ignore[assignment]
        return inst

    monkeypatch.setattr(
        "vllm._aiter_ops.rocm_aiter_ops.get_fused_moe_situv2_activation",
        lambda: "a4w4",
    )
    exp_w4a16 = _make_experts(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True)
    exp_w4a4 = _make_experts(use_mxfp4_w4a4=True, use_mxfp4_w4a16=False)
    exp_latent = _make_experts(cls=KimiLatentAiterExperts)
    assert exp_w4a16.input_quant_key() == kMxfp4Dynamic
    assert exp_w4a4.input_quant_key() == kMxfp4Dynamic
    assert exp_latent.input_quant_key() == kMxfp4Dynamic

    # Non-SITU, MoRI, hook, or non-a4w4 SITUv2 must NOT accept prequant MXFP4.
    assert _make_experts(activation=MoEActivation.SILU).input_quant_key() is None
    assert _make_experts(use_mori=True).input_quant_key() is None
    assert _make_experts(post_gemm2_hook=object()).input_quant_key() is None
    monkeypatch.setattr(
        "vllm._aiter_ops.rocm_aiter_ops.get_fused_moe_situv2_activation",
        lambda: "a8w4",
    )
    assert exp_w4a16.input_quant_key() is None

    # moe_problem_size unpacks fp4x2 width (x2) once, including on latent subclass.
    a1_fp4 = torch.zeros(240, 1792, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    a1_bf16 = torch.zeros(240, 3584, dtype=torch.bfloat16)
    w1 = torch.zeros(16, 512, 1792, dtype=torch.uint8)
    w2 = torch.zeros(16, 3584, 128, dtype=torch.uint8)
    topk_ids = torch.zeros(240, 4, dtype=torch.int32)
    assert exp_w4a16.moe_problem_size(a1_fp4, w1, w2, topk_ids) == (
        16,
        240,
        512,
        3584,
        4,
    )
    assert exp_latent.moe_problem_size(a1_fp4, w1, w2, topk_ids) == (
        16,
        240,
        512,
        3584,
        4,
    )
    assert exp_latent.moe_problem_size(a1_bf16, w1, w2, topk_ids) == (
        16,
        240,
        512,
        3584,
        4,
    )

    # KimiLatentPrepare passes prequantized a1_scale straight through.
    called_transform = False

    def _fail_transform(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal called_transform
        called_transform = True
        raise AssertionError("forward_quantized must not run for prequantized input")

    prep = KimiLatentPrepare(SimpleNamespace(forward_quantized=_fail_transform))  # type: ignore[arg-type]
    assert prep.supports_prequantized_input() is True
    scale = torch.zeros(240, 112, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    out_a1, out_scale, *_ = prep.prepare(
        a1_fp4,
        torch.ones(240, 4, dtype=torch.float32),
        topk_ids,
        16,
        None,
        False,
        SimpleNamespace(),  # type: ignore[arg-type]
        a1_scale=scale,
    )
    assert not called_transform
    assert out_a1 is a1_fp4
    assert out_scale is scale


def _make_fake_stock_down_quant_moe(
    *,
    num_experts: int = 16,
    hidden_size: int = 64,
    latent_size: int = 32,
    topk: int = 4,
    input_quant_key: object = kMxfp4Dynamic,
) -> tuple[SimpleNamespace, Any]:
    from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner

    runner = object.__new__(ROCmLatentMoERunner)
    runner.routed_output_transform = SimpleNamespace(up_proj=None, norm=None)  # type: ignore[assignment]
    runner._tail_shardable = False
    runner._up_proj_preshard = False
    runner._akr_tail = None
    runner._quantized_routed_input = False
    runner.gate = None
    runner.routing_front = None
    runner.apply_router_weight_on_input = False
    runner.moe_config = SimpleNamespace(  # type: ignore[assignment]
        is_lora_enabled=False,
        is_sequence_parallel=False,
        ep_size=1,
        dp_size=1,
        pcp_size=1,
        experts_per_token=topk,
        hidden_dim=latent_size,
        hidden_dim_unpadded=latent_size,
    )
    fake_kernel = SimpleNamespace(input_quant_key=lambda: input_quant_key)
    runner.routed_experts = SimpleNamespace(  # type: ignore[assignment]
        quant_method=SimpleNamespace(
            is_monolithic=False,
            topk_indices_dtype=None,
            moe_kernel=fake_kernel,
        ),
        w13_weight=torch.zeros(4, 4, dtype=torch.uint8),
        w13_weight_scale=torch.zeros(4, 1, dtype=torch.uint8),
        w2_weight=torch.zeros(4, 4, dtype=torch.uint8),
        w2_weight_scale=torch.zeros(4, 1, dtype=torch.uint8),
    )
    runner.routed_input_transform = SimpleNamespace(  # type: ignore[assignment]
        weight=torch.zeros(latent_size, hidden_size, dtype=torch.bfloat16),
        bias=None,
        _token_group=None,
        min_sharded_tokens=8192,
    )
    runner.router = SimpleNamespace(  # type: ignore[assignment]
        eplb_state=None,
        capture_fn=None,
        _routing_replay_out=None,
        num_fused_shared_experts=0,
        scoring_func="sigmoid",
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        masks_padding=False,
    )
    moe = SimpleNamespace(
        experts=runner,
        gate=SimpleNamespace(
            weight=torch.zeros(num_experts, hidden_size, dtype=torch.bfloat16),
            bias=None,
            e_score_correction_bias=torch.zeros(num_experts, dtype=torch.float32),
        ),
        routed_scaling_factor=1.0,
        moe_hidden_size=latent_size,
        _akr_state=None,
        _akr_stock_router=False,
        _akr_stock_down_quant=False,
    )
    return moe, runner


def _make_fake_down_quant_gemm_lib(
    kernel_cap: int,
    calls: list[int],
    *,
    key: tuple[int, int] = (32, 64),
) -> SimpleNamespace:
    host_mod = SimpleNamespace(MAX_M=kernel_cap)
    ld_mod = SimpleNamespace(_shape_host=lambda k: host_mod if k == key else None)

    def _unsupported_reason(
        x: torch.Tensor,
        w: torch.Tensor,
        out: object = None,
        *,
        shuffled: bool = False,
        out_bf16: object = None,
    ) -> str | None:
        m = x.shape[0]
        if not 1 <= m <= kernel_cap:
            return (
                f"bf16_latent_down_mxfp4_quant: {m} rows "
                f"(the kernel takes 1..{kernel_cap})"
            )
        return None

    def _down_quant_call(
        x: torch.Tensor,
        w: torch.Tensor,
        out: object = None,
        *,
        shuffled: bool = False,
        out_bf16: object = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = x.shape[0]
        n = w.shape[0]
        assert 1 <= m <= kernel_cap
        calls.append(m)
        codes = torch.zeros(m, n // 2, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        scales = torch.zeros(m, n // 32, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return codes, scales

    return SimpleNamespace(
        latent_down=ld_mod,
        bf16_latent_down_mxfp4_quant_weight_reason=lambda w, bias=None: None,
        bf16_latent_down_mxfp4_quant_unsupported_reason=_unsupported_reason,
        bf16_latent_down_mxfp4_quant=_down_quant_call,
    )


@pytest.mark.parametrize("kernel_cap", [192, 320])
def test_akr_moe_stock_down_quant_merged_front_and_standalone(
    monkeypatch: pytest.MonkeyPatch, kernel_cap: int
) -> None:
    from vllm.models.kimi_k3.amd.linear import KimiMoE

    dq_calls: list[int] = []
    stock_down_calls: list[int] = []
    merged_calls: list[int] = []
    received_inputs: list[tuple[int, bool]] = []

    key = (32, 64)
    fake_gemm = _make_fake_down_quant_gemm_lib(kernel_cap, dq_calls, key=key)
    moe, runner = _make_fake_stock_down_quant_moe(
        num_experts=16, hidden_size=64, latent_size=32, topk=4
    )

    monkeypatch.delenv("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M", raising=False)
    monkeypatch.setattr(akr_moe, "_gemm", lambda: fake_gemm)
    monkeypatch.setattr(akr_moe.akr_switch, "on", lambda name: name == "DOWN_QUANT")
    monkeypatch.setattr(akr_moe.akr_runtime, "latent_comm", None)

    assert akr_moe.prepare(moe) is False
    assert moe._akr_stock_down_quant is True

    moe.merged_front_weight = torch.zeros(48, 64, dtype=torch.bfloat16)
    moe.shared_experts = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=torch.zeros(16, 64, dtype=torch.bfloat16)),
        act_fn=SimpleNamespace(beta=4.0, linear_beta=25.0),
    )
    moe.gate = lambda x: (torch.zeros(x.shape[0], 16, dtype=torch.float32), None)
    moe.gate.weight = torch.zeros(16, 64, dtype=torch.bfloat16)
    moe.gate.e_score_correction_bias = torch.zeros(16, dtype=torch.float32)

    def _stock_transform(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stock_down_calls.append(x.shape[0])
        return torch.zeros(x.shape[0], 32, dtype=torch.bfloat16), x

    runner.apply_routed_input_transform = _stock_transform  # type: ignore[method-assign]

    def _fake_forward_impl(
        routed_input: torch.Tensor | QuantizedActivation,
        router_logits: torch.Tensor,
        shared_input: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(routed_input, QuantizedActivation):
            assert routed_input.quant_key == kMxfp4Dynamic
            assert routed_input.data.dtype == torch.float4_e2m1fn_x2
            assert routed_input.scale.dtype == torch.float8_e8m0fnu
            assert routed_input.orig_shape == torch.Size(
                (routed_input.data.shape[0], 32)
            )
            m = routed_input.data.shape[0]
            received_inputs.append((m, True))
        else:
            m = routed_input.shape[0]
            received_inputs.append((m, False))
        return (
            torch.zeros(m, 64, dtype=torch.bfloat16),
            torch.zeros(m, 32, dtype=torch.bfloat16),
        )

    runner._forward_impl = _fake_forward_impl  # type: ignore[method-assign]

    fake_epilogue_mod = ModuleType("aiter.ops.triton.moe.moe_situ_epilogue")
    fake_epilogue_mod.moe_situ_epilogue = lambda gemm_out, **kw: (  # type: ignore[attr-defined]
        torch.zeros(gemm_out.shape[0], 8, dtype=torch.bfloat16),
        torch.zeros(gemm_out.shape[0], 16, dtype=torch.float32),
        torch.zeros(gemm_out.shape[0], 32, dtype=torch.bfloat16),
    )
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.moe.moe_situ_epilogue", fake_epilogue_mod
    )

    def _fake_merged_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        merged_calls.append(x.shape[0])
        return torch.zeros(x.shape[0], 48, dtype=torch.float32)

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.merged_front_fp32_gemm",
        _fake_merged_gemm,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM", False
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
        256,
    )

    # 1. M=128 stays BF16 so AITER _f16in inline-quant kernels are preserved.
    KimiMoE._merged_front_core(moe, torch.zeros(128, 64, dtype=torch.bfloat16))  # type: ignore[arg-type]
    assert dq_calls == []
    assert stock_down_calls == [128]
    assert received_inputs == [(128, False)]

    # 2. M=160 (129..192) takes prequantized FP4 on both 192 and 320 caps.
    dq_calls.clear()
    stock_down_calls.clear()
    received_inputs.clear()
    KimiMoE._merged_front_core(moe, torch.zeros(160, 64, dtype=torch.bfloat16))  # type: ignore[arg-type]
    assert dq_calls == [160]
    assert stock_down_calls == []
    assert received_inputs == [(160, True)]

    # 3. M=240 (193..256): prequant FP4 on 320, stock BF16 fallback on 192.
    dq_calls.clear()
    stock_down_calls.clear()
    received_inputs.clear()
    KimiMoE._merged_front_core(moe, torch.zeros(240, 64, dtype=torch.bfloat16))  # type: ignore[arg-type]
    if kernel_cap == 320:
        assert dq_calls == [240]
        assert stock_down_calls == []
        assert received_inputs == [(240, True)]
    else:
        assert dq_calls == []
        assert stock_down_calls == [240]
        assert received_inputs == [(240, False)]

    # 4. M=320 with threshold=256 stays on merged_front; threshold=320 uses prequant.
    dq_calls.clear()
    stock_down_calls.clear()
    merged_calls.clear()
    received_inputs.clear()
    KimiMoE._merged_front_core(moe, torch.zeros(320, 64, dtype=torch.bfloat16))  # type: ignore[arg-type]
    assert dq_calls == []
    assert merged_calls == [320]
    assert received_inputs == [(320, False)]

    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.linear.envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
        320,
    )
    dq_calls.clear()
    stock_down_calls.clear()
    merged_calls.clear()
    received_inputs.clear()
    KimiMoE._merged_front_core(moe, torch.zeros(320, 64, dtype=torch.bfloat16))  # type: ignore[arg-type]
    if kernel_cap == 320:
        assert dq_calls == [320]
        assert stock_down_calls == []
        assert received_inputs == [(320, True)]
    else:
        assert dq_calls == []
        assert stock_down_calls == [320]
        assert received_inputs == [(320, False)]

    # 5. Standalone KimiMoE.forward (merged_front_weight=None): M=320 vs M=321.
    moe.merged_front_weight = None
    runner_seen: list[tuple[int, bool, bool]] = []

    def _fake_runner_call(
        *,
        hidden_states: torch.Tensor | QuantizedActivation,
        router_logits: torch.Tensor,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(hidden_states, QuantizedActivation):
            m = hidden_states.data.shape[0]
            runner_seen.append((m, True, shared_experts_input is not None))
            return torch.zeros(m, 64, dtype=torch.bfloat16)
        m = hidden_states.shape[0]
        runner_seen.append((m, False, shared_experts_input is not None))
        return torch.zeros(m, 64, dtype=torch.bfloat16)

    monkeypatch.setattr(
        type(runner), "__call__", lambda self, **kw: _fake_runner_call(**kw)
    )
    dq_calls.clear()
    for m in (320, 321):
        out = KimiMoE.forward(moe, torch.zeros(m, 64, dtype=torch.bfloat16))  # type: ignore[arg-type]
        assert out.shape == (m, 64)
    if kernel_cap == 320:
        assert dq_calls == [320]
        assert runner_seen == [(320, True, True), (321, False, False)]
    else:
        assert dq_calls == []
        assert runner_seen == [(320, False, False), (321, False, False)]


@pytest.mark.parametrize("kernel_cap", [192, 320])
def test_akr_moe_stock_down_quant_prewarm_and_breakpoints(
    monkeypatch: pytest.MonkeyPatch, kernel_cap: int
) -> None:
    from vllm.models.kimi_k3.amd.linear import KimiMoE

    dq_calls: list[int] = []
    key = (32, 64)
    fake_gemm = _make_fake_down_quant_gemm_lib(kernel_cap, dq_calls, key=key)
    moe, _ = _make_fake_stock_down_quant_moe(
        num_experts=16, hidden_size=64, latent_size=32, topk=4
    )
    moe._akr_stock_down_quant = True
    moe._akr_state = SimpleNamespace(hidden=64, topk=4)

    saved_warmed = set(akr_moe._WARMED_STOCK_DOWN_QUANT)
    try:
        akr_moe._WARMED_STOCK_DOWN_QUANT.clear()
        monkeypatch.delenv("VLLM_KIMI_AKR_DOWN_QUANT_MAX_M", raising=False)
        monkeypatch.delenv("VLLM_KIMI_AKR_ROUTER_MAX_M", raising=False)
        monkeypatch.delenv("VLLM_KIMI_AKR_MOE_MAX_M", raising=False)
        monkeypatch.setattr(akr_moe, "_gemm", lambda: fake_gemm)
        monkeypatch.setattr(akr_moe, "_moe", lambda: SimpleNamespace())
        monkeypatch.setattr(akr_moe.akr_switch, "on", lambda name: name == "DOWN_QUANT")
        monkeypatch.setattr(akr_moe, "_prewarm_one", lambda m, n, dev: None)
        monkeypatch.setattr(
            akr_moe, "current_stream", lambda: SimpleNamespace(cuda_stream=99)
        )
        cpu_dev = torch.device("cpu")
        monkeypatch.setattr("torch.accelerator.current_device_index", lambda: 0)
        monkeypatch.setattr("torch.device", lambda *a, **kw: cpu_dev)
        fake_cfg = SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_capture_sizes=[64, 128, 160, 192, 240, 256, 320]
            )
        )
        monkeypatch.setattr(
            "vllm.config.get_current_vllm_config_or_none", lambda: fake_cfg
        )

        bps = KimiMoE.cudagraph_warmup_breakpoints(moe)  # type: ignore[arg-type]
        assert (320 in bps) is (kernel_cap == 320)

        akr_moe.prewarm_capture_stream(moe)
        if kernel_cap == 320:
            assert dq_calls == [240, 256, 320]
        else:
            assert dq_calls == []

        # Same mt (232 -> mt=15 == 240) is cached; unseen mt (224 -> mt=14) warms.
        before = len(dq_calls)
        akr_moe.prewarm_for_tokens(moe, 232)
        assert len(dq_calls) == before
        akr_moe.prewarm_for_tokens(moe, 224)
        assert len(dq_calls) == (before + 1 if kernel_cap == 320 else before)
    finally:
        akr_moe._WARMED_STOCK_DOWN_QUANT.clear()
        akr_moe._WARMED_STOCK_DOWN_QUANT.update(saved_warmed)


# ---------------------------------------------------------------------------
# 2. akr_sampling widened top_p_mask live capability probing (rows > 64)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_rows_kernel", [False, True])
def test_akr_sampling_top_p_live_rows_cap(
    monkeypatch: pytest.MonkeyPatch, has_rows_kernel: bool
) -> None:
    from vllm.v1.sample.ops import topk_topp_triton

    calls: list[int] = []
    shape_host_obj = (
        SimpleNamespace(SPLIT_MAX_BATCH=64, rows_grid=lambda n, idx: min(n, 256))
        if has_rows_kernel
        else SimpleNamespace(SPLIT_MAX_BATCH=64)
    )

    def _unsupported_reason(logits: torch.Tensor, p: torch.Tensor) -> str | None:
        n = logits.shape[0]
        if not has_rows_kernel and n > 64:
            return f"top_p_mask: {n} rows (the kernel takes 1..64)"
        return None

    def _top_p_mask(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        calls.append(logits.shape[0])
        return logits

    fake_host_mod = SimpleNamespace(
        _shape_host=lambda v: shape_host_obj if v == 163840 else None
    )
    fake_common = ModuleType("amd_kernels.sampling.top_p_mask_common")
    fake_common.host = fake_host_mod  # type: ignore[attr-defined]
    fake_common.available = lambda: True  # type: ignore[attr-defined]
    fake_common.top_p_mask_shapes = lambda: frozenset({(163840,)})  # type: ignore[attr-defined]
    fake_common.top_p_mask_unsupported_reason = _unsupported_reason  # type: ignore[attr-defined]
    fake_common.top_p_mask = _top_p_mask  # type: ignore[attr-defined]

    fake_sampling_pkg = ModuleType("amd_kernels.sampling")
    fake_sampling_pkg.top_p_mask_common = fake_common  # type: ignore[attr-defined]
    fake_root_pkg = ModuleType("amd_kernels")
    fake_root_pkg.sampling = fake_sampling_pkg  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "amd_kernels", fake_root_pkg)
    monkeypatch.setitem(sys.modules, "amd_kernels.sampling", fake_sampling_pkg)
    monkeypatch.setitem(
        sys.modules, "amd_kernels.sampling.top_p_mask_common", fake_common
    )
    monkeypatch.setattr(akr_sampling.akr_nonlayer, "switch", lambda name: True)
    monkeypatch.setattr(akr_sampling.akr_nonlayer, "blocked", lambda name, r: bool(r))

    saved_override = topk_topp_triton.split_top_p_override
    try:
        topk_topp_triton.split_top_p_override = None
        assert akr_sampling.top_p_supports_rows_kernel(163840) is has_rows_kernel
        assert akr_sampling.top_p_supports_rows_kernel(99999) is False
        assert akr_sampling.install_top_p(163840) is True
        override = topk_topp_triton.split_top_p_override
        assert override is not None

        for rows in (64, 160, 240, 320):
            logits = torch.zeros(rows, 163840, dtype=torch.float32)
            p = torch.full((rows,), 0.95, dtype=torch.float32)
            handled = override(logits, p, float("-inf"))
            assert handled is (has_rows_kernel or rows <= 64)
        assert calls == ([64, 160, 240, 320] if has_rows_kernel else [64])
    finally:
        topk_topp_triton.split_top_p_override = saved_override


# ---------------------------------------------------------------------------
# 3. akr_draft spec-ladder max-rows cliff, chunking, and graph clamping
# ---------------------------------------------------------------------------


def _make_fake_draft_spec_and_model(
    *,
    max_num_reqs: int = 128,
    num_spec_steps: int = 4,
    num_query_per_req: int | None = None,
    schedule: list[list[int]] | None = None,
    max_cudagraph_capture_size: int | None = None,
    max_num_tokens: int = 4096,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    spec = SimpleNamespace(
        max_num_reqs=max_num_reqs,
        num_speculative_steps=num_spec_steps,
        num_query_per_req=(
            num_spec_steps if num_query_per_req is None else num_query_per_req
        ),
        max_num_tokens=max_num_tokens,
        _aux_staging=torch.zeros(1, 35840, dtype=torch.bfloat16),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(
                num_speculative_tokens_per_batch_size=schedule
            ),
            compilation_config=SimpleNamespace(
                max_cudagraph_capture_size=max_cudagraph_capture_size
            ),
        ),
    )
    spec._num_graph_context_tokens = lambda n, k=None: min(
        n * ((num_spec_steps if k is None else k) + 1), max_num_tokens
    )

    proj = object.__new__(ReplicatedLinear)
    nn.Module.__init__(proj)
    proj.weight = nn.Parameter(
        torch.zeros(7168, 35840, dtype=torch.bfloat16), requires_grad=False
    )
    proj.bias = None
    norm = SimpleNamespace(
        weight=torch.ones(7168, dtype=torch.bfloat16), variance_epsilon=1e-5
    )

    class SiluAndMul:
        pass

    mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(
            weight=torch.zeros(2 * 2304, 7168, dtype=torch.bfloat16), bias=None
        ),
        down_proj=SimpleNamespace(
            weight=torch.zeros(7168, 2304, dtype=torch.bfloat16), bias=None
        ),
        act_fn=SiluAndMul(),
        shard_sequence_parallel=False,
    )
    model = SimpleNamespace(
        model=SimpleNamespace(
            context_proj=proj,
            context_norm=norm,
            layers=[SimpleNamespace(mlp=mlp)],
        )
    )
    return spec, model


def test_akr_draft_spec_ladder_enables_ctxproj_and_dmlp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ladder = [[1, 64, 4], [65, 80, 3], [81, 106, 2], [107, 128, 1]]
    spec_laddered, model = _make_fake_draft_spec_and_model(
        max_num_reqs=128, num_spec_steps=4, schedule=ladder
    )
    spec_unladdered, _ = _make_fake_draft_spec_and_model(
        max_num_reqs=128, num_spec_steps=4, schedule=None
    )
    spec_unsafe_ladder, _ = _make_fake_draft_spec_and_model(
        max_num_reqs=128, num_spec_steps=4, schedule=[[1, 100, 4], [101, 128, 2]]
    )
    spec_fillin, _ = _make_fake_draft_spec_and_model(
        max_num_reqs=128, num_spec_steps=4, num_query_per_req=5, schedule=ladder
    )
    spec_cg_clamped, _ = _make_fake_draft_spec_and_model(
        max_num_reqs=128,
        num_spec_steps=4,
        schedule=ladder,
        max_cudagraph_capture_size=256,
    )

    monkeypatch.setattr(
        akr_draft.akr_nonlayer, "tp_group", lambda: SimpleNamespace(world_size=8)
    )
    monkeypatch.setattr(akr_draft, "_ctx_max_rows", lambda n, k, w: 320)
    monkeypatch.setattr(akr_draft, "_mlp_max_rows", lambda h, i: 320)
    monkeypatch.setattr(
        akr_draft,
        "_dense",
        lambda: SimpleNamespace(
            available=lambda: True,
            bf16_dense_mlp_shapes=lambda: frozenset({(7168, 2304)}),
        ),
    )

    # Laddered max_num_seqs=128: peak context = 320, peak draft = 256 -> ENABLED.
    assert akr_draft._ctx_graph_rows(spec_laddered) == 320
    assert akr_draft._mlp_draft_rows(spec_laddered) == 256
    assert akr_draft._ctx_reason(spec_laddered, model) is None
    assert akr_draft._mlp_reason(spec_laddered, model) is None

    # Unladdered max_num_seqs=128, K=4: peak context=640, peak draft=512 -> DISABLED.
    assert akr_draft._ctx_graph_rows(spec_unladdered) == 640
    assert akr_draft._mlp_draft_rows(spec_unladdered) == 512
    ctx_why = akr_draft._ctx_reason(spec_unladdered, model)
    mlp_why = akr_draft._mlp_reason(spec_unladdered, model)
    assert ctx_why is not None and "640" in ctx_why
    assert mlp_why is not None and "512" in mlp_why

    # Unsafe ladder exceeding 320 still safely disables both.
    assert akr_draft._ctx_graph_rows(spec_unsafe_ladder) == 500
    assert akr_draft._mlp_draft_rows(spec_unsafe_ladder) == 400
    assert akr_draft._ctx_reason(spec_unsafe_ladder, model) is not None
    assert akr_draft._mlp_reason(spec_unsafe_ladder, model) is not None

    # Fill-in block (q = K + 1) respects offset: peak = 64*5 = 320 -> ENABLED.
    assert akr_draft._mlp_draft_rows(spec_fillin) == 320
    assert akr_draft._mlp_reason(spec_fillin, model) is None

    # max_cudagraph_capture_size clamps graph context rows.
    assert akr_draft._ctx_graph_rows(spec_cg_clamped) == 256


def test_akr_draft_mlp_chunking_and_ctx_graph_clamping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _Mlp.__call__ fast-paths rows <= max_rows and chunks rows > max_rows.
    chunk_sizes: list[int] = []
    mlp = object.__new__(akr_draft._Mlp)
    mlp.max_rows = 320

    def _fake_run_chunk(x: torch.Tensor) -> torch.Tensor:
        chunk_sizes.append(x.shape[0])
        return x * 2

    mlp._run_chunk = _fake_run_chunk  # type: ignore[method-assign]
    x_small = torch.ones(256, 32, dtype=torch.bfloat16)
    assert torch.equal(mlp(x_small), x_small * 2)
    assert chunk_sizes == [256]

    chunk_sizes.clear()
    x_large = torch.arange(512 * 32, dtype=torch.bfloat16).view(512, 32)
    assert torch.equal(mlp(x_large), x_large * 2)
    assert chunk_sizes == [320, 192]

    # 2. store_hidden_states & prepare_graph_forward clamp to ctx.graph_max_rows.
    packed_rows: list[int] = []
    eager_spans: list[tuple[int, int]] = []
    combined_graph_rows: list[int] = []
    precomputed_spans: list[tuple[int, int]] = []

    def _fake_combine_eager(
        aux_in: list[torch.Tensor], s: int, e: int, out: torch.Tensor
    ) -> None:
        eager_spans.append((s, e))
        out.fill_(1.0)

    def _fake_combine_graph(r: int, out: torch.Tensor) -> None:
        combined_graph_rows.append(r)
        out.fill_(2.0)

    fake_ctx = SimpleNamespace(
        num_aux=2,
        max_rows=320,
        graph_max_rows=320,
        pack_graph=lambda aux, r: packed_rows.append(r),
        combine_eager=_fake_combine_eager,
        combine_graph=_fake_combine_graph,
        post_norm=lambda x: x,
    )
    spec = SimpleNamespace(
        _akr_ctx=fake_ctx,
        _aux_staging=torch.empty((0, 64), dtype=torch.bfloat16),
        hidden_states=torch.zeros(640, 32, dtype=torch.bfloat16),
        _num_graph_context_tokens=lambda n: n * 5,
        target_input_buffers=SimpleNamespace(query_start_loc=None),
        _num_rejected=None,
        prepare_context_anchor=lambda *a: None,
        _precompute_context_kv=lambda s, e: precomputed_spans.append((s, e)),
        supports_decode_metadata_update=False,
    )
    aux = [
        torch.ones(350, 32, dtype=torch.bfloat16),
        torch.ones(350, 32, dtype=torch.bfloat16),
    ]
    assert akr_draft.store_hidden_states(spec, 350, None, aux, 400) is True
    assert packed_rows == [320]
    assert eager_spans == [(320, 350)]
    assert torch.all(spec.hidden_states[320:350] == 1.0)

    assert akr_draft.prepare_graph_forward(spec, 80, None) is True
    assert combined_graph_rows == [320]
    assert precomputed_spans == [(0, 400)]
    assert torch.all(spec.hidden_states[:320] == 2.0)
    # Graph combine must NOT overwrite eagerly combined rows [320:350].
    assert torch.all(spec.hidden_states[320:350] == 1.0)


def test_down_quant_skips_f16in_tuned_fmoe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When AITER's tuned BF16 FMoE stage-1 kernel uses inline quantization
    (`_f16in`, e.g. pad=256 `16x256x256_f16in`), `_stock_experts_accepts_prequant`
    must return False so `down_quant_stock_experts` stays on BF16 instead of
    forcing AITER onto an untuned `bm=64` fallback."""
    akr_moe._STOCK_PREQUANT_ACCEPT.clear()

    def _fake_padded_m(m: int) -> int:
        return 256 if m <= 256 else 512

    def _fake_get_2stage_cfgs(pm: int, *_args: Any, **_kwargs: Any) -> Any:
        k1 = (
            "flydsl_mxmoe_g1_a4w4_16x256x256_f16in_hpf_nt_situv2_xcd2"
            if pm == 256
            else "flydsl_mxmoe_g1_a4w4_32x128x256_nt_situv2_xcd2"
        )
        return SimpleNamespace(stage1=SimpleNamespace(keywords={"kernelName1": k1}))

    fake_aiter = ModuleType("aiter")
    fake_aiter.ActivationType = SimpleNamespace(Situv2="situv2")  # type: ignore[attr-defined]
    fake_aiter.QuantType = SimpleNamespace(per_1x32="per_1x32")  # type: ignore[attr-defined]
    fake_aiter.dtypes = SimpleNamespace(bf16="bf16", fp4x2="fp4x2")  # type: ignore[attr-defined]
    fake_fm = ModuleType("aiter.fused_moe")
    fake_fm.get_padded_M = _fake_padded_m  # type: ignore[attr-defined]
    fake_fm.get_2stage_cfgs = _fake_get_2stage_cfgs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fake_fm)

    moe = SimpleNamespace(
        moe_hidden_size=3584,
        padded_moe_intermediate_size=3072,
        tp_size=8,
        top_k=16,
        gate=SimpleNamespace(weight=torch.empty(896, 7168)),
    )
    assert akr_moe._stock_experts_accepts_prequant(moe, 160) is False
    assert akr_moe._stock_experts_accepts_prequant(moe, 240) is False
    assert akr_moe._stock_experts_accepts_prequant(moe, 256) is False
    assert akr_moe._stock_experts_accepts_prequant(moe, 288) is True
    assert akr_moe._stock_experts_accepts_prequant(moe, 320) is True
    akr_moe._STOCK_PREQUANT_ACCEPT.clear()
