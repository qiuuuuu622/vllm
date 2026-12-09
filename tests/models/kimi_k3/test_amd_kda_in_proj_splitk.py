# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only unit tests for ROCm Kimi-K3.1 KDA in_proj split-K GEMM dispatch."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.config.kernel import AmdKernelsConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.kimi_k3.amd import akr_config, akr_kda, akr_switch
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention

N_KDA, K_KDA = 6288, 7168
DECODE_MS = [1, 5, 16, 64, 128, 160, 192, 240, 256, 320]
PREFILL_MS = [321, 6144]


class _FakeKdaInProjLib:
    MAX_M = 320
    VARIANTS = ("auto", "tn256_s8", "tn128_s4")

    def __init__(self, *, avail: bool = True) -> None:
        self._avail = avail
        self.calls: list[tuple[tuple[int, ...], str]] = []
        self.prepared: list[torch.device] = []

    def available(self) -> bool:
        return self._avail

    def supports(self, w: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
        return (
            bias is None
            and tuple(w.shape) == (N_KDA, K_KDA)
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
        )

    def prepare(self, device: torch.device) -> None:
        self.prepared.append(device)

    def bf16_kda_in_proj_n6288_k7168(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        variant: str = "auto",
    ) -> torch.Tensor:
        self.calls.append((tuple(x.shape), variant))
        res = (
            torch.full((x.shape[0], w.shape[0]), 2.0, dtype=x.dtype, device=x.device)
            if out is None
            else out.fill_(2.0)
        )
        return res


class _FakeLinear:
    def __init__(
        self,
        weight: torch.Tensor,
        *,
        quant_method: Any | None = None,
        bias: torch.Tensor | None = None,
        gather_output: bool = False,
    ) -> None:
        self.weight = weight
        self.quant_method = (
            UnquantizedLinearMethod() if quant_method is None else quant_method
        )
        self.bias = bias
        self.gather_output = gather_output
        self.fallback_calls: list[tuple[int, ...]] = []

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        self.fallback_calls.append(tuple(x.shape))
        out = torch.full((x.shape[0], self.weight.shape[0]), 1.0, dtype=x.dtype)
        return out, None


def _make_layer(
    weight: torch.Tensor | None = None, **linear_kw: Any
) -> tuple[KimiK3DeltaAttention, _FakeLinear]:
    w = (
        torch.zeros((N_KDA, K_KDA), dtype=torch.bfloat16)
        if weight is None
        else weight
    )
    linear = _FakeLinear(w, **linear_kw)
    layer = object.__new__(KimiK3DeltaAttention)
    layer.in_proj_qkvgfab = linear  # type: ignore[assignment]
    layer._akr_in_proj = False
    return layer, linear


def test_switch_and_route_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    assert akr_switch.SWITCHES["KDA_IN_PROJ"] == "gemm"
    assert "KDA_IN_PROJ" not in akr_switch.DEFAULT_OFF

    monkeypatch.delenv("VLLM_KIMI_AKR", raising=False)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_IN_PROJ", raising=False)

    # AmdKernelsConfig enabled vs disabled_routes=["gemm"] vs enabled=False.
    assert "gemm" in akr_config._resolve(AmdKernelsConfig(), True)
    assert "gemm" not in akr_config._resolve(
        AmdKernelsConfig(disabled_routes=["gemm"]), True
    )
    assert "gemm" not in akr_config._resolve(AmdKernelsConfig(enabled=False), True)
    assert "gemm" in akr_config._resolve(
        AmdKernelsConfig(disabled_routes=["kda"]), True
    )

    monkeypatch.setattr(akr_config, "on", lambda route: route == "gemm")
    monkeypatch.setattr("vllm.envs.VLLM_BATCH_INVARIANT", False)
    assert akr_switch.on("KDA_IN_PROJ") is True

    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_IN_PROJ", "0")
    assert akr_switch.on("KDA_IN_PROJ") is False

    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_IN_PROJ", "1")
    monkeypatch.setattr("vllm.envs.VLLM_BATCH_INVARIANT", True)
    assert akr_switch.on("KDA_IN_PROJ") is False


def test_setup_in_proj_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _FakeKdaInProjLib(avail=True)
    monkeypatch.setattr(akr_kda, "_in_proj_lib", lambda: lib)
    monkeypatch.setattr(akr_switch, "on", lambda name: name == "KDA_IN_PROJ")
    monkeypatch.setattr(akr_config, "_warned", set())

    layer, _ = _make_layer()
    assert akr_kda.setup_in_proj(layer) is True

    # Reject wrong shape, wrong dtype, bias, gather_output, quantized linear.
    bad_shape, _ = _make_layer(torch.zeros((6272, K_KDA), dtype=torch.bfloat16))
    assert akr_kda.setup_in_proj(bad_shape) is False

    bad_dtype, _ = _make_layer(torch.zeros((N_KDA, K_KDA), dtype=torch.float16))
    assert akr_kda.setup_in_proj(bad_dtype) is False

    has_bias, _ = _make_layer(bias=torch.zeros(N_KDA, dtype=torch.bfloat16))
    assert akr_kda.setup_in_proj(has_bias) is False

    gathers, _ = _make_layer(gather_output=True)
    assert akr_kda.setup_in_proj(gathers) is False

    quantized, _ = _make_layer(quant_method=object())
    assert akr_kda.setup_in_proj(quantized) is False

    # Reject unavailable platform or missing amd_kernels module.
    monkeypatch.setattr(akr_kda, "_in_proj_lib", lambda: _FakeKdaInProjLib(avail=False))
    assert akr_kda.setup_in_proj(layer) is False
    monkeypatch.setattr(akr_kda, "_in_proj_lib", lambda: None)
    assert akr_kda.setup_in_proj(layer) is False


def test_project_in_proj_routes_decode_and_falls_back_for_prefill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = _FakeKdaInProjLib(avail=True)
    monkeypatch.setattr(akr_kda, "_in_proj_lib", lambda: lib)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M", raising=False)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M", raising=False)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT", raising=False)

    layer, linear = _make_layer()
    layer._akr_in_proj = True

    for m in DECODE_MS:
        x = torch.zeros((m, K_KDA), dtype=torch.bfloat16)
        y = layer._project_in_proj(x)
        assert tuple(y.shape) == (m, N_KDA)
        assert float(y[0, 0].item()) == 2.0
    assert [shape[0] for shape, _ in lib.calls] == DECODE_MS
    assert linear.fallback_calls == []

    # Prefill (M > 320) and M == 0 fall back cleanly to stock linear.
    for m in [0, *PREFILL_MS]:
        x = torch.zeros((m, K_KDA), dtype=torch.bfloat16)
        y = layer._project_in_proj(x)
        assert tuple(y.shape) == (m, N_KDA)
    assert [shape[0] for shape in linear.fallback_calls] == [0, *PREFILL_MS]

    # Non-contiguous x, wrong dtype, or SP forward override fall back cleanly.
    x_strided = torch.zeros((16, K_KDA * 2), dtype=torch.bfloat16)[:, :K_KDA]
    assert not x_strided.is_contiguous()
    y_strided = layer._project_in_proj(x_strided)
    assert float(y_strided[0, 0].item()) == 1.0

    x_fp16 = torch.zeros((16, K_KDA), dtype=torch.float16)
    y_fp16 = layer._project_in_proj(x_fp16)
    assert float(y_fp16[0, 0].item()) == 1.0

    # QuantizedActivation (non-Tensor) falls back cleanly.
    fake_qa = SimpleNamespace(shape=(16, K_KDA))
    assert akr_kda.run_in_proj(layer, fake_qa) is None

    # Temporary forward override (as in sequence_parallel._Override) bypasses akr.
    setattr(
        linear,
        "forward",
        lambda t: (torch.full((t.shape[0], N_KDA), 3.0), None),
    )
    x16 = torch.zeros((16, K_KDA), dtype=torch.bfloat16)
    assert akr_kda.run_in_proj(layer, x16) is None
    delattr(linear, "forward")

    # Env overrides: MIN_M, MAX_M, VARIANT.
    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M", "64")
    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M", "256")
    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT", "tn128_s4")
    x32 = torch.zeros((32, K_KDA), dtype=torch.bfloat16)
    x320 = torch.zeros((320, K_KDA), dtype=torch.bfloat16)
    x240 = torch.zeros((240, K_KDA), dtype=torch.bfloat16)
    assert akr_kda.run_in_proj(layer, x32) is None
    assert akr_kda.run_in_proj(layer, x320) is None
    out_240 = akr_kda.run_in_proj(layer, x240)
    assert out_240 is not None
    assert lib.calls[-1] == ((240, K_KDA), "tn128_s4")


def test_warm_up_in_proj_prepares_and_compiles(monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _FakeKdaInProjLib(avail=True)
    synced: list[int] = []
    monkeypatch.setattr(akr_kda, "_in_proj_lib", lambda: lib)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: synced.append(1))
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_IN_PROJ_MIN_M", raising=False)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_IN_PROJ_MAX_M", raising=False)
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_IN_PROJ_VARIANT", raising=False)

    layer, _ = _make_layer()
    akr_kda.warm_up_in_proj(layer)
    assert len(lib.prepared) == 1
    assert lib.calls == [((16, K_KDA), "auto")]
    assert synced == [1]
