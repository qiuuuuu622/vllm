# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for GLM-5.3-Flash indexer BF16/ll_bf16 projections and warmup."""

from __future__ import annotations

import types
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.warmup.kernel_warmup import _warmup_ll_bf16_router_gemm
from vllm.models.glm5next.common import attention as glm5_attn


@pytest.fixture(autouse=True)
def _single_tp_rank(monkeypatch):
    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        types.SimpleNamespace(rank_in_group=0, world_size=1),
    )


def _make_wk_weights_layer(
    hidden_size: int = 64, head_dim: int = 16, n_head: int = 8, *, bias: bool = False
) -> glm5_attn.Glm5NextIndexerWkWeightsLinear:
    layer = glm5_attn.Glm5NextIndexerWkWeightsLinear(
        hidden_size,
        [head_dim, n_head],
        bias=bias,
        disable_tp=True,
        params_dtype=torch.bfloat16,
    )
    torch.manual_seed(42)
    with torch.no_grad():
        layer.weight.copy_(torch.randn_like(layer.weight) / hidden_size**0.5)
        if bias and layer.bias is not None:
            layer.bias.copy_(torch.randn_like(layer.bias) * 0.1)
    layer.process_weights_after_loading()
    return layer


def test_wk_weights_fallback_matches_reference_and_skips_super_forward(monkeypatch):
    monkeypatch.setattr(glm5_attn, "low_batch_bf16_gemm", lambda *args, **kwargs: None)
    layer = _make_wk_weights_layer()
    x = torch.randn(10, 64, dtype=torch.bfloat16)

    expected_k = F.linear(x, layer.weight[:16])
    expected_w = torch.mm(x.float(), layer.weight[16:].t().contiguous().float())
    assert layer._gate_weight_fp32 is not None
    gate_ptr = layer._gate_weight_fp32.data_ptr()

    with mock.patch.object(
        MergedColumnParallelLinear,
        "forward",
        side_effect=AssertionError("unquantized path must not compute dropped rows"),
    ):
        k, weights = layer(x)

    assert k.dtype == torch.bfloat16 and k.is_contiguous()
    assert weights.dtype == torch.float32 and weights.is_contiguous()
    torch.testing.assert_close(k, expected_k)
    torch.testing.assert_close(weights, expected_w)

    # In-place reload preserves the derived FP32 gate buffer address.
    with torch.no_grad():
        layer.weight.copy_(torch.randn_like(layer.weight) / 8.0)
    layer.process_weights_after_loading()
    assert layer._gate_weight_fp32 is not None
    assert layer._gate_weight_fp32.data_ptr() == gate_ptr


def test_wk_weights_uses_low_batch_bf16_gemm_for_both_outputs(monkeypatch):
    layer = _make_wk_weights_layer()
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    calls: list[tuple[tuple[int, ...], torch.dtype, bool, int]] = []

    def fake_low_batch(inp: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype):
        calls.append(
            (
                tuple(weight.shape),
                out_dtype,
                weight.is_contiguous(),
                weight.untyped_storage().data_ptr(),
            )
        )
        out = torch.mm(inp.float(), weight.float().t())
        return out.to(out_dtype)

    monkeypatch.setattr(glm5_attn, "low_batch_bf16_gemm", fake_low_batch)
    k, weights = layer(x)

    storage_ptr = layer.weight.untyped_storage().data_ptr()
    assert calls == [
        ((16, 64), torch.bfloat16, True, storage_ptr),
        ((8, 64), torch.float32, True, storage_ptr),
    ]
    assert k.dtype == torch.bfloat16 and k.is_contiguous()
    assert weights.dtype == torch.float32 and weights.is_contiguous()
    torch.testing.assert_close(
        weights, torch.mm(x.float(), layer._gate_weight_fp32), atol=1e-5, rtol=1e-5
    )


def test_wk_weights_with_bias_falls_back_to_super_forward(monkeypatch):
    monkeypatch.setattr(glm5_attn, "low_batch_bf16_gemm", lambda *args, **kwargs: None)
    layer = _make_wk_weights_layer(bias=True)
    x = torch.randn(5, 64, dtype=torch.bfloat16)

    super_called = False

    def fake_super_forward(self, inp):
        nonlocal super_called
        super_called = True
        return F.linear(inp, self.weight, self.bias), None

    with mock.patch.object(MergedColumnParallelLinear, "forward", fake_super_forward):
        k, weights = layer(x)

    assert super_called
    expected_k = F.linear(x, layer.weight, layer.bias)[:, :16]
    expected_w = torch.mm(x.float(), layer._gate_weight_fp32)
    torch.testing.assert_close(k, expected_k)
    torch.testing.assert_close(weights, expected_w)


def test_indexer_project_inputs_routes_kpool_gate_through_low_batch(monkeypatch):
    layer = _make_wk_weights_layer()
    gate = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16) / 8.0)
    fake_indexer = types.SimpleNamespace(
        wk_weights_proj=layer,
        index_kpool_compress_gate=gate,
    )
    x = torch.randn(6, 64, dtype=torch.bfloat16)

    seen_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []

    def fake_low_batch(inp: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype):
        seen_shapes.append((tuple(weight.shape), out_dtype))
        return torch.mm(inp.float(), weight.float().t()).to(out_dtype)

    monkeypatch.setattr(glm5_attn, "low_batch_bf16_gemm", fake_low_batch)
    k, weights, gate_score = glm5_attn.Indexer.project_inputs(fake_indexer, x)  # type: ignore[arg-type]

    assert seen_shapes == [
        ((16, 64), torch.bfloat16),
        ((8, 64), torch.float32),
        ((16, 64), torch.bfloat16),
    ]
    assert k.shape == (6, 16) and k.is_contiguous()
    assert weights.shape == (6, 8) and weights.dtype == torch.float32
    assert gate_score.shape == (6, 16) and gate_score.is_contiguous()

    # Fallback returns exact F.linear output when low_batch_bf16_gemm declines.
    monkeypatch.setattr(glm5_attn, "low_batch_bf16_gemm", lambda *args, **kwargs: None)
    k_fb, w_fb, g_fb = glm5_attn.Indexer.project_inputs(fake_indexer, x)  # type: ignore[arg-type]
    torch.testing.assert_close(g_fb, F.linear(x, gate))
    torch.testing.assert_close(k_fb, F.linear(x, layer.weight[:16]))
    torch.testing.assert_close(w_fb, torch.mm(x.float(), layer._gate_weight_fp32))


def test_low_batch_shape_registration_and_dtype_aware_warmup(monkeypatch):
    monkeypatch.setattr(ll_bf16, "_low_batch_shapes", set())
    monkeypatch.setattr(ll_bf16, "_low_batch_shape_dtypes", {})
    monkeypatch.setattr(ll_bf16, "_low_batch_supported", lambda: True)
    monkeypatch.setattr(ll_bf16, "is_available", lambda: True)

    ll_bf16.register_low_batch_shape(4096, 128, torch.bfloat16)
    ll_bf16.register_low_batch_shape(4096, 32, torch.float32)
    ll_bf16.register_low_batch_shape(5120, 1024)  # unspecified -> both dtypes

    assert ll_bf16.low_batch_shapes() == ((4096, 32), (4096, 128), (5120, 1024))
    by_dtype = ll_bf16.low_batch_warmup_shapes_by_dtype()
    assert by_dtype[torch.bfloat16] == ((4096, 128), (5120, 1024))
    assert by_dtype[torch.float32] == ((4096, 32), (5120, 1024))

    warm_calls: list[
        tuple[str, tuple[tuple[int, int], ...], tuple[int, ...], torch.dtype]
    ] = []
    compiled_calls: list[tuple[str, ll_bf16.LLBf16Gemm.CompileKey]] = []

    def record_keys(tag: str, kernel: ll_bf16.LLBf16Gemm):
        orig_get_warmup_keys = kernel.get_warmup_keys

        def _get_warmup_keys(*, shapes, m_values, output_dtype=torch.float32):
            warm_calls.append((tag, tuple(shapes), tuple(m_values), output_dtype))
            return orig_get_warmup_keys(
                shapes=shapes, m_values=m_values, output_dtype=output_dtype
            )

        return _get_warmup_keys

    def record_compile(tag: str):
        def _compile(compile_key: ll_bf16.LLBf16Gemm.CompileKey) -> None:
            compiled_calls.append((tag, compile_key))

        return _compile

    monkeypatch.setattr(
        ll_bf16.ll_bf16_gemm_kernel,
        "get_warmup_keys",
        record_keys("main", ll_bf16.ll_bf16_gemm_kernel),
    )
    monkeypatch.setattr(
        ll_bf16.ll_bf16_gemm_c1_pdl_kernel,
        "get_warmup_keys",
        record_keys("c1", ll_bf16.ll_bf16_gemm_c1_pdl_kernel),
    )
    monkeypatch.setattr(ll_bf16.ll_bf16_gemm_kernel, "compile", record_compile("main"))
    monkeypatch.setattr(
        ll_bf16.ll_bf16_gemm_c1_pdl_kernel, "compile", record_compile("c1")
    )

    _warmup_ll_bf16_router_gemm(torch.nn.Module())

    main_by_dtype = {
        dtype: (shapes, m_vals)
        for tag, shapes, m_vals, dtype in warm_calls
        if tag == "main"
    }
    c1_by_dtype = {
        dtype: (shapes, m_vals)
        for tag, shapes, m_vals, dtype in warm_calls
        if tag == "c1"
    }
    assert main_by_dtype[torch.bfloat16][0] == ((4096, 128), (5120, 1024))
    assert 1 not in main_by_dtype[torch.bfloat16][1]
    assert main_by_dtype[torch.float32][0] == ((4096, 32), (5120, 1024))
    assert c1_by_dtype[torch.bfloat16] == (((4096, 128), (5120, 1024)), (1,))
    assert c1_by_dtype[torch.float32] == (((4096, 32), (5120, 1024)), (1,))
    assert any(tag == "main" for tag, _ in compiled_calls)
    assert any(tag == "c1" for tag, _ in compiled_calls)


@pytest.mark.parametrize("supported", [False, True])
def test_low_batch_warmup_shapes_respect_support_gate(monkeypatch, supported):
    monkeypatch.setattr(ll_bf16, "_low_batch_shapes", {(4096, 128)})
    monkeypatch.setattr(
        ll_bf16, "_low_batch_shape_dtypes", {(4096, 128): {torch.bfloat16}}
    )
    monkeypatch.setattr(ll_bf16, "_low_batch_supported", lambda: supported)
    expected = {torch.bfloat16: ((4096, 128),)} if supported else {}
    assert ll_bf16.low_batch_warmup_shapes_by_dtype() == expected
