# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 small-M W8A8 FP8 per-token / per-channel Split-K GEMM."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.cute_dsl.fp8_ptpc_gemm import (
    can_use_fp8_ptpc_gemm,
    fp8_ptpc_gemm,
    fp8_ptpc_kernel,
    is_fp8_ptpc_gemm_supported,
)
from vllm.model_executor.layers.fused_moe.silu_mul_token_quant import (
    silu_mul_token_quant,
)

pytestmark = pytest.mark.skipif(
    not is_fp8_ptpc_gemm_supported(), reason="Requires SM120 CUDA GPU"
)

DEVICE = torch.device("cuda")


def _make_inputs(
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype = torch.bfloat16,
    per_tensor: bool = False,
    with_bias: bool = False,
    seed: int = 0,
):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    a_f = torch.randn((m, k), device=DEVICE, dtype=torch.float32, generator=gen) * 0.5
    b_f = torch.randn((n, k), device=DEVICE, dtype=torch.float32, generator=gen) * 0.5
    if per_tensor:
        sa = (a_f.abs().amax() / 448.0).clamp(min=1e-6).view(1)
        sb = (b_f.abs().amax() / 448.0).clamp(min=1e-6).view(1)
        a_q = (a_f / sa).clamp(-448, 448).to(torch.float8_e4m3fn)
        b_q = (b_f / sb).clamp(-448, 448).to(torch.float8_e4m3fn).t()
    else:
        sa = (a_f.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-6).contiguous()
        sb = (
            (b_f.abs().amax(dim=1, keepdim=True) / 448.0)
            .clamp(min=1e-6)
            .view(1, n)
            .contiguous()
        )
        a_q = (a_f / sa).clamp(-448, 448).to(torch.float8_e4m3fn)
        b_q = (b_f / sb.t()).clamp(-448, 448).to(torch.float8_e4m3fn).t()
    bias = (
        torch.randn((n,), device=DEVICE, dtype=out_dtype, generator=gen) * 0.1
        if with_bias
        else None
    )
    return a_q, b_q, sa, sb, bias


@pytest.mark.parametrize(
    ("m", "n", "k", "out_dtype", "per_tensor", "with_bias"),
    [
        (1, 2624, 6144, torch.bfloat16, False, False),
        (3, 4096, 6144, torch.bfloat16, False, False),
        (7, 6144, 2048, torch.bfloat16, False, True),
        (24, 16384, 2048, torch.bfloat16, False, False),
        (48, 4096, 2048, torch.bfloat16, False, False),
        (64, 16384, 2048, torch.bfloat16, False, False),
        (31, 6144, 12288, torch.bfloat16, False, False),
        (15, 2624, 6144, torch.float16, False, True),
        (8, 4096, 6144, torch.bfloat16, True, False),
        (19, 6144, 2048, torch.float16, True, True),
    ],
)
def test_fp8_ptpc_gemm_accuracy(m, n, k, out_dtype, per_tensor, with_bias):
    a, b, sa, sb, bias = _make_inputs(m, n, k, out_dtype, per_tensor, with_bias)
    assert can_use_fp8_ptpc_gemm(a, b, sa, sb, out_dtype, bias)
    got = fp8_ptpc_gemm(a, b, sa, sb, out_dtype, bias)
    ref = (a.float() @ b.float()) * sa * sb
    if bias is not None:
        ref = ref + bias.float()
    ref = ref.to(out_dtype)
    rel = (got.float() - ref.float()).abs().max().item() / (
        ref.float().abs().max().item() + 1e-6
    )
    assert rel < 0.015


def test_fp8_ptpc_gemm_rejects_unsupported():
    a, b, sa, sb, _ = _make_inputs(8, 4098, 2048)
    assert not can_use_fp8_ptpc_gemm(a, b, sa, sb, torch.bfloat16, None)
    a2, b2, sa2, sb2, _ = _make_inputs(64, 4096, 6144)
    assert not can_use_fp8_ptpc_gemm(a2, b2, sa2, sb2, torch.bfloat16, None)


def test_fp8_ptpc_gemm_cudagraph_and_pdl_chain():
    """Verify CUDA graph replay with dynamic activation scales under PDL."""
    m = 8
    a1, w1, sa1, sb1, _ = _make_inputs(m, 4096, 6144, seed=1)
    _, w2, _, sb2, _ = _make_inputs(m, 6144, 2048, seed=2)
    c1 = torch.zeros(4096 // 16, dtype=torch.int32, device=DEVICE)
    c2 = torch.zeros(6144 // 16, dtype=torch.int32, device=DEVICE)

    # Warmup outside capture.
    mid = fp8_ptpc_gemm(a1, w1, sa1, sb1, torch.bfloat16, counters=c1)
    q, qs = silu_mul_token_quant(mid)
    _ = fp8_ptpc_gemm(q, w2, qs, sb2, torch.bfloat16, counters=c2)
    torch.accelerator.synchronize()

    a_buf = a1.clone()
    sa_buf = sa1.clone()
    stream = torch.cuda.Stream(device=DEVICE)
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_mid = fp8_ptpc_gemm(a_buf, w1, sa_buf, sb1, torch.bfloat16, counters=c1)
            g_q, g_s = silu_mul_token_quant(g_mid)
            g_out = fp8_ptpc_gemm(g_q, w2, g_s, sb2, torch.bfloat16, counters=c2)

    for seed in (10, 20, 30):
        a_new, _, sa_new, _, _ = _make_inputs(m, 4096, 6144, seed=seed)
        caller_stream = torch.cuda.current_stream(DEVICE)
        with torch.cuda.stream(stream):
            stream.wait_stream(caller_stream)
            a_buf.copy_(a_new)
            sa_buf.copy_(sa_new)
            a_new.record_stream(stream)
            sa_new.record_stream(stream)
            graph.replay()
        torch.accelerator.synchronize()

        ref_mid = ops.cutlass_scaled_mm(
            a_new, w1, out_dtype=torch.bfloat16, scale_a=sa_new, scale_b=sb1
        )
        ref_q, ref_s = silu_mul_token_quant(ref_mid)
        ref_out = ops.cutlass_scaled_mm(
            ref_q, w2, out_dtype=torch.bfloat16, scale_a=ref_s, scale_b=sb2
        )
        rel = (g_out.float() - ref_out.float()).abs().max().item() / (
            ref_out.float().abs().max().item() + 1e-6
        )
        assert rel < 0.015

    fp8_ptpc_kernel.warmup(
        device_index=a1.device.index,
        n=w1.shape[1],
        k=w1.shape[0],
        out_dtype=torch.bfloat16,
        has_bias=False,
    )
    warmed = fp8_ptpc_gemm(a_new, w1, sa_new, sb1, torch.bfloat16, counters=c1)
    torch.testing.assert_close(
        warmed,
        fp8_ptpc_gemm(a_new, w1, sa_new, sb1, torch.bfloat16, counters=c1),
        rtol=0,
        atol=0,
    )


def test_registered_warmup_covers_applied_and_deferred_bias():
    """A loaded bias can be applied by GEMM or deferred by the linear layer."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
        CutlassFP8ScaledMMLinearKernel,
        FP8ScaledMMLinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticChannelSym,
    )
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    a, b, sa, sb, bias = _make_inputs(32, 2624, 6144, with_bias=True)
    layer = torch.nn.Module()
    layer.register_parameter("weight", torch.nn.Parameter(b, requires_grad=False))
    layer.register_parameter(
        "weight_scale", torch.nn.Parameter(sb, requires_grad=False)
    )
    layer.register_parameter("bias", torch.nn.Parameter(bias, requires_grad=False))
    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=kFp8StaticChannelSym,
        activation_quant_key=kFp8DynamicTokenSym,
        weight_shape=(b.shape[1], b.shape[0]),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        kernel = CutlassFP8ScaledMMLinearKernel(
            config, ("weight", "weight_scale", "input_scale", "input_scale_ub")
        )
        registry = JitWarmupRegistry(vllm_config)
        with registry.activate():
            kernel.process_weights_after_loading(layer)
        assert len(registry) == 2
        registry.warmup()

        for applied_bias in (None, bias):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = kernel.apply_scaled_mm(
                    A=a,
                    B=layer.weight,
                    As=sa,
                    Bs=layer.weight_scale,
                    out_dtype=torch.bfloat16,
                    bias=applied_bias,
                    output_shape=[a.shape[0], b.shape[1]],
                )
            graph.replay()
            torch.accelerator.synchronize()
            expected = (a.float() @ b.float()) * sa * sb
            if applied_bias is not None:
                expected += applied_bias.float()
            relative_error = (
                result.float() - expected
            ).abs().max() / expected.abs().max()
            assert relative_error.item() < 0.015
