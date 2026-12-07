# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Kimi-K3 ROCm FlyDSL FP32 merged-front GEMM dispatch."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.models.kimi_k3.amd.linear import KimiMoE
from vllm.models.kimi_k3.amd.ops import merged_front_gemm as mfg
from vllm.platforms import current_platform


def _is_gfx950_256cu_with_aiter() -> bool:
    if not current_platform.is_rocm() or not torch.cuda.is_available():
        return False
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    if not (on_gfx950() and rocm_aiter_ops.is_linear_enabled()):
        return False
    if mfg._get_flydsl_hgemm() is None:
        return False
    props = torch.cuda.get_device_properties(0)
    return int(props.multi_processor_count) == 256


_REQUIRES_GFX950_FLYDSL = pytest.mark.skipif(
    not _is_gfx950_256cu_with_aiter(),
    reason="Requires 256-CU gfx950 GPU with AITER FlyDSL HGEMM",
)


def _sigmoid_bias_top16(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.sigmoid(logits.float())
    _, idx = torch.topk(scores + bias.float(), k=16, dim=-1, sorted=True)
    weights = scores.gather(-1, idx)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return idx, weights


@pytest.mark.parametrize(
    ("num_tokens", "expected_block_m"),
    [
        (-1, None),
        (0, None),
        (1, 16),
        (8, 16),
        (16, 16),
        (17, 32),
        (32, 32),
        (33, 48),
        (48, 48),
        (49, 64),
        (64, 64),
        (65, 96),
        (80, 96),
        (96, 96),
        (97, 128),
        (127, 128),
        (128, 128),
        (129, 160),
        (160, 160),
        (161, None),
        (512, None),
        (4096, None),
    ],
)
def test_select_merged_front_flydsl_config_buckets(
    num_tokens: int, expected_block_m: int | None
) -> None:
    cfg = mfg.select_merged_front_flydsl_config(num_tokens)
    if expected_block_m is None:
        assert cfg is None
        return
    assert cfg is not None
    assert cfg.block_m == expected_block_m
    assert cfg.block_m >= num_tokens
    num_pid_n = math.ceil(mfg.MERGED_FRONT_N / cfg.block_n)
    assert num_pid_n * cfg.split_k <= 256


@_REQUIRES_GFX950_FLYDSL
def test_guard_rejects_invalid_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    x = torch.randn(128, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
    w = torch.randn(
        mfg.MERGED_FRONT_N, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16
    )

    assert mfg.can_use_flydsl_fp32_merged_front(x, w)

    # Boundary M
    assert not mfg.can_use_flydsl_fp32_merged_front(x[:0], w)
    x_big = torch.empty(161, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
    assert not mfg.can_use_flydsl_fp32_merged_front(x_big, w)

    # Wrong shapes / dtypes / layout
    assert not mfg.can_use_flydsl_fp32_merged_front(x[:, :128].contiguous(), w)
    assert not mfg.can_use_flydsl_fp32_merged_front(x, w[:1024].contiguous())
    assert not mfg.can_use_flydsl_fp32_merged_front(x.float(), w)
    assert not mfg.can_use_flydsl_fp32_merged_front(x, w.half())
    assert not mfg.can_use_flydsl_fp32_merged_front(x.t().contiguous().t(), w)
    assert not mfg.can_use_flydsl_fp32_merged_front(x.cpu(), w.cpu())

    # Env / platform / capability guards
    monkeypatch.setattr(mfg.envs, "VLLM_BATCH_INVARIANT", True)
    assert not mfg.can_use_flydsl_fp32_merged_front(x, w)
    monkeypatch.setattr(mfg.envs, "VLLM_BATCH_INVARIANT", False)

    with patch.object(mfg.rocm_aiter_ops, "is_linear_enabled", return_value=False):
        assert not mfg.can_use_flydsl_fp32_merged_front(x, w)

    with patch.object(mfg, "_get_flydsl_hgemm", return_value=None):
        assert not mfg.can_use_flydsl_fp32_merged_front(x, w)

    with patch.object(mfg, "_is_256cu_gfx950", return_value=False):
        assert not mfg.can_use_flydsl_fp32_merged_front(x, w)


@_REQUIRES_GFX950_FLYDSL
def test_dispatch_selects_flydsl_vs_torch_mm() -> None:
    device = torch.device("cuda:0")
    w = torch.randn(
        mfg.MERGED_FRONT_N, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16
    )
    real_flydsl = mfg._get_flydsl_hgemm()
    assert real_flydsl is not None
    flydsl_calls: list[int] = []

    def _spy_flydsl(*args, **kwargs):
        flydsl_calls.append(args[0].shape[0])
        return real_flydsl(*args, **kwargs)

    with patch.object(mfg, "_get_flydsl_hgemm", return_value=_spy_flydsl):
        for m in (1, 16, 32, 64, 96, 128, 160):
            x = torch.randn(m, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
            out = mfg.merged_front_fp32_gemm(x, w)
            assert out.shape == (m, mfg.MERGED_FRONT_N)
            assert out.dtype == torch.float32
        assert flydsl_calls == [1, 16, 32, 64, 96, 128, 160]

        flydsl_calls.clear()
        for m in (161, 192, 512):
            x = torch.randn(m, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
            out = mfg.merged_front_fp32_gemm(x, w)
            assert out.shape == (m, mfg.MERGED_FRONT_N)
            assert out.dtype == torch.float32
        assert flydsl_calls == []


@_REQUIRES_GFX950_FLYDSL
@pytest.mark.parametrize(
    "num_tokens",
    [1, 7, 16, 17, 32, 48, 64, 80, 96, 112, 127, 128, 129, 144, 160, 192],
)
def test_numerical_parity_and_topk_agreement(num_tokens: int) -> None:
    from aiter.ops.triton.moe.moe_situ_epilogue import moe_situ_epilogue

    device = torch.device("cuda:0")
    torch.manual_seed(1000 + num_tokens)
    x = torch.randn(num_tokens, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
    w = (
        torch.randn(
            mfg.MERGED_FRONT_N, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16
        )
        * 0.03
    )
    bias = torch.randn(896, device=device, dtype=torch.float32) * 0.025

    proj_ref = torch.mm(x, w.t(), out_dtype=torch.float32)
    proj_opt = mfg.merged_front_fp32_gemm(x, w)

    assert proj_opt.dtype == torch.float32
    assert (proj_opt - proj_ref).abs().max().item() < 1e-3

    s_ref, r_ref, rt_ref = moe_situ_epilogue(
        proj_ref,
        shared_intermediate_size=768,
        num_experts=896,
        routed_latent_size=3584,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )
    s_opt, r_opt, rt_opt = moe_situ_epilogue(
        proj_opt,
        shared_intermediate_size=768,
        num_experts=896,
        routed_latent_size=3584,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    )

    assert (r_opt - r_ref).abs().max().item() < 1e-3
    torch.testing.assert_close(s_opt, s_ref, atol=2**-4, rtol=1e-2)
    torch.testing.assert_close(rt_opt, rt_ref, atol=2**-4, rtol=1e-2)

    idx_ref, w_ref = _sigmoid_bias_top16(r_ref, bias)
    idx_opt, w_opt = _sigmoid_bias_top16(r_opt, bias)
    exact_matches = sum(
        set(idx_opt[i].tolist()) == set(idx_ref[i].tolist()) for i in range(num_tokens)
    )
    assert exact_matches == num_tokens
    order_ref = idx_ref.argsort(dim=-1)
    order_opt = idx_opt.argsort(dim=-1)
    cos = (
        torch.nn.functional.cosine_similarity(
            w_opt.gather(-1, order_opt), w_ref.gather(-1, order_ref), dim=-1
        )
        .min()
        .item()
    )
    assert cos > 0.999999


@_REQUIRES_GFX950_FLYDSL
def test_cuda_graph_capture_and_interleaved_replay() -> None:
    from aiter.ops.triton.moe.moe_situ_epilogue import moe_situ_epilogue

    device = torch.device("cuda:0")
    torch.manual_seed(7)
    weights = [
        torch.randn(
            mfg.MERGED_FRONT_N, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16
        )
        * 0.03
        for _ in range(2)
    ]

    graphs: dict[int, torch.cuda.CUDAGraph] = {}
    inputs: dict[int, torch.Tensor] = {}
    outputs: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}

    for m in (32, 64, 128):
        x = torch.randn(m, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
        inputs[m] = x
        # Warmup before capture
        for w in weights:
            moe_situ_epilogue(
                mfg.merged_front_fp32_gemm(x, w),
                shared_intermediate_size=768,
                num_experts=896,
                routed_latent_size=3584,
                situ_beta=4.0,
                situ_linear_beta=25.0,
            )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        layer_outs = []
        with torch.cuda.graph(g):
            for w in weights:
                layer_outs.append(
                    moe_situ_epilogue(
                        mfg.merged_front_fp32_gemm(x, w),
                        shared_intermediate_size=768,
                        num_experts=896,
                        routed_latent_size=3584,
                        situ_beta=4.0,
                        situ_linear_beta=25.0,
                    )
                )
        graphs[m] = g
        outputs[m] = layer_outs

    for step, m in enumerate((128, 32, 64, 128, 64, 32)):
        torch.manual_seed(200 + step)
        inputs[m].copy_(
            torch.randn(m, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
        )
        graphs[m].replay()
        torch.cuda.synchronize()
        for layer_idx, w in enumerate(weights):
            ref_proj = torch.mm(inputs[m], w.t(), out_dtype=torch.float32)
            s_ref, r_ref, rt_ref = moe_situ_epilogue(
                ref_proj,
                shared_intermediate_size=768,
                num_experts=896,
                routed_latent_size=3584,
                situ_beta=4.0,
                situ_linear_beta=25.0,
            )
            s_g, r_g, rt_g = outputs[m][layer_idx]
            assert (r_g - r_ref).abs().max().item() < 1e-3
            torch.testing.assert_close(s_g, s_ref, atol=2**-4, rtol=1e-2)
            torch.testing.assert_close(rt_g, rt_ref, atol=2**-4, rtol=1e-2)


@_REQUIRES_GFX950_FLYDSL
def test_kimi_moe_merged_front_core_calls_fast_gemm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda:0")
    w = (
        torch.randn(
            mfg.MERGED_FRONT_N, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16
        )
        * 0.03
    )

    captured: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class _DummyRunner:
        def _forward_impl(self, routed_input, router_logits, shared_input):
            captured.append((routed_input, router_logits, shared_input))
            return shared_input, routed_input

        def apply_routed_input_transform(self, hidden_states):
            return hidden_states[:, :3584], hidden_states

    def _gate_fn(x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return torch.mm(x, w[1536:2432].t(), out_dtype=torch.float32), None

    _gate_fn.weight = w[1536:2432]  # type: ignore[attr-defined]

    dummy_moe = SimpleNamespace(
        experts=_DummyRunner(),
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=w[:1536]),
            act_fn=SimpleNamespace(beta=4.0, linear_beta=25.0),
        ),
        gate=_gate_fn,
        moe_hidden_size=3584,
        merged_front_weight=w,
    )

    monkeypatch.setattr("vllm.envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM", False)
    monkeypatch.setattr("vllm.envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD", 16)

    called_ms: list[int] = []
    real_gemm = mfg.merged_front_fp32_gemm

    def _spy_gemm(hidden_states, weight):
        called_ms.append(hidden_states.shape[0])
        return real_gemm(hidden_states, weight)

    with patch("vllm.models.kimi_k3.amd.linear.merged_front_fp32_gemm", _spy_gemm):
        x128 = torch.randn(128, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
        KimiMoE._merged_front_core(dummy_moe, x128)  # type: ignore[arg-type]
        assert called_ms == [128]
        routed_in, router_logits, shared_in = captured[-1]
        assert routed_in.shape == (128, 3584)
        assert routed_in.dtype == torch.bfloat16
        assert router_logits.shape == (128, 896)
        assert router_logits.dtype == torch.float32
        assert shared_in.shape == (128, 768)
        assert shared_in.dtype == torch.bfloat16

        # Below stream threshold -> unfused path (does not call merged_front_fp32_gemm)
        x8 = torch.randn(8, mfg.MERGED_FRONT_K, device=device, dtype=torch.bfloat16)
        KimiMoE._merged_front_core(dummy_moe, x8)  # type: ignore[arg-type]
        assert called_ms == [128]
