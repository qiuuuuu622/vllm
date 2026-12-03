# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/mock unit tests for Item 2 (SM120 multi-group wo_a MXFP8 BMM & BF16 prefill)."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.model_executor.kernels.linear import (
    B12xMxfp8BmmLinearKernel,
    EmulationMxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
    init_mxfp8_linear_kernel,
)
from vllm.model_executor.kernels.linear import b12x_bf16 as b12x_bf16_mod
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.kernels.linear.mxfp8 import b12x_bmm as b12x_bmm_mod
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.models.deepseek_v4.nvidia.ops import o_proj as o_proj_mod
from vllm.platforms import PlatformEnum


def _fake_grouped_b12x_modules():
    """Minimal CPU fake of `b12x.gemm` and `b12x.gemm._shared.wo_mxfp8`."""
    plans_created: list[object] = []
    mm_calls: list[dict] = []
    quant_calls: list[torch.Tensor] = []
    inv_rope_calls: list[dict] = []

    class _FakeQuery:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _FakePlan:
        def __init__(self, query):
            self.query = query

    def _plan(query):
        p = _FakePlan(query)
        plans_created.append(p)
        return p

    def _mm(lhs, rhs, *, plan, out_dtype, stream=None):
        a_val, a_sf = lhs
        b_val, b_sf = rhs
        mm_calls.append(
            {
                "a_shape": tuple(a_val.shape),
                "b_shape": tuple(b_val.shape),
                "plan_max_rows": plan.query.max_rows,
                "batch": plan.query.batch,
                "out_dtype": out_dtype,
            }
        )
        # Compute exact grouped dot product in FP32 from values (scale=1 in unit test).
        # a_val: [T, K, G], b_val: [N, K, G] -> out: [T, N, G]
        a_g = a_val.float().permute(2, 0, 1)  # [G, T, K]
        b_g = b_val.float().permute(2, 1, 0)  # [G, K, N]
        out_gtn = torch.bmm(a_g, b_g).to(out_dtype)  # [G, T, N]
        return out_gtn.permute(1, 2, 0).contiguous()  # [T, N, G]

    def _pack_scales(scale_rows, *, m, k, num_groups):
        assert scale_rows.shape == (num_groups, m, k // 32)
        return torch.full(
            (32, 4, (m + 127) // 128, 4, (k + 127) // 128, num_groups),
            127,
            dtype=torch.uint8,
        )

    def _quant_tgd(x_tgd: torch.Tensor):
        quant_calls.append(x_tgd)
        tokens, groups, k = x_tgd.shape
        values = (
            x_tgd.to(torch.float8_e4m3fn).permute(1, 0, 2).contiguous().permute(1, 2, 0)
        )
        scale_mma = torch.full(
            (32, 4, (tokens + 127) // 128, 4, (k + 127) // 128, groups),
            127,
            dtype=torch.uint8,
        )
        return SimpleNamespace(values=values, scale_mma=scale_mma)

    def _quant_inv_rope(
        o, positions, cos_sin_cache, *, groups, heads_per_group, nope_dim, rope_dim
    ):
        inv_rope_calls.append(
            {
                "shape": tuple(o.shape),
                "groups": groups,
                "heads_per_group": heads_per_group,
                "nope_dim": nope_dim,
                "rope_dim": rope_dim,
            }
        )
        tokens = o.shape[0]
        k = heads_per_group * (nope_dim + rope_dim)
        x_tgd = o.reshape(tokens, groups, k)
        return _quant_tgd(x_tgd)

    fake_gemm = types.SimpleNamespace(DenseGemmQuery=_FakeQuery, plan=_plan, mm=_mm)
    fake_wo = types.SimpleNamespace(
        pack_mxfp8_scales_for_dense_gemm=_pack_scales,
        quantize_wo_a_input_mxfp8=_quant_tgd,
        quantize_wo_a_input_inv_rope_mxfp8=_quant_inv_rope,
    )
    return fake_gemm, fake_wo, plans_created, mm_calls, quant_calls, inv_rope_calls


def test_b12x_mxfp8_bmm_multi_group_selection_and_fallback(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
) -> None:
    """Token-parallel 8-group `wo_a` selects `B12xMxfp8BmmLinearKernel` when
    grouped b12x is supported and cleanly falls back to emulation otherwise."""
    import vllm.model_executor.kernels.linear as linear_mod

    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(linear_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        linear_mod.DeepGemmMxfp8BmmLinearKernel,
        "is_supported",
        classmethod(lambda cls, cc=None: (False, "no sm100")),
    )
    monkeypatch.setattr(
        B12xMxfp8BmmLinearKernel,
        "is_supported",
        classmethod(lambda cls, cc=None: (True, None)),
    )

    # Supported grouped b12x -> selects B12xMxfp8BmmLinearKernel for G=8 (512, 4096).
    monkeypatch.setattr(b12x_bmm_mod, "is_grouped_b12x_mxfp8_supported", lambda: True)
    kernel = init_mxfp8_linear_kernel(weight_shape=(8 * 512, 4096), bmm_batch_size=8)
    assert isinstance(kernel, B12xMxfp8BmmLinearKernel)

    # Older b12x without grouped mm -> falls back to EmulationMxfp8LinearKernel
    # even if --linear-backend=b12x is requested.
    monkeypatch.setattr(b12x_bmm_mod, "is_grouped_b12x_mxfp8_supported", lambda: False)
    monkeypatch.setattr(
        linear_mod, "_get_linear_backend", lambda *, quantization: "b12x"
    )
    monkeypatch.setattr(
        EmulationMxfp8LinearKernel,
        "is_supported",
        classmethod(lambda cls, cc=None: (True, None)),
    )
    fallback = init_mxfp8_linear_kernel(weight_shape=(8 * 512, 4096), bmm_batch_size=8)
    assert isinstance(fallback, EmulationMxfp8LinearKernel)

    # Misaligned per-group output size rejected cleanly.
    monkeypatch.setattr(b12x_bmm_mod, "is_grouped_b12x_mxfp8_supported", lambda: True)
    ok, reason = B12xMxfp8BmmLinearKernel.can_implement(
        Mxfp8LinearLayerConfig(weight_shape=(8 * 96, 4096), bmm_batch_size=8)
    )
    assert not ok and "multiple of 128" in (reason or "")


def test_b12x_mxfp8_bmm_pack_apply_reload_and_inv_rope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-group weight packing, batched `[T, N, G] -> [T, G, N]` apply,
    in-place reload, plan caching, and fused inv-RoPE routing in `o_proj`."""
    fake_gemm, fake_wo, plans, mm_calls, quant_calls, inv_rope_calls = (
        _fake_grouped_b12x_modules()
    )
    b12x_bmm_mod._GROUPED_PLAN_CACHE.clear()
    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_gemm", lambda: fake_gemm)
    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)

    groups, n_group, k = 4, 128, 128
    torch.manual_seed(0)
    raw_w = torch.randint(-2, 3, (groups * n_group, k), dtype=torch.int8).to(
        torch.float8_e4m3fn
    )
    raw_s = torch.full((groups * n_group, k // 32), 127, dtype=torch.uint8)

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(raw_w.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(raw_s.clone(), requires_grad=False)

    kernel = object.__new__(B12xMxfp8BmmLinearKernel)
    kernel.config = Mxfp8LinearLayerConfig(
        weight_shape=(groups * n_group, k), bmm_batch_size=groups
    )
    kernel.process_weights_after_loading(layer)

    packed = layer.b12x_mxfp8_packed_weight
    assert isinstance(packed, b12x_bmm_mod.PackedGroupedMxfp8Weight)
    assert packed.values.shape == (n_group, k, groups)
    assert layer.weight.numel() == 0 and layer.weight_scale.numel() == 0
    assert layer.b12x_warmup_provider is kernel

    # Reload reuses the same packed tensor addresses in place.
    prev_ptr = packed.values.data_ptr()
    layer.weight = torch.nn.Parameter(raw_w.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(raw_s.clone(), requires_grad=False)
    kernel.process_weights_after_loading(layer)
    assert layer.b12x_mxfp8_packed_weight.values.data_ptr() == prev_ptr

    # Verify grouped BMM math matches torch.bmm reference across groups.
    x = torch.randint(-2, 3, (5, groups, k), dtype=torch.int8).to(torch.bfloat16)
    out = kernel.apply_weights(layer, x)
    expected = (
        torch.bmm(
            x.float().transpose(0, 1),
            raw_w.float().view(groups, n_group, k).transpose(1, 2),
        )
        .transpose(0, 1)
        .to(torch.bfloat16)
    )
    assert out.shape == (5, groups, n_group)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    # Power-of-two bucket for T=5 is 8; T=7 reuses the exact same cached plan.
    assert len(plans) == 1 and plans[0].query.max_rows == 8
    kernel.apply_weights(layer, torch.zeros((7, groups, k), dtype=torch.bfloat16))
    assert len(plans) == 1

    # Fused inv-RoPE path in deep_gemm_fp8_o_proj skips fused_inv_rope_fp8_quant.
    monkeypatch.setattr(
        o_proj_mod,
        "fused_inv_rope_fp8_quant",
        lambda *a, **kw: pytest.fail("fused inv-RoPE should bypass separate rotation"),
    )
    o = torch.randint(-1, 2, (3, groups * 2, k // 2), dtype=torch.int8).to(
        torch.bfloat16
    )
    z_flat = o_proj_mod.deep_gemm_fp8_o_proj(
        o,
        torch.arange(3, dtype=torch.int64),
        torch.ones((16, 64), dtype=torch.float32),
        layer,
        lambda flat: flat,
        n_groups=groups,
        heads_per_group=2,
        nope_dim=48,
        rope_dim=16,
        o_lora_rank=n_group,
        einsum_recipe=(1, 1, 128),
        tma_aligned_scales=True,
    )
    assert z_flat.shape == (3, groups * n_group)
    assert len(inv_rope_calls) == 1 and inv_rope_calls[0]["groups"] == groups


def test_sm120_bf16_prefill_gemm_and_gate_compressor_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM120 router & compressor BF16 projections use extended ll_bf16 thresholds
    and b12x `Bf16PrefillKernel` for prefill while preserving FP32 outputs."""
    assert GateLinear.SM12X_LL_BF16_MAX_TOKENS_BY_SHAPE[(5120, 256)] == 368
    assert GateLinear.SM12X_LL_BF16_MAX_TOKENS_BY_SHAPE[(5120, 384)] == 256
    assert 256 in ll_bf16._SM120F_TUNED_SPLITK_CONFIGS[(5120, 384)]

    mm_calls: list[tuple[int, int, int, torch.dtype]] = []
    plans: list[_FakeGemvQuery] = []

    class _FakeGemvQuery:
        max_rows: int

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def _plan_bf16(q: _FakeGemvQuery):
        plans.append(q)
        return SimpleNamespace(query=q)

    def _mm_bf16(x, w, *, plan, output_dtype):
        del plan
        mm_calls.append((x.shape[0], w.shape[0], w.shape[1], output_dtype))
        return torch.mm(x.float(), w.float().T).to(output_dtype)

    fake_bf16_mod = types.SimpleNamespace(
        is_supported=lambda: True,
        GemvQuery=_FakeGemvQuery,
        plan=_plan_bf16,
        mm=_mm_bf16,
    )
    b12x_bf16_mod._PREFILL_PLAN_CACHE.clear()
    b12x_bf16_mod.is_b12x_bf16_prefill_supported.cache_clear()
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(b12x_bf16_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        b12x_bf16_mod.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 120,
    )
    monkeypatch.setattr(b12x_bf16_mod, "get_b12x_bf16_gemv", lambda: fake_bf16_mod)

    # Below prefill threshold returns None (stays on ll_bf16 / fallback).
    w384 = torch.randn((384, 5120), dtype=torch.bfloat16)
    x128 = torch.randn((128, 5120), dtype=torch.bfloat16)
    assert b12x_bf16_mod.b12x_bf16_prefill_gemm(x128, w384, torch.float32) is None

    # M=300 for (384, 5120) hits b12x prefill with power-of-two bucket 512, FP32 out.
    x300 = torch.randn((300, 5120), dtype=torch.bfloat16)
    out = b12x_bf16_mod.b12x_bf16_prefill_gemm(x300, w384, torch.float32)
    assert out is not None and out.dtype == torch.float32 and out.shape == (300, 384)
    assert mm_calls[-1] == (300, 384, 5120, torch.float32)
    assert plans[-1].max_rows == 512

    # M=128 for compressor (1024, 5120) hits b12x prefill with bucket 128.
    w1024 = torch.randn((1024, 5120), dtype=torch.bfloat16)
    out_comp = b12x_bf16_mod.b12x_bf16_prefill_gemm(x128, w1024, torch.float32)
    assert out_comp is not None and out_comp.dtype == torch.float32
    assert mm_calls[-1] == (128, 1024, 5120, torch.float32)

    # Warmup provider compiles buckets >= min_rows only.
    layer = SimpleNamespace(weight=w384)
    unit = b12x_bf16_mod.B12xBf16PrefillWarmupProvider(
        torch.float32
    ).get_b12x_warmup_unit(layer, (1, 64, 256, 300, 512), torch.bfloat16)
    prev = len(mm_calls)
    unit.compile()
    assert [c[0] for c in mm_calls[prev:]] == [256, 512]

    # DeepseekV4CompressorKVScoreLinear routes prefill through b12x_bf16_prefill_gemm.
    from vllm.models.deepseek_v4 import compressor as comp_mod

    comp = object.__new__(comp_mod.DeepseekV4CompressorKVScoreLinear)
    torch.nn.Module.__init__(comp)
    comp.weight = torch.nn.Parameter(w1024.clone(), requires_grad=False)
    monkeypatch.setattr(comp_mod, "low_batch_bf16_gemm", lambda *a: None)
    prev = len(mm_calls)
    comp_out = comp.forward(x128)
    assert comp_out.dtype == torch.float32 and comp_out.shape == (128, 1024)
    assert len(mm_calls) == prev + 1

    # GateLinear Tier 6 routes SM120 prefill through b12x_bf16_prefill_gemm.
    gate = object.__new__(GateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(w384.clone(), requires_grad=False)
    gate.return_bias = True
    gate.bias = None
    gate.out_dtype = torch.float32
    gate.cdna_version = 0
    gate.allow_ll_bf16_gemm = False
    gate.allow_rocm_bf16x3_router_gemm = False
    gate.allow_fp32_router_gemm = False
    gate.allow_ll_fp32w_gemm = False
    gate.allow_bf16x3_router_gemm = False
    gate.allow_cublas_router_gemm = True
    prev = len(mm_calls)
    gate_out, gate_bias = gate.forward(x300)
    assert gate_bias is None
    assert gate_out.dtype == torch.float32 and gate_out.shape == (300, 384)
    assert len(mm_calls) == prev + 1
