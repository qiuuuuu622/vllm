# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU/mock unit tests for Item 2 (SM120 multi-group wo_a MXFP8 BMM & BF16 prefill)."""

from __future__ import annotations

import sys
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


def test_b12x_mxfp8_single_group_inv_rope_decode_gemv_fallback_and_direct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-group SM120 `wo_a` fuses inv-RoPE + MXFP8 quant + 6D `scale_mma`
    GEMM on `decode_gemv` fallback (`M > max_rows`) and when `decode_gemv` is
    absent, while keeping `fp8_gemv` for `M <= max_rows`."""
    from vllm.model_executor.kernels.linear import decode_gemv as decode_gemv_mod

    inv_rope_calls: list[dict] = []
    mm_calls: list[dict] = []
    gemv_calls: list[tuple[int, int]] = []
    tile_rows, group = 16, 32

    def _fake_fp8_gemv(x: torch.Tensor, *a, **kw) -> torch.Tensor:
        del a, kw
        gemv_calls.append((int(x.shape[0]), int(x.shape[1])))
        return torch.zeros((x.shape[0], n), dtype=x.dtype)

    fake_fp8_gemv_mod = types.ModuleType(
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv"
    )
    fake_fp8_gemv_mod.TILE_ROWS = tile_rows  # type: ignore[attr-defined]
    fake_fp8_gemv_mod.GROUP = group  # type: ignore[attr-defined]
    fake_fp8_gemv_mod.GemvConfig = lambda *args: args  # type: ignore[attr-defined]
    fake_fp8_gemv_mod.InverseRope = lambda head_dim, rope_dim: (  # type: ignore[attr-defined]
        head_dim,
        rope_dim,
    )
    fake_fp8_gemv_mod.fp8_gemv = _fake_fp8_gemv  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv",
        fake_fp8_gemv_mod,
    )

    def _quant_inv_rope(
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        *,
        groups: int,
        heads_per_group: int,
        nope_dim: int,
        rope_dim: int,
        _initialize_scales: bool = True,
    ):
        assert positions.stride(0) == 1
        assert cos_sin_cache.stride(1) == 1
        inv_rope_calls.append(
            {
                "shape": tuple(o.shape),
                "groups": groups,
                "heads_per_group": heads_per_group,
                "initialize_scales": _initialize_scales,
            }
        )
        tokens = int(o.shape[0])
        k = heads_per_group * (nope_dim + rope_dim)
        x_flat = o.contiguous().reshape(tokens, k)
        values = x_flat.to(torch.float8_e4m3fn)
        scale_mma = torch.full(
            (32, 4, (tokens + 127) // 128, 4, (k + 127) // 128, groups),
            127,
            dtype=torch.uint8,
        ).view(torch.float8_e8m0fnu)
        return SimpleNamespace(values=values, scale_mma=scale_mma)

    def _mxfp8_mm(source, packed, *, expected_m=None, out_dtype=None, stream=None):
        assert isinstance(source, tuple) and len(source) == 2
        values, scale = source
        assert values.ndim == 2 and values.dtype == torch.float8_e4m3fn
        assert scale.ndim == 6 and scale.shape[-1] == 1
        mm_calls.append(
            {
                "values_shape": tuple(values.shape),
                "scale_shape": tuple(scale.shape),
                "expected_m": expected_m,
                "out_dtype": out_dtype,
            }
        )
        return torch.mm(values.float(), packed.weight.values.float().T).to(out_dtype)

    monkeypatch.setattr(
        b12x_bmm_mod,
        "get_b12x_wo_mxfp8",
        lambda: SimpleNamespace(quantize_wo_a_input_inv_rope_mxfp8=_quant_inv_rope),
    )
    monkeypatch.setattr(
        b12x_bmm_mod,
        "get_b12x_mxfp8_linear",
        lambda: SimpleNamespace(mm=_mxfp8_mm),
    )

    heads, nope_dim, rope_dim = 2, 48, 16
    k = heads * (nope_dim + rope_dim)  # 128
    n = 64
    torch.manual_seed(7)
    raw_w = torch.randint(-2, 3, (n, k), dtype=torch.int8).to(torch.float8_e4m3fn)
    packed = SimpleNamespace(
        in_features=k,
        padded_in_features=k,
        out_features=n,
        weight=SimpleNamespace(values=raw_w),
    )

    # 1. With decode_gemv attached: M > max_rows bypasses fused_inv_rope_fp8_quant.
    layer = torch.nn.Module()
    layer.bias = None
    layer.b12x_mxfp8_packed_weight = packed
    blocks = torch.zeros((n // tile_rows, k // group, 1))
    scales = torch.zeros((n // group, k // group))
    decode_gemv_mod._register_decode_gemv(
        layer,
        blocks,
        scales,
        decode_gemv_mod.DecodeGemvPolicy(max_rows=8),
        lambda *_args: pytest.fail("unfused decode_gemv fallback should not run"),
    )

    monkeypatch.setattr(
        o_proj_mod,
        "fused_inv_rope_fp8_quant",
        lambda *a, **kw: pytest.fail("fused inv-RoPE should bypass separate rotation"),
    )

    # Non-contiguous sliced attention output `[M, :heads, D]` and strided positions.
    o_wide = torch.randint(
        -1, 2, (12, heads * 2, nope_dim + rope_dim), dtype=torch.int8
    )
    o_strided = o_wide[:, :heads, :].to(torch.bfloat16)
    pos_strided = torch.arange(24, dtype=torch.int64)[::2]
    cos_sin = torch.ones((32, rope_dim), dtype=torch.float32)

    out_large = o_proj_mod.deep_gemm_fp8_o_proj(
        o_strided,
        pos_strided,
        cos_sin,
        layer,
        lambda flat: flat,
        n_groups=1,
        heads_per_group=heads,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        o_lora_rank=n,
        einsum_recipe=(1, 1, 128),
        tma_aligned_scales=True,
    )
    expected = torch.mm(
        o_strided.contiguous().reshape(12, k).float(), raw_w.float().T
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_large, expected, rtol=0, atol=0)
    assert len(inv_rope_calls) == 1
    assert inv_rope_calls[0]["groups"] == 1
    assert inv_rope_calls[0]["initialize_scales"] is False
    assert mm_calls[-1]["values_shape"] == (12, k)
    assert mm_calls[-1]["scale_shape"] == (32, 4, 1, 4, 1, 1)
    assert mm_calls[-1]["expected_m"] == 12
    assert gemv_calls == []

    # Low-batch M <= max_rows still hits fp8_gemv directly.
    o_small = torch.zeros((4, heads, nope_dim + rope_dim), dtype=torch.bfloat16)
    out_small = o_proj_mod.deep_gemm_fp8_o_proj(
        o_small,
        torch.arange(4, dtype=torch.int64),
        cos_sin,
        layer,
        lambda flat: flat,
        n_groups=1,
        heads_per_group=heads,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        o_lora_rank=n,
        einsum_recipe=(1, 1, 128),
        tma_aligned_scales=True,
    )
    assert out_small.shape == (4, n)
    assert gemv_calls == [(4, k)]
    assert len(inv_rope_calls) == 1

    # 2. Without decode_gemv (e.g. non-uniform scales): direct fused path runs.
    layer_no_gemv = torch.nn.Module()
    layer_no_gemv.bias = None
    layer_no_gemv.b12x_mxfp8_packed_weight = packed
    out_direct = o_proj_mod.deep_gemm_fp8_o_proj(
        o_strided,
        pos_strided,
        cos_sin,
        layer_no_gemv,
        lambda flat: flat,
        n_groups=1,
        heads_per_group=heads,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        o_lora_rank=n,
        einsum_recipe=(1, 1, 128),
        tma_aligned_scales=True,
    )
    torch.testing.assert_close(out_direct, expected, rtol=0, atol=0)
    assert len(inv_rope_calls) == 2

    # 3. Padded-K weight cannot use unpadded 6D scale_mma -> returns None cleanly.
    packed_padded = SimpleNamespace(
        in_features=k,
        padded_in_features=k + 128,
        out_features=n,
        weight=SimpleNamespace(values=raw_w),
    )
    assert (
        b12x_bmm_mod.apply_b12x_mxfp8_inv_rope(
            packed_padded,
            o_strided,
            pos_strided,
            cos_sin,
            heads_per_group=heads,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )
        is None
    )


def test_b12x_mxfp8_bmm_warmup_unit_covers_inv_rope_single_and_grouped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`B12xMxfp8BmmLinearKernel.get_b12x_warmup_unit` warms both plain GEMM
    and fused inv-RoPE + prequantized 6D `scale_mma` GEMM for G=1 and G>1."""
    from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod

    fake_gemm, fake_wo, _, grouped_mm_calls, quant_calls, inv_rope_calls = (
        _fake_grouped_b12x_modules()
    )
    b12x_bmm_mod._GROUPED_PLAN_CACHE.clear()
    single_mm_calls: list[tuple[bool, int]] = []

    def _single_mm(source, packed, **kwargs):
        is_prequant = isinstance(source, tuple)
        rows = source[0].shape[0] if is_prequant else source.shape[0]
        if is_prequant:
            assert source[0].ndim == 2 and source[1].ndim == 6
        single_mm_calls.append((is_prequant, int(rows)))
        return torch.zeros((rows, packed.out_features), dtype=torch.bfloat16)

    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_gemm", lambda: fake_gemm)
    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(
        b12x_bmm_mod,
        "get_b12x_mxfp8_linear",
        lambda: SimpleNamespace(mm=_single_mm),
    )
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: SimpleNamespace(mm=_single_mm),
    )
    monkeypatch.setattr(
        b12x_mod, "current_stream", lambda: SimpleNamespace(cuda_stream=object())
    )
    monkeypatch.setattr(
        b12x_bmm_mod, "current_stream", lambda: SimpleNamespace(cuda_stream=object())
    )

    kernel = object.__new__(B12xMxfp8BmmLinearKernel)

    # Single-group (G=1) with wo_a_inv_rope_spec warms plain + prequantized MMA.
    packed_single = SimpleNamespace(
        in_features=128,
        padded_in_features=128,
        out_features=64,
        weight=SimpleNamespace(values=torch.empty(1)),
    )
    layer_single = SimpleNamespace(
        b12x_mxfp8_packed_weight=packed_single,
        wo_a_inv_rope_spec=(2, 48, 16),
    )
    unit_single = kernel.get_b12x_warmup_unit(layer_single, (16, 48), torch.bfloat16)
    unit_single.compile()
    assert single_mm_calls == [(False, 16), (False, 48), (True, 16), (True, 48)]
    assert [c["shape"] for c in inv_rope_calls] == [(16, 2, 64), (48, 2, 64)]
    assert isinstance(unit_single.key, tuple) and unit_single.key[-1] == (2, 48, 16)

    # Multi-group (G=4) with wo_a_inv_rope_spec warms both grouped BMM and inv-RoPE.
    inv_rope_calls.clear()
    grouped_mm_calls.clear()
    quant_calls.clear()
    packed_grouped = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=torch.zeros((128, 128, 4), dtype=torch.float8_e4m3fn),
        scale_mma=torch.zeros((32, 4, 1, 4, 1, 4), dtype=torch.uint8),
        num_groups=4,
        out_features=128,
        in_features=128,
    )
    layer_grouped = SimpleNamespace(
        b12x_mxfp8_packed_weight=packed_grouped,
        wo_a_inv_rope_spec=(2, 48, 16),
    )
    unit_grouped = kernel.get_b12x_warmup_unit(layer_grouped, (16,), torch.bfloat16)
    unit_grouped.compile()
    assert len(grouped_mm_calls) == 3
    assert len(inv_rope_calls) == 2 and all(
        c["shape"] == (16, 8, 64) for c in inv_rope_calls
    )
    assert isinstance(unit_grouped.key, tuple) and unit_grouped.key[-1] == (2, 48, 16)


def test_sm120_bf16_prefill_gemm_and_gate_compressor_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM120 router & compressor BF16 projections use extended ll_bf16 thresholds
    and b12x `Bf16PrefillKernel` for prefill while preserving FP32 outputs."""
    assert GateLinear.SM12X_LL_BF16_MAX_TOKENS_BY_SHAPE[(5120, 256)] == 368
    assert GateLinear.SM12X_LL_BF16_MAX_TOKENS_BY_SHAPE[(5120, 384)] == 64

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

    # (384, 5120) router shape stays on cuBLAS torch.mm(out_dtype=fp32).
    w384 = torch.randn((384, 5120), dtype=torch.bfloat16)
    x128 = torch.randn((128, 5120), dtype=torch.bfloat16)
    x300 = torch.randn((300, 5120), dtype=torch.bfloat16)
    assert b12x_bf16_mod.b12x_bf16_prefill_gemm(x128, w384, torch.float32) is None
    assert b12x_bf16_mod.b12x_bf16_prefill_gemm(x300, w384, torch.float32) is None

    # Below prefill threshold for (512, 5120) returns None; M=300 hits bucket 512.
    w512 = torch.randn((512, 5120), dtype=torch.bfloat16)
    assert b12x_bf16_mod.b12x_bf16_prefill_gemm(x128, w512, torch.float32) is None
    out = b12x_bf16_mod.b12x_bf16_prefill_gemm(x300, w512, torch.float32)
    assert out is not None and out.dtype == torch.float32 and out.shape == (300, 512)
    assert mm_calls[-1] == (300, 512, 5120, torch.float32)
    assert plans[-1].max_rows == 512

    # M=128 for compressor (1024, 5120) hits b12x prefill with bucket 128.
    w1024 = torch.randn((1024, 5120), dtype=torch.bfloat16)
    out_comp = b12x_bf16_mod.b12x_bf16_prefill_gemm(x128, w1024, torch.float32)
    assert out_comp is not None and out_comp.dtype == torch.float32
    assert mm_calls[-1] == (128, 1024, 5120, torch.float32)

    # Warmup provider compiles buckets >= min_rows only.
    layer = SimpleNamespace(weight=w512)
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

    # GateLinear Tier 6 routes eligible SM120 prefill shapes via b12x,
    # while (384, 5120) falls through to torch.mm(..., out_dtype=torch.float32).
    gate = object.__new__(GateLinear)
    torch.nn.Module.__init__(gate)
    gate.weight = torch.nn.Parameter(w512.clone(), requires_grad=False)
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
    assert gate_out.dtype == torch.float32 and gate_out.shape == (300, 512)
    assert len(mm_calls) == prev + 1


def test_try_cublas_grouped_dense_gemm_guards_and_mock_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_try_cublas_grouped_dense_gemm` Gate-1 guards and 2-stream
    cuBLASLt mock paths for both `return_mxfp8_mma=False` and `True`."""
    import contextlib

    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, base: torch.Tensor) -> _FakeCudaTensor:
            return torch.Tensor._make_subclass(cls, base)

        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _make_inputs(
        *,
        tokens: int = 4096,
        groups: int = 4,
        k_dim: int = 128,
        n_dim: int = 128,
        fake_cuda: bool = True,
    ):
        m_tiles = (tokens + 127) // 128
        n_tiles = (n_dim + 127) // 128
        k_tiles = k_dim // 128
        x_val = torch.zeros((groups, tokens, k_dim), dtype=torch.float8_e4m3fn).permute(
            1, 2, 0
        )
        x_smma = torch.full(
            (groups, m_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8
        ).permute(3, 4, 1, 5, 2, 0)
        w_val = torch.zeros((groups, n_dim, k_dim), dtype=torch.float8_e4m3fn).permute(
            1, 2, 0
        )
        w_smma = torch.full(
            (groups, n_tiles, k_tiles, 32, 4, 4), 127, dtype=torch.uint8
        ).permute(3, 4, 1, 5, 2, 0)
        if fake_cuda:
            x_val = _FakeCudaTensor(x_val)
            x_smma = _FakeCudaTensor(x_smma)
            w_val = _FakeCudaTensor(w_val)
            w_smma = _FakeCudaTensor(w_smma)
        x_q = SimpleNamespace(values=x_val, scale_mma=x_smma)
        packed = b12x_bmm_mod.PackedGroupedMxfp8Weight(
            values=w_val,
            scale_mma=w_smma,
            num_groups=groups,
            out_features=n_dim,
            in_features=k_dim,
        )
        return x_q, packed

    class _FakeStream:
        def __init__(self, device=None, *, stream_id: int = 202) -> None:
            self.device = device
            self.cuda_stream = stream_id
            self.waited: list[int] = []

        def wait_stream(self, other: _FakeStream) -> None:
            self.waited.append(other.cuda_stream)

    cur_stream = _FakeStream(stream_id=101)
    active_stream = [cur_stream]

    @contextlib.contextmanager
    def _fake_stream_ctx(s: _FakeStream):
        prev = active_stream[0]
        active_stream[0] = s
        try:
            yield
        finally:
            active_stream[0] = prev

    mm_calls: list[dict[str, object]] = []
    fail_on_call: list[int | None] = [None]

    def _fake_scaled_mm_v2_out(
        a_mat,
        b_mat,
        a_sf,
        a_scale_type,
        a_swizzle,
        b_sf,
        b_scale_type,
        b_swizzle,
        bias,
        out_dtype,
        extra,
        use_fast_accum,
        *,
        out,
    ):
        call_idx = len(mm_calls)
        if fail_on_call[0] is not None and call_idx == fail_on_call[0]:
            raise RuntimeError("injected cuBLASLt error")
        mm_calls.append(
            {
                "stream_id": active_stream[0].cuda_stream,
                "a_shape": tuple(a_mat.shape),
                "b_shape": tuple(b_mat.shape),
                "out_shape": tuple(out.shape),
                "out_dtype": out_dtype,
                "bias": bias,
                "use_fast_accum": use_fast_accum,
                "a_sf_len": len(a_sf),
                "b_sf_len": len(b_sf),
                "a_scale_type": a_scale_type,
                "a_swizzle": a_swizzle,
                "b_scale_type": b_scale_type,
                "b_swizzle": b_swizzle,
                "extra": extra,
            }
        )
        out.fill_(float(call_idx + 1))

    fake_scaling = SimpleNamespace(BlockWise1x32=SimpleNamespace(value=1))
    fake_swizzle = SimpleNamespace(SWIZZLE_32_4_4=SimpleNamespace(value=2))

    monkeypatch.setattr(b12x_bmm_mod, "_CUBLAS_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(b12x_bmm_mod, "_E8M0_DTYPE", torch.uint8)
    monkeypatch.setattr(b12x_bmm_mod, "_SCALING_TYPE", fake_scaling)
    monkeypatch.setattr(b12x_bmm_mod, "_SWIZZLE_TYPE", fake_swizzle)
    monkeypatch.setattr(b12x_bmm_mod, "_ATEN_SCALED_MM_V2_OUT", _fake_scaled_mm_v2_out)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(b12x_bmm_mod, "dbo_enabled", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur_stream)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(b12x_bmm_mod, "_CUBLAS_BMM_AUX_STREAMS", {})

    # 1. Non-CUDA CPU tensors short-circuit cleanly.
    x_cpu, p_cpu = _make_inputs(fake_cuda=False)
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_cpu, p_cpu, tokens=4096, out_dtype=torch.bfloat16
        )
        is None
    )

    # 2. tokens < 4096, unaligned M/K/N, G < 2, non-BF16 all reject.
    x_ok, p_ok = _make_inputs(tokens=4096, groups=4, k_dim=128, n_dim=128)
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=2048, out_dtype=torch.bfloat16
        )
        is None
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4097, out_dtype=torch.bfloat16
        )
        is None
    )
    bad_k = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=p_ok.values,
        scale_mma=p_ok.scale_mma,
        num_groups=4,
        out_features=128,
        in_features=192,
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, bad_k, tokens=4096, out_dtype=torch.bfloat16
        )
        is None
    )
    bad_n = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=p_ok.values,
        scale_mma=p_ok.scale_mma,
        num_groups=4,
        out_features=192,
        in_features=128,
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, bad_n, tokens=4096, out_dtype=torch.bfloat16
        )
        is None
    )
    bad_g = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=p_ok.values,
        scale_mma=p_ok.scale_mma,
        num_groups=1,
        out_features=128,
        in_features=128,
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, bad_g, tokens=4096, out_dtype=torch.bfloat16
        )
        is None
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.float16
        )
        is None
    )

    # 3. VLLM_BATCH_INVARIANT and dbo_enabled guards reject.
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16
        )
        is None
    )
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(b12x_bmm_mod, "dbo_enabled", lambda: True)
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16
        )
        is None
    )
    monkeypatch.setattr(b12x_bmm_mod, "dbo_enabled", lambda: False)

    # 4. Non-current stream, mock/unknown stream, bool stream, and capture reject.
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16, stream=999
        )
        is None
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok,
            p_ok,
            tokens=4096,
            out_dtype=torch.bfloat16,
            stream=_FakeStream(stream_id=999),
        )
        is None
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16, stream=object()
        )
        is None
    )
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16, stream=True
        )
        is None
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16
        )
        is None
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert mm_calls == []

    # 5. return_mxfp8_mma=False mock path: even groups on cur_stream, odd on aux.
    out = b12x_bmm_mod._try_cublas_grouped_dense_gemm(
        x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16, stream=cur_stream
    )
    assert isinstance(out, torch.Tensor)
    assert out.shape == (4096, 4, 128) and out.dtype == torch.bfloat16
    assert [c["stream_id"] for c in mm_calls] == [101, 202, 101, 202]
    aux_stream = b12x_bmm_mod._CUBLAS_BMM_AUX_STREAMS[0]
    assert isinstance(aux_stream, _FakeStream)
    assert aux_stream.waited == [101]
    assert cur_stream.waited == [202]
    for g in range(4):
        assert torch.all(out[:, g, :] == float(g + 1))

    # 6. finally: cur_stream.wait_stream(aux_stream) still runs on exception.
    mm_calls.clear()
    cur_stream.waited.clear()
    fail_on_call[0] = 2
    with pytest.raises(RuntimeError, match="injected cuBLASLt error"):
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok, p_ok, tokens=4096, out_dtype=torch.bfloat16, stream=101
        )
    assert cur_stream.waited == [202]
    fail_on_call[0] = None

    # 7. return_mxfp8_mma=True rejects cleanly if row quantizers unavailable.
    mm_calls.clear()
    monkeypatch.setattr(b12x_bmm_mod, "_get_b12x_row_quantizers", lambda: (None, None))
    assert (
        b12x_bmm_mod._try_cublas_grouped_dense_gemm(
            x_ok,
            p_ok,
            tokens=4096,
            out_dtype=torch.bfloat16,
            return_mxfp8_mma=True,
        )
        is None
    )
    assert mm_calls == []

    # 8. return_mxfp8_mma=True mock path produces QuantizedActivation and
    #    _run_grouped_dense_gemm bypasses b12x.gemm.mm when cuBLASLt hits.
    quant_seen: list[torch.Tensor] = []

    def _fake_empty_rows(m: int, k: int, *, device):
        return SimpleNamespace(
            values=torch.empty((m, k, 1), dtype=torch.float8_e4m3fn, device=device),
            scale_rows=torch.empty((m, k // 32), dtype=torch.uint8, device=device),
            scale_mma=torch.full(
                (32, 4, (m + 127) // 128, 4, k // 128, 1),
                127,
                dtype=torch.uint8,
                device=device,
            ),
        )

    def _fake_quant_rows(src, values, scale_rows, scale_mma, *, expected_m: int):
        del scale_rows, scale_mma
        assert expected_m == 4096
        quant_seen.append(src.clone())
        values[:, :, 0].copy_(src.to(torch.float8_e4m3fn))

    monkeypatch.setattr(
        b12x_bmm_mod,
        "_get_b12x_row_quantizers",
        lambda: (_fake_empty_rows, _fake_quant_rows),
    )
    monkeypatch.setattr(
        b12x_bmm_mod,
        "get_b12x_gemm",
        lambda: pytest.fail("b12x.gemm should not be called on cuBLASLt fast path"),
    )
    qa = b12x_bmm_mod._run_grouped_dense_gemm(
        x_ok,
        p_ok,
        tokens=4096,
        out_dtype=torch.bfloat16,
        return_mxfp8_mma=True,
    )
    assert isinstance(qa, QuantizedActivation)
    assert qa.data.shape == (4096, 512) and qa.data.is_contiguous()
    assert qa.scale.shape == (32, 4, 32, 4, 4) and qa.scale.is_contiguous()
    assert qa.orig_dtype == torch.bfloat16
    assert qa.orig_shape == torch.Size((4096, 512))
    assert qa.quant_key == kMxfp8Dynamic
    assert len(quant_seen) == 1
    for g in range(4):
        assert torch.all(quant_seen[0][:, g * 128 : (g + 1) * 128] == float(g + 1))


def test_b12x_mxfp8_bmm_warmup_prepares_fallback_buckets_and_retains_fast_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`compile_grouped` prepares every fallback `DenseGemmQuery(max_rows=bucket_m)`
    outside retention even when prefill WO-A plan/cuBLASLt intercepts
    `tokens >= 2048`/`4096`, and warms/retains fast paths for both
    `return_mxfp8_mma=False` and `True`."""
    import contextlib

    fake_gemm, fake_wo, plan_queries, grouped_mm_calls, _, _ = (
        _fake_grouped_b12x_modules()
    )
    b12x_bmm_mod._GROUPED_PLAN_CACHE.clear()

    retain_active = [False]
    plan_in_retain: list[tuple[int, bool]] = []
    orig_plan = fake_gemm.plan

    def _tracking_plan(query):
        plan_in_retain.append((query.max_rows, retain_active[0]))
        return orig_plan(query)

    fake_gemm.plan = _tracking_plan

    @contextlib.contextmanager
    def _fake_retain():
        retain_active[0] = True
        try:
            yield
        finally:
            retain_active[0] = False

    wo_a_plan_calls: list[tuple[int, bool, bool]] = []
    cublas_calls: list[tuple[int, bool, bool]] = []

    def _fake_wo_a_plan(
        x_q, packed, *, tokens, out_dtype, stream=None, return_mxfp8_mma=False
    ):
        del x_q, stream
        if not b12x_bmm_mod._prefill_wo_a_plan_enabled() or tokens < 2048:
            return None
        wo_a_plan_calls.append((tokens, return_mxfp8_mma, retain_active[0]))
        return torch.zeros(
            (tokens, packed.num_groups, packed.out_features), dtype=out_dtype
        )

    def _fake_cublas(
        x_q, packed, *, tokens, out_dtype, stream=None, return_mxfp8_mma=False
    ):
        del x_q, stream
        if tokens < 4096:
            return None
        cublas_calls.append((tokens, return_mxfp8_mma, retain_active[0]))
        return torch.zeros(
            (tokens, packed.num_groups, packed.out_features), dtype=out_dtype
        )

    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_gemm", lambda: fake_gemm)
    monkeypatch.setattr(b12x_bmm_mod, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(b12x_bmm_mod, "retain_b12x_programs", _fake_retain)
    monkeypatch.setattr(b12x_bmm_mod, "_try_b12x_prefill_wo_a_opt", _fake_wo_a_plan)
    monkeypatch.setattr(b12x_bmm_mod, "_try_cublas_grouped_dense_gemm", _fake_cublas)
    monkeypatch.setattr(
        b12x_bmm_mod, "current_stream", lambda: SimpleNamespace(cuda_stream=object())
    )

    packed = b12x_bmm_mod.PackedGroupedMxfp8Weight(
        values=torch.zeros((128, 128, 4), dtype=torch.float8_e4m3fn),
        scale_mma=torch.zeros((32, 4, 1, 4, 1, 4), dtype=torch.uint8),
        num_groups=4,
        out_features=128,
        in_features=128,
    )
    layer = SimpleNamespace(
        b12x_mxfp8_packed_weight=packed,
        wo_a_inv_rope_spec=(2, 48, 16),
    )
    kernel = object.__new__(B12xMxfp8BmmLinearKernel)

    # 1. Prefill WO-A plan enabled: fallback buckets 16/2048/4096 all prepared
    #    outside retention, while prefill WO-A plan (both mma=False and mma=True)
    #    is warmed inside retention.
    monkeypatch.setenv("VLLM_PREFILL_WO_A_PLAN", "1")
    unit = kernel.get_b12x_warmup_unit(layer, (16, 2048, 3000, 4096), torch.bfloat16)
    unit.compile()

    assert [p.query.max_rows for p in plan_queries] == [16, 2048, 4096]
    assert plan_in_retain == [(16, False), (2048, False), (4096, False)]
    assert wo_a_plan_calls == [
        (2048, False, True),
        (3000, False, True),
        (2048, False, True),
        (2048, True, True),
        (3000, False, True),
        (3000, True, True),
        (4096, False, True),
    ]
    assert cublas_calls == []
    # Fallback gemm.mm runs once per unique bucket (3) + inv-rope t=16 (mma=False/True).
    assert len(grouped_mm_calls) == 5

    # 2. Prefill WO-A plan disabled: cuBLASLt intercepts >= 4096, yet bucket
    #    4096 is still prepared outside retention and cuBLASLt (mma=False & True)
    #    is warmed inside retention.
    b12x_bmm_mod._GROUPED_PLAN_CACHE.clear()
    plan_queries.clear()
    plan_in_retain.clear()
    grouped_mm_calls.clear()
    wo_a_plan_calls.clear()
    cublas_calls.clear()
    monkeypatch.setenv("VLLM_PREFILL_WO_A_PLAN", "0")
    unit_cublas = kernel.get_b12x_warmup_unit(layer, (16, 2048, 4096), torch.bfloat16)
    unit_cublas.compile()

    assert [p.query.max_rows for p in plan_queries] == [16, 2048, 4096]
    assert plan_in_retain == [(16, False), (2048, False), (4096, False)]
    assert wo_a_plan_calls == []
    assert cublas_calls == [
        (4096, False, True),
        (4096, False, True),
        (4096, True, True),
    ]
