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
    assert len(grouped_mm_calls) == 2
    assert len(inv_rope_calls) == 1 and inv_rope_calls[0]["shape"] == (16, 8, 64)
    assert isinstance(unit_grouped.key, tuple) and unit_grouped.key[-1] == (2, 48, 16)


def test_sm120_bf16_prefill_gemm_and_gate_compressor_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM120 router & compressor BF16 projections use extended ll_bf16 thresholds
    and b12x `Bf16PrefillKernel` for prefill while preserving FP32 outputs."""
    assert GateLinear.SM12X_LL_BF16_MAX_TOKENS_BY_SHAPE[(5120, 256)] == 368
    assert GateLinear.SM12X_LL_BF16_MAX_TOKENS_BY_SHAPE[(5120, 384)] == 64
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
