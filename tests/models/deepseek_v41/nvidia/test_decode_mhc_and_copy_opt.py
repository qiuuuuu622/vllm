# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable tests for DeepSeek-V4.1 decode mHC and copy/zero optimizations."""

from __future__ import annotations

import importlib
import inspect
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.models.deepseek_v41.nvidia.specialized_decode.ampere import reference


class _ConstexprStub:
    def __class_getitem__(cls, item):
        return item


def _load_ampere_mhc(monkeypatch: pytest.MonkeyPatch):
    """Import `ampere.mhc`, stubbing `cuda`/`cutlass` on CPU-only hosts."""
    name = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        pass

    def noop(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)

    def mk(mod_name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(mod_name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    cuda_drv = mk("cuda.bindings.driver", CUstream=int)
    cuda_bnd = mk("cuda.bindings", driver=cuda_drv)
    cute_rt = mk("cutlass.cute.runtime", make_fake_stream=lambda: 0)
    cute_mod = mk("cutlass.cute", jit=noop, kernel=noop, Tensor=object, runtime=cute_rt)
    dialects = mk("cutlass._mlir.dialects", llvm=SimpleNamespace())
    mlir = mk("cutlass._mlir", dialects=dialects)
    dsl = mk("cutlass.cutlass_dsl", T=SimpleNamespace(), dsl_user_op=noop)
    cutlass_mod = mk(
        "cutlass",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint32=int,
        Constexpr=_ConstexprStub,
        cute=cute_mod,
    )
    codecs = mk(
        "vllm.cute_utils.codecs",
        f32_from_bits=lambda *a, **k: 0,
        store_u32=lambda *a, **k: None,
        ticket=lambda *a, **k: 0,
    )
    prims = mk(
        "vllm.models.common.ops.moe_tail_fusion.primitives", current_cu_stream=lambda: 0
    )
    for mod in (
        mk("cuda", bindings=cuda_bnd),
        cuda_bnd,
        cuda_drv,
        cutlass_mod,
        cute_mod,
        cute_rt,
        mlir,
        dialects,
        dsl,
        codecs,
        prims,
    ):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    sys.modules.pop(name, None)
    return importlib.import_module(name)


@pytest.mark.parametrize(
    ("cap", "cuda", "streams", "hidden", "expected"),
    [
        (80, True, 4, 5120, True),
        (80, True, 4, 4096, True),
        (120, True, 4, 5120, True),
        (120, True, 4, 4096, True),
        (121, True, 4, 5120, True),
        (90, True, 4, 5120, False),
        (100, True, 4, 5120, False),
        (120, False, 4, 5120, False),
        (120, True, 1, 5120, False),
    ],
)
def test_uses_mma_dispatch_and_geometry(
    monkeypatch, cap, cuda, streams, hidden, expected
):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    assert mhc_mod.MMA_SLICE == mhc_mod.SLICE == 128
    assert mhc_mod.MMA_K_TILES == 4 and mhc_mod.MMA_ROW_WORDS % 32 == 4
    assert (
        mhc_mod.ROW_GROUP * mhc_mod.MMA_ROW_WORDS
        >= mhc_mod.COEF_WARPS * mhc_mod.ROW_GROUP * mhc_mod.STATS
    )
    monkeypatch.setattr(mhc_mod, "is_ampere", lambda: cuda and cap == 80)
    monkeypatch.setattr(
        mhc_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: cuda,
            is_device_capability_family=lambda f: f == cap // 10 * 10,
        ),
    )
    assert mhc_mod._uses_mma(streams, hidden) is expected


@pytest.mark.parametrize("with_stream", [False, True])
def test_mhc_post_pre_single_stream_skips_recompute(monkeypatch, with_stream):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    rows, hidden = 7, 128
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    residual = torch.randn(rows, 4, hidden, dtype=torch.bfloat16)
    out_streams = torch.randn(rows, 4, hidden, dtype=torch.bfloat16)
    order: list[tuple[str, bool, bool]] = []

    def fake_collapse(*args):
        order.append(("collapse", args[0] is not None, args[1] is residual))
        return out_streams, torch.empty_like(x), torch.empty(0, hidden)

    def fake_coefs(*args, stream=None):
        order.append(("coefficients", args[0] is not None, args[1] is out_streams))
        return (torch.zeros(rows, 4), torch.zeros(rows, 4, 4), torch.zeros(rows, 4))

    monkeypatch.setattr(mhc_mod, "mhc_post_collapse", fake_collapse)
    monkeypatch.setattr(mhc_mod, "mhc_coefficients", fake_coefs)
    mhc_mod.mhc_post_pre(
        x,
        residual,
        torch.rand(rows, 4, 1),
        torch.softmax(torch.randn(rows, 4, 4), dim=-1),
        torch.randn(24, 4 * hidden),
        torch.ones(3),
        torch.zeros(24),
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        torch.rand(rows, 4),
        torch.ones(hidden, dtype=torch.bfloat16),
        1e-20,
        stream=SimpleNamespace() if with_stream else None,
    )
    expected = (
        [("coefficients", True, False), ("collapse", True, True)]
        if with_stream
        else [("collapse", True, True), ("coefficients", False, True)]
    )
    assert order == expected


@pytest.mark.parametrize("rows", [1, 3, 7, 15, 16, 17, 31, 48])
@pytest.mark.parametrize("hidden", [4096, 5120])
def test_mhc_fused_stream_tree_sum_and_two_bf16_math(monkeypatch, rows, hidden):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    g = torch.Generator().manual_seed(rows * 31 + hidden)
    x = torch.randn(rows, hidden, generator=g).bfloat16()
    residual = (torch.randn(rows, 4, hidden, generator=g) * 2).bfloat16()
    post = torch.rand(rows, 4, generator=g) * 2
    comb = torch.softmax(torch.randn(rows, 4, 4, generator=g), dim=-1)
    pre = torch.rand(rows, 4, generator=g) + 1e-6
    weight = (torch.rand(hidden, generator=g) + 0.5).bfloat16()

    ref_streams, ref_in, ref_aux = reference.mhc_post_collapse(
        x, residual, post, comb, pre, weight, 1e-20, write_aux=True
    )
    collapsed = torch.zeros(rows, hidden, dtype=torch.float32)
    means = torch.zeros(rows, hidden, dtype=torch.float32)
    streams = torch.empty_like(residual)
    for j in range(4):
        acc = post[:, j : j + 1] * x.float()
        for k in range(4):
            acc = acc + comb[:, k, j : j + 1] * residual[:, k].float()
        rj = acc.bfloat16()
        streams[:, j] = rj
        means = means + rj.float()
        collapsed = collapsed + pre[:, j : j + 1] * rj.float()
    # Fused per-stream loop matches unfused FP32 bit-for-bit and FP64 within 1 BF16 ulp.
    torch.testing.assert_close(
        streams.float(), ref_streams.float(), rtol=2**-7, atol=1e-4
    )
    assert torch.equal((means * 0.25).bfloat16(), streams.double().mean(1).bfloat16())
    torch.testing.assert_close(
        (means * 0.25).bfloat16().float(), ref_aux.float(), rtol=2**-7, atol=1e-3
    )
    collapsed_bf16 = collapsed.bfloat16().float()
    warps = hidden // (8 * 32)
    warp_sums = collapsed_bf16.square().view(rows, warps, -1).sum(dim=-1)
    tree_total = mhc_mod._tree_sum([warp_sums[:, i] for i in range(warps)])
    got_in = (
        collapsed_bf16
        * torch.rsqrt(tree_total / hidden + 1e-20).unsqueeze(-1)
        * weight.float()
    ).bfloat16()
    torch.testing.assert_close(got_in.float(), ref_in.float(), rtol=2**-7, atol=2e-3)

    fn = torch.randn(24, 4 * hidden, generator=g) * 0.02
    hi = fn.bfloat16().float()
    lo = (fn - hi).bfloat16().float()
    flat = streams.reshape(rows, 4 * hidden).float()
    torch.testing.assert_close(
        flat @ hi.T + flat @ lo.T,
        (flat.double() @ (hi + lo).double().T).float(),
        rtol=1e-4,
        atol=1e-4,
    )


@dataclass
class _FakeInnerWeight:
    values: torch.Tensor
    scales: torch.Tensor


@dataclass
class _FakePackedWeight:
    weight: _FakeInnerWeight
    in_features: int
    padded_in_features: int
    out_features: int


def test_b12x_padded_k_weight_eliminates_pad_copy_and_warmup(monkeypatch):
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    k_real, k_pad, n_out = 288, 384, 64
    mm_calls: list[tuple[torch.Tensor, _FakePackedWeight]] = []
    pad_count = 0

    def fake_mm(x, packed, bias=None, expected_m=1, stream=None, out_dtype=None):
        nonlocal pad_count
        if x.shape[-1] < packed.padded_in_features:
            pad_count += 1
            padded = x.new_zeros((x.shape[0], packed.padded_in_features))
            padded[:, : x.shape[-1]] = x
            x = padded
        mm_calls.append((x, packed))
        return x @ packed.weight.values.to(x.dtype).T

    def fake_pack(weight, scale):
        padded_w = torch.zeros((n_out, k_pad), dtype=torch.bfloat16)
        padded_w[:, :k_real] = weight.to(torch.bfloat16)
        return _FakePackedWeight(
            _FakeInnerWeight(padded_w, scale.clone()), k_real, k_pad, n_out
        )

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: SimpleNamespace(mm=fake_mm, pack_weight=fake_pack),
    )
    monkeypatch.setattr(
        b12x_mod, "current_stream", lambda: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(b12x_mod, "is_weights_pre_processed", lambda: False)

    layer = nn.Module()
    layer.register_parameter(
        "weight",
        nn.Parameter(
            torch.randint(1, 5, (n_out, k_real), dtype=torch.uint8).view(
                torch.float8_e4m3fn
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "weight_scale",
        nn.Parameter(
            torch.ones((n_out, k_real // 32), dtype=torch.uint8), requires_grad=False
        ),
    )
    kernel = object.__new__(b12x_mod.B12xMxfp8LinearKernel)
    kernel.process_weights_after_loading(layer)

    packed, padded_view = (
        layer.b12x_mxfp8_packed_weight,
        layer.b12x_mxfp8_padded_k_weight,
    )
    assert padded_view is not None and padded_view.in_features == k_pad
    assert padded_view.weight.values.data_ptr() == packed.weight.values.data_ptr()

    x_real = torch.randn(48, k_real, dtype=torch.bfloat16)
    x_padded = torch.zeros(48, k_pad, dtype=torch.bfloat16)
    x_padded[:, :k_real] = x_real
    out_padded = b12x_mod._apply_b12x_mxfp8_packed_linear(layer, x_padded, None)
    assert pad_count == 0 and mm_calls[-1][1] is padded_view
    assert torch.equal(
        out_padded, b12x_mod._apply_b12x_mxfp8_packed_linear(layer, x_real, None)
    )
    assert pad_count == 1

    mm_calls.clear()
    kernel.get_b12x_warmup_unit(layer, (48,), torch.bfloat16).compile()
    assert [w.in_features for _, w in mm_calls] == [k_real, k_pad]


def test_decode_gemv_gated_mlp_and_activation_padding(monkeypatch):
    import vllm.model_executor.kernels.linear.decode_gemv as dg
    import vllm.model_executor.layers.activation as act_mod

    k_in, d, k_pad, n_out = 64, 288, 384, 128
    gate_up_layer, down_layer = nn.Module(), nn.Module()
    w_gu = torch.randn(2 * d, k_in, dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(n_out, d, dtype=torch.bfloat16) * 0.05
    seen_down_widths: list[int] = []
    seen_gemv: list[str] = []

    def fake_silu(x, limit, alpha=1.0, beta=0.0, *, padded_width=0):
        half = x.shape[-1] // 2
        g = torch.clamp(x[..., :half].float(), max=limit)
        u = torch.clamp(x[..., half:].float(), min=-limit, max=limit)
        val = ((g * torch.sigmoid(alpha * g)).bfloat16().float() * (u + beta)).to(
            x.dtype
        )
        out = x.new_empty((*x.shape[:-1], max(half, padded_width)))
        out[..., :half] = val
        if out.shape[-1] > half:
            out[..., half:].zero_()
        return out

    def dn_fallback(layer, x, bias):
        seen_down_widths.append(x.shape[-1])
        assert x.shape[-1] == k_pad and torch.count_nonzero(x[:, d:]) == 0
        return x[:, :d] @ w_dn.T

    def fake_fp8_gemv(x, blocks, scales, **kwargs):
        gated = kwargs.get("gated")
        seen_gemv.append("gate_up" if gated is not None else "down")
        if gated is not None:
            return fake_silu(x @ w_gu.T, gated.limit, gated.alpha, gated.beta)
        return x @ w_dn.T

    policy = dg.DecodeGemvPolicy(max_rows=24)
    dg._register_decode_gemv(
        gate_up_layer,
        torch.zeros(2 * d // 32, k_in // 32, 32, 32, dtype=torch.uint8),
        torch.zeros(2 * d // 32, k_in // 32, dtype=torch.int32),
        policy,
        lambda layer, x, bias: x @ w_gu.T,
    ).pairs = True
    dg._register_decode_gemv(
        down_layer,
        torch.zeros(n_out // 32, d // 32, 32, 32, dtype=torch.uint8),
        torch.zeros(n_out // 32, d // 32, dtype=torch.int32),
        policy,
        dn_fallback,
    )
    monkeypatch.setattr(act_mod, "silu_and_mul_with_clamp", fake_silu)
    fake_gemv_mod = types.ModuleType(
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv"
    )
    for k, v in (
        ("GROUP", 32),
        ("TILE_ROWS", 32),
        ("GemvConfig", tuple),
        ("fp8_gemv", fake_fp8_gemv),
        (
            "GatedSilu",
            lambda lim, a=1.0, b=0.0: SimpleNamespace(limit=lim, alpha=a, beta=b),
        ),
    ):
        setattr(fake_gemv_mod, k, v)
    monkeypatch.setitem(sys.modules, fake_gemv_mod.__name__, fake_gemv_mod)

    x_s = torch.randn(16, k_in, dtype=torch.bfloat16)
    assert torch.equal(
        dg.apply_gated_silu_mlp(gate_up_layer, down_layer, x_s, 7.0, 1.0, 0.0, k_pad),
        fake_silu(x_s @ w_gu.T, 7.0) @ w_dn.T,
    )
    assert seen_gemv == ["gate_up", "down"]

    x_m = torch.randn(48, k_in, dtype=torch.bfloat16)
    assert torch.equal(
        dg.apply_gated_silu_mlp(gate_up_layer, down_layer, x_m, 7.0, 1.0, 0.0, k_pad),
        fake_silu(x_m @ w_gu.T, 7.0) @ w_dn.T,
    )
    assert seen_down_widths == [k_pad]
    assert dg._decode_gemv_gated_mlp_fake(
        x_m,
        gate_up_layer.decode_gemv.index,
        down_layer.decode_gemv.index,
        7.0,
        1.0,
        0.0,
        k_pad,
    ).shape == (48, n_out)
    assert act_mod._silu_and_mul_clamp_padded_fake(
        torch.empty(48, 2 * d, dtype=torch.bfloat16), 7.0, 1.0, 0.0, k_pad
    ).shape == (48, k_pad)


def test_deepseek_v4_mlp_wires_fused_and_quantized_padded_k(monkeypatch):
    import vllm.models.deepseek_v4.nvidia.model as dsv4_mod
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    mlp = object.__new__(dsv4_mod.DeepseekV4MLP)
    nn.Module.__init__(mlp)
    act = object.__new__(SiluAndMulWithClamp)
    nn.Module.__init__(act)
    act.swiglu_limit, act.alpha, act.beta = 7.0, 1.0, 0.0
    mlp.act_fn = act
    mlp.gate_up_proj = nn.Module()
    down = object.__new__(RowParallelLinear)
    nn.Module.__init__(down)
    down.input_is_parallel = True
    down.bias = None
    down.reduce_results = False
    down.tp_size = 8
    down.b12x_mxfp8_padded_k_weight = SimpleNamespace(in_features=384)
    down.decode_gemv = SimpleNamespace(index=0)
    mlp.down_proj = down
    monkeypatch.setattr(dsv4_mod, "pair_gate_up", lambda layer: True)
    mlp.process_weights_after_loading()
    assert mlp._down_proj_padded_k == 384 and mlp._fused_gated_mlp is True

    calls: list[tuple[str, int]] = []

    def fake_fused(gu, dn, x, lim, a, b, padded_width):
        calls.append(("fused", padded_width))
        return torch.zeros(x.shape[0], 64)

    monkeypatch.setattr(dsv4_mod, "apply_gated_silu_mlp", fake_fused)
    out = mlp(torch.zeros(48, 64, dtype=torch.bfloat16))
    assert calls == [("fused", 384)] and out.shape == (48, 64)

    def fake_down(x):
        calls.append(("down", x.shape[-1]))
        return x, None

    monkeypatch.setattr(
        mlp.gate_up_proj,
        "forward",
        lambda x: (torch.zeros(48, 576, dtype=torch.bfloat16), None),
    )
    monkeypatch.setattr(mlp.down_proj, "forward", fake_down)
    monkeypatch.setattr(
        dsv4_mod,
        "silu_and_mul_with_clamp",
        lambda x, lim, a, b, *, padded_width=0: torch.zeros(
            x.shape[0], padded_width, dtype=x.dtype
        ),
    )
    qa = QuantizedActivation(
        data=torch.zeros(48, 64, dtype=torch.float8_e4m3fn),
        scale=torch.ones(48, 2, dtype=torch.uint8),
        quant_key=kMxfp8Dynamic,
        orig_dtype=torch.bfloat16,
        orig_shape=(48, 64),
    )
    mlp(qa)
    assert calls[-1] == ("down", 384)


def test_inv_rope_token_major_sparse_tail_zero_and_dspark_expand(monkeypatch):
    inv_mod = importlib.import_module(
        "vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant"
    )
    from vllm.models.deepseek_v41.nvidia import dspark
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferSM120Attention,
    )

    t, g, hpg, hd = 16, 2, 4, 512
    o = torch.randn(t, g * hpg, hd, dtype=torch.bfloat16)
    pos, cache = torch.arange(t, dtype=torch.int64), torch.zeros(32, 64)
    out_gm, _ = inv_mod._fused_inv_rope_fp8_quant_kernel_fake(
        o,
        pos,
        cache,
        hpg,
        128,
        4,
        448,
        32,
        False,
        448.0,
        t,
        t,
        g,
        hpg * hd,
        0,
        False,
        True,
    )
    out_tm, _ = inv_mod._fused_inv_rope_fp8_quant_kernel_fake(
        o,
        pos,
        cache,
        hpg,
        128,
        4,
        448,
        32,
        False,
        448.0,
        t,
        t,
        g,
        hpg * hd,
        0,
        False,
        False,
    )
    assert not out_gm.transpose(0, 1).is_contiguous()
    assert out_tm.transpose(0, 1).is_contiguous()
    assert out_tm.stride(0) == hpg * hd and out_tm.stride(1) == g * hpg * hd

    attn = object.__new__(DeepseekV4FlashInferSM120Attention)
    attn.kv_cache_torch_dtype = torch.bfloat16
    q = torch.randn(17, 16, 576, dtype=torch.bfloat16)
    orig_new_zeros, zeros_called = torch.Tensor.new_zeros, False

    def spy_new_zeros(self, *args, **kwargs):
        nonlocal zeros_called
        zeros_called = True
        return orig_new_zeros(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_zeros", spy_new_zeros)
    got = attn._prepare_query(q, torch.empty(17, 64, 512, dtype=torch.bfloat16))
    assert not zeros_called and got.is_contiguous() and got.shape == (17, 64, 576)
    assert torch.equal(got[:, :16, :], q) and torch.count_nonzero(got[:, 16:, :]) == 0

    src = inspect.getsource(dspark.DSparkDeepseekV4Model.forward)
    assert "hc_expand(" in src and ".repeat(1, self.hc_mult, 1)" not in src
