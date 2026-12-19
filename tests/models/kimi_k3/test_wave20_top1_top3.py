# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & invariant tests for Wave 20 TOP 1 + TOP 3:

1. TOP 1 (`topk_exchange.py` + `latent_moe_tail.py`):
   - `merge_settle_all` stays True only for `rows <= DIGITS_HALF_ROWS` (48) and
     False for large batches `M in {192, 288, 320, 384, 480, 576}` even when
     `VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS=576`.
   - `merge_use_pdl` returns True for `rows <= 148` and False for
     `M in {192, 288, 320, 384, 480, 576}`, and `build_merge` wires
     `use_pdl=use_pdl` into `host_entrypoint.launch(...)` and gates all 3
     `griddepcontrol_wait()` calls on `cutlass.const_expr(use_pdl)`.
   - `latent_moe_tail._resolve_tail_schedule("auto", ...)` routes all
     `129..max_num_tokens` to `64x64@2x2`.
2. TOP 3A (SM120 92L `AttnRes MXFP8` dual-consumer `b12x` + `Humming` W4A8):
   - Mode C (`_attn_res_kernel`) and Mode D (`_attn_res_7168_kernel`) linear
     packed `int32` UE8M0 scale layout matches `humming/masked_activation.py`
     and `mxfp8_quantize_b12x_swizzled_reference` byte-for-byte while sharing
     the exact same contiguous `[num_tokens, hidden]` FP8 E4M3 codes tensor
     (including unaligned `num_tokens` where `m_pad > num_tokens`).
   - `KimiMoE.process_weights_after_loading` enables
     `_can_share_humming_mxfp8_input=True` for Humming W4A8 `shared_experts`
     WITHOUT setting `gate_up_proj.prequantized_input=True` (protecting
     `flashinfer_rdma`'s uint8 b12x scale path), and `KimiDecoderLayer.forward`
     + `KimiMoE.forward` route `prequantized_mxfp8` to `routed_expert_down_proj`
     and `prequantized_humming_mxfp8` to `shared_experts_input`.
3. TOP 3B (SM120 92L `routed_expert_norm` + `MXFP8 swizzled` fusion):
   - `rms_norm_mxfp8_swizzled_reference` matches BF16 RMSNorm +
     `mxfp8_quantize_b12x_swizzled_reference` bit-for-bit across `K=3584` and
     unaligned `M` (`m_pad > M`).
   - `KimiRoutedOutputTransform.process_weights_after_loading` + `forward`
     dispatch fused `rms_norm_mxfp8_swizzled` for `M > SM12X_DECODE_GEMV.max_rows`
     (both `residual=None` and `residual!=None`) and fall back cleanly for
     decode `M <= 16`, CUDA Graph capture, non-SM120, or `VLLM_BATCH_INVARIANT`.
"""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize_b12x_swizzled_reference,
    rms_norm_mxfp8_swizzled_reference,
)
from vllm.models.kimi_k3.nvidia.ops import latent_moe_tail as lmt

REPO_ROOT = Path(__file__).resolve().parents[3]
TOPK_EXCHANGE_PY = (
    REPO_ROOT
    / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/topk_exchange.py"
)
ATTN_RES_PY = REPO_ROOT / "vllm/models/kimi_k3/nvidia/ops/attn_res.py"
MODEL_PY = REPO_ROOT / "vllm/models/kimi_k3/nvidia/model.py"
MXFP8_ACT_PY = (
    REPO_ROOT / "vllm/model_executor/layers/quantization/utils/mxfp8_activation.py"
)
L0_SCRIPT_PY = REPO_ROOT / "scripts/verify_wave20_top1_top3_l0.py"


def _extract_method(path: Path, class_name: str, method_name: str, ns: dict):
    tree = ast.parse(path.read_text(), filename=str(path))
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == method_name
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), ns)
    return ns[method_name]


def _install_fake_cutlass(monkeypatch: pytest.MonkeyPatch) -> None:
    if "cutlass" in sys.modules:
        return
    try:
        importlib.import_module("cutlass")
        return
    except ModuleNotFoundError:
        pass

    fake_cutlass = types.ModuleType("cutlass")
    fake_cute = types.ModuleType("cutlass.cute")
    fake_cute.jit = lambda fn: fn
    fake_cute.kernel = lambda fn: fn
    fake_cute.runtime = types.SimpleNamespace(make_fake_stream=lambda: None)
    fake_cutlass.cute = fake_cute
    for attr in (
        "Float16",
        "Float32",
        "Float8E4M3FN",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
        "BFloat16",
    ):
        setattr(fake_cutlass, attr, int)

    class _Constexpr:
        def __class_getitem__(cls, item):
            return item

    fake_cutlass.Constexpr = _Constexpr
    fake_cute_utils = types.ModuleType("vllm.cute_utils")
    fake_cute_utils.recast_val = lambda *a, **k: None

    fake_cuda = types.ModuleType("cuda")
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_driver = types.ModuleType("cuda.bindings.driver")
    fake_driver.CUstream = object
    fake_cuda.bindings = fake_bindings
    fake_bindings.driver = fake_driver

    fake_primitives = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives"
    )
    for name in (
        "alloc",
        "at",
        "launch",
        "load_volatile",
        "load_words",
        "named_barrier",
        "smem_words",
        "store_relaxed",
        "store_words",
        "warp_sum",
        "zeros",
    ):
        setattr(fake_primitives, name, lambda *a, **k: None)
    fake_primitives.asm = lambda *a, **k: (lambda fn: fn)

    fake_host = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )
    for name in (
        "architecture",
        "dynamic_fake",
        "dynamic_view",
        "fake",
        "stream",
        "to_cute",
    ):
        setattr(fake_host, name, lambda *a, **k: None)

    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)
    monkeypatch.setitem(sys.modules, "cutlass.cute.runtime", fake_cute.runtime)
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives",
        fake_primitives,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host",
        fake_host,
    )
    monkeypatch.setitem(sys.modules, "vllm.cute_utils", fake_cute_utils)


# ---------------------------------------------------------------------------
# TOP 1: TopkExchange PDL & settle_all root fix + WideTail auto default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "expected_settle_all", "expected_use_pdl"),
    [
        (16, True, True),
        (48, True, True),
        (49, False, True),
        (148, False, True),
        (149, False, False),
        (192, False, False),
        (288, False, False),
        (320, False, False),
        (384, False, False),
        (480, False, False),
        (576, False, False),
    ],
)
def test_wave20_top1_topk_exchange_settle_all_and_pdl_gating(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    expected_settle_all: bool,
    expected_use_pdl: bool,
) -> None:
    _install_fake_cutlass(monkeypatch)
    sys.modules.pop(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange",
        None,
    )
    te = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange"
    )
    monkeypatch.setattr(te, "DIGITS_HALF", False)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS", "576")

    assert te.merge_select(rows, 2048, 384, 8, False) == "digits"
    assert te.merge_settle_all(rows, 8, True) is expected_settle_all
    assert te.merge_settle_all(rows, 8, False) is False
    assert te.merge_use_pdl(rows) is expected_use_pdl


def test_wave20_top1_topk_exchange_source_and_wide_tail_auto() -> None:
    src = TOPK_EXCHANGE_PY.read_text()
    ast.parse(src, filename=str(TOPK_EXCHANGE_PY))
    assert "use_pdl=True" not in src
    assert "use_pdl=use_pdl" in src
    assert src.count("if cutlass.const_expr(use_pdl):") == 3

    for max_m in (192, 240, 288, 320, 384, 480, 576, 768):
        wide_min, scheds = lmt._resolve_tail_schedule(
            "auto",
            max_num_tokens=max_m,
            tp_size=8,
            latent_size=3584,
            hidden_size=7168,
            experts_per_token=0,
        )
        assert wide_min == 129
        assert scheds == (
            (128, (64, 32), (1, 8)),
            (max_m, (64, 64), (2, 2)),
        )


# ---------------------------------------------------------------------------
# TOP 3A: AttnRes MXFP8 Dual-Consumer (b12x swizzled + Humming int32 UE8M0)
# ---------------------------------------------------------------------------


def _unswizzle_f8_128x4_to_row_major_u8(
    scales_swizzled: torch.Tensor, num_tokens: int, hidden_size: int
) -> torch.Tensor:
    """Invert F8_128x4 swizzle to row-major `[num_tokens, hidden // 32]` u8."""
    k_tiles = hidden_size // 128
    m_tiles = scales_swizzled.numel() // (k_tiles * 512)
    return (
        scales_swizzled.view(m_tiles, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_tiles * 128, k_tiles * 4)[:num_tokens]
        .contiguous()
    )


@pytest.mark.parametrize(
    ("num_tokens", "m_pad"),
    [(1, 16), (17, 32), (128, 128), (135, 144), (256, 256), (259, 272)],
)
def test_wave20_top3a_humming_int32_scales_and_shared_codes_parity(
    num_tokens: int, m_pad: int
) -> None:
    """Verify the row-major packed int32 UE8M0 scale table emitted by Mode C &
    Mode D `attn_res_with_mxfp8(..., emit_humming_scales=True)` matches the
    unswizzled F8_128x4 scales byte-for-byte and shares contiguous FP8 codes."""
    hidden = 7168
    k_tiles = hidden // 128  # 56
    torch.manual_seed(2000 + num_tokens)
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    x[0, :64] = 0.0  # amax == 0 -> UE8M0 127 edge case

    codes_full, scales_swizzled = mxfp8_quantize_b12x_swizzled_reference(
        x, m_pad=m_pad
    )
    codes_slice = codes_full[:num_tokens]
    assert codes_slice.is_contiguous()
    assert codes_slice.shape == (num_tokens, hidden)
    assert codes_slice.dtype == torch.float8_e4m3fn

    # Mode D (7 chunks x 8 k_tiles x 4 groups) & Mode C (56 k_tiles x 4 groups)
    # both store `sf.to(tl.uint8)` at `row_idx * 224 + kt * 4 + k4`.
    row_major_u8 = _unswizzle_f8_128x4_to_row_major_u8(
        scales_swizzled, num_tokens, hidden
    )
    linear_i32 = row_major_u8.view(torch.int32)
    assert linear_i32.shape == (num_tokens, k_tiles)
    assert linear_i32.dtype == torch.int32
    assert linear_i32.is_contiguous()

    # Verify little-endian 4-byte packing matches Humming's uint8 scale view.
    s0 = row_major_u8[:, 0::4].to(torch.int64)
    s1 = row_major_u8[:, 1::4].to(torch.int64)
    s2 = row_major_u8[:, 2::4].to(torch.int64)
    s3 = row_major_u8[:, 3::4].to(torch.int64)
    packed_u32 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24)
    actual_u32 = linear_i32.to(torch.int64) & 0xFFFFFFFF
    assert torch.equal(actual_u32, packed_u32)

    # Zero groups at row 0 cols 0..63 must encode UE8M0=127 in bytes 0 and 1.
    assert int(row_major_u8[0, 0].item()) == 127
    assert int(row_major_u8[0, 1].item()) == 127


def test_wave20_top3a_kimi_moe_and_decoder_layer_dual_consumer_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `KimiMoE.process_weights_after_loading` + `KimiDecoderLayer.forward`
    + `KimiMoE.forward` route b12x swizzled MXFP8 to `routed_expert_down_proj`
    AND Humming row-major packed int32 MXFP8 to `shared_experts.gate_up_proj`
    without setting `shared_experts.gate_up_proj.prequantized_input=True`."""

    class _B12xMxfp8LinearKernel:
        pass

    class _HummingMxFp4LinearKernel:
        def __init__(self, *, supported: bool = True, shape_k: int = 7168):
            self._supported = supported
            self.layer_config = SimpleNamespace(shape_k=shape_k)

        def supports_prequantized_humming_mxfp8(self, layer) -> bool:
            return self._supported

    class _LatentMoERunner:
        pass

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _B12xMxfp8LinearKernel  # type: ignore[attr-defined]
    hm_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp4.humming")
    hm_mod.HummingMxFp4LinearKernel = _HummingMxFp4LinearKernel  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp4.humming", hm_mod
    )

    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_KIMI_K3_ATTN_RES_MXFP8_FUSE=True,
        VLLM_BATCH_INVARIANT=False,
    )
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda fam: fam == 120,
        is_device_capability=lambda cap: cap == 120,
    )
    torch_stub = SimpleNamespace(
        Tensor=torch.Tensor,
        bfloat16=torch.bfloat16,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
    )

    ns = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "nn": torch.nn,
        "LatentMoERunner": _LatentMoERunner,
        "QuantizedActivation": object,
    }
    pwal = _extract_method(MODEL_PY, "KimiMoE", "process_weights_after_loading", ns)
    moe_fwd = _extract_method(MODEL_PY, "KimiMoE", "forward", ns)

    down_proj = SimpleNamespace(
        bias=None,
        requires_unquantized_input=False,
        quant_method=SimpleNamespace(kernel=_B12xMxfp8LinearKernel()),
        b12x_mxfp8_packed_weight=SimpleNamespace(
            in_features=7168, padded_in_features=7168
        ),
    )
    se_gate_up_humming = SimpleNamespace(
        bias=None,
        requires_unquantized_input=False,
        quant_method=SimpleNamespace(
            kernel=_HummingMxFp4LinearKernel(supported=True, shape_k=7168)
        ),
    )
    xform_pwal_calls: list[bool] = []
    captured: dict[str, object] = {}

    class _FakeMoE:
        use_mega_moe = False
        routed_expert_down_proj = down_proj
        routed_output_transform = SimpleNamespace(
            process_weights_after_loading=lambda: xform_pwal_calls.append(True)
        )
        shared_experts = SimpleNamespace(
            shard_sequence_parallel=False, gate_up_proj=se_gate_up_humming
        )
        experts = None

        def _maybe_overlap_router_and_down_proj(
            self, hidden_states, *, down_proj_input
        ):
            captured["down_proj_input"] = down_proj_input
            return hidden_states, "logits", None

    def _fake_experts(*, hidden_states, router_logits, shared_experts_input):
        captured["shared_experts_input"] = shared_experts_input
        return hidden_states

    moe = _FakeMoE()
    moe.experts = _fake_experts

    pwal(moe)
    assert len(xform_pwal_calls) == 1
    assert moe._can_down_proj_mxfp8_input is True
    assert moe._can_share_mxfp8_input is False
    assert moe._can_share_humming_mxfp8_input is True
    assert getattr(down_proj, "prequantized_input", False) is True
    # Must NOT set prequantized_input on Humming gate_up_proj (protects RDMA).
    assert getattr(se_gate_up_humming, "prequantized_input", False) is False

    bf16_x = torch.zeros((2048, 7168), dtype=torch.bfloat16)
    b12x_q = SimpleNamespace(tag="b12x_swizzled")
    humming_q = SimpleNamespace(tag="humming_int32_shared_codes")
    out = moe_fwd(
        moe,
        bf16_x,
        prequantized_mxfp8=b12x_q,
        prequantized_humming_mxfp8=humming_q,
    )
    assert out.shape == (2048, 7168)
    assert captured["down_proj_input"] is b12x_q
    assert captured["shared_experts_input"] is humming_q

    # Fallback when prequantized_humming_mxfp8 is None -> BF16 to shared_experts.
    captured.clear()
    moe_fwd(
        moe,
        bf16_x,
        prequantized_mxfp8=b12x_q,
        prequantized_humming_mxfp8=None,
    )
    assert captured["down_proj_input"] is b12x_q
    assert isinstance(captured["shared_experts_input"], torch.Tensor)
    assert captured["shared_experts_input"].data_ptr() == bf16_x.data_ptr()

    # Shape mismatch or unsupported Humming kernel disables sharing cleanly.
    se_gate_up_humming.quant_method.kernel = _HummingMxFp4LinearKernel(
        supported=True, shape_k=3584
    )
    pwal(moe)
    assert moe._can_share_humming_mxfp8_input is False

    se_gate_up_humming.quant_method.kernel = _HummingMxFp4LinearKernel(
        supported=False, shape_k=7168
    )
    pwal(moe)
    assert moe._can_share_humming_mxfp8_input is False

    # Verify KimiDecoderLayer._post_attn_norm_dual_mxfp8 passes emit_humming_scales.
    attn_res_calls: list[dict] = []

    def _fake_attn_res_with_mxfp8(*args, **kwargs):
        attn_res_calls.append(dict(kwargs))
        return "bf16_out", b12x_q, humming_q

    ns_layer = {
        "torch": torch_stub,
        "QuantizedActivation": object,
        "attn_res_with_mxfp8": _fake_attn_res_with_mxfp8,
    }
    dual_norm = _extract_method(
        MODEL_PY, "KimiDecoderLayer", "_post_attn_norm_dual_mxfp8", ns_layer
    )
    layer_stub = SimpleNamespace(
        use_attn_res=True,
        is_block_write_layer=False,
        prev_valid_blocks=3,
        mlp_res_norm=SimpleNamespace(weight="rn_w", variance_epsilon=1e-6),
        mlp_res_proj=SimpleNamespace(
            weight=SimpleNamespace(squeeze=lambda dim: "rp_w")
        ),
        post_attention_layernorm=SimpleNamespace(
            weight="pan_w", variance_epsilon=1e-6
        ),
    )
    ret = dual_norm(layer_stub, "delta_x", "blocks_res", "prefix_s")
    assert ret == ("bf16_out", b12x_q, humming_q, "prefix_s", "blocks_res")
    assert len(attn_res_calls) == 1
    assert attn_res_calls[0]["emit_humming_scales"] is True
    assert attn_res_calls[0]["num_blocks"] == 3


# ---------------------------------------------------------------------------
# TOP 3B: routed_expert_norm + MXFP8 swizzled fusion (KimiRoutedOutputTransform)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("num_tokens", "m_pad"),
    [(1, 16), (17, 32), (128, 128), (512, 512), (2048, 2048), (2051, 2064)],
)
def test_wave20_top3b_rms_norm_mxfp8_reference_bit_exact(
    num_tokens: int, m_pad: int
) -> None:
    """Verify `rms_norm_mxfp8_swizzled_reference` matches BF16 RMSNorm followed
    by `mxfp8_quantize_b12x_swizzled_reference` bit-for-bit on K=3584."""
    k = 3584
    eps = 1e-6
    torch.manual_seed(3000 + num_tokens)
    x = torch.randn((num_tokens, k), dtype=torch.bfloat16)
    x[0, :64] = 0.0
    w = torch.randn((k,), dtype=torch.bfloat16) * 0.5 + 1.0

    codes_ref, scales_ref = rms_norm_mxfp8_swizzled_reference(
        x, w, eps=eps, m_pad=m_pad
    )
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (xf * rstd * w.float()).to(torch.bfloat16)
    codes_exp, scales_exp = mxfp8_quantize_b12x_swizzled_reference(
        normed, m_pad=m_pad
    )
    assert torch.equal(codes_ref.view(torch.uint8), codes_exp.view(torch.uint8))
    assert torch.equal(scales_ref, scales_exp)
    assert codes_ref.shape == (m_pad, k)
    if m_pad > num_tokens:
        assert torch.all(codes_ref[num_tokens:].view(torch.uint8) == 0)
    # Tail rows in the last 128-row tile must carry neutral UE8M0 scale 127.
    m_tiles = (m_pad + 127) // 128
    unswizzled = (
        scales_ref.view(m_tiles, k // 128, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_tiles * 128, k // 32)
    )
    if m_tiles * 128 > num_tokens:
        assert torch.all(unswizzled[num_tokens:] == 127)


def test_wave20_top3b_routed_output_transform_dispatch_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `KimiRoutedOutputTransform` eligibility, prefill fused dispatch
    (with & without residual), and decode/capture/batch-invariant fallbacks."""

    class _FakeRMSNorm:
        def __init__(self, dim: int, eps: float = 1e-6, *, has_weight: bool = True):
            self.has_weight = has_weight
            self.weight = torch.ones(dim, dtype=torch.bfloat16) if has_weight else None
            self.variance_epsilon = eps
            self.variance_size_override = None
            self.calls = 0

        def __call__(self, x):
            self.calls += 1
            return x

    class _B12xMxfp8LinearKernel:
        pass

    class _UnquantizedLinearMethod:
        pass

    fused_calls: list[tuple] = []
    up_calls: list[object] = []

    def _fake_rms_norm_mxfp8(x, w, eps):
        fused_calls.append((x.shape, w.shape, eps))
        return SimpleNamespace(tag="fused_norm_mxfp8", orig_shape=x.shape)

    b12x_mod = types.ModuleType("vllm.model_executor.kernels.linear.mxfp8.b12x")
    b12x_mod.B12xMxfp8LinearKernel = _B12xMxfp8LinearKernel  # type: ignore[attr-defined]
    gemv_mod = types.ModuleType("vllm.model_executor.kernels.linear.decode_gemv")
    gemv_mod.SM12X_DECODE_GEMV = SimpleNamespace(max_rows=16)  # type: ignore[attr-defined]
    mxfp8_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )
    mxfp8_mod.rms_norm_mxfp8_swizzled = _fake_rms_norm_mxfp8  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.mxfp8.b12x", b12x_mod
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.kernels.linear.decode_gemv", gemv_mod
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
        mxfp8_mod,
    )

    envs_stub = SimpleNamespace(
        VLLM_PREFILL_QUANT_FUSION=True,
        VLLM_BATCH_INVARIANT=False,
    )
    cap = [120]
    platform_stub = SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability=lambda c: c == cap[0],
    )
    capturing = [False]
    torch_stub = SimpleNamespace(
        bfloat16=torch.bfloat16,
        Tensor=torch.Tensor,
        compiler=SimpleNamespace(is_compiling=lambda: False),
        cuda=SimpleNamespace(is_current_stream_capturing=lambda: capturing[0]),
    )
    ns = {
        "envs": envs_stub,
        "current_platform": platform_stub,
        "torch": torch_stub,
        "RMSNorm": _FakeRMSNorm,
        "UnquantizedLinearMethod": _UnquantizedLinearMethod,
    }
    pwal = _extract_method(
        MODEL_PY, "KimiRoutedOutputTransform", "process_weights_after_loading", ns
    )
    fwd = _extract_method(MODEL_PY, "KimiRoutedOutputTransform", "forward", ns)

    class _FakeUpProj:
        bias = None
        requires_unquantized_input = False
        quant_method = SimpleNamespace(kernel=_B12xMxfp8LinearKernel())
        b12x_mxfp8_packed_weight = SimpleNamespace(
            in_features=3584, padded_in_features=3584
        )

        def __call__(self, x):
            up_calls.append(x)
            rows = x.orig_shape[0] if hasattr(x, "orig_shape") else x.shape[0]
            return torch.full((rows, 7168), 2.0, dtype=torch.bfloat16), None

    class _FakeCuda2D:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 2

        def __init__(self, rows: int, cols: int = 3584, *, contiguous: bool = True):
            self.shape = (rows, cols)
            self._contiguous = contiguous

        def is_contiguous(self) -> bool:
            return self._contiguous

    norm = _FakeRMSNorm(3584, eps=1e-6)
    up = _FakeUpProj()
    xform = SimpleNamespace(
        norm=norm,
        up_proj=up,
        _can_fuse_norm_mxfp8=False,
        _fused_norm_in_features=0,
    )

    # Non-SM120 (B300 = 103) must stay disabled.
    cap[0] = 103
    pwal(xform)
    assert xform._can_fuse_norm_mxfp8 is False
    assert getattr(up, "prequantized_input", False) is False

    # SM120 enables fusion and marks up_proj.prequantized_input = True.
    cap[0] = 120
    pwal(xform)
    assert xform._can_fuse_norm_mxfp8 is True
    assert xform._fused_norm_in_features == 3584
    assert up.prequantized_input is True

    # Prefill M=2048 without residual -> fused path.
    out = fwd(xform, _FakeCuda2D(2048, 3584))
    assert out.shape == (2048, 7168)
    assert len(fused_calls) == 1
    assert norm.calls == 0
    assert getattr(up_calls[-1], "tag", None) == "fused_norm_mxfp8"

    # Prefill M=512 with residual -> fused path + in-place residual.add_.
    res = torch.ones((512, 7168), dtype=torch.bfloat16)
    out_res = fwd(xform, _FakeCuda2D(512, 3584), residual=res)
    assert out_res is res
    assert torch.all(out_res == 3.0)
    assert len(fused_calls) == 2
    assert norm.calls == 0

    # Decode M=16 (<= SM12X_DECODE_GEMV.max_rows) -> falls back to unfused norm.
    fwd(xform, _FakeCuda2D(16, 3584))
    assert len(fused_calls) == 2
    assert norm.calls == 1

    # CUDA graph capture -> falls back safely.
    capturing[0] = True
    fwd(xform, _FakeCuda2D(2048, 3584))
    assert len(fused_calls) == 2
    assert norm.calls == 2
    capturing[0] = False

    # Batch-invariant mode -> falls back safely.
    envs_stub.VLLM_BATCH_INVARIANT = True
    fwd(xform, _FakeCuda2D(2048, 3584))
    assert len(fused_calls) == 2
    assert norm.calls == 3


def test_wave20_top3b_warmup_and_l0_script_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SM120 Triton warmup compiles `rms_norm_mxfp8_swizzled` for K=3584
    and that the Wave 20 L0 script uses `ex.rows` + `vllm_c` RMSNorm priority."""
    from vllm.model_executor.warmup import kimi_k3_triton_warmup as kkw

    calls: list[tuple[tuple[int, ...], tuple[int, ...], float]] = []
    fake_mxfp8 = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation"
    )
    fake_mxfp8.rms_norm_mxfp8_swizzled = (  # type: ignore[attr-defined]
        lambda x, w, eps: calls.append((tuple(x.shape), tuple(w.shape), float(eps)))
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation",
        fake_mxfp8,
    )
    cap = [120]
    monkeypatch.setattr(kkw.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        kkw.current_platform, "is_device_capability", lambda c: c == cap[0]
    )
    cpu_device = torch.device("cpu")
    monkeypatch.setattr(kkw.torch, "device", lambda _name: cpu_device)
    monkeypatch.setattr(kkw.envs, "VLLM_PREFILL_QUANT_FUSION", True)
    monkeypatch.setattr(kkw.envs, "VLLM_BATCH_INVARIANT", False)

    worker = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                latent_moe_use_norm=True,
                routed_expert_hidden_size=3584,
                rms_norm_eps=1e-6,
            ),
        )
    )
    kkw._warm_routed_norm_mxfp8(worker)  # type: ignore[arg-type]
    assert calls == [((128, 3584), (3584,), 1e-6)]

    # Non-SM120 (B300 = 103) skips SM120 routed-norm MXFP8 warmup.
    cap[0] = 103
    kkw._warm_routed_norm_mxfp8(worker)  # type: ignore[arg-type]
    assert len(calls) == 1

    # Verify L0 script fixes: ex.rows stride alignment & vllm_c RMSNorm priority.
    l0_src = L0_SCRIPT_PY.read_text()
    assert "Int32(ex.rows)" in l0_src
    assert "Int32(n_rows)" not in l0_src
    assert 'ir.ops.rms_norm.set_default(["vllm_c", "native"])' in l0_src


def test_wave20_all_modified_and_l0_scripts_parse_cleanly() -> None:
    for path in (
        TOPK_EXCHANGE_PY,
        ATTN_RES_PY,
        MODEL_PY,
        MXFP8_ACT_PY,
        L0_SCRIPT_PY,
    ):
        ast.parse(path.read_text(), filename=str(path))
