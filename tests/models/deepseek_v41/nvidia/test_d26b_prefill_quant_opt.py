# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for D26-B (`VLLM_D26_PREFILL_QUANT_OPT=1`) SM120 Prefill
post-GEMM quantization & activation fusion optimizations.

Validates:
1. Env flag default OFF & opt-in parsing, plus SM120 KB VETO invariants.
2. Unified OPT16 M16 zero-pad producer thresholds (`1024` dense, `2048` grouped).
3. L2-hot 2-stripe `shared_experts` (`try_d26_l2_striped_gate_up_silu_mxfp8`)
   stripe partitioning, 128-row scale-tile alignment, and graceful fallback guards.
4. Exhaustive IEEE-754 UE8M0 `/448.0` (`mantissa > 0x600000`) & inverse-RoPE
   64-dim-only bit-exact parity across all 32,639 positive finite BF16 values.
5. `F8_128x4` swizzled scale layout indexing for `d26_quantize_mxfp8_rows_swizzled`
   and `d26_quantize_inv_rope_grouped_contig` (`scale_mma` 6D permute roundtrip).
6. Single-launch `q_kv_norm_quant` grid partitioning (`Q` + `KV_ROWS=4` KV).
7. CPU fallback parity when `VLLM_D26_PREFILL_QUANT_OPT` is toggled.
"""

from __future__ import annotations

import pytest
import torch

import vllm.envs as envs


# ---------------------------------------------------------------------------
# 1. Env flag gating & SM120 VETO invariants
# ---------------------------------------------------------------------------


def test_d26_prefill_quant_opt_env_default_and_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_D26_PREFILL_QUANT_OPT", raising=False)
    assert envs.VLLM_D26_PREFILL_QUANT_OPT is False

    for off_val in ("0", "false", "False", "no", "off", ""):
        monkeypatch.setenv("VLLM_D26_PREFILL_QUANT_OPT", off_val)
        assert envs.VLLM_D26_PREFILL_QUANT_OPT is False

    for on_val in ("1", "true", "True", "yes", "on", " 1 "):
        monkeypatch.setenv("VLLM_D26_PREFILL_QUANT_OPT", on_val)
        assert envs.VLLM_D26_PREFILL_QUANT_OPT is True


def test_sm120_veto_invariants_and_opt16_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.kernels.linear.mxfp8 import b12x, b12x_bmm

    # SM120 KB VETO invariants must NEVER be mutated.
    assert b12x._CUBLAS_MXFP8_MIN_M == 1024
    assert b12x_bmm._CUBLAS_BMM_MIN_M == 4096
    monkeypatch.delenv("VLLM_D18_HUMMING_FUSED_W13_SILU_MXFP8", raising=False)
    assert envs.VLLM_D18_HUMMING_FUSED_W13_SILU_MXFP8 is False
    monkeypatch.delenv("VLLM_D19_PREFILL_WQB_OPT", raising=False)
    monkeypatch.delenv("VLLM_D19_PREFILL_WQB_L2_STRIPE", raising=False)
    assert b12x._d19_prefill_wqb_opt_mode() == "off"

    # OPT16 M16 zero-pad producer thresholds: default OFF preserves 4096.
    monkeypatch.delenv("VLLM_D26_PREFILL_QUANT_OPT", raising=False)
    assert b12x._d26_opt16_m16_min_tokens() == 4096
    assert b12x._d26_opt16_bmm_min_tokens() == 4096

    # Opt-in ON closes 1024..4095 (dense) and 2048..4095 (grouped wo_a) gaps.
    monkeypatch.setenv("VLLM_D26_PREFILL_QUANT_OPT", "1")
    assert b12x._d26_opt16_m16_min_tokens() == 1024
    assert b12x._d26_opt16_bmm_min_tokens() == 2048


# ---------------------------------------------------------------------------
# 2. L2-hot 2-stripe shared_experts partitioning & alignment invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [9216, 9600, 10240, 11040, 11151, 16384])
def test_l2_striped_shared_gate_up_alignment_invariants(m: int) -> None:
    from vllm.model_executor.kernels.linear.mxfp8.b12x import (
        _D26_SHARED_STRIPE_MIN_M,
        _D26_SHARED_STRIPE_ROWS,
    )

    assert _D26_SHARED_STRIPE_MIN_M == 9216
    assert _D26_SHARED_STRIPE_ROWS == 5888
    assert _D26_SHARED_STRIPE_ROWS % 128 == 0
    assert _D26_SHARED_STRIPE_ROWS % 16 == 0

    sr = _D26_SHARED_STRIPE_ROWS
    m_pad = (m + 15) & ~15
    m_tiles = (m_pad + 127) // 128

    covered_rows = 0
    covered_tiles = 0
    for s0 in range(0, m, sr):
        s1 = min(m, s0 + sr)
        sm = s1 - s0
        sm_pad = ((sm + 15) & ~15) if (sm % 16) != 0 else sm
        st0 = s0 // 128
        st1 = (s1 + 127) // 128
        # Every stripe boundary must be 128-row scale-tile aligned.
        assert s0 % 128 == 0
        assert st0 == covered_tiles
        assert s0 + sm_pad <= m_pad
        assert sm_pad % 16 == 0
        assert (sm_pad + 127) // 128 == st1 - st0
        covered_rows += sm
        covered_tiles = st1

    assert covered_rows == m
    assert covered_tiles == m_tiles


def test_l2_striped_shared_gate_up_cpu_guards_return_none() -> None:
    from vllm.model_executor.kernels.linear.mxfp8.b12x import (
        try_d26_l2_striped_gate_up_silu_mxfp8,
    )

    dummy_linear = torch.nn.Linear(5120, 4608, bias=False)
    x_cpu = torch.zeros((11040, 5120), dtype=torch.bfloat16)
    assert try_d26_l2_striped_gate_up_silu_mxfp8(dummy_linear, x_cpu) is None


# ---------------------------------------------------------------------------
# 3. Exhaustive IEEE-754 UE8M0 `/448.0` & 64-dim-only inverse-RoPE parity
# ---------------------------------------------------------------------------


def test_ieee_ue8m0_wo_inv_rope_exhaustive_bf16_bit_exact() -> None:
    """Verify `mantissa > 0x600000` matches `ceil(log2(amax / 448.0))` over ALL
    32,639 positive finite BF16 values with 0 diffs."""
    u16 = torch.arange(1, 0x7F80, dtype=torch.int32).to(torch.uint16)
    f32_pos = u16.view(torch.bfloat16).to(torch.float32)

    bits = f32_pos.view(torch.uint32).to(torch.int64)
    exp_ieee = (
        ((bits >> 23) & 0xFF) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(torch.int64)
    ).clamp(-127, 127)
    sf_ieee = (exp_ieee + 127).to(torch.uint8)
    sf_div = (
        torch.ceil(torch.log2(f32_pos / 448.0)).clamp(-127, 127) + 127
    ).to(torch.uint8)
    assert torch.equal(sf_ieee, sf_div)

    inv_bits = torch.where(
        exp_ieee == 127,
        torch.full_like(exp_ieee, 0x00400000),
        (127 - exp_ieee) << 23,
    ).to(torch.uint32)
    inv_ref = (1.0 / torch.exp2(exp_ieee.to(torch.float32))).view(torch.uint32)
    assert torch.equal(inv_bits, inv_ref)


def test_inv_rope_64_only_bit_exact_vs_masked_512() -> None:
    torch.manual_seed(42)
    x = torch.randn((128, 512), dtype=torch.bfloat16).to(torch.float32)
    cos = torch.randn((128, 32), dtype=torch.float32)
    sin = torch.randn((128, 32), dtype=torch.float32)

    c_full = torch.cat([torch.ones((128, 224)), cos], dim=-1)
    s_full = torch.cat([torch.zeros((128, 224)), sin], dim=-1)
    ev, od = x.view(128, 256, 2).unbind(-1)
    inv_masked = torch.stack(
        [ev * c_full + od * s_full, od * c_full - ev * s_full], dim=-1
    ).view(128, 512)

    ev64, od64 = x[:, 448:].view(128, 32, 2).unbind(-1)
    inv_tail = torch.stack(
        [ev64 * cos + od64 * sin, od64 * cos - ev64 * sin], dim=-1
    ).view(128, 64)
    inv_fast = torch.cat([x[:, :448], inv_tail], dim=-1)
    assert torch.equal(inv_masked.view(torch.uint32), inv_fast.view(torch.uint32))


# ---------------------------------------------------------------------------
# 4. F8_128x4 scale layout indexing & 6D scale_mma roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m, groups, hpg", [(1024, 8, 8), (2703, 8, 8), (11151, 8, 8)])
def test_grouped_inv_rope_scale_mma_layout_bijection(
    m: int, groups: int, hpg: int
) -> None:
    m_pad = (m + 15) & ~15
    m_tiles = (m_pad + 127) // 128
    assert m_tiles == (m + 127) // 128
    k_tiles = (hpg * 512) // 128
    torch.manual_seed(m + groups)

    raw = torch.full((groups, m_tiles * 128, k_tiles * 4), 127, dtype=torch.uint8)
    raw[:, :m, :] = torch.randint(1, 250, (groups, m, k_tiles * 4), dtype=torch.uint8)
    ref_phys = (
        raw.view(groups, m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )

    # Verify flat offset formula used by `_d26_inv_rope_quantize_grouped_contig_kernel`.
    out_phys = torch.zeros_like(ref_phys)
    flat = out_phys.view(-1)
    rows = torch.arange(m_tiles * 128, dtype=torch.int64)
    m_tile = rows // 128
    r32 = rows % 32
    r4 = (rows // 32) % 4
    k4 = torch.arange(4, dtype=torch.int64)
    for g in range(groups):
        g_base = g * m_tiles * k_tiles * 512
        for kt in range(k_tiles):
            soff = g_base + (m_tile * k_tiles + kt) * 512 + r32 * 16 + r4 * 4
            flat[soff[:, None] + k4[None, :]] = raw[g, :, kt * 4 : kt * 4 + 4]

    assert torch.equal(out_phys, ref_phys)
    scale_mma = out_phys.view(torch.float8_e8m0fnu).permute(3, 4, 1, 5, 2, 0)
    assert scale_mma.shape == (32, 4, m_tiles, 4, k_tiles, groups)
    roundtrip = scale_mma.permute(5, 2, 4, 0, 1, 3)
    assert roundtrip.is_contiguous()
    assert torch.equal(roundtrip.view(torch.uint8), ref_phys)


# ---------------------------------------------------------------------------
# 5. Single-launch q_kv_norm_quant grid partitioning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m, kv_rows", [(1024, 4), (2703, 4), (8192, 4), (11040, 4)])
def test_q_kv_norm_1launch_grid_partition_exact(m: int, kv_rows: int) -> None:
    padded_tokens = ((m + 127) // 128) * 128
    kv_ctas = (m + kv_rows - 1) // kv_rows
    total_ctas = padded_tokens + kv_ctas
    # Baseline launches `padded_tokens * 2`; D26 cuts KV CTAs by ~4x.
    assert total_ctas < padded_tokens * 2
    kv_visited = [
        r
        for pid in range(padded_tokens, total_ctas)
        for r in range((pid - padded_tokens) * kv_rows, (pid - padded_tokens + 1) * kv_rows)
        if r < m
    ]
    assert kv_visited == list(range(m))


# ---------------------------------------------------------------------------
# 6. CPU fallback parity when VLLM_D26_PREFILL_QUANT_OPT is toggled
# ---------------------------------------------------------------------------


def test_cpu_fallback_parity_with_flag_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
        quantize_grouped_mxfp8_to_mma,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        quantize_mxfp8_rows,
    )

    torch.manual_seed(7)
    x = torch.randn((32, 256), dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_D26_PREFILL_QUANT_OPT", "0")
    c0, s0 = quantize_mxfp8_rows(x)
    monkeypatch.setenv("VLLM_D26_PREFILL_QUANT_OPT", "1")
    c1, s1 = quantize_mxfp8_rows(x)
    assert torch.equal(c0.view(torch.uint8), c1.view(torch.uint8))
    assert torch.equal(s0, s1)

    phys = torch.randn((2, 32, 128), dtype=torch.bfloat16)
    out_mng = phys.permute(1, 2, 0)
    monkeypatch.setenv("VLLM_D26_PREFILL_QUANT_OPT", "0")
    q0 = quantize_grouped_mxfp8_to_mma(out_mng)
    monkeypatch.setenv("VLLM_D26_PREFILL_QUANT_OPT", "1")
    q1 = quantize_grouped_mxfp8_to_mma(out_mng)
    assert torch.equal(q0.data.view(torch.uint8), q1.data.view(torch.uint8))
    assert torch.equal(q0.scale.view(torch.uint8), q1.scale.view(torch.uint8))


def test_d26_prefill_quant_opt_registered_in_compile_factors() -> None:
    from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS

    assert "VLLM_D26_PREFILL_QUANT_OPT" in COMPILE_FACTORS
    assert "VLLM_D26_PREFILL_QUANT_OPT" not in NOT_COMPILE_FACTORS


def test_d26b_mlp_and_is_compiling_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear.mxfp8 import b12x, b12x_bmm
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils import mxfp8_activation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.models.deepseek_v41.common.ops import query_quant

    class _CudaLikeTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _cuda_like(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_CudaLikeTensor)

    # Enable cublas/e8m0 availability flags to test downstream guards on CPU.
    monkeypatch.setattr(b12x, "_CUBLAS_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(b12x, "_E8M0_DTYPE", torch.uint8)
    monkeypatch.setattr(b12x, "_SCALING_TYPE", SimpleNamespace(BlockWise1x32=1))
    monkeypatch.setattr(b12x, "_SWIZZLE_TYPE", SimpleNamespace(SWIZZLE_32_4_4=1))
    monkeypatch.setattr(b12x, "_ATEN_SCALED_MM_V2_OUT", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    x_fp8 = _cuda_like(torch.zeros((9216, 128), dtype=torch.float8_e4m3fn))
    bad_scale = _cuda_like(torch.zeros((72 * 1 * 512,), dtype=torch.int16))
    qa_bad_scale = QuantizedActivation(
        data=x_fp8,
        scale=bad_scale,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((9216, 128)),
        quant_key=kMxfp8Dynamic,
    )

    # 1. requires_unquantized_input=True -> must decline.
    layer_unq = SimpleNamespace(
        bias=None,
        requires_unquantized_input=True,
        gather_output=False,
        b12x_mxfp8_packed_weight=object(),
    )
    assert b12x.try_d26_l2_striped_gate_up_silu_mxfp8(layer_unq, qa_bad_scale) is None

    # 2. gather_output=True -> must decline.
    layer_gather = SimpleNamespace(
        bias=None,
        requires_unquantized_input=False,
        gather_output=True,
        b12x_mxfp8_packed_weight=object(),
    )
    assert (
        b12x.try_d26_l2_striped_gate_up_silu_mxfp8(layer_gather, qa_bad_scale) is None
    )

    # 3. Pre-quantized scale with element_size() != 1 -> must decline before view().
    layer_ok = SimpleNamespace(
        bias=None,
        requires_unquantized_input=False,
        gather_output=False,
        b12x_mxfp8_packed_weight=object(),
    )
    fake_w = torch.zeros((256, 128), dtype=torch.float8_e4m3fn)
    monkeypatch.setattr(
        b12x, "_get_cublas_mxfp8_weight_views", lambda *a, **k: (fake_w, fake_w)
    )
    assert b12x.try_d26_l2_striped_gate_up_silu_mxfp8(layer_ok, qa_bad_scale) is None

    # 4. torch.compiler.is_compiling() guards present on D26-B dispatch paths.
    assert "torch.compiler.is_compiling()" in inspect.getsource(
        query_quant.fused_q_kv_rmsnorm_quant
    )
    assert "torch.compiler.is_compiling()" in inspect.getsource(
        mxfp8_activation.silu_and_mul_mxfp8_swizzled
    )
    assert "torch.compiler.is_compiling()" in inspect.getsource(
        b12x._try_cublas_mxfp8_packed
    )
    assert "torch.compiler.is_compiling()" in inspect.getsource(
        b12x.try_d26_l2_striped_gate_up_silu_mxfp8
    )
    assert "torch.compiler.is_compiling()" in inspect.getsource(
        b12x_bmm.quantize_grouped_mxfp8_to_mma
    )
