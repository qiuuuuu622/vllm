# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact parity and CUDA-graph tests for GLM-5.3 FP8 quant fusions."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.kernels.triton.activation import (
    silu_and_mul_clamp_pdl,
    silu_and_mul_clamp_token_quant,
)
from vllm.model_executor.layers.mhc import HAS_TILELANG_MHC
from vllm.models.common.ops import (
    fused_q_kv_rmsnorm,
    fused_q_kv_rmsnorm_fp8_quant,
)
from vllm.models.common.ops.fp8_token_quant import (
    can_pdl_fp8_token_quant,
    dual_per_token_fp8_quant_pdl,
    per_token_fp8_quant_pdl,
    unpack_sp_fp8_rows_pdl,
)
from vllm.models.common.ops.sequence_parallel import FP8_ROW_SCALE_BYTES
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not (
        HAS_TRITON
        and current_platform.is_cuda()
        and current_platform.fp8_dtype() == torch.float8_e4m3fn
    ),
    reason="FP8 token quant fusions require CUDA E4M3 + Triton.",
)


def _ref_fp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        return (
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, 1), dtype=torch.float32, device=x.device),
        )
    q, s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    return q, s


def _assert_fp8_parity(
    q_got: torch.Tensor,
    s_got: torch.Tensor,
    q_ref: torch.Tensor,
    s_ref: torch.Tensor,
) -> None:
    assert torch.allclose(s_got, s_ref, rtol=1e-6, atol=1e-7)
    diff_bytes = (q_got.view(torch.uint8) != q_ref.view(torch.uint8)).sum().item()
    assert diff_bytes == 0, f"expected bit-exact FP8 match, got {diff_bytes} diffs"


@pytest.mark.parametrize("rows", [0, 1, 7, 38, 152])
@pytest.mark.parametrize("dim", [128, 1536, 2048, 4096])
def test_per_token_fp8_quant_pdl_parity(rows: int, dim: int):
    torch.manual_seed(0)
    # Non-contiguous row stride (e.g. split view).
    backing = torch.randn(rows, dim + 64, device="cuda", dtype=torch.bfloat16) * 3.0
    x = backing[:, :dim]
    q_ref, s_ref = _ref_fp8_quant(x)
    qa = per_token_fp8_quant_pdl(x)
    _assert_fp8_parity(qa.data, qa.scale, q_ref, s_ref)


@pytest.mark.parametrize("rows", [0, 1, 38, 152])
def test_dual_per_token_fp8_quant_pdl_parity(rows: int):
    torch.manual_seed(1)
    proj = torch.randn(rows, 6416, device="cuda", dtype=torch.bfloat16) * 2.0
    f_a = proj[:, 6160:6288]
    g_a = proj[:, 6288:6416]
    qf_ref, sf_ref = _ref_fp8_quant(f_a)
    qg_ref, sg_ref = _ref_fp8_quant(g_a)
    qa_f, qa_g = dual_per_token_fp8_quant_pdl(f_a, g_a)
    _assert_fp8_parity(qa_f.data, qa_f.scale, qf_ref, sf_ref)
    _assert_fp8_parity(qa_g.data, qa_g.scale, qg_ref, sg_ref)


@pytest.mark.parametrize("rows", [0, 1, 38, 152])
def test_unpack_sp_fp8_rows_pdl_parity(rows: int):
    torch.manual_seed(2)
    hidden = 4096
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    q_ref, s_ref = _ref_fp8_quant(x)
    packed = torch.empty(
        (rows, hidden + FP8_ROW_SCALE_BYTES), dtype=torch.uint8, device="cuda"
    )
    if rows > 0:
        packed[:, :hidden].view(torch.float8_e4m3fn).copy_(q_ref)
        packed[:, hidden : hidden + 4].view(torch.float32).copy_(s_ref)
    qa = unpack_sp_fp8_rows_pdl(packed, hidden, torch.bfloat16)
    assert torch.equal(qa.data.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(qa.scale, s_ref)


@pytest.mark.parametrize("rows", [0, 1, 38, 152])
def test_fused_q_kv_rmsnorm_fp8_quant_parity(rows: int):
    torch.manual_seed(3)
    q_dim, kv_dim, rope_dim = 1536, 512, 64
    qkv = torch.randn(
        rows, q_dim + kv_dim + rope_dim, device="cuda", dtype=torch.bfloat16
    )
    q_in = qkv[:, :q_dim]
    kv_in = qkv[:, q_dim : q_dim + kv_dim]
    qw = torch.randn(q_dim, device="cuda", dtype=torch.bfloat16) + 1.0
    kvw = torch.randn(kv_dim, device="cuda", dtype=torch.bfloat16) + 1.0

    q_bf16_ref, kv_ref = fused_q_kv_rmsnorm(q_in, kv_in, qw, kvw, 1e-6)
    q_fp8_ref, q_sc_ref = _ref_fp8_quant(q_bf16_ref)

    qa_got, kv_got = fused_q_kv_rmsnorm_fp8_quant(q_in, kv_in, qw, kvw, 1e-6)
    assert torch.equal(kv_got, kv_ref)
    _assert_fp8_parity(qa_got.data, qa_got.scale, q_fp8_ref, q_sc_ref)


@pytest.mark.parametrize("rows", [0, 1, 10, 38, 152])
def test_silu_and_mul_clamp_token_quant_parity(rows: int):
    torch.manual_seed(4)
    d = 2048
    x = torch.randn(rows, 2 * d, device="cuda", dtype=torch.bfloat16) * 4.0
    out_bf16 = torch.empty((rows, d), device="cuda", dtype=torch.bfloat16)
    if rows > 0:
        silu_and_mul_clamp_pdl(out_bf16, x, 7.0, 1.0, 0.0)
    q_ref, s_ref = _ref_fp8_quant(out_bf16)

    q_got, s_got = silu_and_mul_clamp_token_quant(x, 7.0, 1.0, 0.0)
    _assert_fp8_parity(q_got, s_got, q_ref, s_ref)


@pytest.mark.skipif(not HAS_TILELANG_MHC, reason="Requires TileLang mHC support.")
@pytest.mark.parametrize("rows", [1, 16, 38])
@pytest.mark.parametrize("packed_mode", [False, True])
def test_mhc_fused_post_pre_tilelang_fp8_parity_and_cudagraph(
    rows: int, packed_mode: bool
):
    # Ensure custom ops are registered.
    import vllm.model_executor.kernels.mhc  # noqa: F401

    torch.manual_seed(5)
    H, hc = 4096, 4
    hc3 = hc * (2 + hc)
    x = torch.randn(rows, H, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(rows, hc, H, device="cuda", dtype=torch.bfloat16)
    post = torch.rand(rows, hc, 1, device="cuda", dtype=torch.float32)
    comb = torch.rand(rows, hc, hc, device="cuda", dtype=torch.float32)
    fn = torch.randn(hc3, hc * H, device="cuda", dtype=torch.float32) * 0.02
    hc_scale = torch.ones(3, device="cuda", dtype=torch.float32)
    hc_base = torch.zeros(hc3, device="cuda", dtype=torch.float32)
    nw = torch.randn(H, device="cuda", dtype=torch.bfloat16) + 1.0

    res_ref, pm_ref, cm_ref, li_ref = torch.ops.vllm.mhc_fused_post_pre_tilelang(
        x,
        res,
        post,
        comb,
        fn,
        hc_scale,
        hc_base,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        1,
        1,
        nw,
        1e-6,
    )
    q_ref, s_ref = _ref_fp8_quant(li_ref)

    write_bf16 = not packed_mode
    pad = FP8_ROW_SCALE_BYTES if packed_mode else 0
    res_g, pm_g, cm_g, li_g, fp8_g, sc_g = (
        torch.ops.vllm.mhc_fused_post_pre_tilelang_fp8(
            x,
            res,
            post,
            comb,
            fn,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            nw,
            1e-6,
            write_bf16,
            pad,
        )
    )
    assert torch.equal(res_g, res_ref)
    assert torch.equal(pm_g, pm_ref)
    assert torch.equal(cm_g, cm_ref)
    if write_bf16:
        assert torch.equal(li_g, li_ref)
        _assert_fp8_parity(fp8_g, sc_g, q_ref, s_ref)
    else:
        assert fp8_g.shape == (rows, H + FP8_ROW_SCALE_BYTES)
        _assert_fp8_parity(fp8_g[:, :H].view(torch.float8_e4m3fn), sc_g, q_ref, s_ref)

    if rows == 38:
        # Verify CUDA graph capture and replay determinism.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_cg = torch.ops.vllm.mhc_fused_post_pre_tilelang_fp8(
                x,
                res,
                post,
                comb,
                fn,
                hc_scale,
                hc_base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
                nw,
                1e-6,
                write_bf16,
                pad,
            )
        g.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out_cg[0], res_ref)
        if write_bf16:
            assert torch.equal(out_cg[3], li_ref)
            _assert_fp8_parity(out_cg[4], out_cg[5], q_ref, s_ref)
        else:
            _assert_fp8_parity(
                out_cg[4][:, :H].view(torch.float8_e4m3fn), out_cg[5], q_ref, s_ref
            )


def test_can_pdl_fp8_token_quant_without_vllm_config():
    """Calling can_pdl_fp8_token_quant during forward() when current_vllm_config
    is unset must not raise AssertionError and must respect resolved QuantFP8."""
    import types

    from vllm.config.vllm import get_current_vllm_config_or_none

    assert get_current_vllm_config_or_none() is None

    def _make_consumer(cuda_mode: bool) -> torch.nn.Module:
        mod = torch.nn.Module()
        qop = types.SimpleNamespace()
        qop.forward_native = lambda *a, **kw: None
        qop.forward_cuda = lambda *a, **kw: None
        qop._forward_method = qop.forward_cuda if cuda_mode else qop.forward_native
        # Fake FP8 dynamic per-token linear quant_method.
        qm = types.SimpleNamespace(
            quant_fp8=qop,
            quant_config=types.SimpleNamespace(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=None,
            ),
            block_quant=False,
        )
        mod.quant_method = qm
        return mod

    # Patch takes_fp8_token_rows to focus on _consumer_quant_fp8_uses_cuda.
    from unittest.mock import patch

    with patch(
        "vllm.models.common.ops.fp8_token_quant.takes_fp8_token_rows",
        return_value=True,
    ):
        assert can_pdl_fp8_token_quant(_make_consumer(True), 1536) is True
        assert can_pdl_fp8_token_quant(_make_consumer(False), 1536) is False
        assert can_pdl_fp8_token_quant(_make_consumer(True), 16384) is False
