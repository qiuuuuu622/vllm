# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.attention.mla_projection import mla_bmm
from vllm.v1.attention.ops.rocm_mla_bmm import (
    apply_output_sigmoid_gate_inplace,
    maybe_rocm_mla_wuk_bmm_cat_pe,
    maybe_rocm_mla_wuv_bmm,
)


def _skip_unless_gfx950() -> None:
    from vllm.platforms import current_platform
    from vllm.platforms.rocm import on_gfx950

    if not current_platform.is_rocm() or not on_gfx950():
        pytest.skip("gfx950-specific Triton MLA BMM test")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 128, 192, 256])
@pytest.mark.parametrize("rope_dim", [64, 0])
def test_rocm_mla_wuk_bmm_cat_pe_parity_gpu(num_tokens: int, rope_dim: int) -> None:
    _skip_unless_gfx950()
    torch.manual_seed(301 + num_tokens + rope_dim)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    n, p, l_dim = 12, 128, 512

    q = torch.randn((num_tokens, n, p + rope_dim), device=device, dtype=dtype) * 0.5
    w_uk_t = torch.randn((n, p, l_dim), device=device, dtype=dtype) * 0.05

    ref = torch.empty((num_tokens, n, l_dim + rope_dim), device=device, dtype=dtype)
    torch.bmm(q[..., :p].transpose(0, 1), w_uk_t, out=ref[..., :l_dim].transpose(0, 1))
    if rope_dim > 0:
        ref[..., l_dim:].copy_(q[..., p:])

    out = torch.empty_like(ref)
    assert maybe_rocm_mla_wuk_bmm_cat_pe(q, w_uk_t, out)
    torch.accelerator.synchronize()

    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=1e-2)
    if rope_dim > 0:
        assert torch.equal(out[..., l_dim:], q[..., p:])

    # Graph capture/replay
    g_out = torch.empty_like(ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert maybe_rocm_mla_wuk_bmm_cat_pe(q, w_uk_t, g_out)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(g_out, out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 128, 192, 512, 4096])
@pytest.mark.parametrize("gated", [False, True])
def test_rocm_mla_wuv_bmm_parity_gpu(num_tokens: int, gated: bool) -> None:
    _skip_unless_gfx950()
    torch.manual_seed(401 + num_tokens + int(gated))
    device = torch.device("cuda")
    dtype = torch.bfloat16
    n, k, v = 12, 512, 128

    x_raw = torch.randn((num_tokens, n, k), device=device, dtype=dtype) * 0.5
    x = x_raw.transpose(0, 1)  # (N, B, L)
    w_uv = torch.randn((n, k, v), device=device, dtype=dtype) * 0.05

    gate: torch.Tensor | None = None
    if gated:
        merged = torch.randn((num_tokens, 3808), device=device, dtype=dtype)
        gate = merged[:, 2112 : 2112 + n * v]  # strided (B, N*V)

    ref = torch.empty((num_tokens, n, v), device=device, dtype=dtype)
    torch.bmm(x, w_uv, out=ref.transpose(0, 1))
    if gate is not None:
        ref = (
            (ref.view(num_tokens, n * v).float() * torch.sigmoid(gate.float()))
            .to(dtype)
            .view(num_tokens, n, v)
        )

    out = torch.empty((num_tokens, n, v), device=device, dtype=dtype)
    assert maybe_rocm_mla_wuv_bmm(x, w_uv, out, output_gate=gate)
    torch.accelerator.synchronize()

    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=1e-2)
    if gate is not None:
        unfused = torch.empty((num_tokens, n, v), device=device, dtype=dtype)
        assert maybe_rocm_mla_wuv_bmm(x, w_uv, unfused)
        unfused_2d = unfused.view(num_tokens, n * v)
        apply_output_sigmoid_gate_inplace(unfused_2d, gate)
        torch.accelerator.synchronize()
        assert torch.equal(out, unfused)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("num_tokens", [16, 64, 128, 192, 256])
@pytest.mark.parametrize("provide_out", [False, True])
def test_rocm_mla_wuv_dcp_bmm_parity_gpu(num_tokens: int, provide_out: bool) -> None:
    _skip_unless_gfx950()
    torch.manual_seed(451 + num_tokens + int(provide_out))
    device = torch.device("cuda")
    dtype = torch.bfloat16
    n, k, v = 96, 512, 128

    cp_out = torch.randn((num_tokens, n, k), device=device, dtype=dtype) * 0.5
    w_uv = torch.randn((n, k, v), device=device, dtype=dtype) * 0.05

    ref = torch.bmm(cp_out.transpose(0, 1), w_uv)
    if provide_out:
        v_buf = torch.empty((num_tokens, n, v), device=device, dtype=dtype)
        got = mla_bmm(cp_out.transpose(0, 1), w_uv, out=v_buf.transpose(0, 1))
        assert got.data_ptr() == v_buf.data_ptr()
    else:
        got = mla_bmm(cp_out.transpose(0, 1), w_uv)
    torch.accelerator.synchronize()

    assert torch.allclose(got.float(), ref.float(), atol=2e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_apply_output_sigmoid_gate_inplace_strided_gpu() -> None:
    torch.manual_seed(501)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    x = torch.randn((32, 1536), device=device, dtype=dtype)
    merged = torch.randn((32, 3808), device=device, dtype=dtype)
    g = merged[:, 2112 : 2112 + 1536]
    ref = (x.float() * torch.sigmoid(g.float())).to(dtype)

    out = x.clone()
    apply_output_sigmoid_gate_inplace(out, g)
    torch.accelerator.synchronize()
    assert torch.equal(out, ref)
