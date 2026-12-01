# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA bit-exactness and CUDA Graph tests for DeepseekV32 eager FP8 fusions."""

from __future__ import annotations

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe.silu_mul_token_quant import (
    silu_mul_token_quant,
)
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.models.common.ops.fused_rms_norm_quant import fused_add_rms_norm_fp8_quant
from vllm.models.deepseek_v32.common.kernels import fused_norm_rope
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.dcp_v_first_int8_rs_fp8_reduce import (
    _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_FP8_QUANT_KERNEL,
    _FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL,
)
from vllm.v1.attention.ops.dcp_v_first_int8_rs_reduce import (
    _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL,
    _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL,
)

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.has_device_capability(90)
        and current_platform.supports_fp8()
    ),
    reason="Requires SM90+ CUDA GPU with native FP8 support",
)


def _assert_fp8_bit_exact(
    q: torch.Tensor,
    scale: torch.Tensor,
    ref_q: torch.Tensor,
    ref_scale: torch.Tensor,
) -> None:
    assert q.shape == ref_q.shape and q.dtype == ref_q.dtype
    assert scale.shape == ref_scale.shape and scale.dtype == torch.float32
    torch.testing.assert_close(scale, ref_scale, rtol=0.0, atol=0.0)
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))


@pytest.mark.parametrize("rows", [1, 7, 64, 256])
@pytest.mark.parametrize("hidden", [256, 512, 2048, 2304, 4608, 12288, 18432])
@torch.inference_mode()
def test_silu_mul_token_quant_bit_exact(rows: int, hidden: int) -> None:
    """Site (b): single-tile and tiled silu_mul_token_quant match unfused BF16."""
    set_random_seed(42)
    x = torch.randn(rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 2.5
    if rows > 1:
        x[0].zero_()

    act = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    torch.ops._C.silu_and_mul(act, x)
    ref_q, ref_s = ops.scaled_fp8_quant(act, None, use_per_token_if_dynamic=True)

    q, s = silu_mul_token_quant(x)
    _assert_fp8_bit_exact(q, s, ref_q, ref_s)


@torch.inference_mode()
def test_maybe_fused_act_quant_dynamic_token() -> None:
    """Site (b): maybe_fused_act_quant dispatches (SiluAndMul, kFp8DynamicTokenSym)."""
    set_random_seed(7)
    linear = torch.nn.Module()
    linear._input_quant_key = kFp8DynamicTokenSym  # type: ignore[attr-defined]
    x = torch.randn(16, 1024, device="cuda", dtype=torch.bfloat16)
    qa = maybe_fused_act_quant(SiluAndMul(), x, linear)  # type: ignore[arg-type]
    assert isinstance(qa, QuantizedActivation)
    assert qa.quant_key == kFp8DynamicTokenSym

    act = torch.empty((16, 512), device="cuda", dtype=torch.bfloat16)
    torch.ops._C.silu_and_mul(act, x)
    ref_q, ref_s = ops.scaled_fp8_quant(act, None, use_per_token_if_dynamic=True)
    _assert_fp8_bit_exact(qa.data, qa.scale, ref_q, ref_s)


@pytest.mark.parametrize("rows", [1, 16, 128, 512])
@pytest.mark.parametrize("hidden", [1536, 6144, 7168])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("write_y", [False, True])
@torch.inference_mode()
def test_fused_add_rms_norm_fp8_quant_bit_exact(
    rows: int, hidden: int, has_residual: bool, write_y: bool
) -> None:
    """Site (a): fused norm + per-token FP8 quant matches standalone norm + quant."""
    set_random_seed(11)
    eps = 1e-6
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    if rows > 1:
        x[0].zero_()

    res_in = (
        torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)
        if has_residual
        else None
    )
    if res_in is not None and rows > 1:
        res_in[0].zero_()

    h_ref = x.float() + (res_in.float() if res_in is not None else 0.0)
    res_ref = h_ref.to(torch.bfloat16)
    var = (h_ref * h_ref).mean(dim=-1, keepdim=True)
    y_ref = (h_ref * torch.rsqrt(var + eps) * w.float()).to(torch.bfloat16)
    ref_q, ref_s = ops.scaled_fp8_quant(y_ref, None, use_per_token_if_dynamic=True)

    res_buf = res_in.clone() if res_in is not None else None
    y, res_out, qa = fused_add_rms_norm_fp8_quant(x, res_buf, w, eps, write_y=write_y)

    if write_y:
        assert y is not None
        torch.testing.assert_close(y, y_ref, rtol=1e-2, atol=1e-2)
        ref_q_from_y, ref_s_from_y = ops.scaled_fp8_quant(
            y, None, use_per_token_if_dynamic=True
        )
        _assert_fp8_bit_exact(qa.data, qa.scale, ref_q_from_y, ref_s_from_y)
    else:
        assert y is None
        torch.testing.assert_close(qa.scale, ref_s, rtol=1e-2, atol=1e-5)
    if has_residual:
        assert res_out is res_buf
        torch.testing.assert_close(res_out, res_ref, rtol=0.0, atol=0.0)
    else:
        assert res_out is x


@pytest.mark.parametrize("hierarchical", [True, False])
@pytest.mark.parametrize("num_tokens", [1, 8, 64])
@pytest.mark.parametrize("h_local", [16, 32])
@torch.inference_mode()
def test_dcp_int8_reduce_transpose_fp8_bit_exact(
    hierarchical: bool, num_tokens: int, h_local: int
) -> None:
    """Site (c): fused DCP INT8 reduce-transpose + FP8 quant matches unfused chain."""
    set_random_seed(23)
    head_dim = 128
    world_size = 8 if hierarchical else 4
    max_tokens = max(num_tokens, 64)
    write_seq = torch.tensor([1], dtype=torch.int64, device="cuda")

    if hierarchical:
        local_partial = torch.randn(
            (max_tokens, h_local, head_dim), device="cuda", dtype=torch.float32
        )
        local_data = torch.randint(
            -127,
            128,
            (2 * max_tokens * h_local, head_dim),
            device="cuda",
            dtype=torch.int8,
        )
        local_scale = (
            torch.rand((2 * max_tokens * h_local,), device="cuda", dtype=torch.float32)
            * 0.05
        )
        ref_kernel = _FUSED_INT8_FINAL_ADD_TRANSPOSE_KERNEL
        fp8_kernel = _FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL
    else:
        local_partial = torch.empty(1, device="cuda", dtype=torch.float32)
        rows = 2 * world_size * max_tokens * h_local
        local_data = torch.randint(
            -127, 128, (rows, head_dim), device="cuda", dtype=torch.int8
        )
        local_scale = torch.rand((rows,), device="cuda", dtype=torch.float32) * 0.05
        ref_kernel = _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_KERNEL
        fp8_kernel = _FUSED_INT8_DIRECT_REDUCE_TRANSPOSE_FP8_QUANT_KERNEL

    bf16_out = torch.empty(
        (num_tokens, h_local, head_dim), device="cuda", dtype=torch.bfloat16
    )
    ref_kernel(
        local_partial,
        local_data,
        local_scale,
        bf16_out,
        write_seq,
        max_tokens=max_tokens,
        world_size=world_size,
        h_local=h_local,
        head_dim=head_dim,
        launch_pdl=False,
    )
    ref_q, ref_s = ops.scaled_fp8_quant(
        bf16_out.view(num_tokens, h_local * head_dim),
        None,
        use_per_token_if_dynamic=True,
    )

    out_fp8 = torch.empty(
        (num_tokens, h_local * head_dim), device="cuda", dtype=torch.float8_e4m3fn
    )
    out_scale = torch.empty((num_tokens, 1), device="cuda", dtype=torch.float32)
    fp8_kernel(
        local_partial,
        local_data,
        local_scale,
        out_fp8,
        out_scale,
        write_seq,
        max_tokens=max_tokens,
        world_size=world_size,
        h_local=h_local,
        head_dim=head_dim,
        orig_is_bf16=True,
        launch_pdl=False,
    )
    _assert_fp8_bit_exact(out_fp8, out_scale, ref_q, ref_s)


@pytest.mark.parametrize("num_tokens", [1, 17, 64])
@pytest.mark.parametrize("q_dim", [1536, 2048])
@pytest.mark.parametrize("write_q_c_out", [False, True])
@torch.inference_mode()
def test_fused_norm_rope_q_c_fp8_bit_exact(
    num_tokens: int, q_dim: int, write_q_c_out: bool
) -> None:
    """Site (d): fused_norm_rope q_c FP8 quant matches standalone norm + quant."""
    set_random_seed(31)
    kv_dim, rope_dim = 512, 64
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    qkv = torch.randn(
        num_tokens, q_dim + kv_dim + rope_dim, device="cuda", dtype=torch.bfloat16
    )
    q_c, kv_c, k_pe = qkv.split([q_dim, kv_dim, rope_dim], dim=-1)
    q_w = torch.randn(q_dim, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    kv_w = torch.randn(kv_dim, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0
    cos_sin = torch.randn(128, rope_dim, device="cuda", dtype=torch.float32)
    topk = torch.zeros((num_tokens, 64), device="cuda", dtype=torch.int32)

    ref_q_bf16 = fused_norm_rope(
        positions,
        q_c,
        q_w,
        1e-6,
        kv_c,
        kv_w,
        1e-6,
        k_pe,
        cos_sin,
        None,
        None,
        None,
        1e-6,
        None,
        topk,
        has_indexer=False,
    )
    assert ref_q_bf16 is not None
    ref_q_fp8, ref_q_scale = ops.scaled_fp8_quant(
        ref_q_bf16, None, use_per_token_if_dynamic=True
    )

    q_fp8 = torch.empty((num_tokens, q_dim), device="cuda", dtype=torch.float8_e4m3fn)
    q_scale = torch.empty((num_tokens, 1), device="cuda", dtype=torch.float32)
    q_bf16 = fused_norm_rope(
        positions,
        q_c,
        q_w,
        1e-6,
        kv_c,
        kv_w,
        1e-6,
        k_pe,
        cos_sin,
        None,
        None,
        None,
        1e-6,
        None,
        topk,
        has_indexer=False,
        q_c_fp8_out=q_fp8,
        q_c_scale_out=q_scale,
        write_q_c_out=write_q_c_out,
    )
    if write_q_c_out:
        assert q_bf16 is not None
        assert torch.equal(q_bf16, ref_q_bf16)
    else:
        assert q_bf16 is None
    _assert_fp8_bit_exact(q_fp8, q_scale, ref_q_fp8, ref_q_scale)


@torch.inference_mode()
def test_cudagraph_capture_and_replay_all_fusions() -> None:
    """Capture and replay Sites (a)-(d) in one CUDA graph with live input swap."""
    set_random_seed(99)
    m, h, q_dim, h_local, head_dim = 8, 6144, 1536, 16, 128
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    res_src = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    res_buf = res_src.clone()
    w = torch.ones(h, device="cuda", dtype=torch.bfloat16)
    gate_up = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
    local_partial = torch.randn(
        m, h_local, head_dim, device="cuda", dtype=torch.float32
    )
    local_data = torch.randint(
        -127, 128, (2 * m * h_local, head_dim), device="cuda", dtype=torch.int8
    )
    local_scale = torch.rand(2 * m * h_local, device="cuda", dtype=torch.float32) * 0.1
    write_seq = torch.tensor([1], dtype=torch.int64, device="cuda")
    o_fp8 = torch.empty(
        (m, h_local * head_dim), device="cuda", dtype=torch.float8_e4m3fn
    )
    o_scale = torch.empty((m, 1), device="cuda", dtype=torch.float32)
    positions = torch.arange(m, device="cuda", dtype=torch.int64)
    q_c = torch.randn(m, q_dim, device="cuda", dtype=torch.bfloat16)
    kv_c = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
    k_pe = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
    q_w = torch.ones(q_dim, device="cuda", dtype=torch.bfloat16)
    kv_w = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    cos_sin = torch.randn(32, 64, device="cuda", dtype=torch.float32)
    topk = torch.zeros((m, 64), device="cuda", dtype=torch.int32)
    q_fp8 = torch.empty((m, q_dim), device="cuda", dtype=torch.float8_e4m3fn)
    q_scale = torch.empty((m, 1), device="cuda", dtype=torch.float32)

    def _run():
        y, _, norm_qa = fused_add_rms_norm_fp8_quant(x, res_buf, w, 1e-6, write_y=True)
        silu_q, silu_s = silu_mul_token_quant(gate_up)
        _FUSED_INT8_FINAL_ADD_TRANSPOSE_FP8_QUANT_KERNEL(
            local_partial,
            local_data,
            local_scale,
            o_fp8,
            o_scale,
            write_seq,
            max_tokens=m,
            world_size=8,
            h_local=h_local,
            head_dim=head_dim,
            orig_is_bf16=True,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
        fused_norm_rope(
            positions,
            q_c,
            q_w,
            1e-6,
            kv_c,
            kv_w,
            1e-6,
            k_pe,
            cos_sin,
            None,
            None,
            None,
            1e-6,
            None,
            topk,
            has_indexer=False,
            q_c_fp8_out=q_fp8,
            q_c_scale_out=q_scale,
            write_q_c_out=False,
        )
        return y, norm_qa, silu_q, silu_s

    # Warmup outside capture.
    _run()
    torch.accelerator.synchronize()

    res_buf.copy_(res_src)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cap, norm_qa_cap, silu_q_cap, silu_s_cap = _run()

    # Mutate static inputs and replay.
    x.mul_(1.5)
    res_buf.copy_(res_src * 0.5)
    gate_up.mul_(0.75)
    local_partial.mul_(1.25)
    q_c.mul_(1.1)
    g.replay()
    torch.accelerator.synchronize()

    res_check = res_src * 0.5
    _, _, norm_qa_ref = fused_add_rms_norm_fp8_quant(
        x, res_check, w, 1e-6, write_y=True
    )
    silu_q_ref, silu_s_ref = silu_mul_token_quant(gate_up)
    _assert_fp8_bit_exact(
        norm_qa_cap.data, norm_qa_cap.scale, norm_qa_ref.data, norm_qa_ref.scale
    )
    _assert_fp8_bit_exact(silu_q_cap, silu_s_cap, silu_q_ref, silu_s_ref)
    assert y_cap is not None
    assert (o_scale > 0).all() and (q_scale > 0).all()
