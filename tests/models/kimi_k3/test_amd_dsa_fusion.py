# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.models.kimi_k3.amd.dsa import (
    KimiK3DSAIndexerKNorm,
    _dsa_indexer_prep_kernel,
    _index_weights_kernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("num_tokens", [1, 7, 32, 128, 256])
def test_dsa_indexer_prep_fused_bit_exact_gpu(num_tokens: int) -> None:
    torch.manual_seed(101 + num_tokens)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, head_dim = 32, 128
    weight_scale = num_heads**-0.5
    softmax_scale = head_dim**-0.5
    eps = 1e-6

    merged = torch.randn((num_tokens, 3808), device=device, dtype=dtype)
    k_raw = merged[:, 3648:3776]
    v_raw = merged[:, 3776:3808]
    index_q = torch.randn((num_tokens, num_heads, head_dim), device=device, dtype=dtype)
    # Inject edge rows: all zeros and tiny subnormals.
    if num_tokens >= 2:
        index_q[0, 0].zero_()
        index_q[1, 3].fill_(1e-7)

    k_norm = KimiK3DSAIndexerKNorm(head_dim, eps=eps).to(device=device)
    with torch.no_grad():
        k_norm.weight.copy_(torch.randn(head_dim, device=device, dtype=torch.float32))
        k_norm.bias.copy_(torch.randn(head_dim, device=device, dtype=torch.float32))

    # Reference 3-kernel path
    ref_k = k_norm(k_raw)
    ref_q_fp8, ref_q_scale = per_token_group_quant_fp8(
        index_q.reshape(-1, head_dim).contiguous(),
        head_dim,
        column_major_scales=False,
        use_ue8m0=True,
    )
    ref_q_fp8 = ref_q_fp8.view(index_q.shape)
    ref_w = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=device)
    _index_weights_kernel[(num_tokens,)](
        v_raw,
        ref_q_scale,
        ref_w,
        v_raw.stride(0),
        weight_scale,
        softmax_scale,
        NUM_HEADS=num_heads,
        BLOCK=triton.next_power_of_2(num_heads),
    )

    # Fused 1-kernel path
    fp8_dtype = current_platform.fp8_dtype()
    finfo = torch.finfo(fp8_dtype)
    out_q_fp8 = torch.empty(index_q.shape, dtype=fp8_dtype, device=device)
    out_w = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=device)
    out_k = torch.empty(k_raw.shape, dtype=dtype, device=device)
    _dsa_indexer_prep_kernel[(num_tokens, num_heads + 1)](
        index_q,
        index_q.stride(0),
        index_q.stride(1),
        v_raw,
        v_raw.stride(0),
        k_raw,
        k_raw.stride(0),
        k_norm.weight,
        k_norm.bias,
        out_q_fp8,
        out_q_fp8.stride(0),
        out_q_fp8.stride(1),
        out_w,
        out_w.stride(0),
        out_k,
        out_k.stride(0),
        weight_scale,
        softmax_scale,
        eps,
        fp8_min=finfo.min,
        fp8_max=finfo.max,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        HEAD_BLOCK=triton.next_power_of_2(head_dim),
        num_warps=2,
    )
    torch.accelerator.synchronize()

    if num_tokens == 1:
        # 1-row slices are contiguous, so KimiK3DSAIndexerKNorm takes F.layer_norm
        # with bf16 weights while the Triton kernel keeps fp32 weights.
        assert torch.allclose(out_k.float(), ref_k.float(), atol=2e-2, rtol=1e-2)
    else:
        assert torch.equal(out_k, ref_k)
    assert torch.equal(out_q_fp8.view(torch.uint8), ref_q_fp8.view(torch.uint8))
    assert torch.equal(out_w, ref_w)
