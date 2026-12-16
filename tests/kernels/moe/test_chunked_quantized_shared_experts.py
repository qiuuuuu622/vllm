# SPDX-License-Identifier: Apache-2.0
"""Unit tests for #449: per-chunk QuantizedActivation slicing in modular_kernel."""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.fused_moe.modular_kernel import (
    _can_slice_shared_experts_input,
    _slice_shared_experts_input,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    swizzle_mxfp8_scale,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic


@pytest.mark.parametrize("num_tokens,chunk_cap", [(1536, 768), (1000, 768), (1536, 512)])
def test_slice_quantized_activation_1d_swizzled_bit_exact(
    num_tokens: int, chunk_cap: int
) -> None:
    k = 5120
    data = torch.randint(0, 255, (num_tokens, k), dtype=torch.uint8)
    raw_scales = torch.randint(1, 254, (num_tokens, k // 32), dtype=torch.uint8)
    swizzled = swizzle_mxfp8_scale(raw_scales, M=num_tokens, K=k)
    qa = QuantizedActivation(
        data=data,
        scale=swizzled,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, k)),
        quant_key=kMxfp8Dynamic,
    )
    assert _can_slice_shared_experts_input(qa, num_tokens, chunk_cap)
    for start in range(0, num_tokens, chunk_cap):
        end = min(start + chunk_cap, num_tokens)
        sub = _slice_shared_experts_input(qa, start, end, num_tokens)
        assert isinstance(sub, QuantizedActivation)
        assert torch.equal(sub.data, data[start:end])
        assert sub.orig_shape == torch.Size((end - start, k))
        expected_swiz = swizzle_mxfp8_scale(raw_scales[start:end], M=end - start, K=k)
        assert torch.equal(sub.scale, expected_swiz)


def test_slice_quantized_activation_2d_row_major_and_guards() -> None:
    num_tokens, k, chunk_cap = 1536, 5120, 768
    data = torch.randint(0, 255, (num_tokens, k), dtype=torch.uint8)
    scales_2d = torch.randint(1, 254, (num_tokens, k // 32), dtype=torch.uint8)
    qa = QuantizedActivation(
        data=data,
        scale=scales_2d,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, k)),
        quant_key=kMxfp8Dynamic,
    )
    assert _can_slice_shared_experts_input(qa, num_tokens, chunk_cap)
    # Unaligned chunk_cap must be conservatively rejected
    assert not _can_slice_shared_experts_input(qa, num_tokens, 700)
    # Row count mismatch must be rejected
    assert not _can_slice_shared_experts_input(qa, num_tokens + 1, chunk_cap)
    sub0 = _slice_shared_experts_input(qa, 0, 768, num_tokens)
    sub1 = _slice_shared_experts_input(qa, 768, 1536, num_tokens)
    assert isinstance(sub0, QuantizedActivation) and isinstance(sub1, QuantizedActivation)
    assert torch.equal(sub0.scale, scales_2d[:768])
    assert torch.equal(sub1.scale, scales_2d[768:])
