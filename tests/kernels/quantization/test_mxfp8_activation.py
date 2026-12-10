# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MXFP8 activation rule of the SM120 Humming and b12x paths."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize_reference,
    quantize_mxfp8_rows,
)
from vllm.platforms import current_platform


def test_scale_rounds_up_to_a_power_of_two():
    x = torch.zeros(4, 32)
    x[0, 0] = 448.0  # 448 * 2^0
    x[1, 0] = 449.0  # just above: 2^1, code 224.5 -> 224
    x[2, 3] = -3.5  # 448 * 2^-7
    # Row 3 is zero: the 1e-30 floor rounds up to 2^-99.
    codes, exponents = mxfp8_quantize_reference(x)
    assert exponents.tolist() == [127, 128, 120, 28]
    assert codes.float()[[0, 1, 2], [0, 0, 3]].tolist() == [448.0, 224.0, -448.0]
    assert not codes.float()[3].any()


def test_rows_on_cpu_follow_the_reference():
    x = (torch.randn(3, 256) * torch.tensor([[1e-3], [1.0], [1e3]])).bfloat16()
    codes, scales = quantize_mxfp8_rows(x)
    ref_codes, ref_exponents = mxfp8_quantize_reference(x.float().view(3, 8, 32))
    ref_bytes = ref_codes.view(torch.uint8).view(3, 256)
    assert torch.equal(codes.view(torch.uint8), ref_bytes)
    assert torch.equal(scales, ref_exponents)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="needs an FP8-capable CUDA GPU",
)
@pytest.mark.parametrize("rows", [1, 3, 517])
@pytest.mark.parametrize("hidden", [288, 7168])
def test_rows_kernel_matches_reference_into_strided_buffers(rows: int, hidden: int):
    g = torch.Generator("cuda").manual_seed(rows + hidden)
    scale = torch.exp(torch.randn(rows, 1, generator=g, device="cuda") * 4)
    x = (torch.randn(rows, hidden, generator=g, device="cuda") * scale).bfloat16()
    x[0, :32] = 0
    codes = torch.empty(rows, hidden + 64, dtype=torch.float8_e4m3fn, device="cuda")
    scales = torch.empty(rows, hidden // 32 + 8, dtype=torch.uint8, device="cuda")
    quantize_mxfp8_rows(x, codes[:, :hidden], scales[:, : hidden // 32])
    ref_codes, ref_exponents = mxfp8_quantize_reference(
        x.float().view(rows, hidden // 32, 32)
    )
    assert torch.equal(
        codes[:, :hidden].view(torch.uint8),
        ref_codes.view(torch.uint8).view(rows, hidden),
    )
    assert torch.equal(scales[:, : hidden // 32], ref_exponents)
