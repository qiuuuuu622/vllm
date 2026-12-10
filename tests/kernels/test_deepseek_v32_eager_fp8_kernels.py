# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA bit-exactness tests for the SiluAndMul + per-token FP8 fusion."""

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
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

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
