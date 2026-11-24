# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed MXFP8 rows of the token-parallel MoE all-gather."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="needs an FP8-capable CUDA GPU",
)

HIDDEN, EXPERTS = 5120, 384


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The Humming experts' MXFP8 activation rule: E4M3 codes and UE8M0 bytes
    of `2^ceil(log2(max(max|x| / 448, 1e-30)))` per 32 columns."""
    groups = x.float().view(x.shape[0], -1, 32)
    raw = torch.clamp_min(groups.abs().amax(-1) / 448.0, 1e-30)
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    codes = (groups / bits.view(torch.float32)[..., None]).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8).view(x.shape[0], -1), (bits >> 23).to(torch.uint8)


def _dequantize(codes: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:
    values = codes.view(torch.float8_e4m3fn).float().view(codes.shape[0], -1, 32)
    return (values * torch.exp2(exponents.float() - 127)[..., None]).flatten(1)


def _rows(n: int) -> torch.Tensor:
    g = torch.Generator("cuda").manual_seed(n)
    scale = torch.exp(torch.randn(n, 1, generator=g, device="cuda") * 2)
    x = (torch.randn(n, HIDDEN, generator=g, device="cuda") * scale).bfloat16()
    x[0] = 0
    x[1 % n, :32] = 0
    x[1 % n, 7] = 1.75 * 2**3  # a group maximum of exactly 448 * 2^k
    return x


@pytest.mark.parametrize("rows", [1, 3, 1027])
def test_pack_rows_matches_quantizer(rows: int):
    from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
        pack_rows,
        row_bytes,
    )

    x = _rows(rows)
    logits = torch.randn(rows, EXPERTS, device="cuda")
    packed = pack_rows(x, logits).view(torch.uint8)
    assert packed.shape == (rows, row_bytes(HIDDEN, EXPERTS))
    codes, exponents = _quantize(x)
    assert torch.equal(packed[:, :HIDDEN], codes)
    assert torch.equal(packed[:, HIDDEN : HIDDEN + HIDDEN // 32], exponents)
    logits_bytes = packed[:, HIDDEN + HIDDEN // 32 :].contiguous()
    assert torch.equal(logits_bytes.view(torch.float32), logits)


@pytest.mark.parametrize("rows", [1, 1027])
def test_unpacked_rows_requantize_to_the_same_values(rows: int):
    """Unpacking is exact, and quantizing the unpacked rows again gives the
    same dequantized values (a group whose largest code is 224 comes back as
    doubled codes at half the scale), so the experts see the same operands."""
    from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
        pack_rows,
        unpack_rows,
    )

    x = _rows(rows)
    logits = torch.randn(rows, EXPERTS, device="cuda")
    unpacked, logits_back = unpack_rows(pack_rows(x, logits), HIDDEN, EXPERTS)
    assert torch.equal(logits_back, logits)
    reference = _dequantize(*_quantize(x))
    assert torch.equal(unpacked.float(), reference)
    assert torch.equal(_dequantize(*_quantize(unpacked)), reference)
