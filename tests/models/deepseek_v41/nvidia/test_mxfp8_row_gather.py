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


def _routing(n: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    weights = torch.rand(n, top_k, device="cuda")
    ids = torch.randint(0, EXPERTS, (n, top_k), dtype=torch.int32, device="cuda")
    return weights, ids


@pytest.mark.parametrize("rows", [1, 3, 1027])
@pytest.mark.parametrize("top_k", [6, 7])
def test_pack_rows_matches_quantizer(rows: int, top_k: int):
    from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
        pack_rows,
        row_bytes,
    )

    x = _rows(rows)
    weights, ids = _routing(rows, top_k)
    packed = pack_rows(x, weights, ids).view(torch.uint8)
    assert packed.shape == (rows, row_bytes(HIDDEN, top_k))
    assert packed.shape[1] % 16 == 0
    codes, exponents = _quantize(x)
    assert torch.equal(packed[:, :HIDDEN], codes)
    assert torch.equal(packed[:, HIDDEN : HIDDEN + HIDDEN // 32], exponents)
    routing = packed[:, HIDDEN + HIDDEN // 32 :][:, : 8 * top_k].contiguous()
    assert torch.equal(
        routing.view(torch.int32)[:, :top_k].view(torch.float32), weights
    )
    assert torch.equal(routing.view(torch.int32)[:, top_k:], ids)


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
    weights, ids = _routing(rows, 6)
    unpacked, weights_back, ids_back = unpack_rows(
        pack_rows(x, weights, ids), HIDDEN, 6
    )
    assert torch.equal(weights_back, weights) and torch.equal(ids_back, ids)
    reference = _dequantize(*_quantize(x))
    assert torch.equal(unpacked.float(), reference)
    assert torch.equal(_dequantize(*_quantize(unpacked)), reference)
