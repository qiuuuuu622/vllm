# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`TopkAlign` (`ops/topk_align.py`) against the stock DSv4 top-k and
`moe_align_block_size`: the top-k ids and weights bitwise, the alignment's
padded total and block experts exactly, each block's tokens as a set (the
stock kernel's atomics leave their order unspecified), the padding sentinel
elsewhere; with CUDA graph padding rows and with image-token routing."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="needs an SM80-or-newer CUDA GPU",
)

SENTINEL_LO = 1000


@pytest.mark.parametrize("experts", [384, 256])
@pytest.mark.parametrize("rows", [1, 6, 12, 24, 32])
@pytest.mark.parametrize("block", [16, 32])
@pytest.mark.parametrize("variant", ["plain", "padding", "image"])
def test_matches_stock(experts: int, rows: int, block: int, variant: str):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk
    from vllm.models.deepseek_v41.nvidia.ops.topk_align import topk_align
    from vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_gemm import (  # noqa: E501
        FrontConfig,
    )

    g = torch.Generator(device="cuda").manual_seed(rows * experts + block)
    logits = torch.randn(rows, experts, device="cuda", generator=g) * 2
    bias = torch.randn(experts, device="cuda", generator=g) * 0.3
    bias_vl = input_ids = is_padding = None
    if variant == "padding":
        is_padding = torch.arange(rows, device="cuda") >= rows // 2
    if variant == "image":
        bias_vl = torch.randn(experts, device="cuda", generator=g) * 0.3
        input_ids = torch.randint(SENTINEL_LO - 3, SENTINEL_LO + 8, (rows,))
        input_ids = input_ids.cuda()
    config = FrontConfig(bias, bias_vl, SENTINEL_LO if bias_vl is not None else 0, 2.5)

    weights, ids, sorted_ids, expert_ids, total = topk_align(
        logits, config, block, input_ids=input_ids, is_padding=is_padding
    )
    want_weights, want_ids = dsv4_topk(
        logits,
        bias,
        torch.int32,
        2.5,
        is_padding=is_padding,
        input_ids=input_ids,
        bias_vl=bias_vl,
        image_sentinel_lo=SENTINEL_LO if bias_vl is not None else 0,
    )
    want_sorted, want_experts, want_total = moe_align_block_size(
        want_ids, block, experts, ignore_invalid_experts=True
    )
    assert torch.equal(ids, want_ids) and torch.equal(weights, want_weights)
    assert torch.equal(total, want_total) and torch.equal(expert_ids, want_experts)
    assert sorted_ids.shape == want_sorted.shape
    padded = int(total.item())
    for start in range(0, padded, block):
        got = sorted(sorted_ids[start : start + block].tolist())
        want = sorted(want_sorted[start : start + block].tolist())
        assert got == want
    assert bool((sorted_ids[padded:] == rows * 6).all())


def _reference_topk(logits, bias, top_k: int, scale: float):
    """The DSv4 sqrt-softplus top-k: experts by score + bias (lowest id on a
    tie), weights the selected scores renormalized and scaled."""
    scores = torch.nn.functional.softplus(logits.double()).sqrt()
    keys = scores + bias.double()
    order = torch.sort(keys, dim=-1, descending=True, stable=True).indices
    ids = order[:, :top_k]
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(-1, keepdim=True) * scale
    return weights, ids.to(torch.int32)


@pytest.mark.parametrize(("experts", "top_k"), [(128, 3), (128, 8), (256, 4)])
@pytest.mark.parametrize("rows", [1, 6, 18, 32])
def test_other_router_shapes(experts: int, top_k: int, rows: int):
    """Shapes without a Triton top-k (the DSpark draft's top-3 of 128): the
    ids of the reference selection, its weights to FP32 rounding, and the
    alignment `moe_align_block_size` gives those ids."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.models.deepseek_v41.nvidia.ops.topk_align import topk_align
    from vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_gemm import (  # noqa: E501
        FrontConfig,
    )

    block = 16
    g = torch.Generator(device="cuda").manual_seed(rows * experts + top_k)
    logits = torch.randn(rows, experts, device="cuda", generator=g) * 2
    bias = torch.randn(experts, device="cuda", generator=g) * 0.3
    config = FrontConfig(bias, None, 0, 2.5, top_k=top_k)
    weights, ids, sorted_ids, expert_ids, total = topk_align(logits, config, block)
    want_weights, want_ids = _reference_topk(logits, bias, top_k, 2.5)
    assert torch.equal(ids, want_ids)
    torch.testing.assert_close(weights.double(), want_weights, rtol=2e-6, atol=0)
    want_sorted, want_experts, want_total = moe_align_block_size(
        want_ids, block, experts, ignore_invalid_experts=True
    )
    assert torch.equal(total, want_total) and torch.equal(expert_ids, want_experts)
    padded = int(total.item())
    for start in range(0, padded, block):
        got = sorted(sorted_ids[start : start + block].tolist())
        want = sorted(want_sorted[start : start + block].tolist())
        assert got == want
    assert bool((sorted_ids[padded:] == rows * top_k).all())
