# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity, edge-case, and CUDA-graph tests for radix top-k/top-p kernels."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.sample.ops.topk_topp_radix import apply_top_k_top_p_radix
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

pytestmark = pytest.mark.skipif(
    not (HAS_TRITON and current_platform.is_cuda()),
    reason="CUDA Triton radix top-k/top-p kernels require CUDA + Triton.",
)


def _make_logits(batch: int, vocab: int, dist: str, seed: int = 42) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    if dist == "llm":
        x = torch.randn(batch, vocab, generator=g, device="cuda", dtype=torch.float32)
        x.mul_(2.5)
        for r in range(batch):
            base = (r * 997) % vocab
            x[r, base] = 22.0
            x[r, (base + 1) % vocab] = 20.5
            x[r, (base + 2) % vocab] = 19.2
            x[r, (base + 3) % vocab] = 18.0
        return x
    if dist == "peaked":
        x = torch.randn(batch, vocab, generator=g, device="cuda", dtype=torch.float32)
        x.mul_(3.0)
        x[:, :64] += 10.0
        return x
    if dist == "wide":
        x = torch.randn(batch, vocab, generator=g, device="cuda", dtype=torch.float32)
        x.mul_(0.5)
        return x
    raise ValueError(dist)


def _assert_parity(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    *,
    has_topp_only_rows: bool = True,
) -> None:
    got = apply_top_k_top_p_radix(
        logits.clone(), k, p, has_topp_only_rows=has_topp_only_rows
    )
    ref = apply_top_k_top_p_pytorch(logits.clone(), k, p)
    assert not got.isnan().any()
    got_kept = torch.isfinite(got).sum(dim=-1)
    ref_kept = torch.isfinite(ref).sum(dim=-1)
    if p is None:
        assert torch.equal(got_kept, ref_kept), (
            f"top-k count mismatch: got={got_kept.tolist()} ref={ref_kept.tolist()}"
        )
        assert torch.equal(torch.isfinite(got), torch.isfinite(ref))
    else:
        max_diff = (got_kept - ref_kept).abs().max().item()
        max_kept = max(ref_kept.max().item(), 1)
        assert max_diff <= 2 or (max_diff / max_kept) < 0.005, (
            f"top-p count drift: max_diff={max_diff} max_kept={max_kept}"
        )


@pytest.mark.parametrize("batch", [1, 37, 64, 148])
@pytest.mark.parametrize("dist", ["llm", "peaked", "wide"])
def test_glm_vocab_distributions(batch: int, dist: str):
    vocab = 154880
    logits = _make_logits(batch, vocab, dist)
    p = torch.full((batch,), 0.95, device="cuda", dtype=torch.float32)
    k = torch.full((batch,), 50, device="cuda", dtype=torch.int32)

    _assert_parity(logits, None, p)
    _assert_parity(logits, k, None)
    _assert_parity(logits, k, p, has_topp_only_rows=False)


def test_mixed_batch_greedy_topk_topp_edge_cases():
    vocab = 154880
    batch = 72
    logits = _make_logits(batch, vocab, "llm")
    # Row 0: all -inf; row 1: forced 1e9; row 2: 5000 tied tokens; row 3: grammar
    logits[0].fill_(float("-inf"))
    logits[1, 13] = 1e9
    logits[2].fill_(-8.0)
    logits[2, :5000] = 0.0
    logits[2, -32:] = 4.0
    logits[3].fill_(float("-inf"))
    logits[3, :10] = torch.linspace(1.0, 2.0, 10, device="cuda")

    k = torch.full((batch,), vocab, device="cuda", dtype=torch.int32)
    p = torch.full((batch,), 0.95, device="cuda", dtype=torch.float32)
    # Mix greedy (k=1), active top-k, top-p only, no-op (p=1.0), and p=0.0.
    k[4:16] = 1
    k[16:32] = 40
    p[16:24] = 1.0
    p[32:40] = 1.0
    p[40:44] = 0.0
    k[3] = 50
    p[3] = 0.6

    got = apply_top_k_top_p_triton(logits.clone(), k, p)
    ref = apply_top_k_top_p_pytorch(logits.clone(), k, p)
    assert not got.isnan().any()
    assert (got[0] == float("-inf")).all()
    assert torch.isfinite(got[1]).sum().item() == 1 and got[1, 13].item() == 1e9
    assert (torch.isfinite(got[4:16]).sum(dim=-1) == 1).all()
    assert (torch.isfinite(got[40:44]).sum(dim=-1) == 1).all()
    assert torch.equal(got[32:40], logits[32:40])
    # Exact tie count and index-ordered tie break on row 2.
    assert torch.isfinite(got[2]).sum().item() == torch.isfinite(ref[2]).sum().item()
    # Grammar row 3 trimmed by top-p.
    assert 0 < torch.isfinite(got[3]).sum().item() < 10


@pytest.mark.parametrize("batch", [37, 148])
def test_radix_cudagraph_capture_and_replay(batch: int):
    vocab = 154880
    src_a = _make_logits(batch, vocab, "llm", seed=1)
    src_b = _make_logits(batch, vocab, "peaked", seed=2)
    p = torch.full((batch,), 0.95, device="cuda", dtype=torch.float32)

    buf = src_a.clone()
    ref_a = apply_top_k_top_p_triton(src_a.clone(), None, p)
    ref_b = apply_top_k_top_p_triton(src_b.clone(), None, p)

    # Warmup before CUDA graph capture.
    apply_top_k_top_p_triton(buf.clone(), None, p)
    torch.accelerator.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        apply_top_k_top_p_triton(buf, None, p)

    buf.copy_(src_a)
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(buf, ref_a)

    buf.copy_(src_b)
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(buf, ref_b)
