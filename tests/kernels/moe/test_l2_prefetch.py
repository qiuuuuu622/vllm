# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE L2 prefetcher only warms the cache: data and results are unchanged,
and its side stream forks and joins inside CUDA graph capture."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.l2_prefetch import (
    L2Prefetcher,
    get_l2_prefetcher,
)

pytestmark = pytest.mark.skipif(
    not L2Prefetcher.supported(), reason="TMA bulk prefetch needs SM90+"
)


def test_prefetch_leaves_data_unchanged():
    prefetcher = get_l2_prefetcher()
    assert prefetcher is not None
    weight = torch.randint(-128, 127, (64 << 20,), dtype=torch.int8, device="cuda")
    transposed = torch.randn(4096, 2048, device="cuda").t()
    expected = (weight.clone(), transposed.clone())
    assert prefetcher.fork((weight, None, transposed, torch.ones(4), object()))
    prefetcher.join()
    torch.accelerator.synchronize()
    assert torch.equal(weight, expected[0]) and torch.equal(transposed, expected[1])
    strided = torch.randn(64, 64, device="cuda")[:, ::2]
    assert not prefetcher.fork((None, torch.ones(4), strided))


def test_prefetch_inside_cuda_graph():
    prefetcher = get_l2_prefetcher()
    assert prefetcher is not None
    a = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    expected = a @ b
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prefetcher.fork((b,))  # compile outside capture
        prefetcher.join()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            assert prefetcher.fork((b,))
            out = a @ b
            prefetcher.join()
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, expected)
