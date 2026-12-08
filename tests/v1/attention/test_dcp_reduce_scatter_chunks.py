# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A long prefill chunk's DCP head reduce-scatter runs over bounded token chunks and
matches one call over the whole partial output."""

from types import SimpleNamespace

import torch

from vllm.v1.attention.ops import dcp


def test_head_reduce_scatter_chunks_match_one_call(monkeypatch):
    world_size, rank = 4, 1

    def reduce_scatter(t: torch.Tensor, dim: int) -> torch.Tensor:
        # This rank's head slice of the sum over ranks that hold identical inputs.
        heads = t.shape[dim] // world_size
        return (t * world_size).narrow(dim, rank * heads, heads).contiguous()

    group = SimpleNamespace(world_size=world_size, reduce_scatter=reduce_scatter)
    out = torch.randn(37, 8, 16)
    row_bytes = out[0].numel() * out.element_size()
    monkeypatch.setattr(dcp, "_HEAD_REDUCE_SCATTER_CHUNK_BYTES", 5 * row_bytes)

    torch.testing.assert_close(
        dcp._reduce_scatter_heads(out, group), reduce_scatter(out, 1)
    )
