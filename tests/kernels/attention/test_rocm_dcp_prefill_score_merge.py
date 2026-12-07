# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ROCm DCP prefill score-only merge path."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.dsa import _can_use_dcp_prefill_scores


def test_can_use_dcp_prefill_scores_guards() -> None:
    scores = torch.empty((128, 16), dtype=torch.float32)
    prefill_ok = SimpleNamespace(shardq_gather_indices=None)
    prefill_shardq = SimpleNamespace(shardq_gather_indices=torch.zeros(4))

    m_ok = SimpleNamespace(num_prefills=1, use_pcp=False, prefill=prefill_ok)
    assert _can_use_dcp_prefill_scores(m_ok, 128, scores) is True
    assert _can_use_dcp_prefill_scores(m_ok, 129, scores) is False
    assert _can_use_dcp_prefill_scores(m_ok, 64, None) is False
    assert _can_use_dcp_prefill_scores(None, 64, scores) is False

    m_decode = SimpleNamespace(num_prefills=0, use_pcp=False, prefill=None)
    assert _can_use_dcp_prefill_scores(m_decode, 64, scores) is False

    m_pcp = SimpleNamespace(num_prefills=1, use_pcp=True, prefill=prefill_ok)
    assert _can_use_dcp_prefill_scores(m_pcp, 64, scores) is False

    m_shardq = SimpleNamespace(num_prefills=1, use_pcp=False, prefill=prefill_shardq)
    assert _can_use_dcp_prefill_scores(m_shardq, 64, scores) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU/Triton")
def test_gather_local_dcp_scores_and_large_row_compaction() -> None:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm import (
        gather_local_dcp_scores,
    )
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        _compact_dcp_indices,
    )

    dev = torch.device("cuda")
    rows, k, width = 1024, 64, 128
    logits = torch.randn((rows, width), dtype=torch.float32, device=dev)
    logits[0, 5] = float("nan")
    logits[1, 3] = float("inf")
    row_starts = torch.arange(rows, dtype=torch.int32, device=dev) % 8
    indices = torch.randint(-1, 64, (rows, k), dtype=torch.int32, device=dev)
    indices[0, 0] = 5 - int(row_starts[0].item())
    indices[1, 0] = 3 - int(row_starts[1].item())
    out = torch.empty((rows, k), dtype=torch.float32, device=dev)

    gather_local_dcp_scores(logits, indices, out, row_starts=row_starts)

    # Verify invalid (-1), NaN, and +inf map to -inf; valid entries match logits.
    col = indices.to(torch.int64) + row_starts[:, None].to(torch.int64)
    valid = (indices >= 0) & (col >= 0) & (col < width)
    safe_col = col.clamp(0, width - 1)
    ref = logits.gather(1, safe_col)
    valid = valid & torch.isfinite(ref)
    expected = torch.where(valid, ref, torch.tensor(float("-inf"), device=dev))
    assert torch.equal(out, expected)

    # Verify _compact_dcp_indices with counts on rows > 512 (ROWS=-1 branch).
    counts = torch.randint(0, k + 1, (rows,), dtype=torch.int32, device=dev)
    staging = torch.full((rows, k), -1, dtype=torch.int32, device=dev)
    for r in range(rows):
        c = int(counts[r].item())
        if c:
            staging[r, :c] = torch.arange(r * 100, r * 100 + c, device=dev)
    indptr, packed = _compact_dcp_indices(staging, counts)
    ref_indptr, ref_packed = _compact_dcp_indices(staging, None)
    assert torch.equal(indptr, ref_indptr)
    total = int(indptr[-1].item())
    assert torch.equal(packed[:total], ref_packed[:total])
