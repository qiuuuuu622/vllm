# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM120 decode indexers select what the dense path does: DeepGEMM paged
MQA logits over the whole context, the candidate mask or block selection and
the per-row top-k. Covers the candidate-only path and FlashInfer's fused
indexer (plain rows, candidate sources and consumers)."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_device_capability_family(120):
    pytest.skip("SM120 only", allow_module_level=True)

from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (  # noqa: E402
    apply_candidate_mask,
    select_candidate_blocks,
)
from vllm.model_executor.kernels.attention.dsa.sparse_decode_sm120 import (  # noqa: E402
    sparse_decode_topk,
)
from vllm.model_executor.layers.indexer_topk import get_indexer_topk  # noqa: E402
from vllm.model_executor.layers.sparse_attn_indexer import (  # noqa: E402
    _fused_sm120_decode_topk,
    _fused_sm120_indexer,
)
from vllm.utils.deep_gemm import (  # noqa: E402
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
)

H, D, PAGE, BLOCK, CANDIDATES, TOPK = 32, 128, 64, 8, 2048, 512


def _paged_cache(num_pages: int) -> torch.Tensor:
    page = torch.empty(num_pages, PAGE * (D + 4), dtype=torch.uint8, device="cuda")
    values = torch.randn(num_pages, PAGE * D, device="cuda") * 0.5
    page[:, : PAGE * D] = values.to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.rand(num_pages, PAGE, device="cuda") * 0.01 + 0.001
    page[:, PAGE * D :] = scales.view(torch.uint8)
    return page.view(num_pages, PAGE, 1, D + 4)


@pytest.mark.parametrize(
    "seqs,next_n,context", [(2, 6, 20000), (3, 1, 9000), (1, 6, 300)]
)
def test_sparse_decode_matches_dense(seqs, next_n, context):
    torch.manual_seed(0)
    rows = seqs * next_n
    pages_per_seq = -(-context // PAGE)
    kv = _paged_cache(seqs * pages_per_seq)
    table = torch.randperm(seqs * pages_per_seq, device="cuda", dtype=torch.int32)
    table = table.view(seqs, pages_per_seq)
    q = (torch.randn(seqs, next_n, H, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, H, device="cuda")
    offsets = torch.arange(next_n, device="cuda", dtype=torch.int32)
    lens = (context - next_n + 1 + offsets).repeat(seqs, 1)
    row_ends = lens.reshape(-1)
    nblocks = -(-context // BLOCK)
    candidates = torch.full((rows, CANDIDATES), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        picked = torch.randperm(nblocks, device="cuda")[: min(CANDIDATES, nblocks)]
        candidates[r, : picked.numel()] = picked.int()

    width = 2 * pages_per_seq * PAGE
    schedule = get_paged_mqa_logits_metadata(lens, PAGE, 188)
    logits = fp8_fp4_paged_mqa_logits(
        (q, None), kv, weights, lens, table, schedule, width, torch.float32
    )
    apply_candidate_mask(logits, None, row_ends, candidates, BLOCK)
    dense = torch.empty(rows, TOPK, dtype=torch.int32, device="cuda")
    get_indexer_topk("per_row")(logits, lens, next_n, dense, TOPK, context)

    sparse = torch.empty(rows, TOPK, dtype=torch.int32, device="cuda")
    sparse_decode_topk(
        q.view(rows, H, D), weights, kv, table, row_ends, candidates, BLOCK, sparse
    )

    for r in range(rows):
        want = dense[r][dense[r] >= 0]
        got = sparse[r][sparse[r] >= 0]
        assert got.numel() == want.numel()
        assert got.unique().numel() == got.numel()
        assert bool((got < row_ends[r]).all())
        # The same scores up to accumulation order: compare the selected values.
        torch.testing.assert_close(
            logits[r, got.long()].sort().values,
            logits[r, want.long()].sort().values,
            rtol=1e-3,
            atol=1e-4,
        )

    # Later consumer layers of a step reuse the first one's expanded candidates.
    expansions: dict = {}
    reused = torch.empty_like(sparse)
    for out in (torch.empty_like(sparse), reused):
        sparse_decode_topk(
            q.view(rows, H, D),
            weights,
            kv,
            table,
            row_ends,
            candidates,
            BLOCK,
            out,
            expansions,
        )
    assert len(expansions) == 1
    # The per-row top-k lists its picks in no fixed order.
    assert torch.equal(reused.sort(dim=1).values, sparse.sort(dim=1).values)


@pytest.mark.parametrize("mode", ["plain", "source", "consumer"])
@pytest.mark.parametrize(
    "seqs,next_n,context", [(2, 6, 20000), (3, 1, 9000), (1, 6, 300)]
)
def test_fused_decode_matches_dense(mode, seqs, next_n, context):
    """The fused indexer picks the dense path's top-k keys and, for a
    candidate source, its candidate blocks."""
    if not _fused_sm120_indexer():
        pytest.skip("FlashInfer's fused SM120 indexer sources are not installed")
    torch.manual_seed(1)
    rows = seqs * next_n
    pages_per_seq = -(-context // PAGE)
    kv = _paged_cache(seqs * pages_per_seq)
    table = torch.randperm(seqs * pages_per_seq, device="cuda", dtype=torch.int32)
    table = table.view(seqs, pages_per_seq)
    q = (torch.randn(seqs, next_n, H, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, H, device="cuda")
    offsets = torch.arange(next_n, device="cuda", dtype=torch.int32)
    lens = (context - next_n + 1 + offsets).repeat(seqs, 1)
    row_ends = lens.reshape(-1)
    nblocks = -(-context // BLOCK)
    candidates = torch.full((rows, CANDIDATES), -1, dtype=torch.int32, device="cuda")
    if mode == "consumer":
        for r in range(rows):
            picked = torch.randperm(nblocks, device="cuda")[: min(CANDIDATES, nblocks)]
            candidates[r, : picked.numel()] = picked.int()

    width = 2 * pages_per_seq * PAGE
    schedule = get_paged_mqa_logits_metadata(lens, PAGE, 188)
    logits = fp8_fp4_paged_mqa_logits(
        (q, None), kv, weights, lens, table, schedule, width, torch.float32
    )
    want_blocks = torch.full_like(candidates, -1)
    if mode == "source":
        select_candidate_blocks(logits, None, row_ends, CANDIDATES, BLOCK, want_blocks)
    elif mode == "consumer":
        apply_candidate_mask(logits, None, row_ends, candidates, BLOCK)
    dense = torch.empty(rows, TOPK, dtype=torch.int32, device="cuda")
    get_indexer_topk("per_row")(logits, lens, next_n, dense, TOPK, context)

    fused = torch.full((rows, TOPK), -2, dtype=torch.int32, device="cuda")
    got_blocks = candidates.clone()
    _fused_sm120_decode_topk(
        q,
        None,
        weights,
        kv,
        table,
        lens,
        fused,
        TOPK,
        None if mode == "plain" else got_blocks,
        BLOCK,
        mode == "source",
    )
    # The per-row top-k lists its picks in no fixed order.
    assert torch.equal(fused.sort(dim=1).values, dense.sort(dim=1).values)
    if mode == "source":
        assert torch.equal(
            got_blocks.sort(dim=1).values, want_blocks.sort(dim=1).values
        )


@pytest.mark.parametrize("mode", ["plain", "source"])
@pytest.mark.parametrize("context", [30000, 300])
@pytest.mark.parametrize("rows_per_req", [[5, 4, 6, 1, 3], [6, 6, 6, 6], [1, 2]])
def test_fused_decode_flattened_rows(mode, context, rows_per_req):
    """Flattened verify rows scored by request (query_start_loc) select what
    one-row requests do, bit for bit."""
    if not _fused_sm120_indexer():
        pytest.skip("FlashInfer's fused SM120 indexer sources are not installed")
    torch.manual_seed(2)
    seqs, rows = len(rows_per_req), sum(rows_per_req)
    pages_per_seq = -(-context // PAGE)
    kv = _paged_cache(seqs * pages_per_seq)
    table = torch.randperm(seqs * pages_per_seq, device="cuda", dtype=torch.int32)
    table = table.view(seqs, pages_per_seq)
    counts = torch.tensor(rows_per_req, device="cuda")
    req = torch.repeat_interleave(torch.arange(seqs, device="cuda"), counts)
    query_start_loc = torch.zeros(seqs + 1, dtype=torch.int32, device="cuda")
    query_start_loc[1:] = counts.cumsum(0)
    # Row j of a request of n rows sees context - n + j + 1 keys.
    j = torch.arange(rows, device="cuda") - query_start_loc[req]
    lens = (context - counts[req] + j + 1).int().view(rows, 1)
    q = (torch.randn(rows, 1, H, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    weights = torch.randn(rows, H, device="cuda")
    results = []
    for grouped in (False, True):
        topk = torch.full((rows, TOPK), -2, dtype=torch.int32, device="cuda")
        blocks = torch.full((rows, CANDIDATES), -1, dtype=torch.int32, device="cuda")
        _fused_sm120_decode_topk(
            q,
            None,
            weights,
            kv,
            table if grouped else table[req],
            lens,
            topk,
            TOPK,
            blocks if mode == "source" else None,
            BLOCK,
            mode == "source",
            query_start_loc if grouped else None,
            max(rows_per_req),
        )
        # The per-row top-k lists its picks in no fixed order.
        results.append((topk.sort(dim=1).values, blocks.sort(dim=1).values))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
