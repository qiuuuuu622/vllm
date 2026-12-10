# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the token-parallel row partitions and each request's tail."""

import numpy as np
import pytest

from vllm.models.deepseek_v41.nvidia.model_state import (
    token_parallel_shard,
    token_parallel_window_rows,
)
from vllm.v1.worker.gpu.tail_window import tail_window_mask


@pytest.mark.parametrize("window", [1, 64, 128])
def test_tail_window_mask_marks_each_requests_last_rows(window):
    rng = np.random.default_rng(0)
    for _ in range(200):
        lens = rng.choice([0, 1, 63, 64, 65, 128, 129, 300], size=rng.integers(1, 9))
        query_start_loc = np.concatenate(([0], np.cumsum(lens)))
        num_rows = int(query_start_loc[-1]) - int(rng.integers(0, 3))
        expected = np.zeros(max(num_rows, 0), dtype=bool)
        for start, end in zip(query_start_loc[:-1], query_start_loc[1:]):
            end = min(end, num_rows)
            expected[max(start, end - window) : end] = True
        mask = tail_window_mask(query_start_loc, max(num_rows, 0), window)
        assert (mask == expected).all()


@pytest.mark.parametrize(
    ("query_lens", "num_padded"),
    [
        ([2278, 2278, 2278, 2280, 3174, 4096], 16384),  # requests cross shards
        ([5, 3], 8),  # fewer rows than ranks: later shards hold none
        ([700, 9], 712),  # padding rows past the last request
    ],
)
def test_token_parallel_shards_cover_every_row_once(query_lens, num_padded):
    """Each rank's share cuts requests to their rows inside it; together the
    shares hold every row once, and a request's rows before, inside and past a
    share add up to its query length."""
    tp_size = 8
    query_start_loc = np.concatenate(([0], np.cumsum(query_lens)))
    num_tokens = int(query_start_loc[-1])
    rows_seen = np.zeros(num_tokens, dtype=np.int64)
    for rank in range(tp_size):
        selected, local_lens, later, shard = token_parallel_shard(
            query_start_loc, num_tokens, num_padded, tp_size, rank
        )
        assert shard == -(-num_padded // tp_size)
        lo = rank * shard
        if not local_lens.any():
            # An empty share keeps one request with no rows.
            assert selected.tolist() == [0] and local_lens.tolist() == [0]
            continue
        assert (local_lens > 0).all()
        for req, n, past in zip(selected, local_lens, later):
            start = max(lo, int(query_start_loc[req]))
            rows_seen[start : start + n] += 1
            before = start - int(query_start_loc[req])
            assert before + n + past == query_lens[req]
    assert (rows_seen == 1).all()


@pytest.mark.parametrize(
    ("query_lens", "window"),
    [
        ([700, 9], 128),
        ([3000, 50, 4000], 128),
        ([2048] * 3, 128),
        ([100] * 10, 128),  # shares shorter than the window
        ([5, 300, 7], 64),
    ],
)
def test_token_parallel_window_rows_cover_every_cross_rank_read(query_lens, window):
    """The rows a rank exports are every row another rank's window reads in
    this step and every request's last window rows, which its next chunk or
    the decoder reads; only those."""
    tp_size = 8
    query_start_loc = np.concatenate(([0], np.cumsum(query_lens)))
    num_tokens = int(query_start_loc[-1])
    shard = -(-num_tokens // tp_size)
    per_rank = token_parallel_window_rows(
        query_start_loc, num_tokens, shard, tp_size, window
    )
    exported = np.zeros(tp_size * shard, dtype=bool)
    for rank, rows in enumerate(per_rank):
        assert (rows < shard).all() and (np.diff(rows) > 0).all()
        exported[rank * shard + rows] = True
    needed = np.zeros_like(exported)
    owner = np.arange(num_tokens) // shard
    for start, end in zip(query_start_loc[:-1], query_start_loc[1:]):
        needed[max(start, end - window) : end] = True
        for q in range(start, end):
            reads = np.arange(max(start, q - window), q)
            needed[reads[owner[reads] != owner[q]]] = True
    assert (exported == needed).all()
