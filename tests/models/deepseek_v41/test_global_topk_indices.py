# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.models.deepseek_v41.common.ops.cache_utils import (
    compute_global_topk_indices_and_lens,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Triton kernel")
def test_local_indices_past_the_block_table_are_invalid():
    """A top-k over non-finite scores can emit any int32: the lookup counts
    indices past the request's block table as invalid instead of reading
    past it."""
    block_table = torch.tensor(
        [[5, 6, 7, 8], [9, 10, 11, 12]], dtype=torch.int32, device="cuda"
    )
    topk = torch.tensor(
        [[0, 7, 8, -1], [3, 2**31 - 1, -(2**31), 5]],
        dtype=torch.int32,
        device="cuda",
    )

    indices, lens = compute_global_topk_indices_and_lens(
        topk,
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        block_table,
        2,
        torch.tensor([True, True], device="cuda"),
    )

    assert indices.tolist() == [[10, 17, -1, -1], [21, -1, -1, 23]]
    assert lens.tolist() == [2, 2]
