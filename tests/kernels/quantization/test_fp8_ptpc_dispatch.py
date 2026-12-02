# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only PTPC occupancy decisions and resource bounds."""

import pytest

from vllm.model_executor.kernels.linear.cute_dsl._fp8_ptpc_config import (
    max_rows_for_shape,
    select_config,
)
from vllm.model_executor.kernels.linear.cute_dsl._fp8_ptpc_layout import (
    PtpcConfig,
    PtpcLayout,
)


@pytest.mark.parametrize(
    "n,k,tiles,expected",
    [
        (2624, 6144, 1, PtpcConfig(1, 4, 4, b_tiles_n=2)),
        (4096, 2048, 6, PtpcConfig(1, 4, 1)),
        (16384, 2048, 8, PtpcConfig(2, 2, 1, b_tiles_n=2)),
        (6144, 12288, 4, PtpcConfig(2, 2, 3, b_tiles_n=2)),
        (4098, 2048, 1, None),
        (4096, 100, 1, None),
    ],
)
def test_occupancy_policy_preserves_6000d_configurations(n, k, tiles, expected):
    config = select_config(n, k, tiles, 156, 101376)
    assert config == expected
    if config is not None:
        layout = PtpcLayout(n, k, tiles, config)
        assert layout.smem_bytes() <= 101376
        assert 128 <= layout.threads <= 256
        assert k % (layout.splits * layout.cta_k) == 0


def test_insufficient_shared_memory_has_no_eligible_config():
    assert select_config(4096, 2048, 1, 156, 1024) is None


@pytest.mark.parametrize(
    "n,k,rows", [(4096, 6144, 32), (4096, 2048, 48), (8192, 512, 64)]
)
def test_warmup_covers_the_dispatch_row_limit(n, k, rows):
    assert max_rows_for_shape(n, k) == rows
    assert select_config(n, k, rows // 8, 156, 101376) is not None
