# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np


def tail_window_mask(
    query_start_loc: np.ndarray, num_rows: int, window: int
) -> np.ndarray:
    """Whether each of a batch's first `num_rows` rows is among the last
    `window` rows of its request (cut at `num_rows`): the rows a sliding window
    of later queries reads."""
    ends = np.minimum(query_start_loc[1:], num_rows)
    starts = np.maximum(query_start_loc[:-1], ends - window)
    valid = starts < ends
    edges = np.zeros(num_rows + 1, dtype=np.int32)
    np.add.at(edges, starts[valid], 1)
    np.add.at(edges, ends[valid], -1)
    return np.cumsum(edges[:-1]) > 0
