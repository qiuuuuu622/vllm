# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.triton_utils import tl, triton


@triton.jit
def _butterfly(x, N: tl.constexpr, STRIDE: tl.constexpr):
    pairs = tl.trans(tl.reshape(x, (N // (2 * STRIDE), 2, STRIDE)), 0, 2, 1)
    a, b = tl.split(pairs)
    return tl.reshape(tl.trans(tl.join(a + b, a - b), 0, 2, 1), (N,))


@triton.jit
def normalized_fwht(x, ROWS: tl.constexpr, LOG_WIDTH: tl.constexpr):
    """Flat, row-wise orthonormal Sylvester Hadamard transform."""
    width: tl.constexpr = 1 << LOG_WIDTH
    n: tl.constexpr = ROWS * width
    x = tl.reshape(x, (n,))
    for i in tl.static_range(LOG_WIDTH):
        x = _butterfly(x, n, 1 << i)
    return x * (width**-0.5)
