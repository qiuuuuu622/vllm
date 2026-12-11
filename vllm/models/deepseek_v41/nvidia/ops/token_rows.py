# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed rows of the token-parallel MoE all-gather.

A packed row is a quantized payload (`mxfp8_row_gather`, `nvfp4_row_gather`)
followed by the row's top-k routing, `k` FP32 weights then `k` int32 expert
ids, and padded to 16 bytes.
"""

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up


def row_bytes(payload_bytes: int, top_k: int) -> int:
    """Bytes of one packed row with a `payload_bytes` payload."""
    return round_up(payload_bytes + 8 * top_k, 16)


@triton.jit
def store_routing(
    routing_ptr, weights_ptr, ids_ptr, row, TOP_K: tl.constexpr, TOP_K_P2: tl.constexpr
):
    """Write row `row` of `[T, k]` weights and ids at `routing_ptr` (int32)."""
    k = tl.arange(0, TOP_K_P2)
    weights = tl.load(weights_ptr + row * TOP_K + k, mask=k < TOP_K)
    ids = tl.load(ids_ptr + row * TOP_K + k, mask=k < TOP_K)
    tl.store(routing_ptr + k, weights.to(tl.int32, bitcast=True), mask=k < TOP_K)
    tl.store(routing_ptr + TOP_K + k, ids, mask=k < TOP_K)


@triton.jit
def load_routing(
    routing_ptr, weights_ptr, ids_ptr, row, TOP_K: tl.constexpr, TOP_K_P2: tl.constexpr
):
    """Read the routing at `routing_ptr` (int32) into row `row` of `[T, k]`
    weights and ids."""
    k = tl.arange(0, TOP_K_P2)
    weights = tl.load(routing_ptr + k, mask=k < TOP_K)
    ids = tl.load(routing_ptr + TOP_K + k, mask=k < TOP_K)
    tl.store(
        weights_ptr + row * TOP_K + k,
        weights.to(tl.float32, bitcast=True),
        mask=k < TOP_K,
    )
    tl.store(ids_ptr + row * TOP_K + k, ids, mask=k < TOP_K)
