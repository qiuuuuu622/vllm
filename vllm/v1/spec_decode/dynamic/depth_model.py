# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative depth per batch size from a throughput model.

With `B` running requests, a decode step that drafts `K` tokens per request
verifies `B * (1 + K)` tokens and emits `tau(K)` tokens per request:

    tau(K) = 1 + a_1 + ... + a_K,

where `a_j` is the probability that the first `j` drafts are accepted. The
depth that maximizes the decode rate at batch size `B` is

    K*(B) = argmax_K tau(K) / T(B, K),
    T(B, K) = base + expert * E_eff(B * (1 + K)) + token * B * (1 + K)
              + request * B,
    E_eff(M) = E * (1 - (1 - topk / E) ** M),

with `E_eff(M)` the expected number of distinct routed experts, of `E` with
`topk` per token, whose weights a step of `M` tokens reads. `request` covers
the per-request work whose cost does not depend on K, such as a DFlash or
DSpark draft pass over the full block.
"""

from collections.abc import Sequence
from dataclasses import dataclass

# Batch sizes above this keep the depth derived for it.
MAX_DERIVED_BATCH_SIZE = 4096
# Depths whose predicted rates are within this fraction of the best count as
# tied, and the deepest of them is kept. Step-time calibrations resolve rate
# differences of about 1%, and every extra depth adds decode CUDA graphs.
DEPTH_MARGIN = 0.01


@dataclass(frozen=True)
class SpeculativeDepthModel:
    acceptance_rates: Sequence[float]
    """`a_j`, the probability that the first `j` drafts are accepted, for
    `j = 1..max_k`."""
    base_ms: float
    expert_ms: float
    token_ms: float
    request_ms: float = 0.0
    num_experts: int = 0
    """Routed experts `E`; 0 for dense models."""
    topk: int = 0

    def expected_tokens(self, k: int) -> float:
        """`tau(k)`, the tokens a request emits per step drafting `k`."""
        return 1.0 + sum(self.acceptance_rates[:k])

    def step_ms(self, batch_size: int, k: int) -> float:
        """`T(batch_size, k)`, the time of a step drafting `k` per request."""
        tokens = batch_size * (1 + k)
        experts = 0.0
        if self.num_experts > 0 and self.topk > 0:
            miss = 1.0 - min(1.0, self.topk / self.num_experts)
            experts = self.num_experts * (1.0 - miss**tokens)
        return (
            self.base_ms
            + self.expert_ms * experts
            + self.token_ms * tokens
            + self.request_ms * batch_size
        )

    def rate(self, batch_size: int, k: int) -> float:
        """Tokens a request emits per millisecond at depth `k`."""
        return self.expected_tokens(k) / self.step_ms(batch_size, k)

    def best_k(self, batch_size: int, min_k: int, max_k: int) -> int:
        """The deepest K in `[min_k, max_k]` within `DEPTH_MARGIN` of the
        best rate."""
        rates = {k: self.rate(batch_size, k) for k in range(min_k, max_k + 1)}
        floor = max(rates.values()) * (1.0 - DEPTH_MARGIN)
        return max(k for k, rate in rates.items() if rate >= floor)

    def schedule(self, min_k: int, max_k: int) -> list[tuple[int, int, int]]:
        """`num_speculative_tokens_per_batch_size` ranges of `K*(B)`.

        The depth never grows with the batch size: a batch picks among the
        depths up to that of the batch below it, which also stops a
        saturated `E_eff` from raising the depth of very large batches.
        """
        if not 1 <= min_k <= max_k <= len(self.acceptance_rates):
            raise ValueError(
                f"Expected 1 <= min_k ({min_k}) <= max_k ({max_k}) <= "
                f"{len(self.acceptance_rates)} acceptance rates."
            )
        ranges: list[tuple[int, int, int]] = []
        k = max_k
        for batch_size in range(1, MAX_DERIVED_BATCH_SIZE + 1):
            k = self.best_k(batch_size, min_k, k)
            if ranges and ranges[-1][2] == k:
                ranges[-1] = (ranges[-1][0], batch_size, k)
            else:
                ranges.append((batch_size, batch_size, k))
            if k == min_k:
                break
        start, _, k = ranges[-1]
        ranges[-1] = (start, MAX_DERIVED_BATCH_SIZE, k)
        return ranges
