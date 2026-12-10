# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative depth per batch size from a throughput model.

With `B` running requests, a decode step that drafts `K` tokens per request
verifies `M = B * (1 + K)` tokens and emits `tau(K)` tokens per request:

    tau(K) = 1 + a_1 + ... + a_K,

where `a_j` is the probability that the first `j` drafts are accepted. The
depth that maximizes the decode rate at batch size `B` is

    K*(B) = argmax_K tau(K) / T(B * (1 + K)),
    T(M) = base + expert * E_eff(M) + token * M,
    E_eff(M) = E * (1 - (1 - topk / E) ** M),

with `E_eff(M)` the expected number of distinct routed experts, of `E` with
`topk` per token, whose weights a step of `M` tokens reads. `T` is the step
time that knife4llm `cudagraph-buckets --fit-step-time` fits to production
decode steps.
"""

from collections.abc import Sequence
from dataclasses import dataclass

# Batch sizes above this keep the depth derived for it.
MAX_DERIVED_BATCH_SIZE = 4096


@dataclass(frozen=True)
class SpeculativeDepthModel:
    acceptance_rates: Sequence[float]
    """`a_j`, the probability that the first `j` drafts are accepted, for
    `j = 1..max_k`."""
    base_ms: float
    expert_ms: float
    token_ms: float
    num_experts: int = 0
    """Routed experts `E`; 0 for dense models."""
    topk: int = 0

    def expected_tokens(self, k: int) -> float:
        """`tau(k)`, the tokens a request emits per step drafting `k`."""
        return 1.0 + sum(self.acceptance_rates[:k])

    def step_ms(self, num_tokens: int) -> float:
        """`T(M)` for a step verifying `num_tokens` tokens."""
        experts = 0.0
        if self.num_experts > 0 and self.topk > 0:
            miss = 1.0 - min(1.0, self.topk / self.num_experts)
            experts = self.num_experts * (1.0 - miss**num_tokens)
        return self.base_ms + self.expert_ms * experts + self.token_ms * num_tokens

    def best_k(self, batch_size: int, min_k: int, max_k: int) -> int:
        """`K*(batch_size)` within `[min_k, max_k]`; ties go to the smaller K."""
        return max(
            range(min_k, max_k + 1),
            key=lambda k: (
                self.expected_tokens(k) / self.step_ms(batch_size * (1 + k)),
                -k,
            ),
        )

    def schedule(self, min_k: int, max_k: int) -> list[tuple[int, int, int]]:
        """`num_speculative_tokens_per_batch_size` ranges of `K*(B)`.

        The depth never grows with the batch size: a batch reached on the way
        down keeps the smallest depth of any smaller batch, which also stops
        a saturated `E_eff` from raising the depth of very large batches.
        """
        if not 1 <= min_k <= max_k <= len(self.acceptance_rates):
            raise ValueError(
                f"Expected 1 <= min_k ({min_k}) <= max_k ({max_k}) <= "
                f"{len(self.acceptance_rates)} acceptance rates."
            )
        ranges: list[tuple[int, int, int]] = []
        k = max_k
        for batch_size in range(1, MAX_DERIVED_BATCH_SIZE + 1):
            k = min(k, self.best_k(batch_size, min_k, max_k))
            if ranges and ranges[-1][2] == k:
                ranges[-1] = (ranges[-1][0], batch_size, k)
            else:
                ranges.append((batch_size, batch_size, k))
            if k == min_k:
                break
        start, _, k = ranges[-1]
        ranges[-1] = (start, MAX_DERIVED_BATCH_SIZE, k)
        return ranges
