# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local Store prefix provenance and save progress."""

from dataclasses import dataclass


@dataclass(slots=True)
class PrefixStoreState:
    """Separate verified Store coverage from asynchronously scheduled saves."""

    lookup_hit_tokens: int = 0
    lookup_start_tokens: int | None = None
    observed_lookup_hit_tokens: int = 0
    verified_store_tokens: int = 0
    num_saved_tokens: int = 0

    def record_lookup(self, hit_tokens: int, start_tokens: int) -> None:
        # Suffix lookups prove nothing about the preceding Store prefix.
        self.lookup_hit_tokens = hit_tokens if start_tokens == 0 else 0
        self.lookup_start_tokens = start_tokens
        self.observed_lookup_hit_tokens = hit_tokens

    def initial_boundary_state_tokens(self, local_computed_tokens: int) -> int:
        """Seed the boundary-state throttle watermark for a newly scheduled request.

        A full lookup from token 0 observes Store coverage directly (allowing
        later requests to recover after Store eviction). When lookup is
        disabled, bypassed by a full GPU hit, or limited to the suffix past
        HBM, count from at least the local prefix hit (or a longer observed
        Store suffix hit).
        """
        if self.lookup_start_tokens == 0:
            return self.lookup_hit_tokens
        return max(self.observed_lookup_hit_tokens, local_computed_tokens)

    def begin_save(self, block_size: int, *, reuse_lookup: bool) -> None:
        self.verified_store_tokens = (
            self.lookup_hit_tokens // block_size * block_size if reuse_lookup else 0
        )
        self.num_saved_tokens = self.verified_store_tokens

    def advance_save(self, num_tokens: int, block_size: int) -> None:
        assert num_tokens >= 0 and num_tokens % block_size == 0
        self.num_saved_tokens = max(self.num_saved_tokens, num_tokens)

    def invalidate(self) -> None:
        self.lookup_hit_tokens = 0
        self.lookup_start_tokens = None
        self.observed_lookup_hit_tokens = 0
        self.verified_store_tokens = 0
        self.num_saved_tokens = 0
