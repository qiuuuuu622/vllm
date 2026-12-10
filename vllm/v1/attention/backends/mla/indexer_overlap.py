# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Batch-planned decode indexer overlap."""

from enum import Enum, auto


class IndexerOverlapPlan(Enum):
    DISABLED = auto()
    DECODE = auto()

    @classmethod
    def for_batch(
        cls,
        *,
        cuda: bool,
        use_pcp: bool,
        shardq_active: bool,
        tensor_parallel_scoring: bool,
        num_decodes: int,
        num_decode_tokens: int,
        has_prefill_chunks: bool,
    ) -> "IndexerOverlapPlan":
        if (
            cuda
            and not use_pcp
            and not shardq_active
            and not tensor_parallel_scoring
            and num_decodes > 0
            and num_decode_tokens > 0
            and not has_prefill_chunks
        ):
            return cls.DECODE
        return cls.DISABLED
