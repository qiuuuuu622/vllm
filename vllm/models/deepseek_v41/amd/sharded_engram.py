# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram with a TP-sharded gate on gfx942 and gfx950."""

from typing import Any

from vllm.models.deepseek_v41.common.engram import (
    Engram,
    _engram_gate_finish_kernel,
    _engram_gate_partials_kernel,
)
from vllm.platforms import current_platform

__all__ = [
    "RocmEngram",
    "_engram_gate_finish_kernel",
    "_engram_gate_partials_kernel",
    "_shards_engram_gate",
]


def _shards_engram_gate() -> bool:
    """Whether TP ranks keep a dim slice of `wkv` and exchange gate partial sums."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() in (3, 4)


class RocmEngram(Engram):
    """`Engram` with a TP-sharded gate enabled on CDNA3/CDNA4."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("shard_wkv_gate", _shards_engram_gate())
        super().__init__(*args, **kwargs)
