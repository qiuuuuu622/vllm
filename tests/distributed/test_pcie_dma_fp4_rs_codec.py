# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for block-16 NVFP4 (`fp4_ring` / `fp4_a2a`) RS codec wiring."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators.pcie_dma_ring import (
    _RS_CODEC_FALLBACKS,
    PcieDmaRing,
    _normalize_rs_codec,
)
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
)


@pytest.mark.parametrize("codec", ["fp4_ring", "fp4_a2a", "FP4_RING", " FP4_A2A "])
def test_normalize_rs_codec_accepts_fp4(codec: str) -> None:
    assert _normalize_rs_codec(codec) == codec.strip().lower()


def test_env_vllm_rs_pcie_dma_codec_accepts_fp4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for val in ("fp4_ring", "fp4_a2a", "FP4_A2A"):
        monkeypatch.setenv("VLLM_RS_PCIE_DMA_CODEC", val)
        assert val == envs.VLLM_RS_PCIE_DMA_CODEC
        assert _normalize_rs_codec(envs.VLLM_RS_PCIE_DMA_CODEC) == val.lower()


def test_fp4_rs_codec_fallback_ladder() -> None:
    assert _RS_CODEC_FALLBACKS["fp4_ring"] == ("i8h_ring", "i8_ring", "")
    assert _RS_CODEC_FALLBACKS["fp4_a2a"] == ("i8h_a2a", "i8_a2a", "")

    ring = object.__new__(PcieDmaRing)
    ring.rs_codec = "fp4_a2a"
    tried: list[str] = []

    class _FakePcie:
        @staticmethod
        def DmaAllReduce(**kwargs: Any) -> object:
            codec = kwargs.get("rs_fp8", "")
            tried.append(codec)
            if codec == "fp4_a2a":
                raise ValueError("unrecognized PCIe DMA reduce-scatter wire mode")
            return SimpleNamespace(rs_fp8=codec)

    rt = ring._init_dma_runtime(_FakePcie(), {})
    assert tried == ["fp4_a2a", "i8h_a2a"]
    assert ring.rs_codec == "i8h_a2a"
    assert rt.rs_fp8 == "i8h_a2a"


def test_can_dma_scatterv_uses_fp4_wire_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under fp4_a2a (0.625 B/elem), a skewed shard that exceeds i8h's
    stage_stride (1.03125 B/elem) still qualifies for native ragged DMA."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    hidden = 5120
    # 3072 rows -> 15,728,640 elems:
    #   i8h wire = 16,220,160 B (~15.47 MiB)
    #   fp4 wire =  9,830,400 B (~ 9.38 MiB)
    # With stage_stride = 12 MiB, fp4 fits while i8h does not.
    stage_stride = 12 << 20
    sizes = [3072, 128, 128, 128, 128, 128, 128, 128]
    inp = torch.empty((sum(sizes), hidden), dtype=torch.bfloat16)

    def _make_transport(rs_codec: str) -> PcieCollectiveRouter:
        ring = SimpleNamespace(
            disabled=False,
            sharded_min_bytes=1 << 20,
            device=torch.device("cpu"),
            max_numel=128 << 20,
            shard_capacity=32 << 20,
            fp8_stage_stride=stage_stride,
            rs_codec=rs_codec,
            curves={},
            supports_ragged_sharded=lambda: True,
        )
        return PcieCollectiveRouter(world_size=8, dma_ring=ring)

    ctx = TransportContext.SM_FREE
    assert _make_transport("fp4_a2a").can_dma_scatterv(inp, sizes, ctx) is True
    assert _make_transport("fp4_ring").can_dma_scatterv(inp, sizes, ctx) is True
    assert _make_transport("i8h_ring").can_dma_scatterv(inp, sizes, ctx) is False
