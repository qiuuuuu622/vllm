# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ll_bf16` tactics on SM12x, chosen by the shared cost model."""

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Literal

import torch

from ..cost_model import Calibration, DeviceSpec, Launch, cheapest, device_spec
from ..tactic_pins import Pin, pinned

if TYPE_CHECKING:
    from .ll_bf16 import LLBf16Gemm

# The split-K CTA tile `LLBf16Gemm` compiles; four DMA and four MMA warps.
TILE_M = 16
TILE_N = 16
TILE_K = 256
THREADS = 256
DOTPROD_BS = 128


@dataclass(frozen=True)
class Tactic:
    backend: Literal["dotprod", "splitk"]
    bs: int = 0
    split_k: int = 0
    num_stages: int = 0


DOTPROD = Tactic("dotprod", bs=DOTPROD_BS)


def _splitk(split_k: int, num_stages: int) -> Tactic:
    return Tactic("splitk", split_k=split_k, num_stages=num_stages)


# Split-K tactics validated on SM12x, in tie-break order: fewer stages, then
# fewer splits.
SPLITK_TACTICS = tuple(_splitk(*t) for t in ((1, 2), (1, 4), (2, 4), (4, 4), (1, 5)))

# Fitted to the router and LM-head sweeps on RTX PRO 6000 and RTX 6000D: the
# measured winners of `(4, 4)` over `(2, 4)` at 9-16 rows, `(1, 5)` at 81-176
# and `(1, 2)` from 177 rows of a 256-expert router, `(1, 4)` over `(2, 4)` at
# 65-96 rows of a 288-expert router on 156 SMs, and `(1, 2)` for LM heads.
LL_BF16_SPLITK = Calibration(
    # A CTA streams at a fixed rate, so a last wave costs a full one.
    tail=1.0,
    # Four cp.async stages in flight per SM keep DRAM busy.
    saturating_depth=4,
    slots_per_sm=2,
    # Row tiles read the weights again, column tiles the activations, from L2.
    reread_cost=0.25,
    # One TILE_K step of a CTA: wait, ldmatrix and the MMAs.
    step_bytes=2 << 10,
    # Each wave fills and drains the pipeline.
    wave_bytes=8 << 10,
    # A split launches a cluster: the DSMEM exchange and two cluster barriers.
    split_bytes=16 << 10,
    split_cta_bytes=4 << 10,
    split_elem_bytes=64,
    # Dense BF16 mma.sync per SM and clock on SM12x.
    flops_per_clock=1024,
)

# Production tactics the cost model does not pick, by `(K, N)` (`tactic_pins`),
# each held until a single-GPU A/B against the model's pick: on RTX PRO 6000
# for K = 512 and 5120, on RTX 6000D (156 SMs) for K = 4096. "default" marks
# the tactic SM12x ran for row counts no sweep covered; the others were
# measured winners over the defaults.
PINS: dict[tuple[int, int], tuple[Pin[Tactic], ...]] = {
    (512, 128): (Pin(9, 64, _splitk(1, 4)),),
    (4096, 32): (Pin(5, 64, _splitk(2, 4)),),  # default; 6000D A/B pending
    (4096, 128): (Pin(5, 64, _splitk(2, 4)),),  # default; 6000D A/B pending
    (4096, 288): (
        Pin(5, 32, _splitk(2, 4)),  # default; 6000D A/B pending
        Pin(65, 96, _splitk(1, 4)),  # 6000D A/B pending
    ),
    (5120, 32): (Pin(5, 8, DOTPROD),),
    (5120, 384): (
        Pin(5, 8, _splitk(2, 4)),  # default
        Pin(49, 64, _splitk(2, 4)),  # default
        Pin(113, 176, _splitk(1, 5)),
        Pin(241, 256, _splitk(1, 2)),
    ),
    (5120, 512): (Pin(5, 16, _splitk(2, 4)),),  # default
}


def _smem(split_k: int, num_stages: int) -> int:
    """Per stage the A and B tiles and an mbarrier pair, the MMA warps'
    partial sums, and with a split one partial tile per cluster rank."""
    stage = 2 * TILE_M * TILE_K * 2 + 16
    partials = TILE_M * TILE_N * 4
    cluster = split_k * partials if split_k > 1 else 0
    return num_stages * stage + 4 * partials + cluster


def _launch(m: int, k: int, n: int, tactic: Tactic) -> Launch:
    m_tiles, n_tiles = -(-m // TILE_M), -(-n // TILE_N)
    weights, activations = n * k * 2, m * k * 2
    return Launch(
        ctas=m_tiles * n_tiles * tactic.split_k,
        threads=THREADS,
        smem=_smem(tactic.split_k, tactic.num_stages),
        dram_bytes=weights + activations,
        reread_bytes=(m_tiles - 1) * weights + (n_tiles - 1) * activations,
        reread_working_set=(weights if m_tiles > 1 else 0)
        + (activations if n_tiles > 1 else 0),
        steps=m_tiles * n_tiles * -(-k // TILE_K),
        depth=tactic.num_stages,
        flops=2 * m_tiles * TILE_M * n * k,
        splits=tactic.split_k,
        out_elems=m * n,
    )


@cache
def _tactic(m: int, k: int, n: int, dotprod: bool, device: DeviceSpec) -> Tactic:
    if dotprod:
        model = DOTPROD
    else:
        candidates = ((t, _launch(m, k, n, t)) for t in SPLITK_TACTICS)
        best = cheapest(candidates, device, LL_BF16_SPLITK)
        assert best is not None, f"no ll_bf16 split-K tactic fits {m}x{k}x{n}"
        model = best
    pin = pinned("ll_bf16", (k, n), m, PINS.get((k, n), ()), lambda: model)
    return model if pin is None else pin


def sm12x_tactic(m: int, k: int, n: int, dotprod: bool) -> Tactic:
    """The tactic of `[m, k] x [n, k]^T` on the current SM12x device:
    the dot-product kernel when `dotprod` (the dispatch rule of every
    architecture), else the cheapest split-K tactic; pins override both."""
    device = device_spec(torch.accelerator.current_device_index())
    return _tactic(m, k, n, dotprod, device)


def sm12x_compile_key(
    key: "type[LLBf16Gemm.CompileKey]",
    m: int,
    k: int,
    n: int,
    dotprod: bool,
    output_dtype: torch.dtype,
) -> "LLBf16Gemm.CompileKey":
    """`LLBf16Gemm.dispatch` on SM12x: the compile key of `sm12x_tactic`."""
    tactic = sm12x_tactic(m, k, n, dotprod)
    if tactic.backend == "dotprod":
        return key(backend="dotprod", M=m, K=k, bs=tactic.bs, output_dtype=output_dtype)
    return key(
        backend="splitk",
        split_k=tactic.split_k,
        num_stages=tactic.num_stages,
        output_dtype=output_dtype,
    )
