# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only tactic choice for SM120 FP8 PTPC GEMM (`cost_model`)."""

from functools import cache

from ..cost_model import Calibration, DeviceSpec, Launch, cheapest, device_spec
from ._fp8_ptpc_layout import K_TILE, TILE_M, TILE_N, PtpcConfig, PtpcLayout

MAX_ROWS_DEFAULT = 32
MAX_ROWS_NO_SPLIT = 48
MAX_ROWS_WIDE = 64
WIDE_DIM_THRESHOLD = 8192

# Fitted to sweeps of the GLM-5.3 projections on RTX 6000D.
PTPC = Calibration(
    # A short last wave runs its CTAs at up to three times the bandwidth each.
    tail=0.35,
    # Two resident CTAs per SM (three stages each) keep DRAM busy.
    saturating_depth=2.0,
    slots_per_sm=3,
    max_ctas_per_sm=4,
    # Every N block reads the activation rows again, from L2.
    reread_cost=0.25,
    # One K_TILE step of a CTA: barrier, scale loads and the MMA chain.
    step_bytes=4096,
    # A split CTA writes its FP32 partial sums, takes a ticket, and the last
    # one reads them back.
    split_cta_bytes=24576,
    split_elem_bytes=16,
    # Dense FP8 mma.sync per SM and clock on SM120.
    flops_per_clock=2048,
    grid_min=1.0,
    grid_max=4.0,
)


def _est_regs(config: PtpcConfig, x_tiles: int) -> int:
    """Registers per thread: the accumulators grow with the tiles a warp owns."""
    regs = 40 + 6 * config.b_tiles_n * x_tiles
    return (regs + 7) // 8 * 8


def _candidates(n: int, k: int, x_tiles: int):
    rows = x_tiles * TILE_M
    for warps_n in (1, 2, 4):
        for warps_k in (2, 4):
            if not 4 <= warps_n * warps_k <= 8:
                continue
            for b_tiles_n in (1, 2):
                cta_n = warps_n * b_tiles_n * TILE_N
                cta_k = warps_k * K_TILE
                if n % cta_n != 0 or k % cta_k != 0:
                    continue
                for splits in (1, 2, 3, 4):
                    if k % (splits * cta_k) != 0 or k // (splits * cta_k) < 2:
                        continue
                    cfg = PtpcConfig(warps_n, warps_k, splits, 3, b_tiles_n)
                    layout = PtpcLayout(n, k, x_tiles, cfg)
                    yield (
                        cfg,
                        Launch(
                            ctas=layout.n_blocks * splits,
                            threads=layout.threads,
                            smem=layout.smem_bytes(),
                            regs=_est_regs(cfg, x_tiles),
                            dram_bytes=n * k,
                            reread_bytes=layout.n_blocks * rows * k,
                            reread_working_set=rows * k,
                            steps=layout.n_blocks * k // cta_k,
                            flops=2 * rows * n * k,
                            splits=splits,
                            out_elems=rows * n,
                        ),
                    )


def select_config(
    n: int, k: int, x_tiles: int, device: DeviceSpec
) -> PtpcConfig | None:
    """The cheapest config of `(n, k, x_tiles)`, None if none fits."""
    return cheapest(_candidates(n, k, x_tiles), device, PTPC)


@cache
def default_config(
    n: int, k: int, x_tiles: int, device_index: int
) -> PtpcConfig | None:
    return select_config(n, k, x_tiles, device_spec(device_index))


def max_rows_for_shape(n: int, k: int) -> int:
    if n >= WIDE_DIM_THRESHOLD or k >= WIDE_DIM_THRESHOLD:
        return MAX_ROWS_WIDE
    if n >= 4096 and k <= 2048:
        return MAX_ROWS_NO_SPLIT
    return MAX_ROWS_DEFAULT
