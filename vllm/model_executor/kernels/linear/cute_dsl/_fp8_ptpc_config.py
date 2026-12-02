# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only occupancy policy for SM120 FP8 PTPC GEMM."""

from functools import cache

import torch

from ._fp8_ptpc_layout import K_TILE, TILE_M, TILE_N, PtpcConfig, PtpcLayout

MAX_ROWS_DEFAULT = 32
MAX_ROWS_NO_SPLIT = 48
MAX_ROWS_WIDE = 64
WIDE_DIM_THRESHOLD = 8192


@cache
def _device_limits(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    smem = props.shared_memory_per_block_optin  # type: ignore[attr-defined]
    return props.multi_processor_count, smem


@cache
def default_config(
    n: int, k: int, x_tiles: int, device_index: int
) -> PtpcConfig | None:
    """Select an occupancy-balanced Split-K config for `(n, k, x_tiles)`."""
    return select_config(n, k, x_tiles, *_device_limits(device_index))


def select_config(
    n: int, k: int, x_tiles: int, sms: int, smem_limit: int
) -> PtpcConfig | None:
    rows = x_tiles * TILE_M
    candidates: list[tuple[bool, float, PtpcConfig]] = []
    for warps_n in (1, 2, 4):
        for warps_k in (2, 4):
            warps = warps_n * warps_k
            if warps < 4 or warps > 8:
                continue
            for b_tiles_n in (1, 2):
                cta_n = warps_n * b_tiles_n * TILE_N
                cta_k = warps_k * K_TILE
                if n % cta_n != 0 or k % cta_k != 0:
                    continue
                n_blocks = n // cta_n
                for splits in (1, 2, 3, 4):
                    if k % (splits * cta_k) != 0:
                        continue
                    k_iters = k // (splits * cta_k)
                    if k_iters < 2:
                        continue
                    cfg = PtpcConfig(
                        warps_n, warps_k, splits, stages=3, b_tiles_n=b_tiles_n
                    )
                    kernel = PtpcLayout(n, k, x_tiles, cfg)
                    smem = kernel.smem_bytes()
                    if smem > smem_limit:
                        continue
                    est_regs = 40 + 6 * b_tiles_n * x_tiles
                    regs_per_cta = ((est_regs + 7) // 8 * 8) * kernel.threads
                    ctas_per_sm = min(
                        smem_limit // max(smem, 1),
                        1536 // kernel.threads,
                        65536 // max(regs_per_cta, 1),
                        4,
                    )
                    if ctas_per_sm < 1:
                        continue
                    total_ctas = n_blocks * splits
                    slots = sms * min(ctas_per_sm, 3)
                    waves = -(-total_ctas // slots)
                    active_ctas = min(total_ctas, slots)
                    occ_factor = max(1.0, (2.0 * sms) / max(active_ctas, 1))
                    wave_factor = 1.0 + 0.35 * (waves * active_ctas / total_ctas - 1.0)
                    total_work = (
                        n * k
                        + 0.25 * n_blocks * rows * k
                        + (n_blocks * k // cta_k) * 4096
                    )
                    split_cost = (
                        (splits * rows * n * 16 + total_ctas * 24576)
                        if splits > 1
                        else 0
                    )
                    cost = occ_factor * wave_factor * total_work + split_cost
                    good_grid = sms <= total_ctas <= 4 * sms
                    candidates.append((not good_grid, cost, cfg))
    if not candidates:
        return None
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


def max_rows_for_shape(n: int, k: int) -> int:
    if n >= WIDE_DIM_THRESHOLD or k >= WIDE_DIM_THRESHOLD:
        return MAX_ROWS_WIDE
    if n >= 4096 and k <= 2048:
        return MAX_ROWS_NO_SPLIT
    return MAX_ROWS_DEFAULT
