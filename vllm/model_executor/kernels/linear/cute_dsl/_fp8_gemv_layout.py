# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side geometry of the FP8 GEMV (`fp8_gemv.py`) and its default split."""

from dataclasses import dataclass
from functools import cache

import torch

from ..cost_model import Calibration, DeviceSpec, Launch, cheapest, device_spec

TILE_ROWS = 16  # weight rows of one MMA tile (its M)
GROUP = 32  # columns of a scale block and of a packed weight block
SCALE_BLOCK = 128  # rows and columns of an FP32 scale block
BLOCK_GROUPS = SCALE_BLOCK // GROUP
BLOCK_BYTES = TILE_ROWS * GROUP
X_TILE = 8  # rows of x per MMA tile (its N)
MAX_ROWS = 48

# Fitted to sweeps of the DeepSeek-V4.1 shapes on RTX PRO 6000. A CTA issues
# all its copies at once, so the busiest SM's bytes set the time: one slot per
# SM, no last-wave discount, and a grid of at least half as many CTAs as SMs
# keeps DRAM busy.
GEMV = Calibration(
    # x is read again by every row block, as dear as weight bytes.
    reread_cost=1.0,
    # A warp decodes and multiplies its blocks one after another.
    step_bytes=2 << 10,
    # A split launch: the ticket, and the last CTA reading the partial sums.
    split_bytes=32 << 10,
    split_partial_cost=1.0,
    # Dense BF16 mma.sync per SM and clock on SM12x.
    flops_per_clock=1024,
    grid_min=0.5,
    grid_max=4.0,
)
# Column splits whose last CTA reads more partial-sum bytes are not tried.
MAX_SPLIT_READ = 96 << 10


@dataclass(frozen=True)
class GemvConfig:
    """How a launch splits the work: `warps_n` x `warps_k` warps per CTA,
    each with `groups` 32-column groups of one 16-row tile."""

    warps_n: int
    warps_k: int
    groups: int

    def splits(self, k: int) -> int:
        """CTAs that share a row block's columns."""
        return k // GROUP // (self.warps_k * self.groups)


class GemvLayout:
    """The CTA geometry and shared memory of one launch of the GEMV."""

    def __init__(
        self,
        n: int,
        k: int,
        x_tiles: int,
        config: GemvConfig,
        block_scales: bool = False,
    ):
        assert n % TILE_ROWS == 0 and k % GROUP == 0
        assert 1 <= x_tiles <= MAX_ROWS // X_TILE
        # FP32 scales of 128 x 128 blocks instead of UE8M0 factors of 32 x 32.
        self.block_scales = block_scales
        assert not block_scales or (
            n % SCALE_BLOCK == 0 and config.groups % BLOCK_GROUPS == 0
        )
        self.n = n
        self.k = k
        self.x_tiles = x_tiles
        self.warps_n = config.warps_n
        self.warps_k = config.warps_k
        self.groups = config.groups
        assert (n // TILE_ROWS) % self.warps_n == 0
        self.cta_groups = self.warps_k * self.groups
        assert (k // GROUP) % self.cta_groups == 0
        self.splits = config.splits(k)
        self.row_blocks = n // TILE_ROWS // self.warps_n
        self.threads = 32 * self.warps_n * self.warps_k
        self.cta_rows = TILE_ROWS * self.warps_n
        self.cta_cols = GROUP * self.cta_groups
        self.x_rows = X_TILE * x_tiles
        # Shared x tile row stride in words: consecutive rows 64 bytes apart
        # modulo 128, so a quarter warp's eight 16-byte reads (two rows) hit
        # distinct banks.
        words = self.cta_cols // 2
        self.row_words = words if words % 32 == 16 else words + 16
        self.x_words = self.x_rows * self.row_words
        # Each warp's weight blocks follow the x tile.
        self.w_words = self.threads // 32 * self.groups * (BLOCK_BYTES // 4)
        # Scale rows the CTA's tiles touch (a first tile can start mid-row),
        # and scale columns per CTA.
        scale_rows = SCALE_BLOCK if block_scales else GROUP
        self.scale_rows = self.cta_rows // scale_rows + 1
        self.scale_cols = self.cta_groups // (BLOCK_GROUPS if block_scales else 1)
        # Partial sums [warps_k][x row][weight row], padded against conflicts;
        # they reuse the x tile and weight space after the products.
        self.red_stride = self.cta_rows + 4
        self.buf_words = max(
            self.x_words + self.w_words,
            self.warps_k * self.x_rows * self.red_stride,
        )

    def smem_bytes(self) -> int:
        """Shared memory of one CTA (alignment padding included)."""
        return (self.buf_words + self.scale_rows * self.scale_cols) * 4 + 64


def _candidates(n: int, k: int, rows: int, block_scales: bool, gated: bool):
    """CTAs of 1 to 16 warps (a power of two), at most 16 blocks per warp
    (whole 128-column scale blocks with `block_scales`), and column splits
    whose last CTA reads at most `MAX_SPLIT_READ`; `gated` CTAs own whole
    64-row gate/up pairs."""
    x_tiles = (rows + X_TILE - 1) // X_TILE
    tiles = n // TILE_ROWS
    k_groups = k // GROUP
    for warps_n in (1, 2, 4, 8, 16):
        for warps_k in (1, 2, 4, 8, 16):
            if tiles % warps_n or warps_n * warps_k > 16 or (gated and warps_n % 4):
                continue
            for groups in range(1, 17):
                if k_groups % (warps_k * groups) or (
                    block_scales and groups % BLOCK_GROUPS
                ):
                    continue
                config = GemvConfig(warps_n, warps_k, groups)
                layout = GemvLayout(n, k, x_tiles, config, block_scales)
                split_read = layout.splits * layout.cta_rows * layout.x_rows * 4
                if layout.splits > 1 and split_read > MAX_SPLIT_READ:
                    continue
                ctas = layout.row_blocks * layout.splits
                yield (
                    config,
                    Launch(
                        ctas=ctas,
                        threads=layout.threads,
                        smem=layout.smem_bytes(),
                        dram_bytes=n * k,
                        reread_bytes=layout.row_blocks * rows * k * 2,
                        reread_working_set=rows * k * 2,
                        steps=ctas * groups,
                        flops=2 * rows * n * k,
                        splits=layout.splits,
                        partial_bytes=layout.splits * layout.cta_rows * rows * 4,
                    ),
                )


def select_config(
    n: int,
    k: int,
    rows: int,
    device: DeviceSpec,
    block_scales: bool = False,
    gated: bool = False,
) -> GemvConfig:
    """The cheapest split of an `n x k` weight for `rows` rows."""
    config = cheapest(_candidates(n, k, rows, block_scales, gated), device, GEMV)
    assert config is not None, f"no split fits a {n} x {k} weight"
    return config


@cache
def default_config(
    n: int,
    k: int,
    rows: int,
    device: torch.device,
    block_scales: bool = False,
    gated: bool = False,
) -> GemvConfig:
    """`select_config` on `device`."""
    index = device.index
    if index is None:
        index = torch.accelerator.current_device_index()
    return select_config(n, k, rows, device_spec(index), block_scales, gated)
