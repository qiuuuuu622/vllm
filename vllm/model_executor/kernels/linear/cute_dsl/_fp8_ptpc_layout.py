# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile-time tile geometry shared by dispatch and the PTPC kernel."""

from dataclasses import dataclass

TILE_N = 16
TILE_M = 8
K_TILE = 64


@dataclass(frozen=True)
class PtpcConfig:
    warps_n: int
    warps_k: int
    splits: int
    stages: int = 3
    b_tiles_n: int = 1


class PtpcLayout:
    def __init__(
        self,
        n: int,
        k: int,
        x_tiles: int,
        cfg: PtpcConfig,
        *,
        is_bf16: bool = True,
        has_bias: bool = False,
        pdl: bool = True,
    ):
        self.n = n
        self.k = k
        self.x_tiles = x_tiles
        self.x_rows = x_tiles * TILE_M
        self.warps_n = cfg.warps_n
        self.warps_k = cfg.warps_k
        self.b_tiles_n = cfg.b_tiles_n
        self.splits = cfg.splits
        self.stages = cfg.stages
        self.is_bf16 = is_bf16
        self.has_bias = has_bias
        self.pdl = pdl

        self.cta_n = self.warps_n * self.b_tiles_n * TILE_N
        self.cta_k = self.warps_k * K_TILE
        assert n % self.cta_n == 0
        assert k % (self.splits * self.cta_k) == 0
        self.n_blocks = n // self.cta_n
        self.k_iters = k // (self.splits * self.cta_k)
        self.threads = 32 * self.warps_n * self.warps_k

        self.b_stage_bytes = self.warps_n * self.warps_k * self.b_tiles_n * 1024
        self.a_stage_bytes = self.warps_k * self.x_rows * K_TILE
        self.stage_bytes = self.b_stage_bytes + self.a_stage_bytes
        self.pipe_words = (self.stages * self.stage_bytes) // 4

        self.red_stride = self.cta_n + 4
        self.red_words = self.warps_k * self.x_rows * self.red_stride
        self.buf_words = max(self.pipe_words, self.red_words)
        self.a_vecs_per_stage = self.warps_k * self.x_rows * 4
        self.a_trips = (self.a_vecs_per_stage + self.threads - 1) // self.threads

    def smem_bytes(self) -> int:
        return self.buf_words * 4 + 64
