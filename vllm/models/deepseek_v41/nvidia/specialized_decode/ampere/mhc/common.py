# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Shapes, quantization modes and shared device helpers of the mHC kernels."""

import os
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
import vllm.envs as envs
from .ptx import (
    bf16_high,
    bf16_low,
    fma,
    load_f32,
    load_f32_shared_by_ctas_strided,
    pack_bf16x2,
    rcp,
    store_f32,
)


# Residual streams and the projection's mixes: pre (4), post (4), comb (16).
HC = 4

MIXES = HC * (HC + 2)

# A row's statistics: the 24 dot products and the sum of squares.
STATS = MIXES + 1

# BF16 values per 16-byte vector; PostCollapse has one per thread.
VEC = 8

# PostCollapse fused MXFP8 quantization modes (SM12x):
# - QUANT_NONE: BF16 layer_input only
# - QUANT_B12X_SWIZZLED: bit-exact to b12x::MXFP8RowsQuant (F8_128x4 scales)
# - QUANT_HUMMING_COMPACT: bit-exact to _quantize_mxfp8_rows_kernel (compact +
#   F8_128x4 swizzled scales for routed dispatch + shared_experts)
QUANT_NONE = 0

QUANT_B12X_SWIZZLED = 1

QUANT_HUMMING_COMPACT = 2

# Coefficients: hidden columns per CTA, rows per CTA, threads, and the three
# mixes each of its eight warps projects.
SLICE = 128

ROW_GROUP = 16

COEF_THREADS = 256

COEF_WARPS = COEF_THREADS // 32

MIXES_PER_WARP = MIXES // COEF_WARPS

# The most rows these kernels take; larger batches keep the stock kernels.
MAX_ROWS = 1024

MAX_ROW_GROUPS = MAX_ROWS // ROW_GROUP

# CoefficientsMma: default hidden columns per CTA (SM80 and smaller SM12x
# GPUs); the projection width each of its eight warps multiplies (a stream's
# half of the slice) in m16n8k16 tiles, and the mixes in tiles of eight.
MMA_SLICE = SLICE

# High-SM SM12x GPUs (e.g. RTX PRO 6000 with 188 SMs, 6000D with 156 SMs)
# use 128-column slices (40 k-CTAs at hidden=5120) paired with a 2D row-tile
# grid `(k_ctas, m_tiles)` (`m_tiles=4` up to 12 row groups / M<=192 -> 160
# CTAs, `m_tiles=8` above -> 320 CTAs): measured on RTX PRO 6000 to beat both
# the old 1D 64-column grid (-46%..-64% at M=128..256) and 2D 64-column grids
# (-15%..-20% across M=1..256) by halving partials gather & atomic contention
# while saturating all 188 SMs with 128-bit coalesced .nc loads.
MMA_SLICE_SM12X = 128

SM12X_SIDE_OVERLAP_ROWS = 48

MMA_SM12X_CTAS_PER_SM = 2

MMA_SM12X_MAX_M_TILES = 4

MMA_SM12X_LARGE_GROUPS = 12

# --- D17_MHC_SM120_TUNE ---
MMA_SM12X_LARGE_MAX_M_TILES = 9 if envs.VLLM_D17_MHC_COEFF_MT9 else 8

PARTIAL_LOAD_BATCH = 8

MMA_WARP_K = HC * MMA_SLICE // COEF_WARPS

MMA_K_TILES = MMA_WARP_K // 16

MMA_N_TILES = MIXES // 8

# Words per staged row (the slice's four streams as BF16 pairs), padded by
# four words so that a warp's fragment loads fall on 32 different banks.
MMA_ROW_WORDS = HC * MMA_SLICE // 2 + 4

assert ROW_GROUP * MMA_ROW_WORDS >= COEF_WARPS * ROW_GROUP * STATS

# Staging threads per row; each slice width must cover a whole number of quads.
MMA_ROW_THREADS = COEF_THREADS // ROW_GROUP

assert MMA_SLICE % (4 * MMA_ROW_THREADS) == 0

assert MMA_SLICE_SM12X % (4 * MMA_ROW_THREADS) == 0


@cute.jit
def _mxfp8_scale_offset_128x4(
    row: Int32, group: Int32, k_tiles: cutlass.Constexpr[int]
) -> Int32:
    """Byte offset in FlashInfer/b12x F8_128x4 swizzled scale layout."""
    return (
        ((row // Int32(128)) * Int32(k_tiles) + group // Int32(4)) * Int32(512)
        + (row % Int32(32)) * Int32(16)
        + ((row // Int32(32)) % Int32(4)) * Int32(4)
        + (group % Int32(4))
    )


def _mxfp8_scale_bytes(rows: int, hidden: int) -> int:
    """Bytes of F8_128x4 swizzled UE8M0 scales for `[rows, hidden]`."""
    return ((rows + 127) // 128) * 128 * (((hidden // 32) + 3) // 4) * 4


def _d18_flag(name: str, *, default_inherit_master: bool = True) -> bool:
    # D18_PREFILL_QUANT_FUSION
    master = envs.VLLM_D18_PREFILL_QUANT_FUSION
    if not master:
        return False
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default_inherit_master
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _d18_q0_v2_min_rows() -> int:
    return max(1, envs.VLLM_D18_MHC_Q0_V2_MIN_ROWS)


def _d138_post_collapse_min_blocks(
    vecs_per_thread: int, threads: int, quant_mode: int = QUANT_NONE
) -> int:
    """Resolve `.minnctapersm` for `PostCollapse` on SM120:
    - `vecs_per_thread == 1` (640 threads): default `1` (0 spills; `2` forces
      <=48 regs and spills 2.49M local sectors per D17 `ncu`).
    - `vecs_per_thread == 2` (320 threads), `QUANT_NONE`: `2` (D17 `ncu`-verified
      96 regs, 0 spills, `8.12 -> 7.27 us` warm / `32.74 -> 24.54 us` cold).
    - `vecs_per_thread == 2`, `quant_mode != QUANT_NONE`: default `1` (0 spills
      guaranteed; override via `VLLM_D18_MHC_V2_MXFP8_MIN_BLOCKS`)."""
    if vecs_per_thread == 2:
        if threads > 512:
            return 1
        if quant_mode == QUANT_NONE:
            return 2 if _d18_flag("VLLM_D18_MHC_Q0_V2_MB2") else 1
        min_blocks = envs.VLLM_D18_MHC_V2_MXFP8_MIN_BLOCKS
        return max(1, min(min_blocks, 1536 // max(1, threads)))
    if vecs_per_thread != 1 or threads > 768:
        return 1
    min_blocks = envs.VLLM_DSV41_MHC_POST_COLLAPSE_MIN_BLOCKS
    return max(1, min(min_blocks, 1536 // max(1, threads)))


@cute.jit
def _post_pair(
    q_j: Float32,
    c0j: Float32,
    c1j: Float32,
    c2j: Float32,
    c3j: Float32,
    x0: Float32,
    x1: Float32,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
) -> tuple[Uint32, Float32, Float32]:
    """Bit-exact post-mix + BF16 round of one 2-element BF16x2 pair for
    output stream `j`, keeping live temporaries to 4 registers."""
    v0 = fma(c0j, bf16_low(w0), q_j * x0)
    v1 = fma(c0j, bf16_high(w0), q_j * x1)
    v0 = fma(c1j, bf16_low(w1), v0)
    v1 = fma(c1j, bf16_high(w1), v1)
    v0 = fma(c2j, bf16_low(w2), v0)
    v1 = fma(c2j, bf16_high(w2), v1)
    v0 = fma(c3j, bf16_low(w3), v0)
    v1 = fma(c3j, bf16_high(w3), v1)
    ow = pack_bf16x2(v0, v1)
    return ow, bf16_low(ow), bf16_high(ow)


def _tree_sum(values: list) -> Float32:
    """Balanced binary tree sum of a compile-time list of FP32 values."""
    current = list(values)
    while len(current) > 1:
        merged = [current[i] + current[i + 1] for i in range(0, len(current) - 1, 2)]
        if len(current) % 2 == 1:
            merged.append(current[-1])
        current = merged
    return current[0]


def _sum_strided_partials(
    address: Int64, ctas: int, stride: int, batch: int = PARTIAL_LOAD_BATCH
) -> Float32:
    """Sum `ctas` strided FP32 partials in CTA order, double-buffering
    batches of `batch` L2 loads so up to `2 * batch` loads overlap in flight."""
    cur = load_f32_shared_by_ctas_strided(address, stride, min(batch, ctas))
    total = cur[0]
    first = True
    for c in range(batch, ctas, batch):
        nxt = load_f32_shared_by_ctas_strided(
            address + c * stride, stride, min(batch, ctas - c)
        )
        for v in cur[1:] if first else cur:
            total = total + v
        cur = nxt
        first = False
    for v in cur[1:] if first else cur:
        total = total + v
    return total


def _weight_swizzle_col(row: Int32, word_col: Int32, word_cols: int) -> Int32:
    """Bank-conflict-free column swizzle for an 8 x `word_cols` warp weight
    tile (`word_cols` in 8, 16, 32): bijective on both coalesced `v4.f32`
    writes and `mma.sync` B-fragment reads."""
    if word_cols == 8:
        return word_col ^ (((row >> 2) & 1) * 5)
    if word_cols == 16:
        half_row = (row >> 1) & 3
        return word_col ^ (half_row << 2) ^ (half_row & 1)
    return word_col ^ ((row & 7) << 2) ^ (row & 1)


@cute.jit
def warp_sum(value: Float32, width: cutlass.Constexpr[int]) -> Float32:
    """Butterfly sum over aligned groups of `width` lanes."""
    offset = 1
    for _ in cutlass.range_constexpr(width.bit_length() - 1):
        value = value + cute.arch.shuffle_sync_bfly(value, offset=offset)
        offset *= 2
    return value


@cute.jit
def transpose_sum(values: cute.Tensor, count: cutlass.Constexpr[int], lane: Int32):
    """Warp sums of the first `count` values of every lane, taken as 16
    groups of `count / 16` consecutive values (group `g` is
    `values[g * count / 16 :]`): on return, the first `count / 16` values
    of lane `l` hold the sums of group `g`, whose 4-bit index is
    `l % 16` reversed. The additions are those of `warp_sum(value, 32)`."""
    assert count % 16 == 0
    n = count
    offset = 1
    for _ in cutlass.range_constexpr(4):
        half = n // 2
        upper = (lane & offset) != 0
        for i in cutlass.range_constexpr(half):
            keep = values[i]
            send = values[i + half]
            if upper:
                keep = values[i + half]
                send = values[i]
            values[i] = keep + cute.arch.shuffle_sync_bfly(send, offset=offset)
        n = half
        offset *= 2
    for i in cutlass.range_constexpr(n):
        values[i] = values[i] + cute.arch.shuffle_sync_bfly(values[i], offset=16)


@cute.jit
def column_sum(value: Float32) -> Float32:
    """Sum over lanes `e ^ 4` and `e ^ 8`: a comb column of a 16-lane
    group."""
    value = value + cute.arch.shuffle_sync_bfly(value, offset=4)
    return value + cute.arch.shuffle_sync_bfly(value, offset=8)


@cute.jit
def sigmoid(x: Float32) -> Float32:
    """`1 / (1 + exp(-x))`."""
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-x, fastmath=False))


@cute.jit
def _store_pre_post(
    sStats: cute.Tensor,
    stats: Int32,
    e: Int32,
    row: Int32,
    inverse_rms: Float32,
    scale: Int64,
    base: Int64,
    post_out: Int64,
    pre_out: Int64,
    pre_eps: Float32,
    post_mult: Float32,
):
    """Pre- and post-mix `e` of a row."""
    pre_logit = fma(
        sStats[stats + e] * inverse_rms, load_f32(scale), load_f32(base + e * 4)
    )
    post_logit = fma(
        sStats[stats + HC + e] * inverse_rms,
        load_f32(scale + 4),
        load_f32(base + (HC + e) * 4),
    )
    store_f32(pre_out + (Int64(row) * HC + e) * 4, sigmoid(pre_logit) + pre_eps)
    store_f32(post_out + (Int64(row) * HC + e) * 4, sigmoid(post_logit) * post_mult)


@cute.jit
def _finish_row_group(
    sStats: cute.Tensor,
    rms_numel: Int32,
    lane: Int32,
    warp: Int32,
    first: Int32,
    rows: Int32,
    scale: Int64,
    base: Int64,
    post_out: Int64,
    comb_out: Int64,
    pre_out: Int64,
    rms_eps: Float32,
    pre_eps: Float32,
    sinkhorn_eps: Float32,
    post_mult: Float32,
    iterations: Int32,
):
    """Mixes of two rows per warp, a 16-lane group per row: lane `e` owns comb
    entry `(e // 4, e % 4)` and, below 4, the pre- and post-mix `e`."""
    local = warp * 2 + lane // 16
    e = lane % 16
    row = first + local
    stats = local * STATS
    inverse_rms = cute.math.rsqrt(sStats[stats + MIXES] / Float32(rms_numel) + rms_eps)
    if e < HC and row < rows:
        _store_pre_post(
            sStats,
            stats,
            e,
            row,
            inverse_rms,
            scale,
            base,
            post_out,
            pre_out,
            pre_eps,
            post_mult,
        )

    # Softmax over each comb row, then alternating column and row
    # normalizations (Sinkhorn); row sums use lanes e ^ 1, e ^ 2 and
    # column sums lanes e ^ 4, e ^ 8.
    value = fma(
        sStats[stats + 2 * HC + e] * inverse_rms,
        load_f32(scale + 8),
        load_f32(base + (2 * HC + e) * 4),
    )
    top = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=1))
    top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, offset=2))
    value = cute.math.exp(value - top, fastmath=False)
    value = value * rcp(warp_sum(value, 4)) + sinkhorn_eps
    value = value * rcp(column_sum(value) + sinkhorn_eps)
    # A NaN row (its RMS is NaN) stays NaN; when the whole warp is NaN,
    # skip the remaining divisions, which take a slow path on NaN.
    repeats = (iterations - 1) * Int32(
        cute.arch.vote_any_sync(inverse_rms >= Float32(0.0))
    )
    for _ in cutlass.range(repeats, unroll=1):
        value = value * rcp(warp_sum(value, 4) + sinkhorn_eps)
        value = value * rcp(column_sum(value) + sinkhorn_eps)
    if row < rows:
        store_f32(comb_out + (Int64(row) * HC * HC + e) * 4, value)
