# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 linear layers at decode batch sizes, in CuTe DSL (SM80 and newer).

The weights are FP8 E4M3 `W [N, K]` with either one UE8M0 scale
(`2^(s - 127)`) per 32 x 32 block -- MXFP8 checkpoints whose scales are
uniform over 32-row blocks, such as DeepSeek-V4.1's dense projections -- or
one FP32 scale per 128 x 128 block (block-FP8 checkpoints). A decode step multiplies
them by a handful of rows (`M` = 1..48), where a GEMM reads its weights once
and does almost no arithmetic per byte, so its time is the weight read plus
fixed costs. This kernel computes `y [M, N] = x [M, K] . dequant(W)^T` (`x`
and `y` BF16) from the FP8 weights in one launch of few CTAs: half the bytes
of a BF16 copy on GPUs without FP8 GEMMs, and a fraction of the fixed costs
of the block-scaled GEMMs on SM12x.

Products. The kernel decodes each FP8 weight to BF16 in registers and
multiplies on BF16 tensor cores (`mma.sync` m16n8k16, FP32 accumulation):
weight rows are the MMA's M (16 per tile) and the rows of `x` its N (8 per
tile, up to six tiles). An E4M3 code `s eeee mmm` placed as the BF16
`s | eeeemmm << 4` is its value times `2^-120` (subnormal codes included,
see `vllm/cute_utils/codecs.py`); one `fma.rn.bf16x2` by `2^(s - 7)` (the
block scale times `2^120`) gives the dequantized weight. That product is
exact whenever the result is a normal BF16, so every weight equals the one
the load-time dequantization produces, and the result differs from a GEMM on
the dequantized weights only in the FP32 summation order. The combined
factor must itself be a BF16, which holds for scale bytes up to 134 (scales
up to `2^7`); `pack_weight` checks it. FP32 block scales are not powers of
two: the factor is then `2^120` alone, which leaves each weight its exact
E4M3 value, and a warp adds its MMA sums of each 128-column block times the
block's scale in FP32, as block-scaled GEMMs do.

Weight layout. `pack_weight` reorders the weights once, at load, into
512-byte blocks of 16 rows x 32 columns (one scale block's column range), in
which lane `l` of a warp finds, as 16 consecutive bytes, the 16 values its
two MMA A fragments need. A warp's load of one block is a single 16-byte
load per lane of 512 consecutive bytes. The K order inside a 32-column group
is permuted (both operands see the same permutation, which leaves the dot
product unchanged): lane `(g, q) = (l / 4, l % 4)` owns columns
`8q .. 8q + 7` of rows `g` and `g + 8`, so its B fragments are the 16
consecutive bytes `x[row, 8q .. 8q + 7]`, one 16-byte shared-memory read.
Within a word, bytes 0 and 2 are row `g` (two adjacent columns) and bytes
1 and 3 are row `g + 8`, so each word yields one BF16 pair of each row
with shifts and masks only. The scales become one word per 32 x 32 block
(`[N / 32, K / 32]`): the factor `2^(s - 7)` in both BF16 halves.

Work split. A CTA owns `16 warps_n` weight rows and `32 warps_k groups`
columns: warp `(wn, wk)` the 16 rows of tile `wn` and the `groups`
32-column groups at `wk`. All copies are `cp.async` to shared memory,
issued before any is used: first (one copy group) the CTA's columns of
`x` (rows past `M` zero-filled) and its scale factors, then each lane's
16 bytes of each of its warp's blocks, one copy group per block. A warp
then waits for its blocks one at a time (`cp.async.wait_group`), so it
decodes block `i` while the later ones are still in flight. (Loads into
registers would do the same with fewer instructions, but the assembler
sinks them next to their uses and keeps only a couple in flight.) After the
MMAs, the `warps_k` partial sums of each output meet in shared memory and
are added in warp order. When the columns are split over `splits` CTAs,
each CTA writes its FP32 partial sums to a workspace and takes an atomic
ticket; the last CTA of a row block adds the `splits` partial sums in
split order and writes BF16. The order of every FP32 addition is therefore
fixed: results are deterministic and do not depend on which CTA finishes
last. The ticket counters reset themselves (CUDA-graph safe). By default a
device's launches share one set, so they must be ordered on one stream at a
time; a caller whose launches can overlap on several streams gives each
weight its own counters.

`default_config` picks the split for a shape and device (its docstring
gives the model); `fp8_gemv` takes an explicit one too.

Inverse RoPE. With `InverseRope`, `x` is heads of `head_dim` columns whose
last `rope_dim` hold GPT-J pairs rotated by the row's position, as attention
outputs them; the CTA rotates its pairs back in shared memory once the x
tile has landed (FP32, rounded to BF16 as a separate rotation kernel would),
having read the positions and cos/sin rows before the grid dependency wait.

Clamped SwiGLU. With `GatedSilu`, the weight is a merged `[gate; up]`
projection whose rows `pair_rows` reorders into 32-row pairs, each gate
block followed by the up block of the same rows. A CTA owns whole pairs
(`warps_n` a multiple of 4), and its output stage writes
`SiluAndMulWithClamp` of each pair: `N / 2` columns, from the gate and up
sums rounded to BF16 as the plain GEMV stores them, with the instruction
sequence of the Triton activation kernel (libdevice `expf`, IEEE division),
so the result equals the two launches bit for bit.
"""

from dataclasses import dataclass
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.cute_utils.codecs import (
    E4M3_SCALE_BF16X2,
    NEGATIVE_ZERO_BF16X2,
    f32_from_bits,
    fma_bf16x2,
    store_u32,
    ticket,
)
from vllm.cute_utils.cvt import bf16x2_to_fp32x2, fp32x2_to_bf16x2
from vllm.utils.torch_utils import current_stream

TILE_ROWS = 16  # weight rows of one MMA tile (its M)
GROUP = 32  # columns of a scale block and of a packed weight block
SCALE_BLOCK = 128  # rows and columns of an FP32 scale block
BLOCK_GROUPS = SCALE_BLOCK // GROUP
BLOCK_BYTES = TILE_ROWS * GROUP
LANE_BYTES = BLOCK_BYTES // 32
X_TILE = 8  # rows of x per MMA tile (its N)
MAX_ROWS = 48
# The largest UE8M0 byte whose combined factor 2^(s - 7) is a BF16.
MAX_SCALE_CODE = 134
# Ticket counters per device: one per row block of a launch.
COUNTERS = 4096
# The weight copy: L2-only (weights are read once).
WEIGHT_COPY = "cp.async.cg.shared.global"


def _asm(result, operands, text, constraints, side_effects, loc, ip):
    """One inline PTX statement."""
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _words(loaded, count: int, kind, wrap, loc, ip) -> list:
    """The `count` members of an inline-assembly result struct."""
    return [
        wrap(llvm.extractvalue(kind, loaded, [i], loc=loc, ip=ip)) for i in range(count)
    ]


@dsl_user_op
def copy_async_weights(shared: Int32, address: Int64, *, loc=None, ip=None):
    """`cp.async` of 16 weight bytes to shared memory (L1 bypassed)."""
    _asm(
        None,
        [
            Int32(shared).ir_value(loc=loc, ip=ip),
            Int64(address).ir_value(loc=loc, ip=ip),
        ],
        f"{WEIGHT_COPY} [$0], [$1], 16;",
        "r,l",
        True,
        loc,
        ip,
    )


@dsl_user_op
def copy_async_word(shared: Int32, address: Int64, *, loc=None, ip=None):
    """`cp.async` of one 4-byte word to shared memory."""
    _asm(
        None,
        [
            Int32(shared).ir_value(loc=loc, ip=ip),
            Int64(address).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        True,
        loc,
        ip,
    )


@dsl_user_op
def load_shared_word(shared: Int32, *, loc=None, ip=None) -> Uint32:
    """One word of shared memory."""
    return Uint32(
        _asm(
            T.i32(),
            [Int32(shared).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def store_shared_word(shared: Int32, value: Uint32, *, loc=None, ip=None) -> None:
    """Store one word of shared memory."""
    _asm(
        None,
        [
            Int32(shared).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u32 [$0], $1;",
        "r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def load_global_i64(address: Int64, *, loc=None, ip=None) -> Int64:
    """One int64 of global memory."""
    return Int64(
        _asm(
            T.i64(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.s64 $0, [$1];",
            "=l,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def load_global_f32(address: Int64, *, loc=None, ip=None) -> Float32:
    """One FP32 of global memory."""
    return Float32(
        _asm(
            T.f32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def rope_fma(value, cos, other, sin, *, subtract=False, loc=None, ip=None):
    """`value * cos + other * sin` (or `- other * sin`) with the product
    `other * sin` rounded first, as the Triton rotation contracts it."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (value, cos, other, sin)],
            "{ .reg .f32 product; mul.rn.f32 product, $3, $4; "
            + ("neg.f32 product, product; " if subtract else "")
            + "fma.rn.f32 $0, $1, $2, product; }",
            "=f,f,f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def clamped_swiglu(
    gate: Float32,
    up: Float32,
    limit: Float32,
    alpha: Float32,
    beta: Float32,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """`a * (clamp(up, +-limit) + beta)` with `g = min(gate, limit)` and the
    activation `a = g / (1 + exp(-alpha g))` rounded to BF16: the PTX that
    `_silu_and_mul_clamp_kernel` (vllm/kernels/triton/activation.py) compiles
    to, whose `exp` is libdevice `__nv_expf` with flush-to-zero."""
    return Float32(
        _asm(
            T.f32(),
            [
                Float32(v).ir_value(loc=loc, ip=ip)
                for v in (gate, up, limit, alpha, beta)
            ],
            "{ .reg .f32 sg_g, sg_t, sg_a, sg_j, sg_k, sg_f, sg_r, sg_s, sg_d, sg_act, "
            "sg_u, sg_lo; .reg .b32 sg_bits; "
            "min.f32 sg_g, $1, $3; neg.f32 sg_t, sg_g; mul.f32 sg_t, $4, sg_t; "
            # exp(t): 2^n from a rounded-down t log2(e) / 256 window, then
            # ex2.approx of the remainder; the 2^n factor and the 1 + exp
            # addition contract into one FMA.
            "fma.rn.ftz.f32 sg_a, sg_t, 0f3BBB989D, 0f3F000000; "
            "cvt.ftz.sat.f32.f32 sg_a, sg_a; "
            "fma.rm.ftz.f32 sg_j, sg_a, 0f437C0000, 0f4B400001; "
            "add.f32 sg_k, sg_j, 0fCB40007F; neg.f32 sg_k, sg_k; "
            "fma.rn.ftz.f32 sg_f, sg_t, 0f3FB8AA3B, sg_k; "
            "fma.rn.ftz.f32 sg_f, sg_t, 0f32A57060, sg_f; "
            "ex2.approx.ftz.f32 sg_r, sg_f; "
            "mov.b32 sg_bits, sg_j; shl.b32 sg_bits, sg_bits, 23; "
            "mov.b32 sg_s, sg_bits; "
            "fma.rn.f32 sg_d, sg_r, sg_s, 0f3F800000; "
            "div.rn.f32 sg_act, sg_g, sg_d; "
            "cvt.rn.bf16x2.f32 sg_bits, sg_act, sg_act; "
            "and.b32 sg_bits, sg_bits, 0xFFFF0000; mov.b32 sg_act, sg_bits; "
            "neg.f32 sg_lo, $3; min.f32 sg_u, $2, $3; max.f32 sg_u, sg_u, sg_lo; "
            "add.f32 sg_u, $5, sg_u; mul.f32 $0, sg_u, sg_act; }",
            "=f,f,f,f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def copy_async(shared: Int32, address: Int64, size: Int32, *, loc=None, ip=None):
    """`cp.async` of 16 bytes to shared memory, of which the first `size`
    (16 or 0) come from `address` and the rest are zeros."""
    _asm(
        None,
        [
            Int32(shared).ir_value(loc=loc, ip=ip),
            Int64(address).ir_value(loc=loc, ip=ip),
            Int32(size).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def load_shared(shared: Int32, *, loc=None, ip=None) -> list:
    """16 bytes of shared memory (16-byte aligned) as four words."""
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(shared).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc,
        ip,
    )
    return _words(loaded, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def mma_bf16(c: list, a: list, b: list, *, loc=None, ip=None) -> list:
    """`mma.sync` m16n8k16 with BF16 operands and FP32 accumulators: the
    four accumulators of `c` plus the product of A (four words) and B (two
    words)."""
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (*a, *b)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc,
        ip,
    )
    return _words(loaded, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def load_partials(address: Int64, *, loc=None, ip=None) -> list:
    """Four FP32 partial sums another CTA wrote, read from L2; the load stays
    after the ticket that orders it."""
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return _words(loaded, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def store_partials(address: Int64, values: list, *, loc=None, ip=None) -> None:
    """Store four FP32 values (16-byte aligned)."""
    _asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def store_pair(address: Int64, low: Uint32, high: Uint32, *, loc=None, ip=None):
    """Store two words (8-byte aligned)."""
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Uint32(low).ir_value(loc=loc, ip=ip),
            Uint32(high).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        True,
        loc,
        ip,
    )


@cute.jit
def decode_pairs(word: Uint32, scale: Uint32) -> tuple:
    """The BF16 pairs of a packed weight word: bytes 0 and 2 (row `g`) and
    bytes 1 and 3 (row `g + 8`), each times the BF16x2 factor `scale`
    (exact; module docstring)."""
    even = ((word << 8) & 0x80008000) | ((word << 4) & 0x07F007F0)
    odd = (word & 0x80008000) | ((word >> 4) & 0x07F007F0)
    negative_zero = Uint32(NEGATIVE_ZERO_BF16X2)
    return (
        fma_bf16x2(even, scale, negative_zero),
        fma_bf16x2(odd, scale, negative_zero),
    )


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


@dataclass(frozen=True)
class InverseRope:
    """GPT-J inverse RoPE on `x`: the last `rope_dim` columns of every
    `head_dim` are pairs rotated back by the row's position, with
    `cos_sin_cache[position] = cos (rope_dim / 2) || sin (rope_dim / 2)`."""

    head_dim: int
    rope_dim: int


@dataclass(frozen=True)
class GatedSilu:
    """`SiluAndMulWithClamp(limit, alpha, beta)` on the output of a weight
    whose rows `pair_rows` ordered (module docstring)."""

    limit: float
    alpha: float = 1.0
    beta: float = 0.0


def gated_words(gate: list, up: list, act: tuple) -> tuple:
    """Two BF16x2 words of the activation (`act` = limit, alpha, beta) of four
    gate and up sums, each sum first rounded to BF16 as the plain GEMV stores
    it."""
    g = [*bf16x2_to_fp32x2(fp32x2_to_bf16x2(gate[0], gate[1]))]
    g += [*bf16x2_to_fp32x2(fp32x2_to_bf16x2(gate[2], gate[3]))]
    u = [*bf16x2_to_fp32x2(fp32x2_to_bf16x2(up[0], up[1]))]
    u += [*bf16x2_to_fp32x2(fp32x2_to_bf16x2(up[2], up[3]))]
    out = [clamped_swiglu(g[e], u[e], *act) for e in range(4)]
    return fp32x2_to_bf16x2(out[0], out[1]), fp32x2_to_bf16x2(out[2], out[3])


class Fp8Gemv:
    """`y = x . dequant(W)^T` for one weight shape and `x_tiles` x 8 rows
    of `x`; see the module docstring."""

    def __init__(
        self,
        n: int,
        k: int,
        x_tiles: int,
        config: GemvConfig,
        block_scales: bool = False,
        pdl: bool = False,
        rope: InverseRope | None = None,
        gated: bool = False,
    ):
        assert n % TILE_ROWS == 0 and k % GROUP == 0
        # Programmatic dependent launch: let the next kernel launch at once and
        # load the weights and scales before waiting for the previous kernel.
        self.pdl = pdl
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
        self.rope = rope
        if rope is not None:
            # A CTA's columns hold whole heads or lie inside one head.
            assert k % rope.head_dim == 0 and rope.rope_dim % 2 == 0
            assert (
                self.cta_cols % rope.head_dim == 0 or rope.head_dim % self.cta_cols == 0
            )
            self.rope_head_dim = rope.head_dim
            self.rope_dim = rope.rope_dim
            self.rope_heads = max(1, self.cta_cols // rope.head_dim)
            self.rope_pairs = rope.rope_dim // 2
        # GatedSilu: a CTA owns whole gate/up pairs of 32-row blocks.
        self.gated = gated
        assert not gated or (not block_scales and self.cta_rows % (2 * GROUP) == 0)

    def smem_bytes(self) -> int:
        """Shared memory of one CTA (alignment padding included)."""
        return (self.buf_words + self.scale_rows * self.scale_cols) * 4 + 64

    @cute.jit
    def __call__(
        self,
        weight: Int64,
        scales: Int64,
        x: Int64,
        y: Int64,
        partials: Int64,
        counters: Int64,
        positions: Int64,
        cos_sin: Int64,
        rows: Int32,
        x_stride: Int32,
        y_stride: Int32,
        limit: Float32,
        alpha: Float32,
        beta: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            buf: cute.struct.Align[cute.struct.MemRange[Uint32, self.buf_words], 16]
            scale: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.scale_rows * self.scale_cols], 16
            ]
            last: cute.struct.MemRange[Int32, 1]

        self.kernel(
            weight,
            scales,
            x,
            y,
            partials,
            counters,
            positions,
            cos_sin,
            rows,
            x_stride,
            y_stride,
            limit,
            alpha,
            beta,
            Storage,
        ).launch(
            grid=(self.row_blocks, self.splits, 1),
            block=[self.threads, 1, 1],
            # cute.struct adds size_in_bytes to the class at runtime.
            smem=Storage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        weight: Int64,
        scales: Int64,
        x: Int64,
        y: Int64,
        partials: Int64,
        counters: Int64,
        positions: Int64,
        cos_sin: Int64,
        rows: Int32,
        x_stride: Int32,
        y_stride: Int32,
        limit: Float32,
        alpha: Float32,
        beta: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, split, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        wn = warp % self.warps_n
        wk = warp // self.warps_n
        g = lane // 4
        q = lane % 4
        groups = self.groups
        k_groups = self.k // GROUP
        tile = block * self.warps_n + wn
        first = split * self.cta_groups + wk * groups

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        x_base = Int32(storage.buf.data_ptr().toint())
        scale_base = Int32(storage.scale.data_ptr().toint())

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        # The weights and scale factors (independent of the previous kernel)
        # are copied first under PDL: groups 0..groups-1 the weights, then
        # the scales, then x after the wait. Otherwise group 0 holds x and the
        # scales and groups 1..groups the weights.
        w_lane = (
            x_base
            + (self.x_words + warp * groups * (BLOCK_BYTES // 4)) * 4
            + lane * LANE_BYTES
        )
        address = (
            weight
            + (Int64(tile) * k_groups + Int64(first)) * BLOCK_BYTES
            + Int64(lane * LANE_BYTES)
        )
        if cutlass.const_expr(self.pdl):
            for i in cutlass.range_constexpr(groups):
                copy_async_weights(w_lane + i * BLOCK_BYTES, address + i * BLOCK_BYTES)
                cute.arch.cp_async_commit_group()
        # Factors or FP32 scales [scale row - first scale row][CTA column].
        scale_size = SCALE_BLOCK if cutlass.const_expr(self.block_scales) else GROUP
        scale_row0 = block * self.cta_rows // scale_size
        scale_k = self.k // scale_size
        total = self.scale_rows * self.scale_cols
        for it in cutlass.range_constexpr((total + self.threads - 1) // self.threads):
            c = tid + it * self.threads
            if c < total:
                r = cutlass.min(
                    scale_row0 + c // self.scale_cols, self.n // scale_size - 1
                )
                column = split * self.scale_cols + c % self.scale_cols
                copy_async_word(
                    scale_base + c * 4,
                    scales + (Int64(r) * scale_k + Int64(column)) * 4,
                )
        # Inverse RoPE: this thread's pairs, with their cos/sin read now.
        rope_pairs = []
        if cutlass.const_expr(self.rope is not None):
            head_dim = self.rope_head_dim
            rope_dim = self.rope_dim
            pairs = self.rope_pairs
            per_row = self.rope_heads * pairs
            rope_total = self.x_rows * per_row
            rope_col0 = split * self.cta_cols
            rope_head0 = rope_col0 // head_dim
            for it in cutlass.range_constexpr(
                (rope_total + self.threads - 1) // self.threads
            ):
                rope_c = tid + it * self.threads
                rope_r = rope_c // per_row
                rope_p = rope_c % pairs
                rope_local = (
                    (rope_head0 + rope_c % per_row // pairs) * head_dim
                    + (head_dim - rope_dim)
                    + 2 * rope_p
                    - rope_col0
                )
                rope_cos = Float32(1.0)
                rope_sin = Float32(0.0)
                if (
                    rope_c < rope_total
                    and rope_r < rows
                    and rope_local >= 0
                    and rope_local < self.cta_cols
                ):
                    position = load_global_i64(positions + Int64(rope_r) * 8)
                    row = cos_sin + position * (rope_dim * 4)
                    rope_cos = load_global_f32(row + Int64(rope_p) * 4)
                    rope_sin = load_global_f32(row + Int64(pairs + rope_p) * 4)
                rope_pairs.append((rope_c, rope_r, rope_local, rope_cos, rope_sin))
        if cutlass.const_expr(self.pdl):
            cute.arch.cp_async_commit_group()
            cute.arch.griddepcontrol_wait()
        # The CTA's columns of x.
        vectors = self.cta_cols // 8  # 16-byte vectors per row
        total = self.x_rows * vectors
        for it in cutlass.range_constexpr((total + self.threads - 1) // self.threads):
            c = tid + it * self.threads
            if c < total:
                r = c // vectors
                v = c % vectors
                source = x
                size = Int32(0)
                if r < rows:
                    source = (
                        x
                        + (
                            Int64(r) * Int64(x_stride)
                            + Int64(split * self.cta_cols + v * 8)
                        )
                        * 2
                    )
                    size = Int32(16)
                copy_async(x_base + (r * self.row_words + v * 4) * 4, source, size)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.pdl):
            cute.arch.cp_async_wait_group(0)
        else:
            # Every weight block of the warp is in flight before any is used.
            for i in cutlass.range_constexpr(groups):
                copy_async_weights(w_lane + i * BLOCK_BYTES, address + i * BLOCK_BYTES)
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(groups)
        cute.arch.barrier()
        if cutlass.const_expr(self.rope is not None):
            for rope_c, rope_r, rope_local, rope_cos, rope_sin in rope_pairs:
                if (
                    rope_c < rope_total
                    and rope_r < rows
                    and rope_local >= 0
                    and rope_local < self.cta_cols
                ):
                    word = x_base + (rope_r * self.row_words + rope_local // 2) * 4
                    even, odd = bf16x2_to_fp32x2(load_shared_word(word))
                    store_shared_word(
                        word,
                        fp32x2_to_bf16x2(
                            rope_fma(even, rope_cos, odd, rope_sin),
                            rope_fma(odd, rope_cos, even, rope_sin, subtract=True),
                        ),
                    )
            cute.arch.barrier()

        # ---- decode and multiply, one 32-column group at a time ----
        acc = cute.make_rmem_tensor(cute.make_layout((self.x_tiles, 4)), Float32)
        acc.fill(0.0)
        # A 128-column block's sums before its FP32 scale.
        block_acc = cute.make_rmem_tensor(cute.make_layout((self.x_tiles, 4)), Float32)
        block_acc.fill(0.0)
        scale_row = (tile * TILE_ROWS // scale_size - scale_row0) * self.scale_cols
        for i in cutlass.range_constexpr(groups):
            # Only this lane's copies of blocks 0..i must have landed.
            if cutlass.const_expr(not self.pdl):
                cute.arch.cp_async_wait_group(groups - 1 - i)
            raw = load_shared(w_lane + i * BLOCK_BYTES)
            into = acc
            if cutlass.const_expr(self.block_scales):
                scale = Uint32(E4M3_SCALE_BF16X2)
                into = block_acc
            else:
                scale = load_shared_word(scale_base + (scale_row + wk * groups + i) * 4)
            a = []
            for j in cutlass.range_constexpr(4):
                even, odd = decode_pairs(raw[j], scale)
                a.append(even)
                a.append(odd)
            column = (wk * groups + i) * 16 + q * 4
            for t in cutlass.range_constexpr(self.x_tiles):
                b = load_shared(
                    x_base + ((t * X_TILE + g) * self.row_words + column) * 4
                )
                c = [into[t, j] for j in range(4)]
                c = mma_bf16(c, a[0:4], b[0:2])
                c = mma_bf16(c, a[4:8], b[2:4])
                for j in cutlass.range_constexpr(4):
                    into[t, j] = c[j]
            if cutlass.const_expr(self.block_scales and i % BLOCK_GROUPS == 3):
                block_scale = f32_from_bits(
                    load_shared_word(
                        scale_base + (scale_row + (wk * groups + i) // BLOCK_GROUPS) * 4
                    )
                )
                for t in cutlass.range_constexpr(self.x_tiles):
                    for j in cutlass.range_constexpr(4):
                        acc[t, j] = acc[t, j] + block_acc[t, j] * block_scale
                        block_acc[t, j] = Float32(0.0)
        cute.arch.barrier()

        # ---- the warps' partial sums, [warps_k][x row][weight row] ----
        red = storage.buf.get_tensor(
            cute.make_layout(
                (self.warps_k, self.x_rows, self.cta_rows),
                stride=(self.x_rows * self.red_stride, self.red_stride, 1),
            ),
            dtype=Float32,
        )
        for t in cutlass.range_constexpr(self.x_tiles):
            for j in cutlass.range_constexpr(4):
                x_row = t * X_TILE + 2 * q + j % 2
                red[wk, x_row, wn * TILE_ROWS + g + 8 * (j // 2)] = acc[t, j]
        cute.arch.barrier()

        # ---- add them in warp order; BF16 out, or this split's FP32 sums ----
        quads = self.cta_rows // 4
        total = self.x_rows * quads
        trips = (total + self.threads - 1) // self.threads
        n0 = block * self.cta_rows
        # GatedSilu: a thread takes a gate quad and the up quad GROUP rows on,
        # and writes 4 of the CTA's cta_rows / 2 output columns.
        act = (limit, alpha, beta)
        gate_quads = quads // 2
        gate_total = self.x_rows * gate_quads
        gate_trips = (gate_total + self.threads - 1) // self.threads
        quads_per_block = GROUP // 4
        if cutlass.const_expr(self.gated and self.splits == 1):
            for it in cutlass.range_constexpr(gate_trips):
                c = tid + it * self.threads
                r = c // gate_quads
                q = c % gate_quads
                column = q // quads_per_block * GROUP + q % quads_per_block * 4
                v = column + q // quads_per_block * GROUP
                if c < gate_total and r < rows:
                    gate = [red[0, r, v + e] for e in range(4)]
                    up = [red[0, r, v + GROUP + e] for e in range(4)]
                    for w in cutlass.range_constexpr(1, self.warps_k):
                        for e in cutlass.range_constexpr(4):
                            gate[e] = gate[e] + red[w, r, v + e]
                            up[e] = up[e] + red[w, r, v + GROUP + e]
                    low, high = gated_words(gate, up, act)
                    store_pair(
                        y + (Int64(r) * Int64(y_stride) + Int64(n0 // 2 + column)) * 2,
                        low,
                        high,
                    )
        else:
            for it in cutlass.range_constexpr(trips):
                c = tid + it * self.threads
                r = c // quads
                v = (c % quads) * 4
                if c < total and r < rows:
                    sums = [red[0, r, v + e] for e in range(4)]
                    for w in cutlass.range_constexpr(1, self.warps_k):
                        for e in cutlass.range_constexpr(4):
                            sums[e] = sums[e] + red[w, r, v + e]
                    if cutlass.const_expr(self.splits == 1):
                        store_pair(
                            y + (Int64(r) * Int64(y_stride) + Int64(n0 + v)) * 2,
                            fp32x2_to_bf16x2(sums[0], sums[1]),
                            fp32x2_to_bf16x2(sums[2], sums[3]),
                        )
                    else:
                        store_partials(
                            partials
                            + (
                                (Int64(split) * self.x_rows + r) * self.n
                                + Int64(n0 + v)
                            )
                            * 4,
                            sums,
                        )

        if cutlass.const_expr(self.splits > 1):
            # The last CTA of the row block adds the splits' sums in split
            # order. Every thread fences its stores before the barrier and
            # thread 0's ticket; in the last CTA, the ticket's acquire, the
            # barrier and each thread's fence order the other CTAs' sums
            # before its reads.
            last = storage.last.get_tensor(cute.make_layout(1))
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier()
            counter = counters + Int64(block) * 4
            if tid == 0:
                last[0] = Int32(0)
                if ticket(counter) == Uint32(self.splits - 1):
                    last[0] = Int32(1)
            cute.arch.barrier()
            if last[0] == 1:
                cute.arch.fence_acq_rel_gpu()
                split_bytes = self.x_rows * self.n * 4
                if cutlass.const_expr(self.gated):
                    for it in cutlass.range_constexpr(gate_trips):
                        c = tid + it * self.threads
                        r = c // gate_quads
                        q = c % gate_quads
                        column = q // quads_per_block * GROUP + q % quads_per_block * 4
                        v = column + q // quads_per_block * GROUP
                        if c < gate_total and r < rows:
                            base = partials + (Int64(r) * self.n + Int64(n0 + v)) * 4
                            gates = [
                                load_partials(base + Int64(s * split_bytes))
                                for s in range(self.splits)
                            ]
                            ups = [
                                load_partials(base + Int64(s * split_bytes + GROUP * 4))
                                for s in range(self.splits)
                            ]
                            gate = gates[0]
                            up = ups[0]
                            for s in cutlass.range_constexpr(1, self.splits):
                                for e in cutlass.range_constexpr(4):
                                    gate[e] = gate[e] + gates[s][e]
                                    up[e] = up[e] + ups[s][e]
                            low, high = gated_words(gate, up, act)
                            store_pair(
                                y
                                + (Int64(r) * Int64(y_stride) + Int64(n0 // 2 + column))
                                * 2,
                                low,
                                high,
                            )
                else:
                    for it in cutlass.range_constexpr(trips):
                        c = tid + it * self.threads
                        r = c // quads
                        v = (c % quads) * 4
                        if c < total and r < rows:
                            base = partials + (Int64(r) * self.n + Int64(n0 + v)) * 4
                            loaded = [
                                load_partials(base + Int64(s * split_bytes))
                                for s in range(self.splits)
                            ]
                            sums = loaded[0]
                            for s in cutlass.range_constexpr(1, self.splits):
                                for e in cutlass.range_constexpr(4):
                                    sums[e] = sums[e] + loaded[s][e]
                            store_pair(
                                y + (Int64(r) * Int64(y_stride) + Int64(n0 + v)) * 2,
                                fp32x2_to_bf16x2(sums[0], sums[1]),
                                fp32x2_to_bf16x2(sums[2], sums[3]),
                            )
                if tid == 0:
                    store_u32(counter, Uint32(0))


def pack_weight(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's layout of an MXFP8 weight (done once, at load).

    `weight` is `[N, K]` E4M3 (`float8_e4m3fn` or its bytes) and
    `scales` the UE8M0 bytes `[N / 32, K / 32]`, or `[N, K / 32]` with
    each 32-row block's rows equal (the loader's row-expanded copy). Returns
    the packed weights `[N / 16, K / 32, 512]` (uint8; module docstring)
    and the scale factors `[N / 32, K / 32]` (int32): each block's
    `2^(s - 7)` as BF16 in both halves of a word.
    """
    n, k = weight.shape
    assert n % (2 * TILE_ROWS) == 0 and k % GROUP == 0
    blocks = scales.view(torch.uint8)
    if blocks.shape[0] == n:
        expanded = blocks.view(n // GROUP, GROUP, k // GROUP)
        blocks = expanded[:, 0]
        assert torch.equal(expanded, blocks.unsqueeze(1).expand_as(expanded)), (
            "the scales differ within a 32-row block"
        )
    assert blocks.shape == (n // GROUP, k // GROUP)
    assert int(blocks.max()) <= MAX_SCALE_CODE, "a weight scale exceeds 2^7"
    # The BF16 exponent field of 2^(s - 7) is s + 120.
    factors = (blocks.to(torch.int32) + 120) * 0x00800080
    return pack_codes(weight), factors.contiguous()


def pack_codes(weight: torch.Tensor) -> torch.Tensor:
    """The kernel's layout of the E4M3 weight `[N, K]` alone: the packed
    weights `[N / 16, K / 32, 512]` (uint8; module docstring). Block-FP8
    weights take it with their FP32 scales `[N / 128, K / 128]` as they are."""
    n, k = weight.shape
    assert n % (2 * TILE_ROWS) == 0 and k % GROUP == 0
    codes = weight.contiguous().view(torch.uint8)
    # [tile, half, g, group, q, word, byte pair] -> [tile, group, g, q, word,
    # column of the pair, half]: lane 4g + q's 16 bytes, rows g and g + 8
    # interleaved byte by byte.
    return (
        codes.view(n // TILE_ROWS, 2, 8, k // GROUP, 4, 4, 2)
        .permute(0, 3, 2, 4, 5, 6, 1)
        .contiguous()
        .view(n // TILE_ROWS, k // GROUP, BLOCK_BYTES)
    )


def pair_rows(
    weight: torch.Tensor, factors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`pack_weight`'s copy of a merged `[gate; up]` weight (two halves of
    whole 32-row blocks) reordered for `GatedSilu`: each 32-row gate block
    followed by the up block of the same rows."""
    half = factors.shape[0] // 2
    assert factors.dtype == torch.int32 and factors.shape[0] == 2 * half
    assert weight.shape[0] == 2 * factors.shape[0]
    order = torch.arange(2 * half, device=factors.device).view(2, half).t()
    tiles = order.reshape(-1, 1) * 2 + torch.arange(2, device=factors.device)
    return weight[tiles.reshape(-1)], factors[order.reshape(-1)]


@cache
def _device_limits(device_index: int) -> tuple[int, int]:
    """(SM count, opt-in shared memory per CTA in bytes) of a device."""
    props = torch.cuda.get_device_properties(device_index)
    # The property exists at runtime; torch's type stub does not list it.
    smem = props.shared_memory_per_block_optin  # type: ignore[attr-defined]
    return props.multi_processor_count, smem


# default_config's cost model, in bytes read by the busiest SM: an x byte
# counts as X_COST weight bytes, a column split costs SPLIT_COST plus the
# partial sums its last CTA reads back, and each block a warp handles in
# sequence BLOCK_COST (its decode and MMAs do not overlap one another).
X_COST = 1.0
SPLIT_COST = 32 << 10
BLOCK_COST = 2 << 10
# Column splits whose last CTA reads more partial-sum bytes are not tried.
MAX_SPLIT_READ = 96 << 10


@cache
def default_config(
    n: int,
    k: int,
    rows: int,
    device: torch.device,
    block_scales: bool = False,
    gated: bool = False,
) -> GemvConfig:
    """The work split of a shape (module docstring).

    Candidates: CTAs of 1 to 16 warps (a power of two) that fit the
    device's shared memory, at most 16 blocks per warp (whole 128-column
    scale blocks with `block_scales`), between half and
    four times as many CTAs as SMs (when any split allows it), and column
    splits whose last CTA reads at most `MAX_SPLIT_READ`. It takes the
    one whose busiest SM has the least modeled cost (the constants above,
    fitted to sweeps of the DeepSeek-V4.1 shapes). `gated` CTAs own whole
    64-row gate/up pairs.
    """
    sms, smem_limit = _device_limits(device.index)
    x_tiles = (rows + X_TILE - 1) // X_TILE
    tiles = n // TILE_ROWS
    k_groups = k // GROUP
    candidates: list[tuple[bool, float, GemvConfig]] = []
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
                kernel = Fp8Gemv(n, k, x_tiles, config, block_scales)
                split_read = kernel.splits * kernel.cta_rows * kernel.x_rows * 4
                if kernel.smem_bytes() > smem_limit or (
                    kernel.splits > 1 and split_read > MAX_SPLIT_READ
                ):
                    continue
                ctas = kernel.row_blocks * kernel.splits
                busiest = -(-ctas // sms)
                cost = busiest * (
                    kernel.cta_rows * kernel.cta_cols
                    + X_COST * 2 * rows * kernel.cta_cols
                    + BLOCK_COST * groups
                )
                if kernel.splits > 1:
                    cost += SPLIT_COST + kernel.splits * kernel.cta_rows * rows * 4
                fills = sms // 2 <= ctas <= 4 * sms
                candidates.append((not fills, cost, config))
    assert candidates, f"no split fits a {n} x {k} weight"
    return min(candidates, key=lambda c: (c[0], c[1]))[2]


@cache
def _kernel(
    device_index: int,
    n: int,
    k: int,
    x_tiles: int,
    config: GemvConfig,
    block_scales: bool,
    pdl: bool,
    rope: InverseRope | None = None,
    gated: bool = False,
):
    """`Fp8Gemv` compiled for a device."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            Fp8Gemv(n, k, x_tiles, config, block_scales, pdl, rope, gated),
            *(Int64(0),) * 8,
            *(Int32(1),) * 3,
            *(Float32(0.0),) * 3,
            make_fake_stream(),
        )


def prepare_fp8_gemv(
    n: int,
    k: int,
    rows: int,
    device: torch.device,
    config: GemvConfig | None = None,
    block_scales: bool = False,
    pdl: bool = False,
    rope: InverseRope | None = None,
    gated: bool = False,
):
    """The config, x tiles and kernel `fp8_gemv` runs on `rows` rows of an
    `N x K` weight, compiled on first use."""
    if config is None:
        config = default_config(n, k, rows, device, block_scales, gated)
    x_tiles = (rows + X_TILE - 1) // X_TILE
    kernel = _kernel(
        device.index, n, k, x_tiles, config, block_scales, pdl, rope, gated
    )
    return config, x_tiles, kernel


def compiled_kernels() -> int:
    """The number of GEMV kernels compiled in this process."""
    return _kernel.cache_info().currsize


@cache
def _counters(device_index: int) -> torch.Tensor:
    """The ticket counters of a device (zero between launches)."""
    return torch.zeros(COUNTERS, dtype=torch.int32, device=f"cuda:{device_index}")


def fp8_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor | None = None,
    config: GemvConfig | None = None,
    counters: torch.Tensor | None = None,
    pdl: bool = False,
    rope: InverseRope | None = None,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
    gated: GatedSilu | None = None,
) -> torch.Tensor:
    """`x [M, K] . dequant(W)^T` as BF16 `[M, N]`, for `M <= 48`.

    `weight` and `scales` come from `pack_weight` (int32 factors of 32 x 32
    blocks), or `weight` from `pack_codes` with the FP32 scales
    `[N / 128, K / 128]` of 128 x 128 blocks; `x` is BF16 with 16-byte
    aligned rows. `config` overrides `default_config`. `counters` (int32,
    zero, at least `N / 16`) replaces the device's shared ticket counters.
    `rope` rotates `x` back first, by int64 `positions [M]` and the FP32
    `cos_sin_cache [max_position, rope_dim]`. `gated` returns the activation
    `[M, N / 2]` of a weight packed by `pair_rows`.
    """
    rows, k = x.shape
    n = weight.shape[0] * TILE_ROWS
    block_scales = scales.dtype == torch.float32
    scale_size = SCALE_BLOCK if block_scales else GROUP
    assert weight.shape == (n // TILE_ROWS, k // GROUP, BLOCK_BYTES)
    assert weight.dtype == torch.uint8 and weight.is_contiguous()
    assert scales.shape == (n // scale_size, k // scale_size)
    assert scales.is_contiguous() and scales.dtype in (torch.int32, torch.float32)
    assert 1 <= rows <= MAX_ROWS and x.dtype == torch.bfloat16
    assert x.stride(1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
    assert gated is None or (not block_scales and rope is None)
    columns = n // 2 if gated is not None else n
    if out is None:
        out = torch.empty((rows, columns), dtype=torch.bfloat16, device=x.device)
    assert out.shape == (rows, columns) and out.stride(1) == 1
    assert out.stride(0) % 4 == 0 and out.data_ptr() % 8 == 0
    config, x_tiles, kernel = prepare_fp8_gemv(
        n, k, rows, x.device, config, block_scales, pdl, rope, gated is not None
    )
    splits = config.splits(k)
    device = x.device.index
    if counters is None:
        counters = _counters(device)
    assert counters.dtype == torch.int32 and counters.is_contiguous()
    assert n // TILE_ROWS // config.warps_n <= counters.numel()
    work = splits * X_TILE * x_tiles * n if splits > 1 else 0
    partials = torch.empty(work, dtype=torch.float32, device=x.device)
    rope_args = (0, 0)
    if rope is not None:
        assert positions is not None and cos_sin_cache is not None
        assert positions.dtype == torch.int64 and positions.shape[0] >= rows
        assert positions.stride(0) == 1
        assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.is_contiguous()
        assert cos_sin_cache.shape[1] == rope.rope_dim
        rope_args = (positions.data_ptr(), cos_sin_cache.data_ptr())
    act = gated if gated is not None else GatedSilu(0.0)
    kernel(
        Int64(weight.data_ptr()),
        Int64(scales.data_ptr()),
        Int64(x.data_ptr()),
        Int64(out.data_ptr()),
        Int64(partials.data_ptr()),
        Int64(counters.data_ptr()),
        Int64(rope_args[0]),
        Int64(rope_args[1]),
        Int32(rows),
        Int32(x.stride(0)),
        Int32(out.stride(0)),
        Float32(act.limit),
        Float32(act.alpha),
        Float32(act.beta),
        cuda.CUstream(current_stream().cuda_stream),
    )
    return out
