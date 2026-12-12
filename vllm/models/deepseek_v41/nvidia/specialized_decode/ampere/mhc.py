# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mHC layer boundary of DeepSeek-V4.1 on SM80, in CuTe DSL.

DeepSeek-V4.1 carries `hc = 4` residual streams per token (manifold
hyper-connections, mHC). Every sublayer boundary does two things with them:

1. **Post and collapse** (`reference.mhc_post_collapse`). The sublayer
   output `x` enters the streams through the previous boundary's
   coefficients, `r'[j] = post[j] x + sum_k comb[k, j] r[k]` (rounded to
   BF16, the stored residual), and the next sublayer's input is the RMSNorm
   of the streams collapsed with the previous pre-mix,
   `norm(sum_j pre[j] r'[j])`. The collapse uses the *carried* pre-mix, so
   this step does not wait for this boundary's own coefficients.
2. **Coefficients** (`reference.mhc_coefficients`). A projection of the
   flattened streams `r'` (`4 x hidden` wide) onto 24 mixes and their
   RMS, then sigmoids for the pre- and post-mixes and a 20-step Sinkhorn
   normalization for the 4 x 4 `comb` matrix. They are used only at the
   next boundary.

The stock path runs both in two TileLang kernels with one CTA per token for
the coefficient math and the collapse; at a handful of decode rows they are
latency-bound (about 14 us per boundary at six rows on A100). Here each step
is its own kernel:

* `PostCollapse` -- one CTA per row, one 16-byte vector of every stream per
  thread: the post-mix, the stored residual, the collapse and its RMSNorm
  (one block reduction), and optionally the stream mean that draft models
  read.
* `Coefficients` -- `hidden / 128` CTAs, each owning 128 hidden columns
  of all four streams for every row, taken in groups of 16 rows. A CTA keeps
  the slice of the projection weights in registers, recomputes `r'` for
  its slice (so it does not wait for `PostCollapse`) and writes per-row
  partial dot products. The last CTA to finish a row group (an atomic ticket
  per group) sums the group's partials in CTA order and runs the Sinkhorn
  normalization, one 16-lane group per row; the CTAs start at different
  groups, so that different CTAs finish them. The ticket counters reset
  themselves, so the kernel needs no initialization per launch and is
  CUDA-graph safe.
* `CoefficientsMma` -- the same work on tensor cores, taken on SM80 and
  SM12x for the four streams (SM90, whose small decode batches run these
  kernels too, keeps `Coefficients`, which is faster there at six rows):
  `hidden / slice_cols` CTAs (`slice_cols = 64` on high-SM SM12x GPUs where
  `hidden / 64 + 48 <= sm_count`, `128` on SM80 and smaller GPUs), each
  staging `r'` of its columns for a row group in shared memory as BF16,
  then multiplying it by the projection with `mma.sync` m16n8k16 (each of
  eight warps one stream's half of the slice, all 24 mixes). Each warp
  loads its FP32 projection slice with coalesced 128-bit `v4.f32` loads,
  splits it once per CTA into two BF16 terms, `hi = bf16(w)` and
  `lo = bf16(w - hi)`, transposes it through warp-private swizzled shared
  memory into `mma.sync` fragment order, and reuses those packed registers
  across every row group. The sums of squares stay on CUDA cores; the
  partials, tickets and Sinkhorn finish are those of `Coefficients`.

Because the coefficients are needed only at the next boundary, the model
runs them on a side stream inside FULL CUDA graphs (see `mhc_post_pre`):
the critical path keeps only `PostCollapse`. At DeepSeek-V4.1's hidden
size of 5120 the side kernel holds 40 CTAs on SM80 (108 SMs) and 80 CTAs
on high-SM SM12x GPUs (156-188 SMs, leaving room beside a 48-row
`PostCollapse` while halving per-CTA weight traffic and register footprint).
With a CTA per slice and row group it took 120 CTAs at 48 rows, more than
A100's 108 SMs, and `PostCollapse`, whose 640-thread CTAs do not fit on an
SM beside one of them, waited about 14 us for SMs at every boundary. Fewer
side CTAs leave more SMs to the sublayers that run beside them.

Numerics: the residual and the collapse round exactly as the stock kernels
do; the projection reads the BF16 residual (as the PyTorch reference and
the stock large-batch path do; the stock fused small-batch kernel projects
the unrounded FP32 values instead, a difference within BF16 rounding of the
projection's input), and the sums run in a different order, so results
differ from the stock kernels by FP32 rounding of the reductions. The
coefficients stay within about 1e-6 of an FP64 reference. The two BF16
terms of `CoefficientsMma` keep about 16 significant bits of each
projection weight, more than the TF32 projection of the stock SM90 kernel;
their effect on the coefficients is bounded in the tests.

The ticket counters are shared per device, so launches of `Coefficients`
must be ordered on one stream at a time, which the model's boundaries are.
"""

import os
from collections.abc import Callable
from functools import cache
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

import vllm.envs as envs
from vllm.cute_utils.codecs import (
    bits_from_f32,
    f32_from_bits,
    store_u8,
    store_u32,
    ticket,
)
from vllm.models.common.ops.moe_tail_fusion.primitives import current_cu_stream
from vllm.platforms import current_platform

from . import is_ampere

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
MMA_SM12X_LARGE_MAX_M_TILES = 9 if os.environ.get("VLLM_D17_MHC_COEFF_MT9", "1").strip().lower() not in ("0", "false", "no", "off") else 8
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


@dsl_user_op
def load_words(address: Int64, count: int, *, loc=None, ip=None) -> list:
    """`count` (2 or 4) consecutive 32-bit words in one vector load."""
    registers = ", ".join(f"${i}" for i in range(count))
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * count),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"ld.global.v{count}.u32 {{{registers}}}, [${count}];",
        ",".join(["=r"] * count + ["l"]),
        False,
        loc,
        ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), loaded, [i], loc=loc, ip=ip))
        for i in range(count)
    ]


@dsl_user_op
def load_words_nc(address: Int64, count: int, *, loc=None, ip=None) -> list:
    """`count` (2 or 4) consecutive read-only 32-bit words in one vector load."""
    registers = ", ".join(f"${i}" for i in range(count))
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * count),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.v{count}.u32 {{{registers}}}, [${count}];",
        ",".join(["=r"] * count + ["l"]),
        False,
        loc,
        ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), loaded, [i], loc=loc, ip=ip))
        for i in range(count)
    ]


@dsl_user_op
def issue_words_nc(address: Int64, count: int, *, loc=None, ip=None) -> list:
    """`count` (2 or 4) consecutive read-only 32-bit words pinned where
    written (`has_side_effects=True`) so LLVM/ptxas cannot hoist the load above
    `barrier()` or `griddepcontrol_wait()` into a higher-register region."""
    registers = ", ".join(f"${i}" for i in range(count))
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * count),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.v{count}.u32 {{{registers}}}, [${count}];",
        ",".join(["=r"] * count + ["l"]),
        True,
        loc,
        ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), loaded, [i], loc=loc, ip=ip))
        for i in range(count)
    ]


@dsl_user_op
def load_weights4(address: Int64, *, loc=None, ip=None) -> list:
    """Four FP32 weights (read-only for the kernel) in one vector load."""
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        False,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), loaded, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def issue_weights4(address: Int64, *, loc=None, ip=None) -> list:
    """Four FP32 weights in one coalesced read-only vector load, pinned where
    written so the batch stays in flight while the first row group stages."""
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), loaded, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def mma_bf16(c: list, a: list, b: list, *, loc=None, ip=None) -> list:
    """`c + a b` for one m16n8k16 BF16 tile with FP32 accumulation, given
    this thread's fragments: four words of `a`, two of `b` and four values
    of `c` (the PTX `mma.sync` layouts)."""
    out = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            *(Uint32(word).ir_value(loc=loc, ip=ip) for word in a),
            *(Uint32(word).ir_value(loc=loc, ip=ip) for word in b),
            *(Float32(value).ir_value(loc=loc, ip=ip) for value in c),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        ",".join(["=f"] * 4 + ["r"] * 6 + ["f"] * 4),
        False,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    ]


@dsl_user_op
def load_f32x4(address: Int64, *, loc=None, ip=None) -> list:
    """Four FP32 values (16-byte aligned) in one vector load."""
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        False,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), loaded, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def store_words(address: Int64, words: list, *, loc=None, ip=None) -> None:
    """Store 2 or 4 consecutive 32-bit words in one vector store."""
    count = len(words)
    registers = ", ".join(f"${i + 1}" for i in range(count))
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            *(Uint32(word).ir_value(loc=loc, ip=ip) for word in words),
        ],
        f"st.global.v{count}.u32 [$0], {{{registers}}};",
        ",".join(["l"] + ["r"] * count),
        True,
        loc,
        ip,
    )


@dsl_user_op
def load_f32(address: Int64, *, loc=None, ip=None) -> Float32:
    """One read-only FP32 global load."""
    return Float32(
        _asm(
            T.f32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def load_f32_shared_by_ctas_strided(
    address: Int64, stride: int, count: int, *, loc=None, ip=None
) -> list:
    """`count` strided FP32 loads from L2 of partials written by peer CTAs,
    issued in one inline-asm block so they stay after the ticket barrier while
    overlapping in flight."""
    if count == 1:
        return [
            Float32(
                _asm(
                    T.f32(),
                    [Int64(address).ir_value(loc=loc, ip=ip)],
                    "ld.global.cg.f32 $0, [$1];",
                    "=f,l",
                    True,
                    loc,
                    ip,
                )
            )
        ]
    lines = [
        f"ld.global.cg.f32 ${i}, [${count}+{i * stride}];"
        if i > 0
        else f"ld.global.cg.f32 $0, [${count}];"
        for i in range(count)
    ]
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * count),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "\n".join(lines),
        ",".join(["=&f"] * count + ["l"]),
        True,
        loc,
        ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), loaded, [i], loc=loc, ip=ip))
        for i in range(count)
    ]


@dsl_user_op
def rcp(x: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE reciprocal of a normal input: the fast path of `rcp.rn.f32`
    without its out-of-range branch."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{\n.reg .f32 r, e;\n"
            "rcp.approx.ftz.f32 r, $1;\n"
            "fma.rn.f32 e, $1, r, 0fBF800000;\n"
            "neg.f32 e, e;\n"
            "fma.rn.f32 $0, r, e, r;\n}",
            "=f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def store_f32(address: Int64, value: Float32, *, loc=None, ip=None) -> None:
    """One FP32 global store."""
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.f32 [$0], $1;",
        "l,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def fence_gpu(*, loc=None, ip=None) -> None:
    """Order this thread's memory accesses at GPU scope (acquire-release)."""
    _asm(None, [], "fence.acq_rel.gpu;", "", True, loc, ip)


@dsl_user_op
def ticket(address: Int64, *, loc=None, ip=None) -> Uint32:
    """Atomically add one to the counter at `address`; the old value."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Int64(address).ir_value(loc=loc, ip=ip),
                Uint32(1).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def fma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """`a * b + c` with one rounding."""
    return Float32(
        _asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def pack_bf16x2(low: Float32, high: Float32, *, loc=None, ip=None) -> Uint32:
    """Two FP32 values rounded to nearest-even BF16, packed low-first."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Float32(high).ir_value(loc=loc, ip=ip),
                Float32(low).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            False,
            loc,
            ip,
        )
    )


@cute.jit
def bf16_low(word: Uint32) -> Float32:
    """The FP32 value of the low BF16 of a packed pair."""
    return f32_from_bits(word << 16)


@cute.jit
def bf16_high(word: Uint32) -> Float32:
    """The FP32 value of the high BF16 of a packed pair."""
    return f32_from_bits(word & Uint32(0xFFFF0000))


def unpack(words: list) -> list:
    """BF16 values of packed words as FP32, in memory order."""
    values = []
    for word in words:
        values.append(bf16_low(word))
        values.append(bf16_high(word))
    return values


def pack(values: list) -> list:
    """FP32 values rounded to BF16 and packed in pairs."""
    return [
        pack_bf16x2(values[2 * i], values[2 * i + 1]) for i in range(len(values) // 2)
    ]


def rounded(values: list) -> tuple[list, list]:
    """The packed BF16 words of `values` and their FP32 values."""
    words = pack(values)
    return words, unpack(words)


@dsl_user_op
def fabs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE FP32 absolute value."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even FP32 division."""
    return Float32(
        _asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def pow2_ceil_ue8m0_b12x(
    scale: Float32, max_abs: Float32, *, loc=None, ip=None
) -> Uint32:
    """Bit-exact replica of `b12x._lib.intrinsics.pow2_ceil_ue8m0` with the
    `max_abs == 0.0 -> 127` zero-block rule from `b12x::MXFP8RowsQuant`."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Float32(scale).ir_value(loc=loc, ip=ip),
                Float32(max_abs).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .pred p_mant, p_zero;\n"
            ".reg .b32 bits, mant, u8;\n"
            "mov.b32 bits, $1;\n"
            "and.b32 mant, bits, 8388607;\n"
            "setp.ne.u32 p_mant, mant, 0;\n"
            "@p_mant add.u32 bits, bits, 8388608;\n"
            "@p_mant and.b32 bits, bits, 2139095040;\n"
            "bfe.u32 u8, bits, 23, 8;\n"
            "setp.eq.f32 p_zero, $2, 0f00000000;\n"
            "selp.u32 $0, 127, u8, p_zero;\n"
            "}",
            "=r,f,f",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def ue8m0_to_inv_scale_b12x(ue8m0_val: Uint32, *, loc=None, ip=None) -> Float32:
    """Bit-exact replica of `b12x._lib.intrinsics.ue8m0_to_output_scale`."""
    return Float32(
        _asm(
            T.f32(),
            [Uint32(ue8m0_val).ir_value(loc=loc, ip=ip)],
            "{\n"
            ".reg .pred p_zero;\n"
            ".reg .s32 neg_exp;\n"
            ".reg .f32 neg_exp_f, result;\n"
            "setp.eq.u32 p_zero, $1, 0;\n"
            "sub.s32 neg_exp, 127, $1;\n"
            "cvt.rn.f32.s32 neg_exp_f, neg_exp;\n"
            "ex2.approx.f32 result, neg_exp_f;\n"
            "selp.f32 $0, 0f00000000, result, p_zero;\n"
            "}",
            "=f,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def cvt_f32x4_to_e4m3x4(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Convert 4 FP32 values to 4 packed E4M3FN bytes (SM89+/SM120)."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b16 lo, hi;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
            "mov.b32 $0, {lo, hi};\n"
            "}",
            "=r,f,f,f,f",
            False,
            loc,
            ip,
        )
    )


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
    master = os.environ.get("VLLM_D18_PREFILL_QUANT_FUSION", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if not master:
        return False
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default_inherit_master
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _d18_q0_v2_min_rows() -> int:
    raw = os.environ.get("VLLM_D18_MHC_Q0_V2_MIN_ROWS", "192").strip()
    try:
        return max(1, int(raw)) if raw else 192
    except ValueError:
        return 192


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
        raw_v2 = os.environ.get("VLLM_D18_MHC_V2_MXFP8_MIN_BLOCKS", "1").strip()
        try:
            val_v2 = int(raw_v2) if raw_v2 else 1
        except ValueError:
            val_v2 = 1
        return max(1, min(val_v2, 1536 // max(1, threads)))
    if vecs_per_thread != 1 or threads > 768:
        return 1
    raw = os.environ.get("VLLM_DSV41_MHC_POST_COLLAPSE_MIN_BLOCKS", "1").strip()
    try:
        val = int(raw) if raw else 1
    except ValueError:
        val = 1
    return max(1, min(val, 1536 // max(1, threads)))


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
    tile (`word_cols` in 16, 32): bijective on both coalesced `v4.f32` writes
    and `mma.sync` B-fragment reads."""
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


class PostCollapse:
    """Post-mix, collapse and RMSNorm of one row per CTA; see the module
    docstring and `reference.mhc_post_collapse`."""

    def __init__(
        self,
        hidden: int,
        has_post: bool,
        write_aux: bool,
        vecs_per_thread: int = 1,
        quant_mode: int = QUANT_NONE,
        min_blocks: int | None = None,
    ):
        assert vecs_per_thread in (1, 2)
        assert quant_mode in (QUANT_NONE, QUANT_B12X_SWIZZLED, QUANT_HUMMING_COMPACT)
        assert hidden % (vecs_per_thread * VEC * 32) == 0
        assert hidden // (vecs_per_thread * VEC) <= 1024
        self.hidden = hidden
        self.vecs_per_thread = vecs_per_thread
        self.threads = hidden // (vecs_per_thread * VEC)
        self.warps = self.threads // 32
        self.has_post = has_post
        self.write_aux = write_aux
        self.quant_mode = quant_mode
        self.min_blocks = (
            _d138_post_collapse_min_blocks(vecs_per_thread, self.threads, quant_mode)
            if min_blocks is None
            else int(min_blocks)
        )
        self.use_smem_means = (
            vecs_per_thread == 1
            and has_post
            and write_aux
            and self.threads <= 768
        )
        self.means_smem_elems = self.threads * VEC if self.use_smem_means else 1

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]
            means: cute.struct.MemRange[Float32, self.means_smem_elems]

        self.kernel(
            x,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            eps,
            Storage,
        ).launch(
            grid=(rows, 1, 1),
            block=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        # The next kernel (a projection under PDL) may start loading its
        # weights now; it waits for this one before reading the layer input.
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))
        sMeans = (
            storage.means.get_tensor(cute.make_layout(self.means_smem_elems))
            if cutlass.const_expr(self.use_smem_means)
            else None
        )
        if cutlass.const_expr(self.vecs_per_thread == 1):
            loaded = self.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )
            # Under PDL the sublayer output is the previous kernel's.
            cute.arch.griddepcontrol_wait()
            xs = None
            if cutlass.const_expr(self.has_post):
                xs = issue_words_nc(
                    x + Int64(row) * (self.hidden * 2) + Int64(tid) * (VEC * 2), 4
                )
            self.finish_row(
                xs,
                loaded,
                residual_out,
                layer_input,
                aux,
                eps,
                sSums,
                row,
                tid,
                mxfp8_codes,
                mxfp8_scales_compact,
                mxfp8_scales_swizzled,
                rows,
                sMeans,
                mxfp8_pad_rows,
            )
        else:
            self.run_multi_vec(
                x,
                residual,
                post,
                comb,
                pre,
                pre_stride,
                weight,
                residual_out,
                layer_input,
                aux,
                eps,
                sSums,
                row,
                tid,
                mxfp8_codes,
                mxfp8_scales_compact,
                mxfp8_scales_swizzled,
                rows,
                mxfp8_pad_rows,
            )

    @cute.jit
    def run_multi_vec(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        eps: Float32,
        sSums: cute.Tensor,
        row: Int32,
        tid: Int32,
        mxfp8_codes: Any = None,
        mxfp8_scales_compact: Any = None,
        mxfp8_scales_swizzled: Any = None,
        rows: Any = None,
        mxfp8_pad_rows: Any = None,
    ):
        """Two 16-byte vectors per thread (`threads = hidden // 16`), keeping
        peak registers low enough for 2 CTAs/SM (`96 regs`, 0 spills) while
        halving block-reduction warps and optionally emitting bit-exact MXFP8."""
        hidden = self.hidden
        p = load_weights4(pre + Int64(row) * Int64(pre_stride) * 4)
        q: Any = None
        c: Any = None
        if cutlass.const_expr(self.has_post):
            q = load_weights4(post + Int64(row) * (HC * 4))
            c = [
                load_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                for k in range(HC)
            ]
        col0 = Int64(tid) * (VEC * 2)
        streams0 = Int64(row) * (HC * hidden * 2) + col0
        words0: Any = None
        if cutlass.const_expr(self.has_post):
            words0 = [
                load_words_nc(residual + streams0 + j * hidden * 2, 4)
                for j in range(HC)
            ]
        cute.arch.griddepcontrol_wait()

        squares = Float32(0.0)
        collapsed_chunks = []
        for chunk in cutlass.range_constexpr(self.vecs_per_thread):
            column = Int64(tid + chunk * self.threads) * (VEC * 2)
            streams = Int64(row) * (HC * hidden * 2) + column
            if cutlass.const_expr(self.has_post):
                words = (
                    words0
                    if chunk == 0
                    else [
                        load_words_nc(residual + streams + j * hidden * 2, 4)
                        for j in range(HC)
                    ]
                )
                xs = unpack(load_words_nc(x + Int64(row) * (hidden * 2) + column, 4))
                collapsed = [Float32(0.0)] * VEC
                means = [Float32(0.0)] * VEC
                for j in cutlass.range_constexpr(HC):
                    values = [q[j] * xs[e] for e in range(VEC)]
                    for k in cutlass.range_constexpr(HC):
                        rk = unpack(words[k])
                        ckj = c[k][j]
                        values = [fma(ckj, rk[e], values[e]) for e in range(VEC)]
                    out_words, stream_vals = rounded(values)
                    store_words(residual_out + streams + j * hidden * 2, out_words)
                    if cutlass.const_expr(self.write_aux):
                        if cutlass.const_expr(j == 0):
                            means = [stream_vals[e] for e in range(VEC)]
                        else:
                            means = [means[e] + stream_vals[e] for e in range(VEC)]
                    if cutlass.const_expr(j == 0):
                        collapsed = [p[0] * stream_vals[e] for e in range(VEC)]
                    else:
                        collapsed = [
                            fma(p[j], stream_vals[e], collapsed[e]) for e in range(VEC)
                        ]
                if cutlass.const_expr(self.write_aux):
                    means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                    store_words(aux + Int64(row) * (hidden * 2) + column, pack(means))
            else:
                # Layer-0 stream-0 fast path (`pre_stride == 0` -> p = [1,0,0,0]):
                # avoids loading 3 redundant zero-weighted residual streams while
                # keeping only scalar Float32 variables across the runtime branch
                # for CuTe DSL MLIR lowering.
                if cutlass.const_expr(not self.write_aux):
                    s0 = unpack(load_words_nc(residual + streams, 4))
                    c0 = p[0] * s0[0]
                    c1 = p[0] * s0[1]
                    c2 = p[0] * s0[2]
                    c3 = p[0] * s0[3]
                    c4 = p[0] * s0[4]
                    c5 = p[0] * s0[5]
                    c6 = p[0] * s0[6]
                    c7 = p[0] * s0[7]
                    if pre_stride != Int32(0):
                        for j in cutlass.range_constexpr(1, HC):
                            sj = unpack(
                                load_words_nc(residual + streams + j * hidden * 2, 4)
                            )
                            c0 = fma(p[j], sj[0], c0)
                            c1 = fma(p[j], sj[1], c1)
                            c2 = fma(p[j], sj[2], c2)
                            c3 = fma(p[j], sj[3], c3)
                            c4 = fma(p[j], sj[4], c4)
                            c5 = fma(p[j], sj[5], c5)
                            c6 = fma(p[j], sj[6], c6)
                            c7 = fma(p[j], sj[7], c7)
                    collapsed = [c0, c1, c2, c3, c4, c5, c6, c7]
                else:
                    words = [
                        load_words_nc(residual + streams + j * hidden * 2, 4)
                        for j in range(HC)
                    ]
                    collapsed = [Float32(0.0)] * VEC
                    means = [Float32(0.0)] * VEC
                    for j in cutlass.range_constexpr(HC):
                        stream_vals = unpack(words[j])
                        if cutlass.const_expr(j == 0):
                            means = [stream_vals[e] for e in range(VEC)]
                            collapsed = [p[0] * stream_vals[e] for e in range(VEC)]
                        else:
                            means = [means[e] + stream_vals[e] for e in range(VEC)]
                            collapsed = [
                                fma(p[j], stream_vals[e], collapsed[e])
                                for e in range(VEC)
                            ]
                    means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                    store_words(aux + Int64(row) * (hidden * 2) + column, pack(means))
            c_words, c_vals = rounded(collapsed)
            collapsed_chunks.append(c_words)
            for e in cutlass.range_constexpr(VEC):
                squares = fma(c_vals[e], c_vals[e], squares)

        squares = warp_sum(squares, 32)
        if tid % 32 == 0:
            sSums[tid // 32] = squares
        cute.arch.barrier()
        total = _tree_sum([sSums[i] for i in range(self.warps)])
        inverse_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
        for chunk in cutlass.range_constexpr(self.vecs_per_thread):
            vec_col = tid + Int32(chunk * self.threads)
            column = Int64(vec_col) * (VEC * 2)
            w = unpack(load_words_nc(weight + column, 4))
            c_vals = unpack(collapsed_chunks[chunk])
            normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
            norm_words = pack(normed)
            store_words(layer_input + Int64(row) * (hidden * 2) + column, norm_words)
            if cutlass.const_expr(self.quant_mode != QUANT_NONE):
                self._emit_mxfp8_vec(
                    norm_words,
                    mxfp8_codes,
                    mxfp8_scales_compact,
                    mxfp8_scales_swizzled,
                    row,
                    vec_col,
                    tid,
                )
        if cutlass.const_expr(self.quant_mode != QUANT_NONE):
            self._pad_mxfp8_tail(
                mxfp8_codes,
                mxfp8_scales_swizzled,
                row,
                tid,
                rows,
                mxfp8_pad_rows,
            )

    @cute.jit
    def load_row(
        self,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        row: Int32,
        tid: Int32,
    ) -> tuple:
        """Issue the four residual-stream vector loads early when `has_post`
        (needed before writing `residual_out` for in-place safety); when
        `not has_post`, stream one stream at a time in `finish_row`. The 10 KB
        `weight` is pinned after the RMS barrier via `issue_words_nc`."""
        hidden = self.hidden
        if cutlass.const_expr(self.has_post):
            streams = Int64(row) * (HC * hidden * 2) + Int64(tid) * (VEC * 2)
            words: Any = [
                load_words_nc(residual + streams + j * hidden * 2, 4) for j in range(HC)
            ]
        else:
            words = residual
        return weight, words, pre, pre_stride, post, comb

    @cute.jit
    def finish_row(
        self,
        xs,
        loaded: tuple,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        eps: Float32,
        sSums: cute.Tensor,
        row: Int32,
        tid: Int32,
        mxfp8_codes: Any = None,
        mxfp8_scales_compact: Any = None,
        mxfp8_scales_swizzled: Any = None,
        rows: Any = None,
        sMeans: Any = None,
        mxfp8_pad_rows: Any = None,
    ):
        """The post-mix (with `xs` packed as 4 BF16x2 words or unpacked as 8
        FP32 values), stored streams, stream mean, collapse, RMSNorm, and
        optional bit-exact MXFP8 quantization within <=48 regs (2 CTAs/SM)."""
        hidden = self.hidden
        weight, words, pre, pre_stride, post, comb = loaded
        pre_row = pre + Int64(row) * Int64(pre_stride) * 4

        if cutlass.const_expr(self.has_post):
            post_row = post + Int64(row) * (HC * 4)
            comb_row = comb + Int64(row) * (HC * HC * 4)
            res_out_base = (
                residual_out + Int64(row) * (HC * hidden * 2) + Int64(tid) * (VEC * 2)
            )
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            c4 = Float32(0.0)
            c5 = Float32(0.0)
            c6 = Float32(0.0)
            c7 = Float32(0.0)
            m0 = Float32(0.0)
            m1 = Float32(0.0)
            m2 = Float32(0.0)
            m3 = Float32(0.0)
            m4 = Float32(0.0)
            m5 = Float32(0.0)
            m6 = Float32(0.0)
            m7 = Float32(0.0)
            # Runtime non-unrolled loop over output stream j = 0..3 stops
            # LLVM/ptxas from hoisting all 24 pre/post/comb loads at once
            # and keeps peak live GPRs ~39-44 (<48 -> 2 CTAs/SM, 0 spills).
            for j in cutlass.range(HC, unroll=1):
                p_j = load_f32(pre_row + Int64(j) * 4)
                q_j = load_f32(post_row + Int64(j) * 4)
                c0j = load_f32(comb_row + Int64(j) * 4)
                c1j = load_f32(comb_row + Int64(HC + j) * 4)
                c2j = load_f32(comb_row + Int64(2 * HC + j) * 4)
                c3j = load_f32(comb_row + Int64(3 * HC + j) * 4)
                is_first = j == Int32(0)

                # Pair 0
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[0])
                    x1 = bf16_high(xs[0])
                else:
                    x0 = xs[0]
                    x1 = xs[1]
                ow0, s0, s1 = _post_pair(
                    q_j, c0j, c1j, c2j, c3j, x0, x1,
                    words[0][0], words[1][0], words[2][0], words[3][0],
                )
                if is_first:
                    c0 = p_j * s0
                    c1 = p_j * s1
                else:
                    c0 = fma(p_j, s0, c0)
                    c1 = fma(p_j, s1, c1)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[tid] = s0
                            sMeans[self.threads + tid] = s1
                        else:
                            sMeans[tid] = sMeans[tid] + s0
                            sMeans[self.threads + tid] = sMeans[self.threads + tid] + s1
                    else:
                        if is_first:
                            m0 = s0
                            m1 = s1
                        else:
                            m0 = m0 + s0
                            m1 = m1 + s1

                # Pair 1
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[1])
                    x1 = bf16_high(xs[1])
                else:
                    x0 = xs[2]
                    x1 = xs[3]
                ow1, s0, s1 = _post_pair(
                    q_j, c0j, c1j, c2j, c3j, x0, x1,
                    words[0][1], words[1][1], words[2][1], words[3][1],
                )
                if is_first:
                    c2 = p_j * s0
                    c3 = p_j * s1
                else:
                    c2 = fma(p_j, s0, c2)
                    c3 = fma(p_j, s1, c3)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[2 * self.threads + tid] = s0
                            sMeans[3 * self.threads + tid] = s1
                        else:
                            sMeans[2 * self.threads + tid] = (
                                sMeans[2 * self.threads + tid] + s0
                            )
                            sMeans[3 * self.threads + tid] = (
                                sMeans[3 * self.threads + tid] + s1
                            )
                    else:
                        if is_first:
                            m2 = s0
                            m3 = s1
                        else:
                            m2 = m2 + s0
                            m3 = m3 + s1

                # Pair 2
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[2])
                    x1 = bf16_high(xs[2])
                else:
                    x0 = xs[4]
                    x1 = xs[5]
                ow2, s0, s1 = _post_pair(
                    q_j, c0j, c1j, c2j, c3j, x0, x1,
                    words[0][2], words[1][2], words[2][2], words[3][2],
                )
                if is_first:
                    c4 = p_j * s0
                    c5 = p_j * s1
                else:
                    c4 = fma(p_j, s0, c4)
                    c5 = fma(p_j, s1, c5)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[4 * self.threads + tid] = s0
                            sMeans[5 * self.threads + tid] = s1
                        else:
                            sMeans[4 * self.threads + tid] = (
                                sMeans[4 * self.threads + tid] + s0
                            )
                            sMeans[5 * self.threads + tid] = (
                                sMeans[5 * self.threads + tid] + s1
                            )
                    else:
                        if is_first:
                            m4 = s0
                            m5 = s1
                        else:
                            m4 = m4 + s0
                            m5 = m5 + s1

                # Pair 3
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[3])
                    x1 = bf16_high(xs[3])
                else:
                    x0 = xs[6]
                    x1 = xs[7]
                ow3, s0, s1 = _post_pair(
                    q_j, c0j, c1j, c2j, c3j, x0, x1,
                    words[0][3], words[1][3], words[2][3], words[3][3],
                )
                if is_first:
                    c6 = p_j * s0
                    c7 = p_j * s1
                else:
                    c6 = fma(p_j, s0, c6)
                    c7 = fma(p_j, s1, c7)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[6 * self.threads + tid] = s0
                            sMeans[7 * self.threads + tid] = s1
                        else:
                            sMeans[6 * self.threads + tid] = (
                                sMeans[6 * self.threads + tid] + s0
                            )
                            sMeans[7 * self.threads + tid] = (
                                sMeans[7 * self.threads + tid] + s1
                            )
                    else:
                        if is_first:
                            m6 = s0
                            m7 = s1
                        else:
                            m6 = m6 + s0
                            m7 = m7 + s1

                store_words(
                    res_out_base + Int64(j) * Int64(hidden * 2),
                    [ow0, ow1, ow2, ow3],
                )

            collapsed = [c0, c1, c2, c3, c4, c5, c6, c7]
            if cutlass.const_expr(self.write_aux):
                if cutlass.const_expr(sMeans is not None):
                    means = [
                        sMeans[e * self.threads + tid] * Float32(1.0 / HC)
                        for e in range(VEC)
                    ]
                else:
                    means = [
                        m * Float32(1.0 / HC)
                        for m in (m0, m1, m2, m3, m4, m5, m6, m7)
                    ]
                store_words(
                    aux + Int64(row) * (hidden * 2) + Int64(tid) * (VEC * 2),
                    pack(means),
                )
        else:
            # has_post=False (Layer 0): stream one input stream at a time (4 regs vs 16).
            res_base = (
                words + Int64(row) * (HC * hidden * 2) + Int64(tid) * (VEC * 2)
            )
            collapsed = [Float32(0.0)] * VEC
            means = [Float32(0.0)] * VEC
            for j in cutlass.range_constexpr(HC):
                p_j = load_f32(pre_row + j * 4)
                wj = load_words_nc(res_base + j * hidden * 2, 4)
                for wi in cutlass.range_constexpr(VEC // 2):
                    s0 = bf16_low(wj[wi])
                    s1 = bf16_high(wj[wi])
                    if cutlass.const_expr(self.write_aux):
                        if cutlass.const_expr(j == 0):
                            means[2 * wi] = s0
                            means[2 * wi + 1] = s1
                        else:
                            means[2 * wi] = means[2 * wi] + s0
                            means[2 * wi + 1] = means[2 * wi + 1] + s1
                    if cutlass.const_expr(j == 0):
                        collapsed[2 * wi] = p_j * s0
                        collapsed[2 * wi + 1] = p_j * s1
                    else:
                        collapsed[2 * wi] = fma(p_j, s0, collapsed[2 * wi])
                        collapsed[2 * wi + 1] = fma(p_j, s1, collapsed[2 * wi + 1])
            if cutlass.const_expr(self.write_aux):
                means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                store_words(
                    aux + Int64(row) * (hidden * 2) + Int64(tid) * (VEC * 2),
                    pack(means),
                )

        c_words, c_vals = rounded(collapsed)
        squares = Float32(0.0)
        for e in cutlass.range_constexpr(VEC):
            squares = fma(c_vals[e], c_vals[e], squares)

        squares = warp_sum(squares, 32)
        if tid % 32 == 0:
            sSums[tid // 32] = squares
        cute.arch.barrier()
        total = _tree_sum([sSums[i] for i in range(self.warps)])
        inverse_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
        # Pin weight load strictly after barrier() so its 4 vector regs never
        # overlap the post-mix peak register region.
        col_post = Int64(tid) * (VEC * 2)
        w = unpack(issue_words_nc(weight + col_post, 4))
        c_vals = unpack(c_words)
        normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
        norm_words = pack(normed)
        store_words(layer_input + Int64(row) * (hidden * 2) + col_post, norm_words)

        if cutlass.const_expr(self.quant_mode != QUANT_NONE):
            self._emit_mxfp8_vec(
                norm_words,
                mxfp8_codes,
                mxfp8_scales_compact,
                mxfp8_scales_swizzled,
                row,
                tid,
                tid,
            )
            self._pad_mxfp8_tail(
                mxfp8_codes,
                mxfp8_scales_swizzled,
                row,
                tid,
                rows,
                mxfp8_pad_rows,
            )

    @cute.jit
    def _emit_mxfp8_vec(
        self,
        norm_words: list,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        row: Int32,
        vec_col: Int32,
        tid: Int32,
    ):
        """Quantize one 8-element BF16 vector (`norm_words` at `vec_col`) to
        MXFP8 in registers (4 consecutive lanes = 32 elements = 1 UE8M0 group)."""
        hidden = self.hidden
        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
        qvals = unpack(norm_words)
        max_abs = fabs_f32(qvals[0])
        for e in cutlass.range_constexpr(1, VEC):
            max_abs = cute.arch.fmax(max_abs, fabs_f32(qvals[e]))
        max_abs = cute.arch.fmax(
            max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
        )
        max_abs = cute.arch.fmax(
            max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
        )
        if cutlass.const_expr(self.quant_mode == QUANT_B12X_SWIZZLED):
            scale_byte = pow2_ceil_ue8m0_b12x(
                max_abs * Float32(1.0 / 448.0), max_abs
            )
            inv_scale = ue8m0_to_inv_scale_b12x(scale_byte)
        else:
            raw = cute.arch.fmax(
                div_rn_f32(max_abs, Float32(448.0)), Float32(1e-30)
            )
            bits = (bits_from_f32(raw) + Uint32(0x007FFFFF)) & Uint32(0x7F800000)
            scale_byte = bits >> Uint32(23)
            inv_scale = div_rn_f32(Float32(1.0), f32_from_bits(bits))
        w0 = cvt_f32x4_to_e4m3x4(
            qvals[0] * inv_scale,
            qvals[1] * inv_scale,
            qvals[2] * inv_scale,
            qvals[3] * inv_scale,
        )
        w1 = cvt_f32x4_to_e4m3x4(
            qvals[4] * inv_scale,
            qvals[5] * inv_scale,
            qvals[6] * inv_scale,
            qvals[7] * inv_scale,
        )
        store_words(
            mxfp8_codes + Int64(row) * hidden + Int64(vec_col) * VEC,
            [w0, w1],
        )
        if tid % 4 == 0:
            group = vec_col // Int32(4)
            if cutlass.const_expr(self.quant_mode == QUANT_HUMMING_COMPACT):
                store_u8(
                    mxfp8_scales_compact + Int64(row) * groups_k + Int64(group),
                    scale_byte,
                )
            swiz_off = _mxfp8_scale_offset_128x4(row, group, k_tiles)
            store_u8(mxfp8_scales_swizzled + Int64(swiz_off), scale_byte)

    @cute.jit
    def _pad_mxfp8_tail(
        self,
        mxfp8_codes: Int64,
        mxfp8_scales_swizzled: Int64,
        row: Int32,
        tid: Int32,
        rows: Int32,
        mxfp8_pad_rows: Int32,
    ):
        """Zero-pad optional OPT16 M16 code tail `[rows, mxfp8_pad_rows)` and
        pad trailing `F8_128x4` swizzled scale rows `[rows, align_up(rows, 128))`
        (`0x7F7F7F7F` for `[rows, mxfp8_pad_rows)` and `0` beyond)."""
        hidden = self.hidden
        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
        if mxfp8_pad_rows > rows:
            vecs_per_row = Int32(hidden // VEC)
            total_pad_vecs = (mxfp8_pad_rows - rows) * vecs_per_row
            vidx = row * Int32(self.threads) + tid
            vstride = rows * Int32(self.threads)
            while vidx < total_pad_vecs:
                p_row = rows + vidx // vecs_per_row
                p_vec = vidx % vecs_per_row
                store_words(
                    mxfp8_codes + Int64(p_row) * hidden + Int64(p_vec) * VEC,
                    [Uint32(0), Uint32(0)],
                )
                vidx = vidx + vstride
        padded_rows = ((rows + Int32(127)) // Int32(128)) * Int32(128)
        pad_words = (padded_rows - rows) * Int32(k_tiles)
        word = row * Int32(self.threads) + tid
        stride_words = rows * Int32(self.threads)
        while word < pad_words:
            pad_row = rows + word // Int32(k_tiles)
            tile_k = word % Int32(k_tiles)
            pad_off = _mxfp8_scale_offset_128x4(
                pad_row, tile_k * Int32(4), k_tiles
            )
            fill_val = Uint32(0)
            if pad_row < mxfp8_pad_rows:
                fill_val = Uint32(0x7F7F7F7F)
            store_u32(mxfp8_scales_swizzled + Int64(pad_off), fill_val)
            word = word + stride_words


class Coefficients:
    """The next pre-, post- and comb mixes; see the module docstring and
    `reference.mhc_coefficients`.

    `streams` is 4 for the residual streams, or 1 when the projection reads
    one hidden-wide row (the first layer's broadcast embedding). With
    `has_post` the streams are the post-mix of `x` and `residual`
    (`PostCollapse`'s output, recomputed); otherwise `residual` itself.
    """

    def __init__(self, hidden: int, streams: int, has_post: bool):
        assert hidden % SLICE == 0 and MIXES % COEF_WARPS == 0
        assert not has_post or streams == HC
        self.hidden = hidden
        self.streams = streams
        self.has_post = has_post
        self.ctas = hidden // SLICE
        self.width = streams * hidden

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        fn: Int64,
        scale: Int64,
        base: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        partials: Int64,
        counters: Int64,
        rows: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            values: cute.struct.MemRange[Uint32, ROW_GROUP * self.streams * SLICE // 2]
            stats: cute.struct.MemRange[Float32, ROW_GROUP * STATS]
            last: cute.struct.MemRange[Int32, 1]

        self.kernel(
            x,
            residual,
            post,
            comb,
            fn,
            scale,
            base,
            post_out,
            comb_out,
            pre_out,
            partials,
            counters,
            rows,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
            Storage,
        ).launch(grid=(self.ctas, 1, 1), block=[COEF_THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        fn: Int64,
        scale: Int64,
        base: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        partials: Int64,
        counters: Int64,
        rows: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        hidden = self.hidden
        streams = self.streams
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        # values[row][stream][w][lane]: columns 4 * lane + 2 w and + 1 of the
        # slice as a BF16 pair (the values are BF16), so that a warp's
        # accesses for one w are consecutive words.
        sValues = storage.values.get_tensor(
            cute.make_layout(ROW_GROUP * streams * SLICE // 2)
        )
        sStats = storage.stats.get_tensor(cute.make_layout(ROW_GROUP * STATS))
        sLast = storage.last.get_tensor(cute.make_layout(1))
        column = cta * SLICE + 4 * lane
        groups = (rows + ROW_GROUP - 1) // ROW_GROUP

        # This warp's three mixes over this lane's four columns of each
        # stream, held in registers for every row.
        mix0 = warp * MIXES_PER_WARP
        weights = cute.make_rmem_tensor(
            cute.make_layout((MIXES_PER_WARP, streams, 4)), Float32
        )
        for m in cutlass.range_constexpr(MIXES_PER_WARP):
            for j in cutlass.range_constexpr(streams):
                quad = load_weights4(
                    fn + ((Int64(mix0 + m) * self.width) + j * hidden + column) * 4
                )
                for e in cutlass.range_constexpr(4):
                    weights[m, j, e] = quad[e]

        for g in cutlass.range(groups, unroll=1):
            # The CTAs start at different groups, so that the last arrivals
            # at the groups, which finish them, fall on different CTAs.
            group = (cta + g) % groups
            first = group * ROW_GROUP
            # The group's streams for this CTA's columns, as BF16 pairs;
            # eight rows at a time, a warp per row and four columns
            # per lane. A row past the batch stages the last row again, so
            # that no branch holds back the loads; its statistics are not
            # stored.
            for it in cutlass.range_constexpr(ROW_GROUP // COEF_WARPS):
                local = it * COEF_WARPS + warp
                self.stage(
                    sValues,
                    x,
                    residual,
                    post,
                    comb,
                    local,
                    cutlass.min(first + local, rows - 1),
                    lane,
                    column,
                )
            cute.arch.barrier()

            # Per-lane dot products and (warp 0) sums of squares of every
            # row, reduced over the warp into partials[group][cta][row][stat].
            acc = cute.make_rmem_tensor(
                cute.make_layout((MIXES_PER_WARP, ROW_GROUP)), Float32
            )
            acc.fill(0.0)
            squares = cute.make_rmem_tensor(cute.make_layout(ROW_GROUP), Float32)
            squares.fill(0.0)
            for local in cutlass.range_constexpr(ROW_GROUP):
                self.accumulate(sValues, weights, acc, squares, local, lane, warp)
            self.publish(
                acc,
                squares,
                partials + (Int64(group) * self.ctas + cta) * (ROW_GROUP * STATS * 4),
                rows - first,
                lane,
                warp,
                mix0,
            )

            # The last CTA to arrive at the group finishes its rows. The
            # barrier orders the CTA's partials before thread 0's release
            # fence and ticket (and frees the values for the next group); in
            # the last CTA, the ticket's acquire and the second barrier order
            # the other CTAs' partials before its reads.
            cute.arch.barrier()
            counter = counters + Int64(group) * 4
            if tid == 0:
                sLast[0] = Int32(0)
                fence_gpu()
                if ticket(counter) == Uint32(self.ctas - 1):
                    sLast[0] = Int32(1)
            cute.arch.barrier()
            if sLast[0] == 1:
                self.finish_group(
                    sStats,
                    partials,
                    counter,
                    tid,
                    group,
                    first,
                    rows,
                    scale,
                    base,
                    post_out,
                    comb_out,
                    pre_out,
                    rms_eps,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                    iterations,
                )

    @cute.jit
    def stage(
        self,
        sValues: cute.Tensor,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        local: Int32,
        row: Int32,
        lane: Int32,
        column: Int32,
    ):
        """One row's four columns per lane of every stream into shared
        memory as BF16 pairs, post-mixed and rounded with `has_post`."""
        words = self.stream_words(x, residual, post, comb, row, column)
        for j in cutlass.range_constexpr(self.streams):
            for w in cutlass.range_constexpr(2):
                sValues[((local * self.streams + j) * 2 + w) * 32 + lane] = words[j][w]

    @cute.jit
    def stream_words(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        row: Int32,
        column: Int32,
    ) -> list:
        """Four columns of every stream of a row as two words of BF16 pairs
        each, post-mixed and rounded with `has_post`."""
        hidden = self.hidden
        streams = self.streams
        words = [
            load_words_nc(
                residual + ((Int64(row) * streams + j) * hidden + column) * 2, 2
            )
            for j in range(streams)
        ]
        if cutlass.const_expr(self.has_post):
            xs = unpack(load_words_nc(x + (Int64(row) * hidden + column) * 2, 2))
            q = load_weights4(post + Int64(row) * (HC * 4))
            c = [
                load_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                for k in range(HC)
            ]
            mixed = []
            for j in cutlass.range_constexpr(HC):
                values = [q[j] * xs[e] for e in range(4)]
                for k in cutlass.range_constexpr(HC):
                    rk = unpack(words[k])
                    ckj = c[k][j]
                    values = [fma(ckj, rk[e], values[e]) for e in range(4)]
                mixed.append(pack(values))
            words = mixed
        return words

    @cute.jit
    def accumulate(
        self,
        sValues: cute.Tensor,
        weights: cute.Tensor,
        acc: cute.Tensor,
        squares: cute.Tensor,
        local: cutlass.Constexpr[int],
        lane: Int32,
        warp: Int32,
    ):
        """This lane's share of row `local`'s dot products (and, in warp
        0, its sum of squares)."""
        streams = self.streams
        v = [
            unpack(
                [sValues[((local * streams + j) * 2 + w) * 32 + lane] for w in range(2)]
            )
            for j in range(streams)
        ]
        for m in cutlass.range_constexpr(MIXES_PER_WARP):
            total = acc[m, local]
            for j in cutlass.range_constexpr(streams):
                for e in cutlass.range_constexpr(4):
                    total = fma(weights[m, j, e], v[j][e], total)
            acc[m, local] = total
        if warp == 0:
            self.accumulate_squares(squares, v, local)

    @cute.jit
    def accumulate_squares(
        self, squares: cute.Tensor, v: list, local: cutlass.Constexpr[int]
    ):
        """Row `local`'s sum of squares over this lane's columns."""
        total = squares[local]
        for j in cutlass.range_constexpr(self.streams):
            for e in cutlass.range_constexpr(4):
                total = fma(v[j][e], v[j][e], total)
        squares[local] = total

    @cute.jit
    def publish(
        self,
        acc: cute.Tensor,
        squares: cute.Tensor,
        address: Int64,
        valid: Int32,
        lane: Int32,
        warp: Int32,
        mix0: Int32,
    ):
        """Warp sums of the group's statistics into its partials at
        `address`, for its first `valid` rows.

        A transposed butterfly: at each of the offsets 1, 2, 4 and 8 a lane
        keeps one half of its values (by its lane bit) and adds its
        partner's copy of that half, so the 48 sums (16 for the squares)
        take 48 shuffles (16) instead of five each. The additions are those
        of `warp_sum`, so the sums are bitwise the same. Lane `l` and
        `l ^ 16` end with the row whose index is the low four bits of
        `l` reversed."""
        row = (
            ((lane & 1) << 3)
            | ((lane & 2) << 1)
            | ((lane & 4) >> 1)
            | ((lane & 8) >> 3)
        )
        transpose_sum(acc, MIXES_PER_WARP * ROW_GROUP, lane)
        if lane < 16 and row < valid:
            for m in cutlass.range_constexpr(MIXES_PER_WARP):
                store_f32(address + (row * STATS + mix0 + m) * 4, acc[m])
        if warp == 0:
            transpose_sum(squares, ROW_GROUP, lane)
            if lane < 16 and row < valid:
                store_f32(address + (row * STATS + MIXES) * 4, squares[0])

    @cute.jit
    def finish_group(
        self,
        sStats: cute.Tensor,
        partials: Int64,
        counter: Int64,
        tid: Int32,
        group: Int32,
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
        """In the row group's last CTA: reset its counter, sum every row's
        partials in CTA order and compute its mixes."""
        if tid == 0:
            store_u32(counter, Uint32(0))
        for it in cutlass.range_constexpr(
            (ROW_GROUP * STATS + COEF_THREADS - 1) // COEF_THREADS
        ):
            if it * COEF_THREADS + tid < ROW_GROUP * STATS:
                self.gather(
                    sStats, partials, it * COEF_THREADS + tid, group, first, rows
                )
        cute.arch.barrier()
        self.finish(
            sStats,
            tid % 32,
            tid // 32,
            first,
            rows,
            scale,
            base,
            post_out,
            comb_out,
            pre_out,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
        )

    @cute.jit
    def gather(
        self,
        sStats: cute.Tensor,
        partials: Int64,
        pair: Int32,
        group: Int32,
        first: Int32,
        rows: Int32,
    ):
        """Statistic `pair % STATS` of row `pair // STATS`, summed over
        the CTAs in order (zero for a row past the batch)."""
        local = pair // STATS
        address = (
            partials
            + (Int64(group) * self.ctas * ROW_GROUP + local) * (STATS * 4)
            + (pair % STATS) * 4
        )
        if first + local < rows:
            sStats[pair] = self.sum_partials(address)
        else:
            sStats[pair] = Float32(0.0)

    @cute.jit
    def sum_partials(self, address: Int64) -> Float32:
        """The sum, in CTA order, of one statistic's partials."""
        return _sum_strided_partials(address, self.ctas, ROW_GROUP * STATS * 4)

    @cute.jit
    def finish(
        self,
        sStats: cute.Tensor,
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
        """Mixes of two rows per warp, a 16-lane group per row."""
        _finish_row_group(
            sStats,
            Int32(self.width),
            lane,
            warp,
            first,
            rows,
            scale,
            base,
            post_out,
            comb_out,
            pre_out,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
        )


class StatsFinish:
    """Reduce split-K mHC projection partials (`[n_splits, rows, 24]` and
    `[n_splits, rows]`) and compute post-, comb- and pre-mixes (16 rows per
    CTA, no `MAX_ROWS` cap)."""

    @cute.jit
    def __call__(
        self,
        mixes: Int64,
        sqrsum: Int64,
        scale: Int64,
        base: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        rows: Int32,
        n_splits: Int32,
        rms_numel: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            stats: cute.struct.MemRange[Float32, ROW_GROUP * STATS]

        groups = (rows + ROW_GROUP - 1) // ROW_GROUP
        self.kernel(
            mixes,
            sqrsum,
            scale,
            base,
            post_out,
            comb_out,
            pre_out,
            rows,
            n_splits,
            rms_numel,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
            Storage,
        ).launch(
            grid=(groups, 1, 1),
            block=[COEF_THREADS, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        mixes: Int64,
        sqrsum: Int64,
        scale: Int64,
        base: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        rows: Int32,
        n_splits: Int32,
        rms_numel: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        Storage: cutlass.Constexpr,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        group, _, _ = cute.arch.block_idx()
        first = group * ROW_GROUP
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sStats = storage.stats.get_tensor(cute.make_layout(ROW_GROUP * STATS))

        mix_stride = Int64(rows) * (MIXES * 4)
        local0 = tid // MIXES
        mix0 = tid % MIXES
        if first + local0 < rows:
            acc = Float32(0.0)
            addr = mixes + (Int64(first + local0) * MIXES + mix0) * 4
            for s in cutlass.range(n_splits, unroll=1):
                acc = acc + load_f32(addr + Int64(s) * mix_stride)
            sStats[local0 * STATS + mix0] = acc
        else:
            sStats[local0 * STATS + mix0] = Float32(0.0)

        tail_mixes = ROW_GROUP * MIXES - COEF_THREADS
        if tid < tail_mixes:
            idx1 = COEF_THREADS + tid
            local1 = idx1 // MIXES
            mix1 = idx1 % MIXES
            if first + local1 < rows:
                acc = Float32(0.0)
                addr = mixes + (Int64(first + local1) * MIXES + mix1) * 4
                for s in cutlass.range(n_splits, unroll=1):
                    acc = acc + load_f32(addr + Int64(s) * mix_stride)
                sStats[local1 * STATS + mix1] = acc
            else:
                sStats[local1 * STATS + mix1] = Float32(0.0)
        elif tid < tail_mixes + ROW_GROUP:
            local_sq = tid - tail_mixes
            if first + local_sq < rows:
                acc = Float32(0.0)
                addr = sqrsum + Int64(first + local_sq) * 4
                sq_stride = Int64(rows) * 4
                for s in cutlass.range(n_splits, unroll=1):
                    acc = acc + load_f32(addr + Int64(s) * sq_stride)
                sStats[local_sq * STATS + MIXES] = acc
            else:
                sStats[local_sq * STATS + MIXES] = Float32(0.0)

        cute.arch.barrier()
        _finish_row_group(
            sStats,
            rms_numel,
            tid % 32,
            tid // 32,
            first,
            rows,
            scale,
            base,
            post_out,
            comb_out,
            pre_out,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
        )


class CoefficientsMma(Coefficients):
    """`Coefficients` of the four residual streams with the projection on
    tensor cores, in `hidden / slice_cols` CTAs; see the module docstring.

    A CTA owns `slice_cols` (64 or 128) hidden columns of the four streams, a
    projection width of `4 * slice_cols`, which its eight warps split into a
    stream's half (`slice_cols / 2` columns) each. A warp loads its 24 x
    `warp_k` slice of the FP32 projection with coalesced 128-bit `v4.f32`
    loads while staging the first row group, splits it once into two packed
    BF16 terms, `hi = bf16(w)` and `lo = bf16(w - hi)`, transposes them into
    `mma.sync` fragment order through warp-private swizzled shared memory, and
    reuses those packed registers across every row group. For each group of 16
    rows the CTA stages the post-mixed streams in shared memory, each warp
    multiplies them by both terms (m16n8k16, FP32 accumulation) and sums the
    squares of its fragments, and the warps' partials are added in warp order
    into the CTA's partials, which the group's last CTA finishes as
    `Coefficients` does.
    """

    def __init__(self, hidden: int, has_post: bool, slice_cols: int = MMA_SLICE):
        super().__init__(hidden, HC, has_post)
        assert slice_cols in (64, MMA_SLICE)
        assert hidden % slice_cols == 0
        self.slice_cols = slice_cols
        self.ctas = hidden // slice_cols
        self.warp_k = HC * slice_cols // COEF_WARPS
        self.word_cols = self.warp_k // 2
        self.k_tiles = self.warp_k // 16
        self.quads = slice_cols // 4 // MMA_ROW_THREADS
        self.row_words = HC * slice_cols // 2 + 4
        # Coalesced 128-bit weight load geometry: `quads_per_row` lanes span
        # one mix row's `warp_k` floats, so one warp loads `rows_per_load` full
        # rows per `ld.global.nc.v4.f32` instruction.
        self.quads_per_row = self.warp_k // 4
        self.rows_per_load = 32 // self.quads_per_row
        self.loads_per_nt = 8 // self.rows_per_load
        # Per-warp swizzled weight transpose buffer (hi + lo for one 8-row tile),
        # aliased with the 8-warp reduction scratch (`sWarpStats`) and kept
        # separate from `sValues` to avoid an extra barrier per row group.
        self.weight_tile_words = 2 * 8 * self.word_cols
        self.scratch_words = max(
            COEF_WARPS * ROW_GROUP * STATS, COEF_WARPS * self.weight_tile_words
        )

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        fn: Int64,
        scale: Int64,
        base: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        partials: Int64,
        counters: Int64,
        rows: Int32,
        m_tiles: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            values: cute.struct.Align[  # type: ignore[type-arg,valid-type]
                cute.struct.MemRange[Uint32, ROW_GROUP * self.row_words],  # type: ignore[name-defined,valid-type]
                16,  # type: ignore[valid-type]
            ]
            scratch: cute.struct.MemRange[Uint32, self.scratch_words]  # type: ignore[name-defined]
            stats: cute.struct.MemRange[Float32, ROW_GROUP * STATS]
            last: cute.struct.MemRange[Int32, 1]

        self.kernel(
            x,
            residual,
            post,
            comb,
            fn,
            scale,
            base,
            post_out,
            comb_out,
            pre_out,
            partials,
            counters,
            rows,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
            Storage,
        ).launch(
            grid=(self.ctas, m_tiles, 1), block=[COEF_THREADS, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        fn: Int64,
        scale: Int64,
        base: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        partials: Int64,
        counters: Int64,
        rows: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, m_tile, _ = cute.arch.block_idx()
        _, m_tiles, _ = cute.arch.grid_dim()
        warp = tid // 32
        lane = tid % 32
        # The fragment coordinates: rows g and g + 8, word t of a k-tile.
        g = lane // 4
        t = lane % 4
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        # values[row][word]: the group's streams of this CTA's columns as
        # BF16 pairs, word = stream * (slice_cols / 2) + column / 2.
        # scratch holds warp-private swizzled weight tiles during the prologue,
        # then warp_stats[warp][row][stat] in the group loop (disjoint from
        # values, so no barrier is needed between MMA and warp-stat stores).
        sValues = storage.values.get_tensor(
            cute.make_layout(ROW_GROUP * self.row_words)
        )
        sWeights = storage.scratch.get_tensor(  # type: ignore[attr-defined]
            cute.make_layout(self.scratch_words)
        )
        sWarpStats = cute.make_tensor(
            cute.recast_ptr(sWeights.iterator, dtype=Float32),
            cute.make_layout(COEF_WARPS * ROW_GROUP * STATS),
        )
        sStats = storage.stats.get_tensor(cute.make_layout(ROW_GROUP * STATS))
        sLast = storage.last.get_tensor(cute.make_layout(1))
        groups = (rows + ROW_GROUP - 1) // ROW_GROUP
        g_start = (m_tile * groups) // m_tiles
        g_end = ((m_tile + 1) * groups) // m_tiles
        my_groups = g_end - g_start

        # Load this warp's projection slice with coalesced 128-bit v4.f32 loads,
        # stage this tile's first row group while the loads are in flight, split
        # into hi/lo BF16 terms, and transpose into mma.sync B-fragment
        # registers via sWeights.
        stream = warp // 2
        half = warp % 2
        r_sub = lane // self.quads_per_row
        c_quad = lane % self.quads_per_row
        k_base = (
            stream * self.hidden
            + cta * self.slice_cols
            + half * self.warp_k
            + 4 * c_quad
        )
        weight_warp_base = warp * self.weight_tile_words
        lo_offset = 8 * self.word_cols
        w_hi = cute.make_rmem_tensor(
            cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
        )
        w_lo = cute.make_rmem_tensor(
            cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
        )
        local = tid // MMA_ROW_THREADS

        if cutlass.const_expr(self.k_tiles <= 2):
            # 64-col slice: all 24 mixes fit in 6 coalesced v4.f32 loads (24
            # FP32 regs), issued before group-0 staging for full overlap.
            weights = cute.make_rmem_tensor(
                cute.make_layout((MMA_N_TILES, self.loads_per_nt, 4)), Float32
            )
            for nt in cutlass.range_constexpr(MMA_N_TILES):
                for p in cutlass.range_constexpr(self.loads_per_nt):
                    mix = nt * 8 + p * self.rows_per_load + r_sub
                    quad = issue_weights4(fn + (Int64(mix) * self.width + k_base) * 4)
                    for e in cutlass.range_constexpr(4):
                        weights[nt, p, e] = quad[e]
            self.stage_group(
                sValues,
                x,
                residual,
                post,
                comb,
                cta,
                g_start + cta % my_groups,
                rows,
                tid,
                local,
            )
            for nt in cutlass.range_constexpr(MMA_N_TILES):
                if cutlass.const_expr(nt > 0):
                    cute.arch.sync_warp()
                for p in cutlass.range_constexpr(self.loads_per_nt):
                    row = p * self.rows_per_load + r_sub
                    for e in cutlass.range_constexpr(2):
                        w0 = weights[nt, p, 2 * e]
                        w1 = weights[nt, p, 2 * e + 1]
                        hi_word = pack_bf16x2(w0, w1)
                        lo_word = pack_bf16x2(
                            w0 - bf16_low(hi_word), w1 - bf16_high(hi_word)
                        )
                        slot = row * self.word_cols + _weight_swizzle_col(
                            row, 2 * c_quad + e, self.word_cols
                        )
                        sWeights[weight_warp_base + slot] = hi_word
                        sWeights[weight_warp_base + lo_offset + slot] = lo_word
                cute.arch.sync_warp()
                for kt in cutlass.range_constexpr(self.k_tiles):
                    for w in cutlass.range_constexpr(2):
                        slot = g * self.word_cols + _weight_swizzle_col(
                            g, kt * 8 + w * 4 + t, self.word_cols
                        )
                        w_hi[kt, nt, w] = sWeights[weight_warp_base + slot]
                        w_lo[kt, nt, w] = sWeights[weight_warp_base + lo_offset + slot]
        else:
            # 128-col slice: pipeline one 8-row N-tile at a time (16 FP32 regs
            # per tile) to keep peak registers low while overlapping tile 0
            # with group-0 staging and tile nt + 1 with tile nt.
            cur_w = cute.make_rmem_tensor(
                cute.make_layout((self.loads_per_nt, 4)), Float32
            )
            nxt_w = cute.make_rmem_tensor(
                cute.make_layout((self.loads_per_nt, 4)), Float32
            )
            for p in cutlass.range_constexpr(self.loads_per_nt):
                mix = p * self.rows_per_load + r_sub
                quad = issue_weights4(fn + (Int64(mix) * self.width + k_base) * 4)
                for e in cutlass.range_constexpr(4):
                    cur_w[p, e] = quad[e]
            self.stage_group(
                sValues,
                x,
                residual,
                post,
                comb,
                cta,
                g_start + cta % my_groups,
                rows,
                tid,
                local,
            )
            for nt in cutlass.range_constexpr(MMA_N_TILES):
                if cutlass.const_expr(nt + 1 < MMA_N_TILES):
                    for p in cutlass.range_constexpr(self.loads_per_nt):
                        mix = (nt + 1) * 8 + p * self.rows_per_load + r_sub
                        quad = issue_weights4(
                            fn + (Int64(mix) * self.width + k_base) * 4
                        )
                        for e in cutlass.range_constexpr(4):
                            nxt_w[p, e] = quad[e]
                if cutlass.const_expr(nt > 0):
                    cute.arch.sync_warp()
                for p in cutlass.range_constexpr(self.loads_per_nt):
                    row = p * self.rows_per_load + r_sub
                    for e in cutlass.range_constexpr(2):
                        w0 = cur_w[p, 2 * e]
                        w1 = cur_w[p, 2 * e + 1]
                        hi_word = pack_bf16x2(w0, w1)
                        lo_word = pack_bf16x2(
                            w0 - bf16_low(hi_word), w1 - bf16_high(hi_word)
                        )
                        slot = row * self.word_cols + _weight_swizzle_col(
                            row, 2 * c_quad + e, self.word_cols
                        )
                        sWeights[weight_warp_base + slot] = hi_word
                        sWeights[weight_warp_base + lo_offset + slot] = lo_word
                cute.arch.sync_warp()
                for kt in cutlass.range_constexpr(self.k_tiles):
                    for w in cutlass.range_constexpr(2):
                        slot = g * self.word_cols + _weight_swizzle_col(
                            g, kt * 8 + w * 4 + t, self.word_cols
                        )
                        w_hi[kt, nt, w] = sWeights[weight_warp_base + slot]
                        w_lo[kt, nt, w] = sWeights[weight_warp_base + lo_offset + slot]
                if cutlass.const_expr(nt + 1 < MMA_N_TILES):
                    for p in cutlass.range_constexpr(self.loads_per_nt):
                        for e in cutlass.range_constexpr(4):
                            cur_w[p, e] = nxt_w[p, e]
        cute.arch.barrier()

        # The words of this warp's A fragments in a staged row.
        a0 = (
            g * self.row_words
            + stream * (self.slice_cols // 2)
            + half * self.word_cols
            + t
        )

        for i in cutlass.range(my_groups, unroll=1):
            # The CTAs start at different groups within their row-tile, so that
            # the last arrivals at the groups, which finish them, fall on
            # different CTAs.
            group = g_start + (cta + i) % my_groups
            first = group * ROW_GROUP
            if i > 0:
                self.stage_group(
                    sValues,
                    x,
                    residual,
                    post,
                    comb,
                    cta,
                    group,
                    rows,
                    tid,
                    local,
                )
                cute.arch.barrier()

            # acc[nt][term] += A x term, and the squares of rows g, g + 8.
            acc = cute.make_rmem_tensor(cute.make_layout((MMA_N_TILES, 2, 4)), Float32)
            acc.fill(0.0)
            squares = cute.make_rmem_tensor(cute.make_layout(2), Float32)
            squares.fill(0.0)
            for kt in cutlass.range_constexpr(self.k_tiles):
                a = [
                    sValues[a0 + r * 8 * self.row_words + kt * 8 + w * 4]
                    for w in range(2)
                    for r in range(2)
                ]
                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    hi = [w_hi[kt, nt, w] for w in range(2)]
                    lo = [w_lo[kt, nt, w] for w in range(2)]
                    for term, b in ((0, hi), (1, lo)):
                        c = mma_bf16([acc[nt, term, e] for e in range(4)], a, b)
                        for e in cutlass.range_constexpr(4):
                            acc[nt, term, e] = c[e]
                # a[0], a[2] are row g; a[1], a[3] row g + 8.
                for r in cutlass.range_constexpr(2):
                    for v in unpack([a[r], a[r + 2]]):
                        squares[r] = fma(v, v, squares[r])

            # The warps' partials, then their sums in warp order into
            # partials[group][cta][row][stat]. sWarpStats is disjoint from
            # sValues, so warps publish immediately without an extra barrier.
            for nt in cutlass.range_constexpr(MMA_N_TILES):
                for e in cutlass.range_constexpr(4):
                    sWarpStats[
                        (warp * ROW_GROUP + g + 8 * (e // 2)) * STATS
                        + nt * 8
                        + 2 * t
                        + e % 2
                    ] = acc[nt, 0, e] + acc[nt, 1, e]
            for r in cutlass.range_constexpr(2):
                total = warp_sum(squares[r], 4)
                if t == 0:
                    sWarpStats[(warp * ROW_GROUP + g + 8 * r) * STATS + MIXES] = total
            cute.arch.barrier()
            address = partials + (Int64(group) * self.ctas + cta) * (
                ROW_GROUP * STATS * 4
            )
            for it in cutlass.range_constexpr(
                (ROW_GROUP * STATS + COEF_THREADS - 1) // COEF_THREADS
            ):
                stat = it * COEF_THREADS + tid
                if stat < ROW_GROUP * STATS and stat // STATS < rows - first:
                    total = sWarpStats[stat]
                    for w in cutlass.range_constexpr(1, COEF_WARPS):
                        total = total + sWarpStats[w * ROW_GROUP * STATS + stat]
                    store_f32(address + stat * 4, total)

            # The last CTA to arrive at the group finishes its rows, as in
            # Coefficients; the barrier also frees sWarpStats for the next
            # group.
            cute.arch.barrier()
            counter = counters + Int64(group) * 4
            if tid == 0:
                sLast[0] = Int32(0)
                fence_gpu()
                if ticket(counter) == Uint32(self.ctas - 1):
                    sLast[0] = Int32(1)
            cute.arch.barrier()
            if sLast[0] == 1:
                self.finish_group(
                    sStats,
                    partials,
                    counter,
                    tid,
                    group,
                    first,
                    rows,
                    scale,
                    base,
                    post_out,
                    comb_out,
                    pre_out,
                    rms_eps,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                    iterations,
                )

    @cute.jit
    def stream_words8(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        row: Int32,
        column: Int32,
    ) -> list:
        """Eight columns of every stream of a row as four words (128-bit
        coalesced loads), post-mixed and rounded with `has_post`."""
        hidden = self.hidden
        words = [
            load_words_nc(residual + ((Int64(row) * HC + j) * hidden + column) * 2, 4)
            for j in range(HC)
        ]
        if cutlass.const_expr(self.has_post):
            xs = unpack(load_words_nc(x + (Int64(row) * hidden + column) * 2, 4))
            q = load_weights4(post + Int64(row) * (HC * 4))
            c = [
                load_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                for k in range(HC)
            ]
            mixed = []
            for j in cutlass.range_constexpr(HC):
                values = [q[j] * xs[e] for e in range(VEC)]
                for k in cutlass.range_constexpr(HC):
                    rk = unpack(words[k])
                    ckj = c[k][j]
                    values = [fma(ckj, rk[e], values[e]) for e in range(VEC)]
                mixed.append(pack(values))
            words = mixed
        return words

    @cute.jit
    def stage_group(
        self,
        sValues: cute.Tensor,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        cta: Int32,
        group: Int32,
        rows: Int32,
        tid: Int32,
        local: Int32,
    ):
        """Stage a row group into shared memory using 128-bit coalesced loads
        where register pressure permits (`slice_cols == 128` or 64-col
        `has_post=False`), else 64-bit read-only loads."""
        first = group * ROW_GROUP
        row = cutlass.min(first + local, rows - 1)
        if cutlass.const_expr(self.slice_cols == MMA_SLICE):
            vec = tid % MMA_ROW_THREADS
            words = self.stream_words8(
                x, residual, post, comb, row, cta * self.slice_cols + VEC * vec
            )
            for j in cutlass.range_constexpr(HC):
                for w in cutlass.range_constexpr(4):
                    sValues[
                        local * self.row_words
                        + j * (self.slice_cols // 2)
                        + 4 * vec
                        + w
                    ] = words[j][w]
        elif cutlass.const_expr(not self.has_post):
            # 64-col slice without post-mix: 8 threads/row x 2 stream-halves,
            # each issuing two coalesced 128-bit loads (128B/cache-line).
            s_half = (tid // 8) % 2
            vec = tid % 8
            col = cta * self.slice_cols + VEC * vec
            for sj in cutlass.range_constexpr(2):
                j = s_half * 2 + sj
                words = load_words_nc(
                    residual + ((Int64(row) * HC + j) * self.hidden + col) * 2, 4
                )
                for w in cutlass.range_constexpr(4):
                    sValues[
                        local * self.row_words
                        + j * (self.slice_cols // 2)
                        + 4 * vec
                        + w
                    ] = words[w]
        else:
            for q in cutlass.range_constexpr(self.quads):
                quad = tid % MMA_ROW_THREADS + q * MMA_ROW_THREADS
                words = self.stream_words(
                    x, residual, post, comb, row, cta * self.slice_cols + 4 * quad
                )
                for j in cutlass.range_constexpr(HC):
                    for w in cutlass.range_constexpr(2):
                        sValues[
                            local * self.row_words
                            + j * (self.slice_cols // 2)
                            + 2 * quad
                            + w
                        ] = words[j][w]


def _fake_stream():
    """A placeholder stream for compilation."""
    return make_fake_stream()


@cache
def _post_collapse_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    write_aux: bool,
    vecs_per_thread: int = 1,
    quant_mode: int = QUANT_NONE,
    min_blocks: int | None = None,
):
    """`PostCollapse` compiled for a device and variant."""
    resolved_min_blocks = (
        _d138_post_collapse_min_blocks(
            vecs_per_thread, hidden // (vecs_per_thread * VEC), quant_mode
        )
        if min_blocks is None
        else min_blocks
    )
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostCollapse(
                hidden,
                has_post,
                write_aux,
                vecs_per_thread=vecs_per_thread,
                quant_mode=quant_mode,
                min_blocks=resolved_min_blocks,
            ),
            *(Int64(0),) * 5,
            Int32(4),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            _fake_stream(),
        )


@cache
def _coefficients_kernel(device_index: int, hidden: int, streams: int, has_post: bool):
    """`Coefficients` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            Coefficients(hidden, streams, has_post),
            *(Int64(0),) * 12,
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


@cache
def _coefficients_mma_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    slice_cols: int = MMA_SLICE,
):
    """`CoefficientsMma` compiled for a device, variant and slice width."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CoefficientsMma(hidden, has_post, slice_cols=slice_cols),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


@cache
def _stats_finish_kernel(device_index: int):
    """`StatsFinish` compiled once per device (runtime `rows`, `n_splits`,
    `rms_numel`)."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            StatsFinish(),
            *(Int64(0),) * 7,
            Int32(1),
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


def _address(tensor: torch.Tensor | None) -> Int64:
    """A tensor's device address as a kernel argument (0 for None)."""
    return Int64(0 if tensor is None else tensor.data_ptr())


@cache
def _counters(device_index: int) -> torch.Tensor:
    """The per-device ticket counters of `Coefficients`, zeroed once."""
    return torch.zeros(
        MAX_ROW_GROUPS, dtype=torch.int32, device=torch.device("cuda", device_index)
    )


@cache
def _select_first_stream(device_index: int) -> torch.Tensor:
    """The pre-mix `(1, 0, 0, 0)` that selects stream zero, for every row."""
    pre = torch.zeros(
        HC, dtype=torch.float32, device=torch.device("cuda", device_index)
    )
    pre[0] = 1.0
    return pre


@cache
def _sm_count(device_index: int) -> int:
    """Streaming multiprocessor count on `device_index`."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _mma_slice(device_index: int, hidden: int) -> int:
    """Hidden columns per CTA for `CoefficientsMma`.

    High-SM SM12x GPUs (such as RTX PRO 6000 with 188 SMs and RTX PRO 6000D
    with 156 SMs) use 64-column slices (80 CTAs at hidden=5120) when
    `hidden // 64 + SM12X_SIDE_OVERLAP_ROWS <= sm_count`, keeping headroom
    beside a 48-row `PostCollapse` while halving per-CTA work and registers.
    SM80 (108 SMs) and smaller SM12x GPUs keep 128-column slices (40 CTAs).
    """
    if (
        hidden % MMA_SLICE_SM12X == 0
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and (hidden // MMA_SLICE_SM12X) + SM12X_SIDE_OVERLAP_ROWS
        <= _sm_count(device_index)
    ):
        return MMA_SLICE_SM12X
    return MMA_SLICE


def _mma_m_tiles(device_index: int, hidden: int, slice_cols: int, groups: int) -> int:
    """Row-group parallelism (`grid.y`) for `CoefficientsMma`.

    On SM12x, spreads `groups` across enough row-tiles to reach up to
    `MMA_SM12X_CTAS_PER_SM * sm_count` CTAs (capped at `MMA_SM12X_MAX_M_TILES`
    for `groups <= MMA_SM12X_LARGE_GROUPS`, expanding to
    `MMA_SM12X_LARGE_MAX_M_TILES` above when `slice_cols >= 128` keeps total
    CTAs within 2/SM) and trims redundant tiles that would not reduce the
    maximum groups per CTA. SM80 keeps `m_tiles = 1`.
    """
    if (
        groups <= 1
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        return 1
    k_ctas = hidden // slice_cols
    max_tiles = (
        MMA_SM12X_LARGE_MAX_M_TILES
        if groups > MMA_SM12X_LARGE_GROUPS and slice_cols >= 128
        else MMA_SM12X_MAX_M_TILES
    )
    target = min(
        max_tiles,
        max(1, (MMA_SM12X_CTAS_PER_SM * _sm_count(device_index)) // k_ctas),
    )
    max_per_tile = (groups + target - 1) // target
    return (groups + max_per_tile - 1) // max_per_tile


def _uses_mma(streams: int, hidden: int) -> bool:
    """Whether `CoefficientsMma` projects these streams: the four residual
    streams in 64- or 128-column slices, on SM80 and SM12x. One hidden-wide row
    (the first layer's broadcast embedding) and SM90 project on CUDA cores:
    on H100 at TP8 with five draft tokens the tensor-core kernel made the
    decode step 1.7% slower at 6 rows and 0.5-0.7% faster at 24 and 48."""
    return (
        streams == HC
        and hidden % MMA_SLICE == 0
        and (
            is_ampere()
            or (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
            )
        )
    )


def supports_post_collapse(hidden: int, hc_mult: int) -> bool:
    """Whether `PostCollapse` takes rows of `(hc_mult, hidden)` (any count)."""
    return hc_mult == HC and hidden % (VEC * 32) == 0 and hidden // VEC <= 1024


def supports(rows: int, hidden: int, hc_mult: int) -> bool:
    """Whether these kernels take a boundary of `rows` rows."""
    return (
        0 < rows <= MAX_ROWS
        and hidden % SLICE == 0
        and supports_post_collapse(hidden, hc_mult)
    )


def prepare(device_index: int, hidden: int) -> None:
    """Allocate the ticket counters and the stream-zero pre-mix, and compile
    every kernel variant the model uses, before any CUDA-graph capture."""
    _counters(device_index)
    _select_first_stream(device_index)
    for has_post, write_aux in ((True, False), (True, True), (False, False)):
        _post_collapse_kernel(device_index, hidden, has_post, write_aux)
    for has_post in (True, False):
        if _uses_mma(HC, hidden):
            _coefficients_mma_kernel(
                device_index, hidden, has_post, _mma_slice(device_index, hidden)
            )
        else:
            _coefficients_kernel(device_index, hidden, HC, has_post)
    _coefficients_kernel(device_index, hidden, 1, False)
    if current_platform.is_cuda() and current_platform.is_device_capability_family(120):
        for has_post, write_aux in ((True, False), (True, True), (False, False)):
            _post_collapse_kernel(
                device_index, hidden, has_post, write_aux, vecs_per_thread=2
            )
        if envs.VLLM_DSV41_MHC_FUSE_MXFP8:
            for has_post, write_aux, qmode in (
                (True, False, QUANT_B12X_SWIZZLED),
                (True, True, QUANT_B12X_SWIZZLED),
                (False, False, QUANT_B12X_SWIZZLED),
                (True, False, QUANT_HUMMING_COMPACT),
            ):
                _post_collapse_kernel(
                    device_index,
                    hidden,
                    has_post,
                    write_aux,
                    quant_mode=qmode,
                )
                if _d18_flag("VLLM_D18_PREFILL_MHC_MXFP8") or _d18_flag(
                    "VLLM_D18_DECODE_MHC_V2_MXFP8", default_inherit_master=False
                ):
                    _post_collapse_kernel(
                        device_index,
                        hidden,
                        has_post,
                        write_aux,
                        vecs_per_thread=2,
                        quant_mode=qmode,
                    )
        _stats_finish_kernel(device_index)


def mhc_stats_finish(
    mixes: torch.Tensor,
    sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    rms_numel: int,
    *,
    post: torch.Tensor | None = None,
    comb: torch.Tensor | None = None,
    pre: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce `[n_splits, rows, 24]` projection partials and `[n_splits, rows]`
    sums of squares into `(post, comb, pre)` mixes (`[rows, 4]`,
    `[rows, 4, 4]`, `[rows, 4]`, FP32)."""
    n_splits, rows, mix_dim = mixes.shape
    assert mix_dim == MIXES and mixes.dtype == torch.float32 and mixes.is_contiguous()
    assert sqrsum.shape == (n_splits, rows) and sqrsum.dtype == torch.float32
    assert sqrsum.is_contiguous()
    assert hc_scale.is_contiguous() and hc_base.is_contiguous()
    device = mixes.device
    if post is None:
        post = torch.empty((rows, HC), dtype=torch.float32, device=device)
    else:
        assert (
            post.shape == (rows, HC)
            and post.dtype == torch.float32
            and post.device == device
            and post.is_contiguous()
        )
    if comb is None:
        comb = torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
    else:
        assert (
            comb.shape == (rows, HC, HC)
            and comb.dtype == torch.float32
            and comb.device == device
            and comb.is_contiguous()
        )
    if pre is None:
        pre = torch.empty((rows, HC), dtype=torch.float32, device=device)
    else:
        assert (
            pre.shape == (rows, HC)
            and pre.dtype == torch.float32
            and pre.device == device
            and pre.is_contiguous()
        )
    if rows == 0:
        return post, comb, pre
    _stats_finish_kernel(device.index)(
        Int64(mixes.data_ptr()),
        Int64(sqrsum.data_ptr()),
        Int64(hc_scale.data_ptr()),
        Int64(hc_base.data_ptr()),
        Int64(post.data_ptr()),
        Int64(comb.data_ptr()),
        Int64(pre.data_ptr()),
        Int32(rows),
        Int32(n_splits),
        Int32(rms_numel),
        Float32(rms_eps),
        Float32(hc_pre_eps),
        Float32(hc_sinkhorn_eps),
        Float32(hc_post_mult_value),
        Int32(sinkhorn_repeat),
        current_cu_stream(),
    )
    return post, comb, pre


def mhc_post_collapse(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    post_mix: torch.Tensor | None,
    comb_mix: torch.Tensor | None,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    write_aux: bool = False,
    *,
    vecs_per_thread: int | None = None,
    residual_out: torch.Tensor | None = None,
    layer_input: torch.Tensor | None = None,
    aux: torch.Tensor | None = None,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None = None,
    mxfp8_codes_out: torch.Tensor | None = None,
    mxfp8_scales_compact_out: torch.Tensor | None = None,
    mxfp8_scales_swizzled_out: torch.Tensor | None = None,
    mxfp8_pad_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`reference.mhc_post_collapse` on the GPU.

    With `x` the streams are first post-mixed (`post_mix` `[rows, 4]`,
    `comb_mix` `[rows, 4, 4]`); `pre_mix` None selects stream zero.
    Returns the streams (new, or `residual` itself without `x`), the
    normalized layer input and the stream mean (empty without
    `write_aux`).
    """
    rows, hc, hidden = residual.shape
    assert hc == HC and residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    device = residual.device
    has_post = x is not None
    out = residual
    if x is not None:
        assert post_mix is not None and comb_mix is not None
        assert x.shape == (rows, hidden) and x.dtype == torch.bfloat16
        assert (
            x.is_contiguous() and post_mix.is_contiguous() and comb_mix.is_contiguous()
        )
        assert post_mix.dtype == comb_mix.dtype == torch.float32
        if residual_out is None:
            out = torch.empty_like(residual)
        else:
            assert (
                residual_out.shape == residual.shape
                and residual_out.dtype == torch.bfloat16
                and residual_out.device == device
                and residual_out.is_contiguous()
            )
            out = residual_out
    if pre_mix is None:
        pre, pre_stride = _select_first_stream(device.index), 0
    else:
        assert pre_mix.shape == (rows, HC) and pre_mix.dtype == torch.float32
        assert pre_mix.is_contiguous()
        pre, pre_stride = pre_mix, HC
    if layer_input is None:
        layer_input = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    else:
        assert (
            layer_input.shape == (rows, hidden)
            and layer_input.dtype == torch.bfloat16
            and layer_input.device == device
            and layer_input.is_contiguous()
        )
    if aux is None:
        aux = torch.empty(
            (rows if write_aux else 0, hidden), dtype=torch.bfloat16, device=device
        )
    else:
        assert (
            aux.shape == (rows if write_aux else 0, hidden)
            and aux.dtype == torch.bfloat16
            and aux.device == device
            and aux.is_contiguous()
        )
    if vecs_per_thread is None:
        use_v2_sm120 = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and hidden % (2 * VEC * 32) == 0
            and rows >= _d18_q0_v2_min_rows()
            and (
                (mxfp8_mode == QUANT_NONE and _d18_flag("VLLM_D18_MHC_Q0_V2_MB2"))
                or (
                    mxfp8_mode != QUANT_NONE
                    and _d18_flag(
                        "VLLM_D18_DECODE_MHC_V2_MXFP8", default_inherit_master=False
                    )
                )
            )
        )
        vecs_per_thread = 2 if use_v2_sm120 else 1
    mxfp8_codes: torch.Tensor | None = None
    mxfp8_scales_compact: torch.Tensor | None = None
    mxfp8_scales_swizzled: torch.Tensor | None = None
    resolved_pad_rows = rows
    if mxfp8_mode != QUANT_NONE:
        assert vecs_per_thread in (1, 2) and hidden % 128 == 0
        resolved_pad_rows = max(rows, int(mxfp8_pad_rows))
        if mxfp8_codes_out is None:
            mxfp8_codes = torch.empty(
                (resolved_pad_rows, hidden), dtype=torch.float8_e4m3fn, device=device
            )
        else:
            assert (
                mxfp8_codes_out.ndim == 2
                and mxfp8_codes_out.shape[0] >= resolved_pad_rows
                and mxfp8_codes_out.shape[1] == hidden
                and mxfp8_codes_out.dtype == torch.float8_e4m3fn
                and mxfp8_codes_out.device == device
                and mxfp8_codes_out.is_contiguous()
            )
            mxfp8_codes = mxfp8_codes_out
        if mxfp8_mode == QUANT_HUMMING_COMPACT:
            if mxfp8_scales_compact_out is None:
                mxfp8_scales_compact = torch.empty(
                    (rows, hidden // 32), dtype=torch.uint8, device=device
                )
            else:
                assert (
                    mxfp8_scales_compact_out.shape == (rows, hidden // 32)
                    and mxfp8_scales_compact_out.dtype == torch.uint8
                    and mxfp8_scales_compact_out.device == device
                    and mxfp8_scales_compact_out.is_contiguous()
                )
                mxfp8_scales_compact = mxfp8_scales_compact_out
        req_swiz_bytes = _mxfp8_scale_bytes(rows, hidden) if rows > 0 else 0
        if mxfp8_scales_swizzled_out is None:
            mxfp8_scales_swizzled = torch.empty(
                (req_swiz_bytes,), dtype=torch.uint8, device=device
            )
        else:
            assert (
                mxfp8_scales_swizzled_out.ndim == 1
                and mxfp8_scales_swizzled_out.numel() >= req_swiz_bytes
                and mxfp8_scales_swizzled_out.dtype == torch.uint8
                and mxfp8_scales_swizzled_out.device == device
                and mxfp8_scales_swizzled_out.is_contiguous()
            )
            mxfp8_scales_swizzled = mxfp8_scales_swizzled_out
        if mxfp8_out is not None:
            mxfp8_out.append(
                (
                    mxfp8_codes[:rows],
                    mxfp8_scales_compact,
                    mxfp8_scales_swizzled,
                )
            )
    if rows == 0:
        return out, layer_input, aux
    _post_collapse_kernel(
        device.index, hidden, has_post, write_aux, vecs_per_thread, mxfp8_mode
    )(
        _address(x),
        Int64(residual.data_ptr()),
        _address(post_mix),
        _address(comb_mix),
        Int64(pre.data_ptr()),
        Int32(pre_stride),
        Int64(norm_weight.data_ptr()),
        Int64(out.data_ptr()),
        Int64(layer_input.data_ptr()),
        Int64(aux.data_ptr()),
        _address(mxfp8_codes),
        _address(mxfp8_scales_compact),
        _address(mxfp8_scales_swizzled),
        Int32(rows),
        Int32(resolved_pad_rows),
        Float32(norm_eps),
        current_cu_stream(),
    )
    return out, layer_input, aux


def mhc_coefficients(
    x: torch.Tensor | None,
    residual: torch.Tensor,
    post_mix: torch.Tensor | None,
    comb_mix: torch.Tensor | None,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    stream: torch.cuda.Stream | None = None,
    max_m_tiles: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    partials: torch.Tensor | None = None,
    wait_event: torch.cuda.Event | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`reference.mhc_coefficients` on the GPU: the post-, comb- and
    pre-mix `[rows, 4]`, `[rows, 4, 4]`, `[rows, 4]` (FP32).

    `residual` is `[rows, 4, hidden]` or, for a projection of one
    hidden-wide row, `[rows, hidden]`; with `x` the streams are first
    post-mixed as in `mhc_post_collapse`. With `stream` the kernel runs
    there after the work queued so far on the current stream (or after
    `wait_event` when supplied); the outputs are allocated on the current
    stream, which must wait for `stream` before reading them.
    """
    rows = residual.shape[0]
    hidden = residual.shape[-1]
    streams = residual.shape[1] if residual.dim() == 3 else 1
    width = streams * hidden
    device = residual.device
    has_post = x is not None
    assert residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert fn.shape == (MIXES, width) and fn.dtype == torch.float32
    assert fn.is_contiguous()
    assert hc_scale.is_contiguous() and hc_base.is_contiguous()
    if x is not None:
        assert post_mix is not None and comb_mix is not None
        assert x.shape == (rows, hidden) and x.is_contiguous()
        assert post_mix.is_contiguous() and comb_mix.is_contiguous()
    if out is None:
        post = torch.empty((rows, HC), dtype=torch.float32, device=device)
        comb = torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
        pre = torch.empty((rows, HC), dtype=torch.float32, device=device)
    else:
        post, comb, pre = out
        assert (
            post.shape == (rows, HC)
            and comb.shape == (rows, HC, HC)
            and pre.shape == (rows, HC)
            and post.dtype == comb.dtype == pre.dtype == torch.float32
            and post.device == comb.device == pre.device == device
            and post.is_contiguous()
            and comb.is_contiguous()
            and pre.is_contiguous()
        )
    if rows == 0:
        return post, comb, pre
    assert rows <= MAX_ROWS
    groups = (rows + ROW_GROUP - 1) // ROW_GROUP
    mma = _uses_mma(streams, hidden)
    slice_cols = _mma_slice(device.index, hidden) if mma else SLICE
    ctas = hidden // slice_cols
    if partials is None:
        partials = torch.empty(
            (groups, ctas, ROW_GROUP, STATS), dtype=torch.float32, device=device
        )
    else:
        assert (
            partials.shape == (groups, ctas, ROW_GROUP, STATS)
            and partials.dtype == torch.float32
            and partials.device == device
            and partials.is_contiguous()
        )
    cu_stream = current_cu_stream()
    if stream is not None:
        if wait_event is not None:
            stream.wait_event(wait_event)
        else:
            stream.wait_stream(torch.cuda.current_stream())
        cu_stream = cuda.CUstream(stream.cuda_stream)
        # The caching allocator must not hand these to the current stream
        # before the side stream is done with them.
        for tensor in (x, residual, post_mix, comb_mix, partials):
            if tensor is not None:
                tensor.record_stream(stream)
    if mma:
        m_tiles = _mma_m_tiles(device.index, hidden, slice_cols, groups)
        if stream is not None:
            side_cap = (
                max_m_tiles
                if max_m_tiles is not None
                else envs.VLLM_DSV41_MHC_SIDE_MAX_M_TILES
            )
            if side_cap > 0 and m_tiles > side_cap:
                max_per_tile = (groups + side_cap - 1) // side_cap
                m_tiles = (groups + max_per_tile - 1) // max_per_tile
        _coefficients_mma_kernel(device.index, hidden, has_post, slice_cols)(
            _address(x),
            Int64(residual.data_ptr()),
            _address(post_mix),
            _address(comb_mix),
            Int64(fn.data_ptr()),
            Int64(hc_scale.data_ptr()),
            Int64(hc_base.data_ptr()),
            Int64(post.data_ptr()),
            Int64(comb.data_ptr()),
            Int64(pre.data_ptr()),
            Int64(partials.data_ptr()),
            Int64(_counters(device.index).data_ptr()),
            Int32(rows),
            Int32(m_tiles),
            Float32(rms_eps),
            Float32(hc_pre_eps),
            Float32(hc_sinkhorn_eps),
            Float32(hc_post_mult_value),
            Int32(sinkhorn_repeat),
            cu_stream,
        )
    else:
        _coefficients_kernel(device.index, hidden, streams, has_post)(
            _address(x),
            Int64(residual.data_ptr()),
            _address(post_mix),
            _address(comb_mix),
            Int64(fn.data_ptr()),
            Int64(hc_scale.data_ptr()),
            Int64(hc_base.data_ptr()),
            Int64(post.data_ptr()),
            Int64(comb.data_ptr()),
            Int64(pre.data_ptr()),
            Int64(partials.data_ptr()),
            Int64(_counters(device.index).data_ptr()),
            Int32(rows),
            Float32(rms_eps),
            Float32(hc_pre_eps),
            Float32(hc_sinkhorn_eps),
            Float32(hc_post_mult_value),
            Int32(sinkhorn_repeat),
            cu_stream,
        )
    return post, comb, pre


def mhc_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    capture_aux: bool = False,
    *,
    stream: torch.cuda.Stream | None = None,
    defer_coefficients_out: (
        list[Callable[[torch.cuda.Event | None], None]] | None
    ) = None,
    inplace_residual: bool = False,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """A boundary between sublayers: `mhc_post_collapse` and
    `mhc_coefficients` of the sublayer output `x`.

    Returns, as the stock fused post + pre op does, the new streams, the
    post-, comb-mix `[rows, 4, 1]`, `[rows, 4, 4]`, the layer input, the
    next pre-mix and the stream mean (empty without `capture_aux`). With
    `stream` the coefficients run there, concurrently with whatever follows
    `PostCollapse`; join `stream` before reading them.
    """
    rows = x.shape[0]
    x = x.contiguous()
    post_mix = post_mix.reshape(rows, HC).contiguous()
    if stream is None or envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST:
        # Run PostCollapse first on the caller stream (uncontended, preserving
        # PDL), then let mhc_coefficients(has_post=False) read the L2-hot
        # post-mixed `streams` without recomputing the 4x4 post-mix.
        use_inplace = (
            inplace_residual
            and envs.VLLM_DSV41_MHC_INPLACE_RESIDUAL
            and not torch.compiler.is_compiling()
        )
        streams, layer_input, aux = mhc_post_collapse(
            x,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            norm_eps,
            capture_aux,
            residual_out=residual if use_inplace else None,
            mxfp8_mode=mxfp8_mode,
            mxfp8_out=mxfp8_out,
        )
        if stream is not None and defer_coefficients_out is not None and rows > 0:
            hidden = streams.shape[-1]
            device = streams.device
            post = torch.empty((rows, HC), dtype=torch.float32, device=device)
            comb = torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
            pre = torch.empty((rows, HC), dtype=torch.float32, device=device)
            groups = (rows + ROW_GROUP - 1) // ROW_GROUP
            mma = _uses_mma(HC, hidden)
            slice_cols = _mma_slice(device.index, hidden) if mma else SLICE
            ctas = hidden // slice_cols
            partials = torch.empty(
                (groups, ctas, ROW_GROUP, STATS), dtype=torch.float32, device=device
            )
            launched = [False]

            def _launch_deferred(wait_event: torch.cuda.Event | None = None) -> None:
                if launched[0]:
                    return
                launched[0] = True
                mhc_coefficients(
                    None,
                    streams,
                    None,
                    None,
                    fn,
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                    stream=stream,
                    out=(post, comb, pre),
                    partials=partials,
                    wait_event=wait_event,
                )

            defer_coefficients_out.append(_launch_deferred)
            return streams, post.unsqueeze(-1), comb, layer_input, pre, aux
        post, comb, pre = mhc_coefficients(
            None,
            streams,
            None,
            None,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            stream=stream,
        )
        return streams, post.unsqueeze(-1), comb, layer_input, pre, aux
    # Legacy order (VLLM_DSV41_MHC_ASYNC_POST_FIRST=0): queue coefficients
    # before PostCollapse so the side stream waits only for sublayer output.
    post, comb, pre = mhc_coefficients(
        x,
        residual,
        post_mix,
        comb_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        stream=stream,
    )
    streams, layer_input, aux = mhc_post_collapse(
        x,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        capture_aux,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=mxfp8_out,
    )
    return streams, post.unsqueeze(-1), comb, layer_input, pre, aux


def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
    x: torch.Tensor | None,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    stream: torch.cuda.Stream | None = None,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A boundary without a sublayer output to add: the coefficients of
    `residual` (or of the one-row projection input `x`) and its collapse
    with `pre_mix` (stream zero when None), as the stock delayed mHC pre
    op returns them: post-, comb-mix, layer input and next pre-mix."""
    if stream is not None and envs.VLLM_DSV41_MHC_ASYNC_POST_FIRST:
        _, layer_input, _ = mhc_post_collapse(
            None,
            residual,
            None,
            None,
            pre_mix,
            norm_weight,
            norm_eps,
            mxfp8_mode=mxfp8_mode,
            mxfp8_out=mxfp8_out,
        )
        post, comb, pre = mhc_coefficients(
            None,
            residual if x is None else x,
            None,
            None,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            stream=stream,
        )
        return post.unsqueeze(-1), comb, layer_input, pre
    post, comb, pre = mhc_coefficients(
        None,
        residual if x is None else x,
        None,
        None,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        stream=stream,
    )
    _, layer_input, _ = mhc_post_collapse(
        None,
        residual,
        None,
        None,
        pre_mix,
        norm_weight,
        norm_eps,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=mxfp8_out,
    )
    return post.unsqueeze(-1), comb, layer_input, pre
