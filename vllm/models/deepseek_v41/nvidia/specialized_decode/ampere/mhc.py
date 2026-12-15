# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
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

import ctypes
import os
import threading
import weakref
from collections.abc import Callable
from functools import cache
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64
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
def issue_words_cs(address: Int64, count: int, *, loc=None, ip=None) -> list:
    """`count` (2 or 4) consecutive 32-bit words with cache-streaming
    (evict-first) hint, pinned where written (`has_side_effects=True`) so
    LLVM/ptxas cannot hoist above `barrier()` or `griddepcontrol_wait()`."""
    registers = ", ".join(f"${i}" for i in range(count))
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * count),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"ld.global.cs.v{count}.u32 {{{registers}}}, [${count}];",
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
def store_words_cs(address: Int64, words: list, *, loc=None, ip=None) -> None:
    """Store 2 or 4 consecutive 32-bit words with cache-streaming (evict-first) hint."""
    count = len(words)
    registers = ", ".join(f"${i + 1}" for i in range(count))
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            *(Uint32(word).ir_value(loc=loc, ip=ip) for word in words),
        ],
        f"st.global.cs.v{count}.u32 [$0], {{{registers}}};",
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
def load_f32_cg(address: Int64, *, loc=None, ip=None) -> Float32:
    """One L2-coherent FP32 global load (bypasses L1 after cross-CTA atomics)."""
    return Float32(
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


@dsl_user_op
def store_f32_cg(address: Int64, value: Float32, *, loc=None, ip=None) -> None:
    """One L2-coherent FP32 global store (for self-resetting atomic accumulators)."""
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.f32 [$0], $1;",
        "l,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def red_add_f32(address: Int64, value: Float32, *, loc=None, ip=None) -> None:
    """Non-returning L2 hardware FP32 atomic reduction (GPU scope, relaxed)."""
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.f32 [$0], $1;",
        "l,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def store_u32_cg(address: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    """One L2-coherent 32-bit global store (for self-resetting ticket counters)."""
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.u32 [$0], $1;",
        "l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def pack_u32x2_u64(lo: Uint32, hi: Uint32, *, loc=None, ip=None) -> Uint64:
    """Pack two 32-bit words into one 64-bit register (`mov.b64`)."""
    return Uint64(
        _asm(
            T.i64(),
            [
                Uint32(lo).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
            ],
            "mov.b64 $0, {$1, $2};",
            "=l,r,r",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def unpack_u64_u32x2(pair: Uint64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """Unpack one 64-bit register into two 32-bit words (`mov.b64`)."""
    out = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint64(pair).ir_value(loc=loc, ip=ip)],
        "mov.b64 {$0, $1}, $2;",
        "=r,=r,l",
        False,
        loc,
        ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip)),
    )


@cute.jit
def pack_f32x2_u64(lo: Float32, hi: Float32) -> Uint64:
    """Pack two FP32 values into one 64-bit word for guaranteed `STS.64`."""
    return pack_u32x2_u64(bits_from_f32(lo), bits_from_f32(hi))


@cute.jit
def unpack_u64_f32x2(pair: Uint64) -> tuple[Float32, Float32]:
    """Unpack one 64-bit word (from guaranteed `LDS.64`) into two FP32 values."""
    w0, w1 = unpack_u64_u32x2(pair)
    return f32_from_bits(w0), f32_from_bits(w1)


@dsl_user_op
def shfl_idx_u32(
    value: Uint32, source_lane: Int32, *, loc=None, ip=None
) -> Uint32:
    """Full-warp indexed shuffle (`shfl.sync.idx.b32`)."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Uint32(value).ir_value(loc=loc, ip=ip),
                Int32(source_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            True,
            loc,
            ip,
        )
    )


@cute.jit
def shfl_idx_f32(value: Float32, source_lane: Int32) -> Float32:
    """Full-warp indexed shuffle of an FP32 value."""
    return f32_from_bits(shfl_idx_u32(bits_from_f32(value), source_lane))


@dsl_user_op
def selp_even_u32(
    even_val: Uint32, odd_val: Uint32, selector: Int32, *, loc=None, ip=None
) -> Uint32:
    """Branchless select: `even_val` if `(selector & 1) == 0`, else `odd_val`."""
    return Uint32(
        _asm(
            T.i32(),
            [
                Uint32(even_val).ir_value(loc=loc, ip=ip),
                Uint32(odd_val).ir_value(loc=loc, ip=ip),
                Int32(selector).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .pred p;\n"
            ".reg .u32 m;\n"
            "and.b32 m, $3, 1;\n"
            "setp.eq.u32 p, m, 0;\n"
            "selp.u32 $0, $1, $2, p;\n"
            "}",
            "=r,r,r,r",
            False,
            loc,
            ip,
        )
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


class PostCollapseV2Prefetch:
    """D21 SM120 PostCollapse (`vecs_per_thread=2`, `min_blocks=2`, `REG:78`, `LOCAL:0`).

    Issues both chunk-0 and chunk-1 residual + x loads before chunk-0 post-mix
    and global stores (overlapping GDDR7/L2 latency of chunk 1 with chunk 0
    compute/stores and guaranteeing race-free in-place `residual_out=residual`),
    achieves 2 CTAs/SM with zero spills for all `quant_mode in (0, 1, 2)`, and
    prefetches both norm-weight chunks before the RMSNorm epilogue loop.
    """

    def __init__(
        self,
        hidden: int,
        quant_mode: int = QUANT_NONE,
        min_blocks: int = 2,
        write_aux: bool = False,
        write_residual: bool = True,
    ):
        assert quant_mode in (QUANT_NONE, QUANT_B12X_SWIZZLED, QUANT_HUMMING_COMPACT)
        assert hidden % (2 * VEC * 32) == 0
        self.hidden = hidden
        self.threads = hidden // (2 * VEC)
        self.warps = self.threads // 32
        self.quant_mode = quant_mode
        self.min_blocks = min_blocks
        self.write_aux = write_aux
        self.write_residual = write_residual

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
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        hidden = self.hidden
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))

        p = load_weights4(pre + Int64(row) * Int64(pre_stride) * 4)
        q = load_weights4(post + Int64(row) * (HC * 4))
        c = [
            load_weights4(comb + (Int64(row) * HC + k) * (HC * 4)) for k in range(HC)
        ]

        col0 = Int64(tid) * (VEC * 2)
        col1 = Int64(tid + Int32(self.threads)) * (VEC * 2)
        row_res = Int64(row) * (HC * hidden * 2)
        s0 = row_res + col0
        s1 = row_res + col1

        words0 = [load_words_nc(residual + s0 + j * hidden * 2, 4) for j in range(HC)]
        cute.arch.griddepcontrol_wait()
        xs0_w = issue_words_nc(x + Int64(row) * (hidden * 2) + col0, 4)
        words1 = [issue_words_nc(residual + s1 + j * hidden * 2, 4) for j in range(HC)]
        xs1_w = issue_words_nc(x + Int64(row) * (hidden * 2) + col1, 4)

        squares = Float32(0.0)
        collapsed_chunks = []
        for chunk in cutlass.range_constexpr(2):
            col_bytes = col0 if chunk == 0 else col1
            streams = s0 if chunk == 0 else s1
            words = words0 if chunk == 0 else words1
            xs = unpack(xs0_w if chunk == 0 else xs1_w)
            collapsed = [Float32(0.0)] * VEC
            means = [Float32(0.0)] * VEC
            for j in cutlass.range_constexpr(HC):
                values = [q[j] * xs[e] for e in range(VEC)]
                for k in cutlass.range_constexpr(HC):
                    rk = unpack(words[k])
                    ckj = c[k][j]
                    values = [fma(ckj, rk[e], values[e]) for e in range(VEC)]
                out_words, stream_vals = rounded(values)
                if cutlass.const_expr(self.write_residual):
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
                store_words(aux + Int64(row) * (hidden * 2) + col_bytes, pack(means))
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

        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
        w0_raw = load_words_nc(weight + col0, 4)
        w1_raw = load_words_nc(weight + col1, 4)

        for chunk in cutlass.range_constexpr(2):
            vec_col = tid + Int32(chunk * self.threads)
            col_bytes = col0 if chunk == 0 else col1
            w = unpack(w0_raw if chunk == 0 else w1_raw)
            c_vals = unpack(collapsed_chunks[chunk])
            normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
            norm_words = pack(normed)
            store_words(
                layer_input + Int64(row) * (hidden * 2) + col_bytes, norm_words
            )
            if cutlass.const_expr(self.quant_mode != QUANT_NONE):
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
                    bits = (bits_from_f32(raw) + Uint32(0x007FFFFF)) & Uint32(
                        0x7F800000
                    )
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
                    mxfp8_codes + Int64(row) * hidden + Int64(vec_col) * VEC, [w0, w1]
                )
                if tid % 4 == 0:
                    group = vec_col // Int32(4)
                    if cutlass.const_expr(self.quant_mode == QUANT_HUMMING_COMPACT):
                        store_u8(
                            mxfp8_scales_compact
                            + Int64(row) * groups_k
                            + Int64(group),
                            scale_byte,
                        )
                    swiz_off = _mxfp8_scale_offset_128x4(row, group, k_tiles)
                    store_u8(mxfp8_scales_swizzled + Int64(swiz_off), scale_byte)

        if cutlass.const_expr(self.quant_mode != QUANT_NONE):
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


class PostOnlyV2Prefetch:
    """D24 SM120 standalone mHC post-mix (`vecs_per_thread=2`, `min_blocks=2`,
    zero shared memory, optional fused stream-mean `write_aux`).

    Mirrors the post-mix prologue of `PostCollapseV2Prefetch` so Engram
    layers, Target final `_collapse`, Boundary Encoder L19->L20, DSpark final
    layer, and `mhc_shifted_post_pre` stream fallback run on CuTe DSL instead
    of TileLang `mhc_post_tilelang`. Issuing both chunk-0 and chunk-1 loads
    before any global stores keeps in-place `residual_out=residual` race-free.
    """

    def __init__(
        self,
        hidden: int,
        min_blocks: int = 2,
        write_aux: bool = False,
    ):
        assert hidden % (2 * VEC * 32) == 0
        self.hidden = hidden
        self.threads = hidden // (2 * VEC)
        self.min_blocks = min_blocks
        self.write_aux = write_aux

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        residual_out: Int64,
        aux: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            residual,
            post,
            comb,
            residual_out,
            aux,
            rows,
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
        residual_out: Int64,
        aux: Int64,
        rows: Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        hidden = self.hidden

        q = load_weights4(post + Int64(row) * (HC * 4))
        c = [
            load_weights4(comb + (Int64(row) * HC + k) * (HC * 4)) for k in range(HC)
        ]

        col0 = Int64(tid) * (VEC * 2)
        col1 = Int64(tid + Int32(self.threads)) * (VEC * 2)
        row_res = Int64(row) * (HC * hidden * 2)
        s0 = row_res + col0
        s1 = row_res + col1

        words0 = [load_words_nc(residual + s0 + j * hidden * 2, 4) for j in range(HC)]
        cute.arch.griddepcontrol_wait()
        xs0_w = issue_words_nc(x + Int64(row) * (hidden * 2) + col0, 4)
        words1 = [issue_words_nc(residual + s1 + j * hidden * 2, 4) for j in range(HC)]
        xs1_w = issue_words_nc(x + Int64(row) * (hidden * 2) + col1, 4)

        for chunk in cutlass.range_constexpr(2):
            col_bytes = col0 if chunk == 0 else col1
            streams = s0 if chunk == 0 else s1
            words = words0 if chunk == 0 else words1
            xs = unpack(xs0_w if chunk == 0 else xs1_w)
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
            if cutlass.const_expr(self.write_aux):
                means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                store_words(aux + Int64(row) * (hidden * 2) + col_bytes, pack(means))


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
        if cutlass.const_expr(getattr(self, "use_pdl", False)):
            words = [
                issue_words_nc(
                    residual + ((Int64(row) * streams + j) * hidden + column) * 2, 2
                )
                for j in range(streams)
            ]
        else:
            words = [
                load_words_nc(
                    residual + ((Int64(row) * streams + j) * hidden + column) * 2, 2
                )
                for j in range(streams)
            ]
        if cutlass.const_expr(self.has_post):
            if cutlass.const_expr(getattr(self, "use_pdl", False)):
                xs = unpack(
                    issue_words_nc(x + (Int64(row) * hidden + column) * 2, 2)
                )
                q = issue_weights4(post + Int64(row) * (HC * 4))
                c = [
                    issue_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                    for k in range(HC)
                ]
            else:
                xs = unpack(
                    load_words_nc(x + (Int64(row) * hidden + column) * 2, 2)
                )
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


class StatsFinishV2:
    """D21 Zero-SMEM, Zero-Barrier StatsFinish (`row_group=4`, `REG:38`,
    `SHARED:0`, `LOCAL:0`).

    Each 16-lane half-warp directly reduces one row across `n_splits` (4x
    unrolled tree sum) and runs Sinkhorn in registers. Warp-level shuffles and
    votes execute convergently across all 32 lanes (even on odd `rows`), while
    global loads and stores are predicated on `row < rows`.
    """

    def __init__(self, row_group: int = 4, min_blocks: int = 8):
        assert row_group in (4, 8)
        self.row_group = row_group
        self.threads = row_group * 16
        self.min_blocks = min_blocks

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
        groups = (rows + Int32(self.row_group - 1)) // Int32(self.row_group)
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
        ).launch(
            grid=(groups, 1, 1),
            block=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks,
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
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        group, _, _ = cute.arch.block_idx()
        local_row = tid // 16
        e = tid % 16
        row = group * Int32(self.row_group) + local_row
        half_base = (tid % 32) - e

        sc_pre = load_f32(scale)
        sc_post = load_f32(scale + 4)
        sc_comb = load_f32(scale + 8)
        b_comb = load_f32(base + Int64(2 * HC + e) * 4)
        b_pp = load_f32(base + Int64(e) * 4) if e < Int32(2 * HC) else Float32(0.0)

        cute.arch.griddepcontrol_wait()

        acc_comb = Float32(0.0)
        acc_pp = Float32(0.0)
        acc_sq = Float32(0.0)

        if row < rows:
            mix_stride = Int64(rows) * (MIXES * 4)
            sq_stride = Int64(rows) * 4
            row_mix_base = mixes + Int64(row) * (MIXES * 4)
            comb_addr = row_mix_base + Int64(2 * HC + e) * 4
            pp_addr = row_mix_base + Int64(e) * 4
            sq_addr = sqrsum + Int64(row) * 4

            s = Int32(0)
            while s + Int32(3) < n_splits:
                off0 = Int64(s) * mix_stride
                off1 = off0 + mix_stride
                off2 = off1 + mix_stride
                off3 = off2 + mix_stride
                c0 = load_f32(comb_addr + off0)
                c1 = load_f32(comb_addr + off1)
                c2 = load_f32(comb_addr + off2)
                c3 = load_f32(comb_addr + off3)
                acc_comb = acc_comb + (c0 + c1) + (c2 + c3)
                if e < Int32(2 * HC):
                    p0 = load_f32(pp_addr + off0)
                    p1 = load_f32(pp_addr + off1)
                    p2 = load_f32(pp_addr + off2)
                    p3 = load_f32(pp_addr + off3)
                    acc_pp = acc_pp + (p0 + p1) + (p2 + p3)
                elif e == Int32(2 * HC):
                    sq0_off = Int64(s) * sq_stride
                    q0 = load_f32(sq_addr + sq0_off)
                    q1 = load_f32(sq_addr + sq0_off + sq_stride)
                    q2 = load_f32(sq_addr + sq0_off + sq_stride * 2)
                    q3 = load_f32(sq_addr + sq0_off + sq_stride * 3)
                    acc_sq = acc_sq + (q0 + q1) + (q2 + q3)
                s = s + Int32(4)
            while s < n_splits:
                off = Int64(s) * mix_stride
                acc_comb = acc_comb + load_f32(comb_addr + off)
                if e < Int32(2 * HC):
                    acc_pp = acc_pp + load_f32(pp_addr + off)
                elif e == Int32(2 * HC):
                    acc_sq = acc_sq + load_f32(sq_addr + Int64(s) * sq_stride)
                s = s + Int32(1)

        total_sq = shfl_idx_f32(acc_sq, half_base + Int32(2 * HC))
        inv_rms = cute.math.rsqrt(total_sq / Float32(rms_numel) + rms_eps)

        if row < rows:
            if e < Int32(HC):
                pre_logit = fma(acc_pp * inv_rms, sc_pre, b_pp)
                store_f32(
                    pre_out + (Int64(row) * HC + e) * 4, sigmoid(pre_logit) + pre_eps
                )
            elif e < Int32(2 * HC):
                post_logit = fma(acc_pp * inv_rms, sc_post, b_pp)
                store_f32(
                    post_out + (Int64(row) * HC + (e - Int32(HC))) * 4,
                    sigmoid(post_logit) * post_mult,
                )

        val = fma(acc_comb * inv_rms, sc_comb, b_comb)
        top = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1))
        top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, offset=2))
        val = cute.math.exp(val - top, fastmath=False)
        val = val * rcp(warp_sum(val, 4)) + sinkhorn_eps
        val = val * rcp(column_sum(val) + sinkhorn_eps)
        repeats = (iterations - 1) * Int32(
            cute.arch.vote_any_sync(inv_rms >= Float32(0.0))
        )
        for _ in cutlass.range(repeats, unroll=1):
            val = val * rcp(warp_sum(val, 4) + sinkhorn_eps)
            val = val * rcp(column_sum(val) + sinkhorn_eps)
        if row < rows:
            store_f32(comb_out + (Int64(row) * HC * HC + e) * 4, val)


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
        if cutlass.const_expr(getattr(self, "use_pdl", False)):
            words = [
                issue_words_nc(
                    residual + ((Int64(row) * HC + j) * hidden + column) * 2, 4
                )
                for j in range(HC)
            ]
        else:
            words = [
                load_words_nc(
                    residual + ((Int64(row) * HC + j) * hidden + column) * 2, 4
                )
                for j in range(HC)
            ]
        if cutlass.const_expr(self.has_post):
            if cutlass.const_expr(getattr(self, "use_pdl", False)):
                xs = unpack(
                    issue_words_nc(x + (Int64(row) * hidden + column) * 2, 4)
                )
                q = issue_weights4(post + Int64(row) * (HC * 4))
                c = [
                    issue_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                    for k in range(HC)
                ]
            else:
                xs = unpack(
                    load_words_nc(x + (Int64(row) * hidden + column) * 2, 4)
                )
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
                if cutlass.const_expr(getattr(self, "use_pdl", False)):
                    words = issue_words_nc(
                        residual + ((Int64(row) * HC + j) * self.hidden + col) * 2, 4
                    )
                else:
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



class CoefficientsMmaAtomic(CoefficientsMma):
    """SM120 low-latency `CoefficientsMma` using L2 hardware FP32 reduction
    (`red.relaxed.gpu.global.add.f32`) into a self-resetting 102.4 KB L2-hot
    accumulator (`[MAX_ROW_GROUPS, 16, 25]`).

    Eliminates both the `O(k_ctas)` strided partials gather in `finish_group`
    (dropping 80 strided L2 loads per group to 2 coalesced loads + zero-reset)
    and per-launch `partials` allocations, unlocking `slice_cols` in
    `(32, 64, 128)` with 4+ CTAs/SM occupancy and 1-burst weight loads.
    """

    def __init__(self, hidden: int, has_post: bool, slice_cols: int = 64):
        Coefficients.__init__(self, hidden, HC, has_post)
        assert slice_cols in (32, 64, MMA_SLICE)
        assert hidden % slice_cols == 0
        self.slice_cols = slice_cols
        self.ctas = hidden // slice_cols
        self.warp_k = HC * slice_cols // COEF_WARPS
        self.word_cols = self.warp_k // 2
        self.k_tiles = self.warp_k // 16
        self.quads = max(1, slice_cols // 4 // MMA_ROW_THREADS)
        self.row_words = HC * slice_cols // 2 + 4
        self.quads_per_row = self.warp_k // 4
        self.rows_per_load = 32 // self.quads_per_row
        self.loads_per_nt = 8 // self.rows_per_load
        self.weight_tile_words = 2 * 8 * self.word_cols
        self.scratch_words = max(
            COEF_WARPS * ROW_GROUP * STATS, COEF_WARPS * self.weight_tile_words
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
        accum: Int64,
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
        g = lane // 4
        t = lane % 4
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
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

        a0 = (
            g * self.row_words
            + stream * (self.slice_cols // 2)
            + half * self.word_cols
            + t
        )

        for i in cutlass.range(my_groups, unroll=1):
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
                for r in cutlass.range_constexpr(2):
                    for v in unpack([a[r], a[r + 2]]):
                        squares[r] = fma(v, v, squares[r])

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

            accum_group = accum + Int64(group) * (ROW_GROUP * STATS * 4)
            for it in cutlass.range_constexpr(
                (ROW_GROUP * STATS + COEF_THREADS - 1) // COEF_THREADS
            ):
                stat = it * COEF_THREADS + tid
                if stat < ROW_GROUP * STATS and stat // STATS < rows - first:
                    total = sWarpStats[stat]
                    for w in cutlass.range_constexpr(1, COEF_WARPS):
                        total = total + sWarpStats[w * ROW_GROUP * STATS + stat]
                    red_add_f32(accum_group + stat * 4, total)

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
                    accum,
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
        """Stage a row group into shared memory; adds 128-bit 1-load/thread
        vectorized staging for `slice_cols == 32` without `super()`."""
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
        elif cutlass.const_expr(self.slice_cols == 32):
            row_tid = tid % MMA_ROW_THREADS
            if cutlass.const_expr(not self.has_post):
                # 32-col slice without post-mix: 16 threads/row = 4 streams x
                # 4 128-bit vectors -> exactly ONE coalesced v4.u32 per thread.
                j = row_tid // 4
                vec = row_tid % 4
                col = cta * self.slice_cols + VEC * vec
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
                if row_tid < 8:
                    words = self.stream_words(
                        x, residual, post, comb, row, cta * self.slice_cols + 4 * row_tid
                    )
                    for j in cutlass.range_constexpr(HC):
                        for w in cutlass.range_constexpr(2):
                            sValues[
                                local * self.row_words
                                + j * (self.slice_cols // 2)
                                + 2 * row_tid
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
                if cutlass.const_expr(getattr(self, "use_pdl", False)):
                    words = issue_words_nc(
                        residual + ((Int64(row) * HC + j) * self.hidden + col) * 2, 4
                    )
                else:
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

    @cute.jit
    def finish_group(
        self,
        sStats: cute.Tensor,
        accum: Int64,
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
        """Last CTA reads L2-reduced group stats in 2 coalesced loads/thread,
        self-resets `accum[group]` and `counter`, and runs Sinkhorn."""
        if tid == 0:
            store_u32(counter, Uint32(0))
        accum_group = accum + Int64(group) * (ROW_GROUP * STATS * 4)
        for it in cutlass.range_constexpr(
            (ROW_GROUP * STATS + COEF_THREADS - 1) // COEF_THREADS
        ):
            stat = it * COEF_THREADS + tid
            if stat < ROW_GROUP * STATS:
                if stat // STATS < rows - first:
                    addr = accum_group + stat * 4
                    sStats[stat] = load_f32_cg(addr)
                    store_f32_cg(addr, Float32(0.0))
                else:
                    sStats[stat] = Float32(0.0)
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



# Phase 2 accumulator layout per row group (`512` FP32 = `2048` B, 128B aligned):
#   [0..255]:   comb[16, 16]      (nt=1 writes cols 0..7, nt=2 writes cols 8..15)
#   [256..383]: pre_post[16, 8]   (nt=0 writes pre[0..3], post[0..3])
#   [384..399]: sq[16]            (row sum of squares)
#   [400..511]: padding to 2048 B (128B cache-line isolated across groups)
P2_ACCUM_GROUP_FLOATS = 512
P2_ACCUM_PREPOST_OFFSET = 256
P2_ACCUM_SQ_OFFSET = 384
P2_COUNTER_STRIDE_I32 = 32  # 128 B cache-line isolated ticket counter per group
P2_WARP_MIX_PAIRS = MMA_N_TILES * ROW_GROUP * 4  # 3 * 16 * 4 = 192 u64 pairs/warp
P2_S256_PIPE_STAGES = 3


class CoefficientsMmaP2(CoefficientsMma):
    """SM120 Phase 2 `mhcCoefficientsMma` (Win 2A Zero-BC + Win 2B Pre-Packed `fn`).

    Eliminates every microarchitectural bottleneck seen in Phase 1 NCU:
    1. **0 `BC_ST` / 0 `BC_LD`**: Replaces stride-25 `sWarpStats` (`96 BC_ST/CTA/group`,
       `30,720-46,080` total) with 16B-aligned `Uint64` `sWarpMixes[warp, nt, row, pair]`
       using guaranteed `STS.64` (6 stores/warp, 0 BC) and `LDS.64` (8 loads/thread, 0 BC),
       and eliminates `sStats` + its barrier (`8 BC_LD/group`) via register-direct
       `finish_group_direct`.
    2. **Zero `sWeights` SMEM & Zero `__syncwarp()`**:
       - `prepacked=False` (Win 2A): 1-burst `ld.global.nc.v4.f32` per `(kt, nt)` with
         in-register FP32->BF16 `(hi, lo)` split + 4-lane `shfl.sync.idx.b32`.
       - `prepacked=True` (Win 2B): reads lazily pre-packed static `fn`
         `[ctas, 8, k_tiles, 3, 32, 4]` directly into MMA B-fragment registers via
         100% coalesced 512B/warp `ld.global.nc.v4.u32` (0 ALU split, 0 shuffles,
         exact same 1.97 MB size & `<1.5e-6` FP64 accuracy).
    3. **Pipelined `stage_group(next)` + Isolated L2 Atomics**: Overlaps next-group
       non-blocking `residual` loads with `tid == 0`'s `fence_gpu() + ticket()`
       (dropping 4 -> 3 `__syncthreads()` per group), isolates ticket counters to
       128B cache lines and accum groups to 2048B boundaries, and shrinks `s128`
       SMEM `34,640 B -> 29,456 B` (`3 CTAs/SM`).
    """

    def __init__(
        self,
        hidden: int,
        has_post: bool,
        slice_cols: int = MMA_SLICE,
        prepacked: bool = False,
        use_pdl: bool = False,
    ):
        Coefficients.__init__(self, hidden, HC, has_post)
        assert slice_cols in (64, MMA_SLICE, 256)
        assert hidden % slice_cols == 0
        assert not (slice_cols == 256 and not prepacked)
        self.slice_cols = slice_cols
        self.prepacked = prepacked
        self.use_pdl = use_pdl
        self.ctas = hidden // slice_cols
        self.warp_k = HC * slice_cols // COEF_WARPS
        self.word_cols = self.warp_k // 2
        self.k_tiles = self.warp_k // 16
        self.quads = max(1, slice_cols // 4 // MMA_ROW_THREADS)
        self.row_words = HC * slice_cols // 2 + 4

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
        accum: Int64,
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
            warp_mixes: cute.struct.Align[  # type: ignore[type-arg,valid-type]
                cute.struct.MemRange[Uint64, COEF_WARPS * P2_WARP_MIX_PAIRS],  # type: ignore[name-defined,valid-type]
                16,  # type: ignore[valid-type]
            ]
            warp_sq: cute.struct.MemRange[Float32, COEF_WARPS * ROW_GROUP]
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
            accum,
            counters,
            rows,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
            Storage,
        ).launch(
            grid=(self.ctas, m_tiles, 1),
            block=[COEF_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _unpack_shuffle_quad(
        self,
        w0: Float32,
        w1: Float32,
        w2: Float32,
        w3: Float32,
        src0: Int32,
        src1: Int32,
        t: Int32,
    ) -> tuple[Uint32, Uint32, Uint32, Uint32]:
        """Split 4 FP32 weights into `(hi, lo)` BF16 pairs and 4-lane shuffle
        directly into `mma.sync` m16n8k16 B-fragment order (zero SMEM)."""
        hi_p0 = pack_bf16x2(w0, w1)
        hi_p1 = pack_bf16x2(w2, w3)
        lo_p0 = pack_bf16x2(w0 - bf16_low(hi_p0), w1 - bf16_high(hi_p0))
        lo_p1 = pack_bf16x2(w2 - bf16_low(hi_p1), w3 - bf16_high(hi_p1))
        hi0 = selp_even_u32(
            shfl_idx_u32(hi_p0, src0), shfl_idx_u32(hi_p1, src0), t
        )
        hi1 = selp_even_u32(
            shfl_idx_u32(hi_p0, src1), shfl_idx_u32(hi_p1, src1), t
        )
        lo0 = selp_even_u32(
            shfl_idx_u32(lo_p0, src0), shfl_idx_u32(lo_p1, src0), t
        )
        lo1 = selp_even_u32(
            shfl_idx_u32(lo_p0, src1), shfl_idx_u32(lo_p1, src1), t
        )
        return hi0, hi1, lo0, lo1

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
        accum: Int64,
        counters: Int64,
        rows: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        Storage: cutlass.Constexpr,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        cta, m_tile, _ = cute.arch.block_idx()
        _, m_tiles, _ = cute.arch.grid_dim()
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        t = lane % 4
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sValues = storage.values.get_tensor(
            cute.make_layout(ROW_GROUP * self.row_words)
        )
        sWarpMixes = storage.warp_mixes.get_tensor(  # type: ignore[attr-defined]
            cute.make_layout(COEF_WARPS * P2_WARP_MIX_PAIRS)
        )
        sWarpSq = storage.warp_sq.get_tensor(  # type: ignore[attr-defined]
            cute.make_layout(COEF_WARPS * ROW_GROUP)
        )
        sLast = storage.last.get_tensor(cute.make_layout(1))

        groups = (rows + ROW_GROUP - 1) // ROW_GROUP
        g_start = (m_tile * groups) // m_tiles
        g_end = ((m_tile + 1) * groups) // m_tiles
        my_groups = g_end - g_start

        stream = warp // 2
        half = warp % 2
        local = tid // MMA_ROW_THREADS
        group0 = g_start + cta % my_groups

        a0 = (
            g * self.row_words
            + stream * (self.slice_cols // 2)
            + half * self.word_cols
            + t
        )

        if cutlass.const_expr(self.prepacked and self.slice_cols == 256):
            # 256-col streaming pre-packed path (`k_ctas=20`, `k_tiles=8`):
            # 3-stage software-pipelined B-fragment ring buffer (`36` regs) keeps
            # peak registers low (~72) while overlapping `kt=0..2` with group-0
            # staging and `kt+3` with `kt` MMAs.
            warp_tile_base = fn + (
                (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                + lane
            ) * 16
            b_pipe = cute.make_rmem_tensor(
                cute.make_layout((P2_S256_PIPE_STAGES, MMA_N_TILES, 4)), Uint32
            )
            for kt_p in cutlass.range_constexpr(P2_S256_PIPE_STAGES):
                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_idx = kt_p * MMA_N_TILES + nt
                    quad = issue_words_nc(
                        warp_tile_base + Int64(tile_idx) * (32 * 16), 4
                    )
                    for q in cutlass.range_constexpr(4):
                        b_pipe[kt_p, nt, q] = quad[q]
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            self.stage_group(
                sValues, x, residual, post, comb, cta, group0, rows, tid, local
            )
            cute.arch.barrier()

            for i in cutlass.range(my_groups, unroll=1):
                group = g_start + (cta + i) % my_groups
                first = group * ROW_GROUP
                if i > 0:
                    for kt_p in cutlass.range_constexpr(P2_S256_PIPE_STAGES):
                        for nt in cutlass.range_constexpr(MMA_N_TILES):
                            tile_idx = kt_p * MMA_N_TILES + nt
                            quad = issue_words_nc(
                                warp_tile_base + Int64(tile_idx) * (32 * 16), 4
                            )
                            for q in cutlass.range_constexpr(4):
                                b_pipe[kt_p, nt, q] = quad[q]

                acc = cute.make_rmem_tensor(
                    cute.make_layout((MMA_N_TILES, 2, 4)), Float32
                )
                acc.fill(0.0)
                squares = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                squares.fill(0.0)
                for kt in cutlass.range_constexpr(self.k_tiles):
                    slot = kt % P2_S256_PIPE_STAGES
                    a = [
                        sValues[a0 + r * 8 * self.row_words + kt * 8 + w * 4]
                        for w in range(2)
                        for r in range(2)
                    ]
                    for nt in cutlass.range_constexpr(MMA_N_TILES):
                        hi = [b_pipe[slot, nt, 0], b_pipe[slot, nt, 1]]
                        lo = [b_pipe[slot, nt, 2], b_pipe[slot, nt, 3]]
                        for term, b in ((0, hi), (1, lo)):
                            c = mma_bf16(
                                [acc[nt, term, e] for e in range(4)], a, b
                            )
                            for e in cutlass.range_constexpr(4):
                                acc[nt, term, e] = c[e]
                    if cutlass.const_expr(kt + P2_S256_PIPE_STAGES < self.k_tiles):
                        nxt_kt = kt + P2_S256_PIPE_STAGES
                        for nt in cutlass.range_constexpr(MMA_N_TILES):
                            tile_idx = nxt_kt * MMA_N_TILES + nt
                            quad = issue_words_nc(
                                warp_tile_base + Int64(tile_idx) * (32 * 16), 4
                            )
                            for q in cutlass.range_constexpr(4):
                                b_pipe[slot, nt, q] = quad[q]
                    for r in cutlass.range_constexpr(2):
                        for v in unpack([a[r], a[r + 2]]):
                            squares[r] = fma(v, v, squares[r])

                self._epilogue_and_advance(
                    acc,
                    squares,
                    sValues,
                    sWarpMixes,
                    sWarpSq,
                    sLast,
                    x,
                    residual,
                    post,
                    comb,
                    scale,
                    base,
                    post_out,
                    comb_out,
                    pre_out,
                    accum,
                    counters,
                    cta,
                    g_start,
                    my_groups,
                    i,
                    group,
                    first,
                    rows,
                    tid,
                    warp,
                    lane,
                    g,
                    t,
                    local,
                    rms_eps,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                    iterations,
                )
        else:
            # 64-col or 128-col persistent-weight path (`k_tiles` in 2, 4):
            # Loads entire warp projection slice in registers once and reuses
            # across all `my_groups` row groups.
            w_hi = cute.make_rmem_tensor(
                cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
            )
            w_lo = cute.make_rmem_tensor(
                cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
            )

            if cutlass.const_expr(self.prepacked):
                # Win 2B: 1-burst coalesced 512B/warp loads directly into MMA
                # B-fragment registers, overlapped with group-0 staging!
                warp_tile_base = fn + (
                    (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                    + lane
                ) * 16
                for kt in cutlass.range_constexpr(self.k_tiles):
                    for nt in cutlass.range_constexpr(MMA_N_TILES):
                        tile_idx = kt * MMA_N_TILES + nt
                        quad = issue_words_nc(
                            warp_tile_base + Int64(tile_idx) * (32 * 16), 4
                        )
                        w_hi[kt, nt, 0] = quad[0]
                        w_hi[kt, nt, 1] = quad[1]
                        w_lo[kt, nt, 0] = quad[2]
                        w_lo[kt, nt, 1] = quad[3]
                if cutlass.const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                self.stage_group(
                    sValues, x, residual, post, comb, cta, group0, rows, tid, local
                )
            else:
                # Win 2A: unpacked FP32 `fn`, 0-SMEM in-register (hi, lo) split
                # + 4-lane `shfl.sync.idx.b32` (no `sWeights`, no `__syncwarp`).
                warp_k_base = (
                    stream * self.hidden
                    + cta * self.slice_cols
                    + half * self.warp_k
                    + 4 * t
                )
                src0 = g * 4 + (t // 2)
                src1 = g * 4 + 2 + (t // 2)
                if cutlass.const_expr((not self.has_post) or self.k_tiles <= 2):
                    # Issue 100% of warp's `fn` loads in 1 burst before group-0 staging.
                    raw_w = cute.make_rmem_tensor(
                        cute.make_layout((self.k_tiles, MMA_N_TILES, 4)), Float32
                    )
                    for kt in cutlass.range_constexpr(self.k_tiles):
                        for nt in cutlass.range_constexpr(MMA_N_TILES):
                            mix = nt * 8 + g
                            quad = issue_weights4(
                                fn
                                + (
                                    Int64(mix) * self.width + warp_k_base + kt * 16
                                )
                                * 4
                            )
                            for e in cutlass.range_constexpr(4):
                                raw_w[kt, nt, e] = quad[e]
                    if cutlass.const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_wait()
                    self.stage_group(
                        sValues, x, residual, post, comb, cta, group0, rows, tid, local
                    )
                    for kt in cutlass.range_constexpr(self.k_tiles):
                        for nt in cutlass.range_constexpr(MMA_N_TILES):
                            hi0, hi1, lo0, lo1 = self._unpack_shuffle_quad(
                                raw_w[kt, nt, 0],
                                raw_w[kt, nt, 1],
                                raw_w[kt, nt, 2],
                                raw_w[kt, nt, 3],
                                src0,
                                src1,
                                t,
                            )
                            w_hi[kt, nt, 0] = hi0
                            w_hi[kt, nt, 1] = hi1
                            w_lo[kt, nt, 0] = lo0
                            w_lo[kt, nt, 1] = lo1
                else:
                    # `s128` + `has_post=True`: keep peak regs low during
                    # `stream_words8` by overlapping `nt=0` with group-0 staging
                    # and `nt=1,2` with `nt=0` unpack/shuffle.
                    nt0_w = cute.make_rmem_tensor(
                        cute.make_layout((self.k_tiles, 4)), Float32
                    )
                    rest_w = cute.make_rmem_tensor(
                        cute.make_layout((MMA_N_TILES - 1, self.k_tiles, 4)), Float32
                    )
                    for kt in cutlass.range_constexpr(self.k_tiles):
                        quad = issue_weights4(
                            fn + (Int64(g) * self.width + warp_k_base + kt * 16) * 4
                        )
                        for e in cutlass.range_constexpr(4):
                            nt0_w[kt, e] = quad[e]
                    if cutlass.const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_wait()
                    self.stage_group(
                        sValues, x, residual, post, comb, cta, group0, rows, tid, local
                    )
                    for nt_off in cutlass.range_constexpr(MMA_N_TILES - 1):
                        nt = nt_off + 1
                        mix = nt * 8 + g
                        for kt in cutlass.range_constexpr(self.k_tiles):
                            quad = issue_weights4(
                                fn
                                + (Int64(mix) * self.width + warp_k_base + kt * 16)
                                * 4
                            )
                            for e in cutlass.range_constexpr(4):
                                rest_w[nt_off, kt, e] = quad[e]
                    for kt in cutlass.range_constexpr(self.k_tiles):
                        hi0, hi1, lo0, lo1 = self._unpack_shuffle_quad(
                            nt0_w[kt, 0],
                            nt0_w[kt, 1],
                            nt0_w[kt, 2],
                            nt0_w[kt, 3],
                            src0,
                            src1,
                            t,
                        )
                        w_hi[kt, 0, 0] = hi0
                        w_hi[kt, 0, 1] = hi1
                        w_lo[kt, 0, 0] = lo0
                        w_lo[kt, 0, 1] = lo1
                    for nt_off in cutlass.range_constexpr(MMA_N_TILES - 1):
                        nt = nt_off + 1
                        for kt in cutlass.range_constexpr(self.k_tiles):
                            hi0, hi1, lo0, lo1 = self._unpack_shuffle_quad(
                                rest_w[nt_off, kt, 0],
                                rest_w[nt_off, kt, 1],
                                rest_w[nt_off, kt, 2],
                                rest_w[nt_off, kt, 3],
                                src0,
                                src1,
                                t,
                            )
                            w_hi[kt, nt, 0] = hi0
                            w_hi[kt, nt, 1] = hi1
                            w_lo[kt, nt, 0] = lo0
                            w_lo[kt, nt, 1] = lo1
            cute.arch.barrier()

            for i in cutlass.range(my_groups, unroll=1):
                group = g_start + (cta + i) % my_groups
                first = group * ROW_GROUP
                # Note: `sValues` for group `i` is ALREADY staged and synced
                # (by prologue for `i == 0`, or by `_epilogue_and_advance` of `i - 1`).
                acc = cute.make_rmem_tensor(
                    cute.make_layout((MMA_N_TILES, 2, 4)), Float32
                )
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
                            c = mma_bf16(
                                [acc[nt, term, e] for e in range(4)], a, b
                            )
                            for e in cutlass.range_constexpr(4):
                                acc[nt, term, e] = c[e]
                    for r in cutlass.range_constexpr(2):
                        for v in unpack([a[r], a[r + 2]]):
                            squares[r] = fma(v, v, squares[r])

                self._epilogue_and_advance(
                    acc,
                    squares,
                    sValues,
                    sWarpMixes,
                    sWarpSq,
                    sLast,
                    x,
                    residual,
                    post,
                    comb,
                    scale,
                    base,
                    post_out,
                    comb_out,
                    pre_out,
                    accum,
                    counters,
                    cta,
                    g_start,
                    my_groups,
                    i,
                    group,
                    first,
                    rows,
                    tid,
                    warp,
                    lane,
                    g,
                    t,
                    local,
                    rms_eps,
                    pre_eps,
                    sinkhorn_eps,
                    post_mult,
                    iterations,
                )

    @cute.jit
    def _epilogue_and_advance(
        self,
        acc: cute.Tensor,
        squares: cute.Tensor,
        sValues: cute.Tensor,
        sWarpMixes: cute.Tensor,
        sWarpSq: cute.Tensor,
        sLast: cute.Tensor,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        scale: Int64,
        base: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        accum: Int64,
        counters: Int64,
        cta: Int32,
        g_start: Int32,
        my_groups: Int32,
        i: Int32,
        group: Int32,
        first: Int32,
        rows: Int32,
        tid: Int32,
        warp: Int32,
        lane: Int32,
        g: Int32,
        t: Int32,
        local: Int32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
    ):
        """Zero-BC `STS.64`/`LDS.64` 8-warp reduction + L2 `red_add_f32` +
        overlapped next-group `stage_group` + register-direct `finish_group`."""
        # 1. Zero-BC `STS.64` into sWarpMixes[warp, nt, row, pair]:
        #    Half-warp 0 (g=0..3, t=0..3) hits banks 0..31; half-warp 1 (g=4..7)
        #    hits banks 0..31 -> 6 STS.64, 0 BC_ST!
        for nt in cutlass.range_constexpr(MMA_N_TILES):
            tile_base = (warp * MMA_N_TILES + nt) * 64
            sWarpMixes[tile_base + g * 4 + t] = pack_f32x2_u64(
                acc[nt, 0, 0] + acc[nt, 1, 0],
                acc[nt, 0, 1] + acc[nt, 1, 1],
            )
            sWarpMixes[tile_base + (g + 8) * 4 + t] = pack_f32x2_u64(
                acc[nt, 0, 2] + acc[nt, 1, 2],
                acc[nt, 0, 3] + acc[nt, 1, 3],
            )
        for r in cutlass.range_constexpr(2):
            total_sq = warp_sum(squares[r], 4)
            if t == 0:
                sWarpSq[warp * ROW_GROUP + g + 8 * r] = total_sq
        cute.arch.barrier()

        # 2. Single-pass zero-BC `LDS.64` warp reduction + L2 `red_add_f32`
        #    into 2048B-aligned `accum_group`:
        #      tid 0..191  -> 192 mix pairs (3 nt * 16 rows * 4 pairs)
        #      tid 192..207 -> 16 row sum-of-squares
        accum_group = accum + Int64(group) * (P2_ACCUM_GROUP_FLOATS * 4)
        valid_rows = rows - first
        if tid < P2_WARP_MIX_PAIRS:
            nt_r = tid // 64
            rem = tid % 64
            row_r = rem // 4
            pair_r = rem % 4
            if row_r < valid_rows:
                sum0, sum1 = unpack_u64_f32x2(sWarpMixes[tid])
                for w in cutlass.range_constexpr(1, COEF_WARPS):
                    x0, x1 = unpack_u64_f32x2(sWarpMixes[w * P2_WARP_MIX_PAIRS + tid])
                    sum0 = sum0 + x0
                    sum1 = sum1 + x1
                off0 = row_r * 16 + (nt_r - 1) * 8 + 2 * pair_r
                if nt_r == 0:
                    off0 = P2_ACCUM_PREPOST_OFFSET + row_r * 8 + 2 * pair_r
                red_add_f32(accum_group + off0 * 4, sum0)
                red_add_f32(accum_group + (off0 + 1) * 4, sum1)
        elif tid < P2_WARP_MIX_PAIRS + ROW_GROUP:
            row_s = tid - P2_WARP_MIX_PAIRS
            if row_s < valid_rows:
                total = sWarpSq[row_s]
                for w in cutlass.range_constexpr(1, COEF_WARPS):
                    total = total + sWarpSq[w * ROW_GROUP + row_s]
                red_add_f32(accum_group + (P2_ACCUM_SQ_OFFSET + row_s) * 4, total)

        # 3. Order `red_add_f32` before `fence_gpu + ticket`, AND overlap
        #    next-group `stage_group` with `tid == 0`'s `fence_gpu + ticket`!
        cute.arch.barrier()
        counter = counters + Int64(group) * (P2_COUNTER_STRIDE_I32 * 4)
        if i + 1 < my_groups:
            next_group = g_start + (cta + i + 1) % my_groups
            if cutlass.const_expr((not self.has_post) and self.slice_cols != 256):
                # All 8 warps (including Warp 0) issue non-blocking LDG for
                # `next_group` BEFORE `tid == 0` runs `fence_gpu + ticket`!
                next_words = self.load_group_words_nopost(
                    residual, cta, next_group, rows, tid, local
                )
                if tid == 0:
                    sLast[0] = Int32(0)
                    fence_gpu()
                    if ticket(counter) == Uint32(self.ctas - 1):
                        sLast[0] = Int32(1)
                self.store_group_words_nopost(sValues, next_words, tid, local)
            else:
                if tid == 0:
                    sLast[0] = Int32(0)
                    fence_gpu()
                    if ticket(counter) == Uint32(self.ctas - 1):
                        sLast[0] = Int32(1)
                self.stage_group(
                    sValues, x, residual, post, comb, cta, next_group, rows, tid, local
                )
        else:
            if tid == 0:
                sLast[0] = Int32(0)
                fence_gpu()
                if ticket(counter) == Uint32(self.ctas - 1):
                    sLast[0] = Int32(1)
        # Single barrier broadcasts `sLast[0]` AND synchronizes `sValues` for `i + 1`!
        cute.arch.barrier()
        if sLast[0] == 1:
            self.finish_group_direct(
                accum_group,
                counter,
                tid,
                warp,
                lane,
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
    def load_group_words_nopost(
        self,
        residual: Int64,
        cta: Int32,
        group: Int32,
        rows: Int32,
        tid: Int32,
        local: Int32,
    ) -> list:
        """Issue non-blocking coalesced 128-bit loads for a row group (`has_post=False`,
        `slice_cols` in 64, 128) so loads overlap with `fence_gpu + ticket`."""
        first = group * ROW_GROUP
        row = cutlass.min(first + local, rows - 1)
        if cutlass.const_expr(self.slice_cols == MMA_SLICE):
            vec = tid % MMA_ROW_THREADS
            col = cta * self.slice_cols + VEC * vec
            return [
                issue_words_nc(
                    residual + ((Int64(row) * HC + j) * self.hidden + col) * 2, 4
                )
                for j in range(HC)
            ]
        s_half = (tid // 8) % 2
        vec = tid % 8
        col = cta * self.slice_cols + VEC * vec
        return [
            issue_words_nc(
                residual
                + ((Int64(row) * HC + (s_half * 2 + sj)) * self.hidden + col) * 2,
                4,
            )
            for sj in range(2)
        ]

    @cute.jit
    def store_group_words_nopost(
        self,
        sValues: cute.Tensor,
        words: list,
        tid: Int32,
        local: Int32,
    ):
        """Commit prefetched 128-bit row-group words into `sValues` (`0 BC_ST`)."""
        if cutlass.const_expr(self.slice_cols == MMA_SLICE):
            vec = tid % MMA_ROW_THREADS
            for j in cutlass.range_constexpr(HC):
                for w in cutlass.range_constexpr(4):
                    sValues[
                        local * self.row_words
                        + j * (self.slice_cols // 2)
                        + 4 * vec
                        + w
                    ] = words[j][w]
        else:
            s_half = (tid // 8) % 2
            vec = tid % 8
            for sj in cutlass.range_constexpr(2):
                j = s_half * 2 + sj
                for w in cutlass.range_constexpr(4):
                    sValues[
                        local * self.row_words
                        + j * (self.slice_cols // 2)
                        + 4 * vec
                        + w
                    ] = words[sj][w]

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
        """Stage a row group into `sValues` (`slice_cols` in 64, 128, 256, `0 BC_ST`)."""
        first = group * ROW_GROUP
        row = cutlass.min(first + local, rows - 1)
        if cutlass.const_expr(self.slice_cols == 256):
            vec = tid % MMA_ROW_THREADS
            for v in cutlass.range_constexpr(2):
                v_idx = v * MMA_ROW_THREADS + vec
                words = self.stream_words8(
                    x, residual, post, comb, row, cta * self.slice_cols + VEC * v_idx
                )
                for j in cutlass.range_constexpr(HC):
                    for w in cutlass.range_constexpr(4):
                        sValues[
                            local * self.row_words
                            + j * (self.slice_cols // 2)
                            + 4 * v_idx
                            + w
                        ] = words[j][w]
        elif cutlass.const_expr(self.slice_cols == MMA_SLICE):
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
            s_half = (tid // 8) % 2
            vec = tid % 8
            col = cta * self.slice_cols + VEC * vec
            for sj in cutlass.range_constexpr(2):
                j = s_half * 2 + sj
                if cutlass.const_expr(getattr(self, "use_pdl", False)):
                    words = issue_words_nc(
                        residual + ((Int64(row) * HC + j) * self.hidden + col) * 2, 4
                    )
                else:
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

    @cute.jit
    def finish_group_direct(
        self,
        accum_group: Int64,
        counter: Int64,
        tid: Int32,
        warp: Int32,
        lane: Int32,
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
        """Register-direct last-CTA finish: loads & self-resets L2-reduced stats
        directly into Sinkhorn lane registers (zero `sStats` SMEM, zero barrier,
        zero `BC_LD`)."""
        if tid == 0:
            store_u32_cg(counter, Uint32(0))
        local = warp * 2 + lane // 16
        e = lane % 16
        row = first + local

        # Issue constant `scale`/`base` loads early alongside `accum_group` loads.
        scale_comb = load_f32(scale + 8)
        base_comb = load_f32(base + (2 * HC + e) * 4)

        comb_dot = Float32(0.0)
        if row < rows:
            comb_addr = accum_group + (local * 16 + e) * 4
            comb_dot = load_f32_cg(comb_addr)
            store_f32_cg(comb_addr, Float32(0.0))

        sq = Float32(0.0)
        if e == 0 and row < rows:
            sq_addr = accum_group + (P2_ACCUM_SQ_OFFSET + local) * 4
            sq = load_f32_cg(sq_addr)
            store_f32_cg(sq_addr, Float32(0.0))

        pre_dot = Float32(0.0)
        post_dot = Float32(0.0)
        if e < HC and row < rows:
            pre_addr = accum_group + (P2_ACCUM_PREPOST_OFFSET + local * 8 + e) * 4
            post_addr = (
                accum_group + (P2_ACCUM_PREPOST_OFFSET + local * 8 + HC + e) * 4
            )
            pre_dot = load_f32_cg(pre_addr)
            post_dot = load_f32_cg(post_addr)
            store_f32_cg(pre_addr, Float32(0.0))
            store_f32_cg(post_addr, Float32(0.0))

        # Uniform full-warp broadcast of each row's `sq` from lane 0 / lane 16.
        sq = shfl_idx_f32(sq, (lane // 16) * 16)
        inverse_rms = cute.math.rsqrt(sq / Float32(self.width) + rms_eps)

        if e < HC and row < rows:
            pre_logit = fma(
                pre_dot * inverse_rms, load_f32(scale), load_f32(base + e * 4)
            )
            post_logit = fma(
                post_dot * inverse_rms,
                load_f32(scale + 4),
                load_f32(base + (HC + e) * 4),
            )
            store_f32(
                pre_out + (Int64(row) * HC + e) * 4, sigmoid(pre_logit) + pre_eps
            )
            store_f32(
                post_out + (Int64(row) * HC + e) * 4, sigmoid(post_logit) * post_mult
            )

        value = fma(comb_dot * inverse_rms, scale_comb, base_comb)
        top = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, offset=1))
        top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, offset=2))
        value = cute.math.exp(value - top, fastmath=False)
        value = value * rcp(warp_sum(value, 4)) + sinkhorn_eps
        value = value * rcp(column_sum(value) + sinkhorn_eps)
        repeats = (iterations - 1) * Int32(
            cute.arch.vote_any_sync(inverse_rms >= Float32(0.0))
        )
        for _ in cutlass.range(repeats, unroll=1):
            value = value * rcp(warp_sum(value, 4) + sinkhorn_eps)
            value = value * rcp(column_sum(value) + sinkhorn_eps)
        if row < rows:
            store_f32(comb_out + (Int64(row) * HC * HC + e) * 4, value)


class PostPrenormFusedMma:
    """D26-A SM120 fused mHC post-mix + collapse-partial + BF16-MMA prenorm GEMM.

    Eliminates the `41.94 MB` L2 re-read of `residual_out` between
    `PostCollapseV2Prefetch` and `deep_gemm::sm120_tf32_hc_prenorm_gemm_impl`
    on `chunk <= 1024` Prefill boundaries:
    1. Computes BF16-rounded `r'[j] = post[j] * x + sum_k comb[k, j] * r[k]`
       in registers, streams `residual_out` via `st.global.cs.v4.u32`
       (evict-first, race-free in-place, 0-ULP bit-exact to `PostCollapseV2`),
       writes L2-hot `collapsed = bf16(sum_j pre[j] * r'[j])` (`10.49 MB` at
       `M=1024`, 4x smaller than `residual_out`), and stages `r'` directly
       into `sValues` (`0 BC_ST`).
    2. Runs `mma.sync.m16n8k16` BF16 Tensor Core projection against pre-packed
       `fn` (`hi + lo` 16-bit mantissa when `bf16_1x=False`, or single-BF16
       `hi` when `bf16_1x=True`) plus `sqrsum`, then reduces across 8 warps
       with zero-BC `STS.64`/`LDS.64` and `red.relaxed.gpu.global.add.f32`
       into L2-hot `_accum_buf_d26` (`128 KB`).
    3. Drops `fence.acq_rel.gpu`, `ticket` atomics, and in-kernel Sinkhorn
       (`2` barriers/group instead of `3`), delegating deterministic RMSNorm,
       optional MXFP8 quantization, Sinkhorn, and `accum` self-reset to the
       PDL-chained `CollapseNormStatsFinish` kernel.
    """

    def __init__(
        self,
        hidden: int,
        write_aux: bool = False,
        slice_cols: int = MMA_SLICE,
        bf16_1x: bool = False,
        min_blocks: int = 2,
    ):
        assert slice_cols == MMA_SLICE
        assert hidden % (2 * VEC * 32) == 0 and hidden % slice_cols == 0
        self.hidden = hidden
        self.write_aux = write_aux
        self.slice_cols = slice_cols
        self.bf16_1x = bf16_1x
        self.min_blocks = min_blocks
        self.ctas = hidden // slice_cols
        self.warp_k = HC * slice_cols // COEF_WARPS
        self.word_cols = self.warp_k // 2
        self.k_tiles = self.warp_k // 16
        self.row_words = HC * slice_cols // 2 + 4

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        fn: Int64,
        residual_out: Int64,
        collapsed: Int64,
        aux: Int64,
        accum: Int64,
        rows: Int32,
        m_tiles: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            values: cute.struct.Align[  # type: ignore[type-arg,valid-type]
                cute.struct.MemRange[Uint32, ROW_GROUP * self.row_words],  # type: ignore[name-defined,valid-type]
                16,  # type: ignore[valid-type]
            ]
            warp_mixes: cute.struct.Align[  # type: ignore[type-arg,valid-type]
                cute.struct.MemRange[Uint64, COEF_WARPS * P2_WARP_MIX_PAIRS],  # type: ignore[name-defined,valid-type]
                16,  # type: ignore[valid-type]
            ]
            warp_sq: cute.struct.MemRange[Float32, COEF_WARPS * ROW_GROUP]

        self.kernel(
            x,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            fn,
            residual_out,
            collapsed,
            aux,
            accum,
            rows,
            Storage,
        ).launch(
            grid=(self.ctas, m_tiles, 1),
            block=[COEF_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _stage_post_group(
        self,
        sValues: cute.Tensor,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        residual_out: Int64,
        collapsed: Int64,
        aux: Int64,
        cta: Int32,
        group: Int32,
        rows: Int32,
        tid: Int32,
        local: Int32,
    ):
        """Load one 16-row x 128-col tile, compute bit-exact post-mix + collapse,
        stream `residual_out` via `.cs`, store L2-hot `collapsed`, and stage `r'`
        into `sValues` (`0 BC_ST`). Predicates global I/O on `raw_row < rows` for
        race-free in-place `residual_out = residual` on unaligned `rows`."""
        raw_row = group * ROW_GROUP + local
        vec = tid % MMA_ROW_THREADS
        col = cta * self.slice_cols + VEC * vec
        if raw_row < rows:
            hidden = self.hidden
            row_res = Int64(raw_row) * (HC * hidden * 2) + Int64(col) * 2
            words = [
                issue_words_cs(residual + row_res + j * hidden * 2, 4)
                for j in range(HC)
            ]
            xs_w = issue_words_cs(x + (Int64(raw_row) * hidden + col) * 2, 4)
            p = issue_weights4(pre + Int64(raw_row) * Int64(pre_stride) * 4)
            q = issue_weights4(post + Int64(raw_row) * (HC * 4))
            c = [
                issue_weights4(comb + (Int64(raw_row) * HC + k) * (HC * 4))
                for k in range(HC)
            ]
            xs = unpack(xs_w)
            collapsed_vals = [Float32(0.0)] * VEC
            means = [Float32(0.0)] * VEC
            for j in cutlass.range_constexpr(HC):
                values = [q[j] * xs[e] for e in range(VEC)]
                for k in cutlass.range_constexpr(HC):
                    rk = unpack(words[k])
                    ckj = c[k][j]
                    values = [fma(ckj, rk[e], values[e]) for e in range(VEC)]
                out_words, stream_vals = rounded(values)
                store_words_cs(
                    residual_out + row_res + j * hidden * 2, out_words
                )
                for w in cutlass.range_constexpr(4):
                    sValues[
                        local * self.row_words
                        + j * (self.slice_cols // 2)
                        + 4 * vec
                        + w
                    ] = out_words[w]
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(j == 0):
                        means = [stream_vals[e] for e in range(VEC)]
                    else:
                        means = [means[e] + stream_vals[e] for e in range(VEC)]
                if cutlass.const_expr(j == 0):
                    collapsed_vals = [p[0] * stream_vals[e] for e in range(VEC)]
                else:
                    collapsed_vals = [
                        fma(p[j], stream_vals[e], collapsed_vals[e])
                        for e in range(VEC)
                    ]
            if cutlass.const_expr(self.write_aux):
                means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                store_words_cs(
                    aux + (Int64(raw_row) * hidden + col) * 2, pack(means)
                )
            store_words(
                collapsed + (Int64(raw_row) * hidden + col) * 2,
                pack(collapsed_vals),
            )
        else:
            for j in cutlass.range_constexpr(HC):
                for w in cutlass.range_constexpr(4):
                    sValues[
                        local * self.row_words
                        + j * (self.slice_cols // 2)
                        + 4 * vec
                        + w
                    ] = Uint32(0)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        fn: Int64,
        residual_out: Int64,
        collapsed: Int64,
        aux: Int64,
        accum: Int64,
        rows: Int32,
        Storage: cutlass.Constexpr,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        cta, m_tile, _ = cute.arch.block_idx()
        _, m_tiles, _ = cute.arch.grid_dim()
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        t = lane % 4

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sValues = storage.values.get_tensor(
            cute.make_layout(ROW_GROUP * self.row_words)
        )
        sWarpMixes = storage.warp_mixes.get_tensor(  # type: ignore[attr-defined]
            cute.make_layout(COEF_WARPS * P2_WARP_MIX_PAIRS)
        )
        sWarpSq = storage.warp_sq.get_tensor(  # type: ignore[attr-defined]
            cute.make_layout(COEF_WARPS * ROW_GROUP)
        )

        groups = (rows + ROW_GROUP - 1) // ROW_GROUP
        g_start = (m_tile * groups) // m_tiles
        g_end = ((m_tile + 1) * groups) // m_tiles
        my_groups = g_end - g_start

        stream = warp // 2
        half = warp % 2
        local = tid // MMA_ROW_THREADS
        a0 = (
            g * self.row_words
            + stream * (self.slice_cols // 2)
            + half * self.word_cols
            + t
        )

        w_hi = cute.make_rmem_tensor(
            cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
        )
        if cutlass.const_expr(self.bf16_1x):
            warp_tile_base = fn + (
                (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                + lane
            ) * 8
            for kt in cutlass.range_constexpr(self.k_tiles):
                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_idx = kt * MMA_N_TILES + nt
                    pair = issue_words_nc(
                        warp_tile_base + Int64(tile_idx) * (32 * 8), 2
                    )
                    w_hi[kt, nt, 0] = pair[0]
                    w_hi[kt, nt, 1] = pair[1]
            cute.arch.griddepcontrol_wait()
            group0 = g_start
            self._stage_post_group(
                sValues,
                x,
                residual,
                post,
                comb,
                pre,
                pre_stride,
                residual_out,
                collapsed,
                aux,
                cta,
                group0,
                rows,
                tid,
                local,
            )
            cute.arch.barrier()

            for i in cutlass.range(my_groups, unroll=1):
                group = g_start + i
                first = group * ROW_GROUP
                acc = cute.make_rmem_tensor(
                    cute.make_layout((MMA_N_TILES, 4)), Float32
                )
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
                        c = mma_bf16([acc[nt, e] for e in range(4)], a, hi)
                        for e in cutlass.range_constexpr(4):
                            acc[nt, e] = c[e]
                    for r in cutlass.range_constexpr(2):
                        for v in unpack([a[r], a[r + 2]]):
                            squares[r] = fma(v, v, squares[r])

                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_base = (warp * MMA_N_TILES + nt) * 64
                    sWarpMixes[tile_base + g * 4 + t] = pack_f32x2_u64(
                        acc[nt, 0], acc[nt, 1]
                    )
                    sWarpMixes[tile_base + (g + 8) * 4 + t] = pack_f32x2_u64(
                        acc[nt, 2], acc[nt, 3]
                    )
                for r in cutlass.range_constexpr(2):
                    total_sq = warp_sum(squares[r], 4)
                    if t == 0:
                        sWarpSq[warp * ROW_GROUP + g + 8 * r] = total_sq
                self._reduce_and_advance(
                    sValues,
                    sWarpMixes,
                    sWarpSq,
                    x,
                    residual,
                    post,
                    comb,
                    pre,
                    pre_stride,
                    residual_out,
                    collapsed,
                    aux,
                    accum,
                    cta,
                    g_start,
                    my_groups,
                    i,
                    group,
                    first,
                    rows,
                    tid,
                    local,
                )
        else:
            w_lo = cute.make_rmem_tensor(
                cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
            )
            warp_tile_base = fn + (
                (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                + lane
            ) * 16
            for kt in cutlass.range_constexpr(self.k_tiles):
                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_idx = kt * MMA_N_TILES + nt
                    quad = issue_words_nc(
                        warp_tile_base + Int64(tile_idx) * (32 * 16), 4
                    )
                    w_hi[kt, nt, 0] = quad[0]
                    w_hi[kt, nt, 1] = quad[1]
                    w_lo[kt, nt, 0] = quad[2]
                    w_lo[kt, nt, 1] = quad[3]
            cute.arch.griddepcontrol_wait()
            group0 = g_start
            self._stage_post_group(
                sValues,
                x,
                residual,
                post,
                comb,
                pre,
                pre_stride,
                residual_out,
                collapsed,
                aux,
                cta,
                group0,
                rows,
                tid,
                local,
            )
            cute.arch.barrier()

            for i in cutlass.range(my_groups, unroll=1):
                group = g_start + i
                first = group * ROW_GROUP
                acc = cute.make_rmem_tensor(
                    cute.make_layout((MMA_N_TILES, 2, 4)), Float32
                )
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
                            c = mma_bf16(
                                [acc[nt, term, e] for e in range(4)], a, b
                            )
                            for e in cutlass.range_constexpr(4):
                                acc[nt, term, e] = c[e]
                    for r in cutlass.range_constexpr(2):
                        for v in unpack([a[r], a[r + 2]]):
                            squares[r] = fma(v, v, squares[r])

                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_base = (warp * MMA_N_TILES + nt) * 64
                    sWarpMixes[tile_base + g * 4 + t] = pack_f32x2_u64(
                        acc[nt, 0, 0] + acc[nt, 1, 0],
                        acc[nt, 0, 1] + acc[nt, 1, 1],
                    )
                    sWarpMixes[tile_base + (g + 8) * 4 + t] = pack_f32x2_u64(
                        acc[nt, 0, 2] + acc[nt, 1, 2],
                        acc[nt, 0, 3] + acc[nt, 1, 3],
                    )
                for r in cutlass.range_constexpr(2):
                    total_sq = warp_sum(squares[r], 4)
                    if t == 0:
                        sWarpSq[warp * ROW_GROUP + g + 8 * r] = total_sq
                self._reduce_and_advance(
                    sValues,
                    sWarpMixes,
                    sWarpSq,
                    x,
                    residual,
                    post,
                    comb,
                    pre,
                    pre_stride,
                    residual_out,
                    collapsed,
                    aux,
                    accum,
                    cta,
                    g_start,
                    my_groups,
                    i,
                    group,
                    first,
                    rows,
                    tid,
                    local,
                )

    @cute.jit
    def _reduce_and_advance(
        self,
        sValues: cute.Tensor,
        sWarpMixes: cute.Tensor,
        sWarpSq: cute.Tensor,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        residual_out: Int64,
        collapsed: Int64,
        aux: Int64,
        accum: Int64,
        cta: Int32,
        g_start: Int32,
        my_groups: Int32,
        i: Int32,
        group: Int32,
        first: Int32,
        rows: Int32,
        tid: Int32,
        local: Int32,
    ):
        """Zero-BC `LDS.64` 8-warp reduction -> L2 `red_add_f32` + next-group
        staging (`2` barriers/group, zero `fence_gpu`, zero `ticket`)."""
        cute.arch.barrier()
        accum_group = accum + Int64(group) * (P2_ACCUM_GROUP_FLOATS * 4)
        valid_rows = rows - first
        if tid < P2_WARP_MIX_PAIRS:
            nt_r = tid // 64
            rem = tid % 64
            row_r = rem // 4
            pair_r = rem % 4
            if row_r < valid_rows:
                sum0, sum1 = unpack_u64_f32x2(sWarpMixes[tid])
                for w in cutlass.range_constexpr(1, COEF_WARPS):
                    x0, x1 = unpack_u64_f32x2(sWarpMixes[w * P2_WARP_MIX_PAIRS + tid])
                    sum0 = sum0 + x0
                    sum1 = sum1 + x1
                off0 = row_r * 16 + (nt_r - 1) * 8 + 2 * pair_r
                if nt_r == 0:
                    off0 = P2_ACCUM_PREPOST_OFFSET + row_r * 8 + 2 * pair_r
                red_add_f32(accum_group + off0 * 4, sum0)
                red_add_f32(accum_group + (off0 + 1) * 4, sum1)
        elif tid < P2_WARP_MIX_PAIRS + ROW_GROUP:
            row_s = tid - P2_WARP_MIX_PAIRS
            if row_s < valid_rows:
                total = sWarpSq[row_s]
                for w in cutlass.range_constexpr(1, COEF_WARPS):
                    total = total + sWarpSq[w * ROW_GROUP + row_s]
                red_add_f32(accum_group + (P2_ACCUM_SQ_OFFSET + row_s) * 4, total)

        if i + 1 < my_groups:
            next_group = g_start + i + 1
            self._stage_post_group(
                sValues,
                x,
                residual,
                post,
                comb,
                pre,
                pre_stride,
                residual_out,
                collapsed,
                aux,
                cta,
                next_group,
                rows,
                tid,
                local,
            )
            cute.arch.barrier()


class CollapseNormStatsFinish:
    """D26-A SM120 PDL-chained RMSNorm (+ optional bit-exact MXFP8) + fused Sinkhorn.

    Pairs with `PostPrenormFusedMma`:
    - Reads L2-hot `collapsed [rows, hidden]` (`10.49 MB` at `M=1024`), runs the
      exact deterministic 10-warp tree-sum RMSNorm + optional MXFP8 quantization
      of `PostCollapseV2Prefetch` (`0-ULP` bit-exact `layer_input` & `mxfp8`).
    - In the same CTA (Warp 0, all 32 lanes convergent, predicated stores on
      lanes `0..15`), reads and self-resets L2-hot `_accum_buf_d26` (`100 B/row`)
      and finishes `sigmoid` + 20-step Sinkhorn, eliminating `StatsFinishV2`.
    """

    def __init__(
        self,
        hidden: int,
        quant_mode: int = QUANT_NONE,
        min_blocks: int = 2,
    ):
        assert quant_mode in (QUANT_NONE, QUANT_B12X_SWIZZLED, QUANT_HUMMING_COMPACT)
        assert hidden % (2 * VEC * 32) == 0
        self.hidden = hidden
        self.width = HC * hidden
        self.threads = hidden // (2 * VEC)
        self.warps = self.threads // 32
        self.quant_mode = quant_mode
        self.min_blocks = min_blocks

    @cute.jit
    def __call__(
        self,
        collapsed: Int64,
        weight: Int64,
        accum: Int64,
        scale: Int64,
        base: Int64,
        layer_input: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        norm_eps: Float32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            collapsed,
            weight,
            accum,
            scale,
            base,
            layer_input,
            post_out,
            comb_out,
            pre_out,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            norm_eps,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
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
        collapsed: Int64,
        weight: Int64,
        accum: Int64,
        scale: Int64,
        base: Int64,
        layer_input: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        norm_eps: Float32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        Storage: cutlass.Constexpr,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        hidden = self.hidden
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))

        col0 = Int64(tid) * (VEC * 2)
        col1 = Int64(tid + Int32(self.threads)) * (VEC * 2)
        w0_raw = load_words_nc(weight + col0, 4)
        w1_raw = load_words_nc(weight + col1, 4)

        cute.arch.griddepcontrol_wait()

        row_base = Int64(row) * (hidden * 2)
        c0_w = issue_words_nc(collapsed + row_base + col0, 4)
        c1_w = issue_words_nc(collapsed + row_base + col1, 4)

        c0_vals = unpack(c0_w)
        c1_vals = unpack(c1_w)
        squares = Float32(0.0)
        for e in cutlass.range_constexpr(VEC):
            squares = fma(c0_vals[e], c0_vals[e], squares)
        for e in cutlass.range_constexpr(VEC):
            squares = fma(c1_vals[e], c1_vals[e], squares)

        squares = warp_sum(squares, 32)
        if tid % 32 == 0:
            sSums[tid // 32] = squares
        cute.arch.barrier()
        total = _tree_sum([sSums[i] for i in range(self.warps)])
        inverse_rms = cute.math.rsqrt(total / Float32(hidden) + norm_eps)

        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
        for chunk in cutlass.range_constexpr(2):
            vec_col = tid + Int32(chunk * self.threads)
            col_bytes = col0 if chunk == 0 else col1
            w = unpack(w0_raw if chunk == 0 else w1_raw)
            c_vals = c0_vals if chunk == 0 else c1_vals
            normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
            norm_words = pack(normed)
            store_words_cs(layer_input + row_base + col_bytes, norm_words)
            if cutlass.const_expr(self.quant_mode != QUANT_NONE):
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
                    bits = (bits_from_f32(raw) + Uint32(0x007FFFFF)) & Uint32(
                        0x7F800000
                    )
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
                store_words_cs(
                    mxfp8_codes + Int64(row) * hidden + Int64(vec_col) * VEC, [w0, w1]
                )
                if tid % 4 == 0:
                    group_k = vec_col // Int32(4)
                    if cutlass.const_expr(self.quant_mode == QUANT_HUMMING_COMPACT):
                        store_u8(
                            mxfp8_scales_compact
                            + Int64(row) * groups_k
                            + Int64(group_k),
                            scale_byte,
                        )
                    swiz_off = _mxfp8_scale_offset_128x4(row, group_k, k_tiles)
                    store_u8(mxfp8_scales_swizzled + Int64(swiz_off), scale_byte)

        if cutlass.const_expr(self.quant_mode != QUANT_NONE):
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

        # Warp 0 finishes this row's Sinkhorn + self-resets `_accum_buf_d26`
        # (warp-uniform branch; all 32 lanes execute shuffles/votes convergently).
        if tid < Int32(32):
            e = tid % Int32(16)
            is_active = tid < Int32(16)
            group = row // Int32(ROW_GROUP)
            local = row % Int32(ROW_GROUP)
            accum_group = accum + Int64(group) * (P2_ACCUM_GROUP_FLOATS * 4)

            sc_comb = load_f32(scale + 8)
            b_comb = load_f32(base + Int64(2 * HC + e) * 4)

            comb_dot = Float32(0.0)
            if is_active:
                comb_addr = accum_group + Int64(local * 16 + e) * 4
                comb_dot = load_f32_cg(comb_addr)
                store_f32_cg(comb_addr, Float32(0.0))

            sq = Float32(0.0)
            if is_active and e == Int32(0):
                sq_addr = accum_group + Int64(P2_ACCUM_SQ_OFFSET + local) * 4
                sq = load_f32_cg(sq_addr)
                store_f32_cg(sq_addr, Float32(0.0))

            pre_dot = Float32(0.0)
            post_dot = Float32(0.0)
            if is_active and e < Int32(HC):
                pre_addr = (
                    accum_group + Int64(P2_ACCUM_PREPOST_OFFSET + local * 8 + e) * 4
                )
                post_addr = (
                    accum_group
                    + Int64(P2_ACCUM_PREPOST_OFFSET + local * 8 + HC + e) * 4
                )
                pre_dot = load_f32_cg(pre_addr)
                post_dot = load_f32_cg(post_addr)
                store_f32_cg(pre_addr, Float32(0.0))
                store_f32_cg(post_addr, Float32(0.0))

            sq = shfl_idx_f32(sq, Int32(0))
            hc_inv_rms = cute.math.rsqrt(sq / Float32(self.width) + rms_eps)

            if is_active and e < Int32(HC):
                pre_logit = fma(
                    pre_dot * hc_inv_rms,
                    load_f32(scale),
                    load_f32(base + Int64(e) * 4),
                )
                post_logit = fma(
                    post_dot * hc_inv_rms,
                    load_f32(scale + 4),
                    load_f32(base + Int64(HC + e) * 4),
                )
                store_f32(
                    pre_out + (Int64(row) * HC + e) * 4,
                    sigmoid(pre_logit) + pre_eps,
                )
                store_f32(
                    post_out + (Int64(row) * HC + e) * 4,
                    sigmoid(post_logit) * post_mult,
                )

            val = fma(comb_dot * hc_inv_rms, sc_comb, b_comb)
            top = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1))
            top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, offset=2))
            val = cute.math.exp(val - top, fastmath=False)
            val = val * rcp(warp_sum(val, 4)) + sinkhorn_eps
            val = val * rcp(column_sum(val) + sinkhorn_eps)
            repeats = (iterations - 1) * Int32(
                cute.arch.vote_any_sync(hc_inv_rms >= Float32(0.0))
            )
            for _ in cutlass.range(repeats, unroll=1):
                val = val * rcp(warp_sum(val, 4) + sinkhorn_eps)
                val = val * rcp(column_sum(val) + sinkhorn_eps)
            if is_active:
                store_f32(comb_out + (Int64(row) * HC * HC + e) * 4, val)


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


def _d21_mhc_post_opt_enabled() -> bool:
    return bool(
        getattr(envs, "VLLM_D21_MHC_POST_OPT", False)
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _d23_mhc_opt_enabled() -> bool:
    return bool(
        getattr(envs, "VLLM_D23_MHC_OPT", False)
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _d24_mhc_post_cute_enabled() -> bool:
    return bool(
        getattr(envs, "VLLM_D24_MHC_POST_CUTE", False)
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


@cache
def _post_only_v2_prefetch_kernel(
    device_index: int,
    hidden: int,
    write_aux: bool = False,
):
    """D24 SM120 `PostOnlyV2Prefetch` (`min_blocks=2`, zero smem)."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostOnlyV2Prefetch(
                hidden,
                min_blocks=2,
                write_aux=write_aux,
            ),
            *(Int64(0),) * 6,
            Int32(1),
            _fake_stream(),
        )


@cache
def _post_collapse_v2_prefetch_kernel(
    device_index: int,
    hidden: int,
    quant_mode: int = QUANT_NONE,
    write_aux: bool = False,
    write_residual: bool = True,
):
    """D21/D23/D28 SM120 `PostCollapseV2Prefetch` (`has_post=True`, `min_blocks=2`)."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostCollapseV2Prefetch(
                hidden,
                quant_mode=quant_mode,
                min_blocks=2,
                write_aux=write_aux,
                write_residual=write_residual,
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


@cache
def _stats_finish_v2_kernel(device_index: int):
    """D21 SM120 `StatsFinishV2(row_group=4, min_blocks=8)` compiled once per
    device."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            StatsFinishV2(row_group=4, min_blocks=8),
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


def _d20_mhc_coeff_mode() -> str:
    """Resolve `VLLM_D20_MHC_COEFF_SM120` mode:
    - "off" (default "0"): untouched stock path
    - "s64" ("1"/"s64"): Phase 1 CoefficientsMmaAtomic(slice_cols=64)
    - "s32": Phase 1 CoefficientsMmaAtomic(slice_cols=32)
    - "s128": Phase 1 CoefficientsMmaAtomic(slice_cols=128)
    - "mt_only": stock CoefficientsMma(slice_cols=128) with raised m_tiles cap
    - "p2" ("p2_s128"): Phase 2 Win 2A CoefficientsMmaP2(slice_cols=128, prepacked=False)
    - "p2_s64": Phase 2 Win 2A CoefficientsMmaP2(slice_cols=64, prepacked=False)
    - "p2_prepack" ("p2_prepack_s128"): Phase 2 Win 2B CoefficientsMmaP2(slice_cols=128, prepacked=True)
    - "p2_prepack_s64": Phase 2 Win 2B CoefficientsMmaP2(slice_cols=64, prepacked=True)
    - "p2_prepack_s256": Phase 2 Win 2B CoefficientsMmaP2(slice_cols=256, prepacked=True)
    """
    raw = str(
        getattr(
            envs,
            "VLLM_D20_MHC_COEFF_SM120",
            os.environ.get("VLLM_D20_MHC_COEFF_SM120", "0"),
        )
    ).strip().lower()
    if not raw or raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "s64"):
        return "s64"
    if raw in ("p2", "p2_s128"):
        return "p2"
    if raw in ("p2_prepack", "p2_prepack_s128"):
        return "p2_prepack"
    if raw in (
        "s32",
        "s128",
        "mt_only",
        "p2_s64",
        "p2_prepack_s64",
        "p2_prepack_s256",
    ):
        return raw
    raise ValueError(
        f"Unknown VLLM_D20_MHC_COEFF_SM120={raw!r}; expected "
        "0|1|s64|s32|s128|mt_only|p2|p2_s64|p2_prepack|p2_prepack_s64|p2_prepack_s256"
    )


def _d20_mhc_coeff_p2_flags(mode: str) -> tuple[bool, bool]:
    """Return `(is_p2, use_prepack)` for a resolved `VLLM_D20_MHC_COEFF_SM120` mode."""
    if mode in ("p2", "p2_s64"):
        return True, False
    if mode in ("p2_prepack", "p2_prepack_s64", "p2_prepack_s256"):
        return True, True
    return False, False


def _d20_mhc_coeff_max_m_tiles(mode: str) -> int:
    raw = int(
        getattr(
            envs,
            "VLLM_D20_MHC_COEFF_MAX_M_TILES",
            int(os.environ.get("VLLM_D20_MHC_COEFF_MAX_M_TILES", "-1")),
        )
    )
    if raw >= 0:
        return raw
    return {
        "s64": 4,
        "s32": 2,
        "s128": 4,
        "mt_only": 7,
        "p2": 4,
        "p2_s64": 4,
        "p2_prepack": 4,
        "p2_prepack_s64": 8,
        "p2_prepack_s256": 12,
    }.get(mode, 4)


def _d20_mhc_coeff_plan(
    device_index: int,
    hidden: int,
    groups: int,
    *,
    is_sm12x: bool | None = None,
    sm_count: int | None = None,
    max_m_tiles_override: int | None = None,
) -> tuple[bool, int, int]:
    """Return `(use_atomic, slice_cols, m_tiles)` for D20 SM120 mHC mode.

    When `VLLM_D20_MHC_COEFF_SM120` is disabled or hardware is non-SM12x,
    returns `(False, 0, 0)` to signal the untouched stock path.
    """
    mode = _d20_mhc_coeff_mode()
    if mode == "off":
        return False, 0, 0
    if is_sm12x is None:
        is_sm12x = current_platform.is_cuda() and current_platform.is_device_capability_family(120)
    if not is_sm12x:
        return False, 0, 0
    use_atomic = mode != "mt_only"
    is_p2 = mode.startswith("p2")
    slice_cols = {
        "s32": 32,
        "s64": 64,
        "s128": 128,
        "mt_only": 128,
        "p2": 128,
        "p2_s64": 64,
        "p2_prepack": 128,
        "p2_prepack_s64": 64,
        "p2_prepack_s256": 256,
    }[mode]
    if hidden % slice_cols != 0:
        return False, 0, 0
    if groups <= 1:
        return use_atomic, slice_cols, 1
    k_ctas = hidden // slice_cols
    sms = _sm_count(device_index) if sm_count is None else sm_count
    if is_p2:
        ctas_per_sm = 4 if slice_cols <= 64 else (3 if slice_cols == 128 else 2)
    else:
        ctas_per_sm = 4 if (use_atomic and slice_cols <= 64) else MMA_SM12X_CTAS_PER_SM
    hw_cap = max(1, (ctas_per_sm * sms) // k_ctas)
    cfg_cap = (
        max_m_tiles_override
        if max_m_tiles_override is not None
        else _d20_mhc_coeff_max_m_tiles(mode)
    )
    target = hw_cap if cfg_cap == 0 else min(hw_cap, cfg_cap)
    target = max(1, min(target, groups))
    max_per_tile = (groups + target - 1) // target
    m_tiles = (groups + max_per_tile - 1) // max_per_tile
    return use_atomic, slice_cols, m_tiles


@cache
def _coefficients_mma_atomic_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    slice_cols: int = 64,
):
    """`CoefficientsMmaAtomic` compiled for a device, variant and slice width."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CoefficientsMmaAtomic(hidden, has_post, slice_cols=slice_cols),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


@cache
def _coefficients_mma_p2_kernel(
    device_index: int,
    hidden: int,
    has_post: bool,
    slice_cols: int = MMA_SLICE,
    prepacked: bool = False,
    use_pdl: bool = False,
):
    """`CoefficientsMmaP2` compiled for a device, variant, slice width & packing mode."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CoefficientsMmaP2(
                hidden,
                has_post,
                slice_cols=slice_cols,
                prepacked=prepacked,
                use_pdl=use_pdl,
            ),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 4,
            Int32(20),
            _fake_stream(),
        )


D26_PREFILL_MHC_MODES = ("off", "fused", "fused_hilo", "tail_p2")
D26_FUSED_MAX_ROWS = 1536
D26_FUSED_MAX_ROW_GROUPS = D26_FUSED_MAX_ROWS // ROW_GROUP
D26_TAIL_P2_MAX_ROWS = 768
D26_FUSED_MIN_ROWS_SINGLE_CHUNK = 128


def _d26_prefill_mhc_prenorm_mode() -> str:
    """Resolve `VLLM_D26_PREFILL_MHC_PRENORM_OPT` mode:
    - "off" (default "0"): untouched stock / D21 / D23 / D24 path
    - "fused" ("1"/"fused"/"fused_bf16"): silicon-verified SM120 champion —
      2-kernel `PostPrenormFusedMma(bf16_1x=True, seq, allcs, mt=16)` +
      `CollapseNormStatsFinish` (`0-ULP` on residual/layer_input/aux/mxfp8,
      `cos >= 0.999999` on DSv4.1; wins on both pure GPU latency and `mJ/call`
      across `M=128..11151`)
    - "fused_hilo": explicit dual-BF16 `(hi+lo)` opt-in (`comb_max_f64 ~ 1e-6`,
      higher tensor-core power than single-BF16 `fused`)
    - "tail_p2": conservative non-fused mode keeping `tf32_hc_prenorm_gemm` for
      `chunk_rows > 768` and routing `chunk_rows <= 768` tails to PDL `p2_prepack`
    """
    raw = str(
        getattr(
            envs,
            "VLLM_D26_PREFILL_MHC_PRENORM_OPT",
            os.environ.get("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "0"),
        )
    ).strip().lower()
    if not raw or raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "fused", "fused_bf16"):
        return "fused"
    if raw in ("fused_hilo", "tail_p2"):
        return raw
    raise ValueError(
        f"Unknown VLLM_D26_PREFILL_MHC_PRENORM_OPT={raw!r}; expected "
        "0|off|1|fused|fused_bf16|fused_hilo|tail_p2"
    )


def _d26_dbo_enabled() -> bool:
    """Return True when dual-batch overlap (DBO) is active on this thread.

    D26-A kernels share per-device global scratch buffers
    (`_collapsed_scratch_buf`, `_accum_buf_d26`, `_accum_buf_p2`,
    `_counters_p2`) that are unsafe for concurrent DBO microbatch streams.
    """
    try:
        from vllm.v1.worker.ubatching import dbo_enabled
    except Exception:
        return False
    return bool(dbo_enabled())


def _d26_prefill_m_tiles(
    device_index: int,
    hidden: int,
    groups: int,
    *,
    bf16_1x: bool = True,
    standalone_pdl: bool = False,
    is_sm12x: bool | None = None,
    sm_count: int | None = None,
    max_m_tiles_override: int | None = None,
) -> int:
    """Select `grid.y` (`m_tiles`) for D26-A SM120 Prefill mHC kernels.

    Defaults to `16` on SM12x (`hidden=5120` -> 40 K-CTAs x 16 = 640 CTAs),
    dividing `groups=64` (`M=1024`) evenly (4 row-groups/CTA) for optimal PDL
    overlap with `CollapseNormStatsFinish` and lowest `mJ/call`.
    """
    if is_sm12x is None:
        is_sm12x = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )
    if not is_sm12x or groups <= 1 or hidden % MMA_SLICE != 0:
        return 1
    k_ctas = hidden // MMA_SLICE
    sms = _sm_count(device_index) if sm_count is None else sm_count
    hard_cap = max(16, (8 * sms) // k_ctas)
    if max_m_tiles_override is not None:
        cfg_cap = max_m_tiles_override
    else:
        cfg_cap = int(
            getattr(
                envs,
                "VLLM_D26_PREFILL_MHC_M_TILES",
                int(os.environ.get("VLLM_D26_PREFILL_MHC_M_TILES", "-1")),
            )
        )
    if cfg_cap < 0:
        target = min(hard_cap, 16)
    elif cfg_cap == 0:
        ctas_per_sm = 3 if (bf16_1x or standalone_pdl) else 2
        target = max(1, (ctas_per_sm * sms) // k_ctas)
    else:
        target = min(hard_cap, cfg_cap)
    target = max(1, min(target, groups))
    max_per_tile = (groups + target - 1) // target
    return (groups + max_per_tile - 1) // max_per_tile


class _FastCuteLauncher:
    """Thread-safe zero-allocation ctypes launcher for compiled CuTe DSL kernels.

    Avoids per-chunk Python `Int64`/`Int32`/`Float32` boxing and
    `generate_execution_args` overhead (~40 us/launch in eager Prefill). Falls
    back cleanly to standard `compiled_fn(*boxed_args)` if CUTLASS executor
    internals differ across versions.
    """

    def __init__(
        self,
        device_index: int,
        compiled_fn: Any,
        ctypes_spec: tuple[type, ...],
        box_spec: tuple[Callable[[Any], Any], ...],
    ) -> None:
        self._fn = compiled_fn
        self._ctypes_spec = ctypes_spec
        self._box_spec = box_spec
        self._tls = threading.local()
        self._fast = False
        try:
            with torch.accelerator.device_index(device_index):
                ex = compiled_fn.to(None)
            capi = getattr(ex, "capi_func", None)
            has_res = getattr(ex, "_has_cuda_result", None)
            num_extra = getattr(ex, "_num_extra_args", None)
            if capi is not None and has_res is not None and num_extra is not None:
                self._ex = ex
                self._capi = capi
                self._has_res = bool(has_res)
                self._cuda_res = getattr(ex, "cuda_result", None)
                self._cuda_res_addr = getattr(ex, "_cuda_result_addr", 0)
                self._kernel_ptrs = getattr(ex, "_kernel_ptrs", None)
                self._total_args = len(ctypes_spec) + int(num_extra)
                self._fast = True
        except Exception:
            self._fast = False

    def _get_tls_buf(self):
        buf = getattr(self._tls, "buf", None)
        if buf is None:
            slots = [t() for t in self._ctypes_spec]
            packed = (ctypes.c_void_p * self._total_args)()
            for i, s in enumerate(slots):
                packed[i] = ctypes.addressof(s)
            idx = len(slots)
            if self._has_res:
                packed[idx] = self._cuda_res_addr
                idx += 1
            if self._kernel_ptrs is not None:
                for ptr in self._kernel_ptrs:
                    packed[idx] = ptr
                    idx += 1
            buf = (slots, packed)
            self._tls.buf = buf
        return buf

    def launch(self, *vals: Any) -> None:
        if self._fast:
            slots, packed = self._get_tls_buf()
            for i, v in enumerate(vals):
                slots[i].value = v
            self._capi(packed)
            if (
                self._has_res
                and self._cuda_res is not None
                and self._cuda_res.value != 0
            ):
                raise RuntimeError(
                    f"CUDA error in CuTe DSL fast launch: {self._cuda_res.value}"
                )
            return
        boxed = [box(v) for box, v in zip(self._box_spec, vals)]
        self._fn(*boxed)


_D26_FUSED_CTYPES_SPEC = (
    (ctypes.c_int64,) * 5
    + (ctypes.c_int32,)
    + (ctypes.c_int64,) * 5
    + (ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64)
)
_D26_FUSED_BOX_SPEC = (
    (Int64,) * 5 + (Int32,) + (Int64,) * 5 + (Int32, Int32, cuda.CUstream)
)
_D26_FINISH_CTYPES_SPEC = (
    (ctypes.c_int64,) * 12
    + (ctypes.c_int32, ctypes.c_int32)
    + (ctypes.c_float,) * 5
    + (ctypes.c_int32, ctypes.c_uint64)
)
_D26_FINISH_BOX_SPEC = (
    (Int64,) * 12
    + (Int32, Int32)
    + (Float32,) * 5
    + (Int32, cuda.CUstream)
)
_D26_P2_PDL_CTYPES_SPEC = (
    (ctypes.c_int64,) * 12
    + (ctypes.c_int32, ctypes.c_int32)
    + (ctypes.c_float,) * 4
    + (ctypes.c_int32, ctypes.c_uint64)
)
_D26_P2_PDL_BOX_SPEC = (
    (Int64,) * 12
    + (Int32, Int32)
    + (Float32,) * 4
    + (Int32, cuda.CUstream)
)


@cache
def _post_prenorm_fused_mma_launcher(
    device_index: int,
    hidden: int,
    write_aux: bool = False,
    slice_cols: int = MMA_SLICE,
    bf16_1x: bool = True,
) -> _FastCuteLauncher:
    fn = _post_prenorm_fused_mma_kernel(
        device_index, hidden, write_aux, slice_cols, bf16_1x
    )
    return _FastCuteLauncher(
        device_index, fn, _D26_FUSED_CTYPES_SPEC, _D26_FUSED_BOX_SPEC
    )


@cache
def _collapse_norm_stats_finish_launcher(
    device_index: int,
    hidden: int,
    quant_mode: int = QUANT_NONE,
) -> _FastCuteLauncher:
    fn = _collapse_norm_stats_finish_kernel(device_index, hidden, quant_mode)
    return _FastCuteLauncher(
        device_index, fn, _D26_FINISH_CTYPES_SPEC, _D26_FINISH_BOX_SPEC
    )


@cache
def _coefficients_mma_p2_pdl_launcher(
    device_index: int,
    hidden: int,
    slice_cols: int = MMA_SLICE,
) -> _FastCuteLauncher:
    fn = _coefficients_mma_p2_kernel(
        device_index, hidden, False, slice_cols, True, use_pdl=True
    )
    return _FastCuteLauncher(
        device_index, fn, _D26_P2_PDL_CTYPES_SPEC, _D26_P2_PDL_BOX_SPEC
    )


@cache
def _post_prenorm_fused_mma_kernel(
    device_index: int,
    hidden: int,
    write_aux: bool = False,
    slice_cols: int = MMA_SLICE,
    bf16_1x: bool = True,
):
    """D26-A SM120 `PostPrenormFusedMma` compiled per device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            PostPrenormFusedMma(
                hidden,
                write_aux=write_aux,
                slice_cols=slice_cols,
                bf16_1x=bf16_1x,
                min_blocks=2,
            ),
            *(Int64(0),) * 5,
            Int32(4),
            *(Int64(0),) * 5,
            Int32(1),
            Int32(1),
            _fake_stream(),
        )


@cache
def _collapse_norm_stats_finish_kernel(
    device_index: int,
    hidden: int,
    quant_mode: int = QUANT_NONE,
):
    """D26-A SM120 `CollapseNormStatsFinish` compiled per device and quant mode."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            CollapseNormStatsFinish(
                hidden,
                quant_mode=quant_mode,
                min_blocks=2,
            ),
            *(Int64(0),) * 12,
            Int32(1),
            Int32(1),
            *(Float32(1e-6),) * 5,
            Int32(20),
            _fake_stream(),
        )


@cache
def _accum_buf_d26(device_index: int) -> torch.Tensor:
    """Dedicated per-device self-resetting FP32 accumulator (`192 KB`, L2-hot,
    supports up to `D26_FUSED_MAX_ROWS = 1536`) isolated from Decode's
    `_accum_buf_p2`."""
    return torch.zeros(
        (D26_FUSED_MAX_ROW_GROUPS, P2_ACCUM_GROUP_FLOATS),
        dtype=torch.float32,
        device=torch.device("cuda", device_index),
    )


@cache
def _collapsed_scratch_buf(device_index: int, hidden: int) -> torch.Tensor:
    """Per-device L2-hot reusable `(D26_FUSED_MAX_ROWS, hidden)` BF16 scratch
    (`15.7 MB` at `hidden=5120`, `10.49 MB` touched per `M=1024` chunk) bridging
    `PostPrenormFusedMma` and `CollapseNormStatsFinish`."""
    return torch.empty(
        (D26_FUSED_MAX_ROWS, hidden),
        dtype=torch.bfloat16,
        device=torch.device("cuda", device_index),
    )


@cache
def _accum_buf(device_index: int) -> torch.Tensor:
    """Per-device self-resetting FP32 atomic accumulator (`102.4 KB`, L2-hot)."""
    return torch.zeros(
        (MAX_ROW_GROUPS, ROW_GROUP, STATS),
        dtype=torch.float32,
        device=torch.device("cuda", device_index),
    )


@cache
def _accum_buf_p2(device_index: int) -> torch.Tensor:
    """Per-device Phase 2 2048B-aligned FP32 atomic accumulator (`128 KB`, L2-hot)."""
    return torch.zeros(
        (MAX_ROW_GROUPS, P2_ACCUM_GROUP_FLOATS),
        dtype=torch.float32,
        device=torch.device("cuda", device_index),
    )


@cache
def _counters_p2(device_index: int) -> torch.Tensor:
    """Per-device 128B cache-line-isolated ticket counters (`8 KB`), zeroed once."""
    return torch.zeros(
        (MAX_ROW_GROUPS, P2_COUNTER_STRIDE_I32),
        dtype=torch.int32,
        device=torch.device("cuda", device_index),
    )


# Weakref-guarded cache for lazily pre-packed static `fn` weights:
#   key: (device_index, data_ptr, shape, slice_cols)
#   val: (weakref.ref(fn), fn._version, packed_int32_tensor)
_FN_PACKED_CACHE: dict[
    tuple[int, int, tuple[int, ...], int],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}


def pack_mhc_fn(fn: torch.Tensor, slice_cols: int = MMA_SLICE) -> torch.Tensor:
    """Pre-pack static FP32 `fn` `[24, 4 * hidden]` into exact `mma.sync`
    m16n8k16 B-fragment `(hi0, hi1, lo0, lo1)` layout `[ctas, 8, k_tiles, 3, 32, 4]`
    (int32/uint32 words, identical byte footprint `1.97 MB` at `hidden=5120`,
    zero precision loss vs `CoefficientsMma`)."""
    assert fn.ndim == 2 and fn.shape[0] == MIXES and fn.dtype == torch.float32
    assert slice_cols in (64, MMA_SLICE, 256)
    assert fn.shape[1] % (HC * slice_cols) == 0
    hidden = fn.shape[1] // HC
    ctas = hidden // slice_cols
    warp_k = slice_cols // 2
    k_tiles = warp_k // 16

    fn_c = fn.contiguous()
    hi_bf16 = fn_c.to(torch.bfloat16)
    lo_bf16 = (fn_c - hi_bf16.float()).to(torch.bfloat16)
    hi_u32 = hi_bf16.view(torch.int32)
    lo_u32 = lo_bf16.view(torch.int32)

    shape_8d = (MMA_N_TILES, 8, HC, ctas, 2, k_tiles, 2, 4)
    hi_8d = hi_u32.view(shape_8d)
    lo_8d = lo_u32.view(shape_8d)
    # [term=2, nt=3, g=8, stream=4, cta, half=2, kt, w=2, t=4]
    # -> [cta, stream, half, kt, nt, g, t, term, w]
    # == [cta, warp=8, kt, nt=3, lane=32, (hi0, hi1, lo0, lo1)]
    packed = torch.stack((hi_8d, lo_8d), dim=0)
    packed = packed.permute(4, 3, 5, 6, 1, 2, 8, 0, 7).contiguous()
    return packed.view(ctas, COEF_WARPS, k_tiles, MMA_N_TILES, 32, 4)


_FN_PACKED_BF16_CACHE: dict[
    tuple[int, int, tuple[int, ...], int],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}


def pack_mhc_fn_bf16(fn: torch.Tensor, slice_cols: int = MMA_SLICE) -> torch.Tensor:
    """Pre-pack static FP32 `fn` `[24, 4 * hidden]` into single-BF16 `mma.sync`
    m16n8k16 B-fragment `(hi0, hi1)` layout `[ctas, 8, k_tiles, 3, 32, 2]`
    (int32/uint32 words, `0.98 MB` at `hidden=5120`, bit-exact to
    `pack_mhc_fn(fn, slice_cols)[..., :2]`)."""
    assert fn.ndim == 2 and fn.shape[0] == MIXES and fn.dtype == torch.float32
    assert slice_cols in (64, MMA_SLICE, 256)
    assert fn.shape[1] % (HC * slice_cols) == 0
    hidden = fn.shape[1] // HC
    ctas = hidden // slice_cols
    warp_k = slice_cols // 2
    k_tiles = warp_k // 16

    hi_u32 = fn.contiguous().to(torch.bfloat16).view(torch.int32)
    shape_8d = (MMA_N_TILES, 8, HC, ctas, 2, k_tiles, 2, 4)
    hi_8d = hi_u32.view(shape_8d)
    # [nt=3, g=8, stream=4, cta, half=2, kt, w=2, t=4]
    # -> [cta, stream, half, kt, nt, g, t, w]
    # == [cta, warp=8, kt, nt=3, lane=32, (hi0, hi1)]
    packed = hi_8d.permute(3, 2, 4, 5, 0, 1, 7, 6).contiguous()
    return packed.view(ctas, COEF_WARPS, k_tiles, MMA_N_TILES, 32, 2)


def _get_or_pack_mhc_fn_bf16(
    fn: torch.Tensor, slice_cols: int
) -> tuple[torch.Tensor | None, bool]:
    """Return `(packed_fn_bf16, newly_packed)` from the weakref/version cache."""
    dev_idx = -1 if fn.device.index is None else int(fn.device.index)
    key = (dev_idx, int(fn.data_ptr()), tuple(fn.shape), int(slice_cols))
    ver = int(getattr(fn, "_version", 0))
    entry = _FN_PACKED_BF16_CACHE.get(key)
    if entry is not None:
        ref, cached_ver, packed = entry
        if ref() is fn and cached_ver == ver:
            return packed, False
        _FN_PACKED_BF16_CACHE.pop(key, None)
    if fn.is_cuda and torch.cuda.is_current_stream_capturing():
        return None, False
    packed = pack_mhc_fn_bf16(fn, slice_cols)

    def _evict(_dead_ref, _key=key):
        cur = _FN_PACKED_BF16_CACHE.get(_key)
        if cur is not None and cur[0] is _dead_ref:
            _FN_PACKED_BF16_CACHE.pop(_key, None)

    _FN_PACKED_BF16_CACHE[key] = (weakref.ref(fn, _evict), ver, packed)
    return packed, True


def clear_fn_packed_cache() -> None:
    """Clear cached pre-packed `fn` weights (for tests and benchmarks)."""
    _FN_PACKED_CACHE.clear()
    _FN_PACKED_BF16_CACHE.clear()


def _get_or_pack_mhc_fn(
    fn: torch.Tensor, slice_cols: int
) -> tuple[torch.Tensor | None, bool]:
    """Return `(packed_fn, newly_packed)` from the weakref/version-validated cache.

    Never allocates or mutates cache while CUDA Graph capture is active (returns
    `(None, False)` on capture-time miss so caller falls back to unpacked P2).
    """
    dev_idx = -1 if fn.device.index is None else int(fn.device.index)
    key = (dev_idx, int(fn.data_ptr()), tuple(fn.shape), int(slice_cols))
    ver = int(getattr(fn, "_version", 0))
    entry = _FN_PACKED_CACHE.get(key)
    if entry is not None:
        ref, cached_ver, packed = entry
        if ref() is fn and cached_ver == ver:
            return packed, False
        _FN_PACKED_CACHE.pop(key, None)
    if fn.is_cuda and torch.cuda.is_current_stream_capturing():
        return None, False
    packed = pack_mhc_fn(fn, slice_cols)

    def _evict(_dead_ref, _key=key):
        cur = _FN_PACKED_CACHE.get(_key)
        if cur is not None and cur[0] is _dead_ref:
            _FN_PACKED_CACHE.pop(_key, None)

    _FN_PACKED_CACHE[key] = (weakref.ref(fn, _evict), ver, packed)
    return packed, True


def prepack_mhc_fn(
    fn: torch.Tensor, slice_cols: int | None = None
) -> torch.Tensor | None:
    """Eagerly pre-pack `fn` into the P2 cache (optional; otherwise lazy on warmup)."""
    if slice_cols is None:
        mode = _d20_mhc_coeff_mode()
        is_p2, use_prepack = _d20_mhc_coeff_p2_flags(mode)
        if not (is_p2 and use_prepack):
            return None
        slice_cols = {"p2_prepack": 128, "p2_prepack_s64": 64, "p2_prepack_s256": 256}[
            mode
        ]
    packed, _ = _get_or_pack_mhc_fn(fn, slice_cols)
    return packed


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
    d20_mode = _d20_mhc_coeff_mode()
    d20_is_p2, d20_prepack = _d20_mhc_coeff_p2_flags(d20_mode)
    d20_atomic, d20_slice, _ = _d20_mhc_coeff_plan(device_index, hidden, 1)
    if d20_atomic:
        if d20_is_p2:
            _accum_buf_p2(device_index)
            _counters_p2(device_index)
        else:
            _accum_buf(device_index)
    for has_post in (True, False):
        if _uses_mma(HC, hidden):
            if d20_atomic and d20_is_p2:
                _coefficients_mma_p2_kernel(
                    device_index, hidden, has_post, d20_slice, d20_prepack
                )
                if d20_prepack:
                    # Capture-time fallback kernel (unpacked `fn`) for unseen weights.
                    fb_slice = MMA_SLICE if d20_slice == 256 else d20_slice
                    _coefficients_mma_p2_kernel(
                        device_index, hidden, has_post, fb_slice, False
                    )
            elif d20_atomic:
                _coefficients_mma_atomic_kernel(
                    device_index, hidden, has_post, d20_slice
                )
            else:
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
        if _d21_mhc_post_opt_enabled() or _d23_mhc_opt_enabled():
            if hidden % (2 * VEC * 32) == 0:
                write_aux_modes = (
                    (False, True) if _d23_mhc_opt_enabled() else (False,)
                )
                for wa in write_aux_modes:
                    _post_collapse_v2_prefetch_kernel(
                        device_index, hidden, QUANT_NONE, wa
                    )
                    if envs.VLLM_DSV41_MHC_FUSE_MXFP8:
                        _post_collapse_v2_prefetch_kernel(
                            device_index, hidden, QUANT_B12X_SWIZZLED, wa
                        )
                        _post_collapse_v2_prefetch_kernel(
                            device_index, hidden, QUANT_HUMMING_COMPACT, wa
                        )
            if _d21_mhc_post_opt_enabled():
                _stats_finish_v2_kernel(device_index)
        if _d24_mhc_post_cute_enabled() and hidden % (2 * VEC * 32) == 0:
            for wa in (False, True):
                _post_only_v2_prefetch_kernel(device_index, hidden, wa)
        if (
            getattr(envs, "VLLM_D28_FUSED_FINAL_MHC_NORM", False)
            and hidden % (2 * VEC * 32) == 0
        ):
            for wa in (False, True):
                _post_collapse_v2_prefetch_kernel(
                    device_index,
                    hidden,
                    QUANT_NONE,
                    wa,
                    write_residual=False,
                )
        d26_mode = _d26_prefill_mhc_prenorm_mode()
        if d26_mode != "off" and hidden % (2 * VEC * 32) == 0:
            if d26_mode in ("fused", "fused_hilo"):
                _accum_buf_d26(device_index)
                _collapsed_scratch_buf(device_index, hidden)
                bf16_1x = d26_mode == "fused"
                for wa in (False, True):
                    _post_prenorm_fused_mma_launcher(
                        device_index, hidden, wa, MMA_SLICE, bf16_1x
                    )
                _collapse_norm_stats_finish_launcher(device_index, hidden, QUANT_NONE)
                if envs.VLLM_DSV41_MHC_FUSE_MXFP8:
                    _collapse_norm_stats_finish_launcher(
                        device_index, hidden, QUANT_B12X_SWIZZLED
                    )
                    _collapse_norm_stats_finish_launcher(
                        device_index, hidden, QUANT_HUMMING_COMPACT
                    )
            _accum_buf_p2(device_index)
            _counters_p2(device_index)
            _coefficients_mma_p2_pdl_launcher(device_index, hidden, MMA_SLICE)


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
    sf_kernel = (
        _stats_finish_v2_kernel(device.index)
        if _d21_mhc_post_opt_enabled()
        else _stats_finish_kernel(device.index)
    )
    sf_kernel(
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
    mxfp8_out: (
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None
    ) = None,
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
    # D21-2: Gate PostCollapseV2Prefetch (REG:78, 2 CTA/SM, 0 spill) for
    # M <= 256 and M >= 1024 (keeping v1 at 256 < M < 1024 to avoid M=384
    # cold delta) and for explicit vecs_per_thread=2 Prefill calls.
    use_d21_v2_pf = (
        _d21_mhc_post_opt_enabled()
        and has_post
        and not write_aux
        and hidden % (2 * VEC * 32) == 0
        and (
            vecs_per_thread == 2
            or (vecs_per_thread is None and (rows <= 256 or rows >= 1024))
        )
    )
    # D23-W1: Close the 256 < M < 1024 V1 fallback hole on 156-SM GreenCtx
    # (3D EP24 Decode) and enable register-mean write_aux=True for
    # M <= 64 or M >= 160 (avoiding the 1-wave M=128 warm regression).
    use_d23_v2_pf = (
        _d23_mhc_opt_enabled()
        and has_post
        and hidden % (2 * VEC * 32) == 0
        and (
            vecs_per_thread == 2
            or (
                vecs_per_thread is None
                and (not write_aux or rows <= 64 or rows >= 160)
            )
        )
    )
    use_v2_pf = use_d21_v2_pf or use_d23_v2_pf
    if vecs_per_thread is None:
        if use_v2_pf:
            vecs_per_thread = 2
        else:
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
                            "VLLM_D18_DECODE_MHC_V2_MXFP8",
                            default_inherit_master=False,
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
    if use_v2_pf:
        _post_collapse_v2_prefetch_kernel(
            device.index, hidden, mxfp8_mode, write_aux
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
    else:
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


def mhc_post_only(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    write_aux: bool = False,
    residual_out: torch.Tensor | None = None,
    aux: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone CuTe DSL mHC post-mix
    (`r'[j] = post[j] * x + sum_k comb[k, j] * r[k]`), optionally fusing the
    `r'.mean(dim=1)` aux stream output on SM120."""
    rows, hc, hidden = residual.shape
    assert hc == HC and residual.dtype == torch.bfloat16 and x.dtype == torch.bfloat16
    assert hidden % (2 * VEC * 32) == 0
    x_c = x.contiguous()
    res_c = residual.contiguous()
    post_c = post_mix.reshape(rows, HC).contiguous()
    comb_c = comb_mix.contiguous()
    assert x_c.shape == (rows, hidden)
    assert post_c.dtype == comb_c.dtype == torch.float32
    device = res_c.device
    if residual_out is None:
        out = torch.empty_like(res_c)
    else:
        assert (
            residual_out.shape == res_c.shape
            and residual_out.dtype == torch.bfloat16
            and residual_out.device == device
            and residual_out.is_contiguous()
        )
        out = residual_out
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
    if rows == 0:
        return out, aux
    _post_only_v2_prefetch_kernel(device.index, hidden, write_aux)(
        Int64(x_c.data_ptr()),
        Int64(res_c.data_ptr()),
        Int64(post_c.data_ptr()),
        Int64(comb_c.data_ptr()),
        Int64(out.data_ptr()),
        _address(aux),
        Int32(rows),
        current_cu_stream(),
    )
    return out, aux


def mhc_post_collapse_norm_final(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    write_aux: bool = False,
    out: torch.Tensor | None = None,
    aux: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """D28-B SM120 single-kernel final `mhc_post + hc_collapse + RMSNorm`
    (`PostCollapseV2Prefetch(write_residual=False)`).

    Skips allocating and writing the dead `[rows, 4, hidden]` post-mixed
    residual tensor and eliminates the separate `hc_collapse_triton` and
    `RMSNorm` launches (~100 KiB/token DRAM saved). Optionally emits the
    `r'.mean(dim=1)` aux stream in the same pass when `write_aux=True`.
    """
    rows, hc, hidden = residual.shape
    assert hc == HC and residual.dtype == torch.bfloat16 and x.dtype == torch.bfloat16
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.shape == (hidden,)
    assert hidden % (2 * VEC * 32) == 0
    x_c = x.contiguous()
    res_c = residual.contiguous()
    post_c = post_mix.reshape(rows, HC).contiguous()
    comb_c = comb_mix.contiguous()
    pre_c = pre_mix.reshape(rows, HC).contiguous()
    w_c = norm_weight.contiguous()
    assert x_c.shape == (rows, hidden)
    assert post_c.dtype == comb_c.dtype == pre_c.dtype == torch.float32
    device = res_c.device
    if out is None:
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    else:
        assert (
            out.shape == (rows, hidden)
            and out.dtype == torch.bfloat16
            and out.device == device
            and out.is_contiguous()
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
    if rows == 0:
        return out, aux
    _post_collapse_v2_prefetch_kernel(
        device.index,
        hidden,
        QUANT_NONE,
        write_aux,
        write_residual=False,
    )(
        Int64(x_c.data_ptr()),
        Int64(res_c.data_ptr()),
        Int64(post_c.data_ptr()),
        Int64(comb_c.data_ptr()),
        Int64(pre_c.data_ptr()),
        Int32(HC),
        Int64(w_c.data_ptr()),
        Int64(0),
        Int64(out.data_ptr()),
        _address(aux),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(rows),
        Int32(rows),
        Float32(norm_eps),
        current_cu_stream(),
    )
    return out, aux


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
    d20_mode = _d20_mhc_coeff_mode() if mma else "off"
    d20_is_p2, d20_prepack = _d20_mhc_coeff_p2_flags(d20_mode)
    d20_atomic, d20_slice, d20_m_tiles = (
        _d20_mhc_coeff_plan(
            device.index,
            hidden,
            groups,
            max_m_tiles_override=max_m_tiles,
        )
        if mma
        else (False, 0, 0)
    )
    fn_packed: torch.Tensor | None = None
    fn_newly_packed = False
    if d20_atomic and d20_is_p2 and d20_prepack:
        fn_packed, fn_newly_packed = _get_or_pack_mhc_fn(fn, d20_slice)
        if fn_packed is None:
            # Capture-time cache miss: fall back cleanly to unpacked P2 without allocating.
            d20_prepack = False
            if d20_slice == 256:
                d20_slice = MMA_SLICE
                fb_target = max(1, min(4, groups))
                fb_per_tile = (groups + fb_target - 1) // fb_target
                d20_m_tiles = (groups + fb_per_tile - 1) // fb_per_tile
    slice_cols = (
        d20_slice
        if d20_slice > 0
        else (_mma_slice(device.index, hidden) if mma else SLICE)
    )
    ctas = hidden // slice_cols
    if not d20_atomic:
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
            if fn_newly_packed:
                stream.wait_stream(torch.cuda.current_stream())
        else:
            stream.wait_stream(torch.cuda.current_stream())
        cu_stream = cuda.CUstream(stream.cuda_stream)
        # The caching allocator must not hand these to the current stream
        # before the side stream is done with them.
        for tensor in (x, residual, post_mix, comb_mix, partials, fn_packed):
            if tensor is not None:
                tensor.record_stream(stream)
    if mma:
        if d20_slice > 0:
            m_tiles = d20_m_tiles
        else:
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
        if d20_atomic and d20_is_p2:
            fn_arg = fn_packed if (d20_prepack and fn_packed is not None) else fn
            _coefficients_mma_p2_kernel(
                device.index, hidden, has_post, slice_cols, d20_prepack
            )(
                _address(x),
                Int64(residual.data_ptr()),
                _address(post_mix),
                _address(comb_mix),
                Int64(fn_arg.data_ptr()),
                Int64(hc_scale.data_ptr()),
                Int64(hc_base.data_ptr()),
                Int64(post.data_ptr()),
                Int64(comb.data_ptr()),
                Int64(pre.data_ptr()),
                Int64(_accum_buf_p2(device.index).data_ptr()),
                Int64(_counters_p2(device.index).data_ptr()),
                Int32(rows),
                Int32(m_tiles),
                Float32(rms_eps),
                Float32(hc_pre_eps),
                Float32(hc_sinkhorn_eps),
                Float32(hc_post_mult_value),
                Int32(sinkhorn_repeat),
                cu_stream,
            )
        elif d20_atomic:
            _coefficients_mma_atomic_kernel(device.index, hidden, has_post, slice_cols)(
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
                Int64(_accum_buf(device.index).data_ptr()),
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


def mhc_prenorm_mma_pdl(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    *,
    post: torch.Tensor | None = None,
    comb: torch.Tensor | None = None,
    pre: torch.Tensor | None = None,
    max_m_tiles: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """D26-A standalone PDL `CoefficientsMmaP2(has_post=False, prepacked=True)`.

    Returns `(post, comb, pre)` (`[rows, 4]`, `[rows, 4, 4]`, `[rows, 4]`), or
    `None` on a CUDA-graph capture-time cache miss (or under DBO) so the caller
    falls back without allocating or racing on shared scratch buffers.
    """
    if _d26_dbo_enabled():
        return None
    rows, streams, hidden = residual.shape
    assert (
        streams == HC
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
    )
    assert hidden % MMA_SLICE == 0 and rows <= MAX_ROWS
    assert fn.shape == (MIXES, HC * hidden) and fn.dtype == torch.float32
    assert fn.is_contiguous() and hc_scale.is_contiguous() and hc_base.is_contiguous()
    device = residual.device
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
    fn_packed, _ = _get_or_pack_mhc_fn(fn, MMA_SLICE)
    if fn_packed is None:
        return None
    groups = (rows + ROW_GROUP - 1) // ROW_GROUP
    m_tiles = _d26_prefill_m_tiles(
        device.index,
        hidden,
        groups,
        standalone_pdl=True,
        max_m_tiles_override=max_m_tiles,
    )
    _coefficients_mma_p2_pdl_launcher(device.index, hidden, MMA_SLICE).launch(
        0,
        residual.data_ptr(),
        0,
        0,
        fn_packed.data_ptr(),
        hc_scale.data_ptr(),
        hc_base.data_ptr(),
        post.data_ptr(),
        comb.data_ptr(),
        pre.data_ptr(),
        _accum_buf_p2(device.index).data_ptr(),
        _counters_p2(device.index).data_ptr(),
        rows,
        m_tiles,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        torch.cuda.current_stream(device).cuda_stream,
    )
    return post, comb, pre


def mhc_post_pre_fused_d26(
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
    bf16_1x: bool = True,
    residual_out: torch.Tensor | None = None,
    post_out: torch.Tensor | None = None,
    comb_out: torch.Tensor | None = None,
    layer_out: torch.Tensor | None = None,
    pre_out: torch.Tensor | None = None,
    aux_out: torch.Tensor | None = None,
    mxfp8_mode: int = QUANT_NONE,
    mxfp8_out: (
        list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] | None
    ) = None,
    mxfp8_codes_out: torch.Tensor | None = None,
    mxfp8_scales_compact_out: torch.Tensor | None = None,
    mxfp8_scales_swizzled_out: torch.Tensor | None = None,
    mxfp8_pad_rows: int = 0,
    max_m_tiles: int | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
] | None:
    """D26-A 2-kernel SM120 Prefill mHC boundary (`PostPrenormFusedMma` +
    `CollapseNormStatsFinish`, up to `D26_FUSED_MAX_ROWS = 1536`).

    Returns `(residual_cur, post.unsqueeze(-1), comb, layer_input, next_pre, aux)`,
    or `None` on a capture-time weight-pack miss (or under DBO) so the caller
    falls back cleanly.
    """
    if _d26_dbo_enabled():
        return None
    rows, hc, hidden = residual.shape
    assert hc == HC and residual.dtype == torch.bfloat16 and residual.is_contiguous()
    assert hidden % (2 * VEC * 32) == 0 and rows <= D26_FUSED_MAX_ROWS
    assert x.shape == (rows, hidden) and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert post_mix.dtype == comb_mix.dtype == torch.float32
    post_in = post_mix.reshape(rows, HC).contiguous()
    comb_in = comb_mix.contiguous()
    assert fn.shape == (MIXES, HC * hidden) and fn.dtype == torch.float32
    assert fn.is_contiguous() and hc_scale.is_contiguous() and hc_base.is_contiguous()
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    device = residual.device

    if rows > 0:
        if bf16_1x:
            fn_packed, _ = _get_or_pack_mhc_fn_bf16(fn, MMA_SLICE)
        else:
            fn_packed, _ = _get_or_pack_mhc_fn(fn, MMA_SLICE)
        if fn_packed is None:
            return None
    else:
        fn_packed = None

    out = residual_out if residual_out is not None else torch.empty_like(residual)
    if residual_out is not None:
        assert (
            residual_out.shape == residual.shape
            and residual_out.dtype == torch.bfloat16
            and residual_out.device == device
            and residual_out.is_contiguous()
        )
    if pre_mix is None:
        pre_in, pre_stride = _select_first_stream(device.index), 0
    else:
        assert (
            pre_mix.shape == (rows, HC)
            and pre_mix.dtype == torch.float32
            and pre_mix.is_contiguous()
        )
        pre_in, pre_stride = pre_mix, HC

    layer_input = (
        layer_out
        if layer_out is not None
        else torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    )
    if layer_out is not None:
        assert (
            layer_out.shape == (rows, hidden)
            and layer_out.dtype == torch.bfloat16
            and layer_out.device == device
            and layer_out.is_contiguous()
        )
    aux = (
        aux_out
        if aux_out is not None
        else torch.empty(
            (rows if capture_aux else 0, hidden), dtype=torch.bfloat16, device=device
        )
    )
    if aux_out is not None:
        assert (
            aux_out.shape == (rows if capture_aux else 0, hidden)
            and aux_out.dtype == torch.bfloat16
            and aux_out.device == device
            and aux_out.is_contiguous()
        )
    post = (
        post_out
        if post_out is not None
        else torch.empty((rows, HC), dtype=torch.float32, device=device)
    )
    comb = (
        comb_out
        if comb_out is not None
        else torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
    )
    next_pre = (
        pre_out
        if pre_out is not None
        else torch.empty((rows, HC), dtype=torch.float32, device=device)
    )
    assert (
        post.shape == (rows, HC)
        and comb.shape == (rows, HC, HC)
        and next_pre.shape == (rows, HC)
        and post.dtype == comb.dtype == next_pre.dtype == torch.float32
        and post.is_contiguous()
        and comb.is_contiguous()
        and next_pre.is_contiguous()
    )

    mxfp8_codes: torch.Tensor | None = None
    mxfp8_scales_compact: torch.Tensor | None = None
    mxfp8_scales_swizzled: torch.Tensor | None = None
    resolved_pad_rows = rows
    if mxfp8_mode != QUANT_NONE:
        assert hidden % 128 == 0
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
                (mxfp8_codes[:rows], mxfp8_scales_compact, mxfp8_scales_swizzled)
            )
    if rows == 0:
        return out, post.unsqueeze(-1), comb, layer_input, next_pre, aux

    assert fn_packed is not None
    groups = (rows + ROW_GROUP - 1) // ROW_GROUP
    m_tiles = _d26_prefill_m_tiles(
        device.index,
        hidden,
        groups,
        bf16_1x=bf16_1x,
        max_m_tiles_override=max_m_tiles,
    )
    collapsed = _collapsed_scratch_buf(device.index, hidden)
    accum = _accum_buf_d26(device.index)
    st_ptr = torch.cuda.current_stream(device).cuda_stream
    _post_prenorm_fused_mma_launcher(
        device.index, hidden, capture_aux, MMA_SLICE, bf16_1x
    ).launch(
        x.data_ptr(),
        residual.data_ptr(),
        post_in.data_ptr(),
        comb_in.data_ptr(),
        pre_in.data_ptr(),
        pre_stride,
        fn_packed.data_ptr(),
        out.data_ptr(),
        collapsed.data_ptr(),
        0 if not capture_aux else aux.data_ptr(),
        accum.data_ptr(),
        rows,
        m_tiles,
        st_ptr,
    )
    _collapse_norm_stats_finish_launcher(device.index, hidden, mxfp8_mode).launch(
        collapsed.data_ptr(),
        norm_weight.data_ptr(),
        accum.data_ptr(),
        hc_scale.data_ptr(),
        hc_base.data_ptr(),
        layer_input.data_ptr(),
        post.data_ptr(),
        comb.data_ptr(),
        next_pre.data_ptr(),
        0 if mxfp8_codes is None else mxfp8_codes.data_ptr(),
        0 if mxfp8_scales_compact is None else mxfp8_scales_compact.data_ptr(),
        0 if mxfp8_scales_swizzled is None else mxfp8_scales_swizzled.data_ptr(),
        rows,
        resolved_pad_rows,
        norm_eps,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        st_ptr,
    )
    return out, post.unsqueeze(-1), comb, layer_input, next_pre, aux


def mhc_post_pre_fused_d26_range(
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
    capture_aux: bool,
    *,
    r_start: int,
    r_end: int,
    chunk: int,
    bf16_1x: bool,
    residual_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    layer_out: torch.Tensor,
    pre_out: torch.Tensor,
    aux_out: torch.Tensor | None,
    mxfp8_mode: int = QUANT_NONE,
    seg_base: int = 0,
    seg_codes_buf: torch.Tensor | None = None,
    seg_compact: torch.Tensor | None = None,
    seg_swiz: torch.Tensor | None = None,
    seg_rows: int = 0,
    seg_m_pad: int = 0,
) -> bool:
    """Zero-allocation hoisted multi-chunk launcher for D26-A Prefill ranges.

    Avoids per-chunk Python tensor slicing, env lookups, and CuTe arg boxing
    across `chunk`-sized (`1024`-row) L2 chunks. Returns `False` on a capture-
    time weight-pack miss so the caller falls back cleanly.
    """
    if r_start >= r_end:
        return True
    if _d26_dbo_enabled():
        return False
    _, hc, hidden = residual.shape
    assert hc == HC and hidden % (2 * VEC * 32) == 0 and chunk <= D26_FUSED_MAX_ROWS
    device = residual.device
    if bf16_1x:
        fn_packed, _ = _get_or_pack_mhc_fn_bf16(fn, MMA_SLICE)
    else:
        fn_packed, _ = _get_or_pack_mhc_fn(fn, MMA_SLICE)
    if fn_packed is None:
        return False

    dev_idx = device.index
    emit_mx = (
        seg_codes_buf is not None
        and seg_swiz is not None
        and mxfp8_mode != QUANT_NONE
    )
    eff_qmode = mxfp8_mode if emit_mx else QUANT_NONE
    l1 = _post_prenorm_fused_mma_launcher(
        dev_idx, hidden, capture_aux, MMA_SLICE, bf16_1x
    )
    l2 = _collapse_norm_stats_finish_launcher(dev_idx, hidden, eff_qmode)
    collapsed_ptr = _collapsed_scratch_buf(dev_idx, hidden).data_ptr()
    accum_ptr = _accum_buf_d26(dev_idx).data_ptr()
    st_ptr = torch.cuda.current_stream(device).cuda_stream

    x_base = x.data_ptr()
    res_in_base = residual.data_ptr()
    res_out_base = residual_out.data_ptr()
    post_in_base = post_mix.data_ptr()
    comb_in_base = comb_mix.data_ptr()
    if pre_mix is None:
        pre_in_base = _select_first_stream(dev_idx).data_ptr()
        pre_stride = 0
        pre_row_bytes = 0
    else:
        pre_in_base = pre_mix.data_ptr()
        pre_stride = HC
        pre_row_bytes = HC * 4
    fn_ptr = fn_packed.data_ptr()
    nw_ptr = norm_weight.data_ptr()
    sc_ptr = hc_scale.data_ptr()
    bs_ptr = hc_base.data_ptr()
    li_base = layer_out.data_ptr()
    po_base = post_out.data_ptr()
    co_base = comb_out.data_ptr()
    preo_base = pre_out.data_ptr()
    aux_base = aux_out.data_ptr() if (capture_aux and aux_out is not None) else 0

    codes_base = (
        seg_codes_buf.data_ptr() if (emit_mx and seg_codes_buf is not None) else 0
    )
    compact_base = (
        seg_compact.data_ptr()
        if (emit_mx and seg_compact is not None)
        else 0
    )
    swiz_base = seg_swiz.data_ptr() if emit_mx and seg_swiz is not None else 0
    k_tiles = (hidden // 32 + 3) // 4
    swiz_tile_bytes = k_tiles * 512
    compact_row_bytes = hidden // 32

    x_row_bytes = hidden * 2
    res_row_bytes = HC * hidden * 2
    post_row_bytes = HC * 4
    comb_row_bytes = HC * HC * 4

    for start in range(r_start, r_end, chunk):
        end = min(start + chunk, r_end)
        cr = end - start
        groups = (cr + ROW_GROUP - 1) // ROW_GROUP
        m_tiles = _d26_prefill_m_tiles(dev_idx, hidden, groups, bf16_1x=bf16_1x)
        if emit_mx:
            rel_start = start - seg_base
            rel_end = end - seg_base
            assert rel_start % 128 == 0
            c_pad_rows = (
                (seg_m_pad - rel_start)
                if (rel_end == seg_rows and seg_m_pad > seg_rows)
                else cr
            )
            c_codes_ptr = codes_base + rel_start * hidden
            c_compact_ptr = (
                compact_base + rel_start * compact_row_bytes if compact_base else 0
            )
            c_swiz_ptr = swiz_base + (rel_start // 128) * swiz_tile_bytes
        else:
            c_pad_rows = cr
            c_codes_ptr = 0
            c_compact_ptr = 0
            c_swiz_ptr = 0

        l1.launch(
            x_base + start * x_row_bytes,
            res_in_base + start * res_row_bytes,
            post_in_base + start * post_row_bytes,
            comb_in_base + start * comb_row_bytes,
            pre_in_base + start * pre_row_bytes,
            pre_stride,
            fn_ptr,
            res_out_base + start * res_row_bytes,
            collapsed_ptr,
            aux_base + start * x_row_bytes if aux_base else 0,
            accum_ptr,
            cr,
            m_tiles,
            st_ptr,
        )
        l2.launch(
            collapsed_ptr,
            nw_ptr,
            accum_ptr,
            sc_ptr,
            bs_ptr,
            li_base + start * x_row_bytes,
            po_base + start * post_row_bytes,
            co_base + start * comb_row_bytes,
            preo_base + start * post_row_bytes,
            c_codes_ptr,
            c_compact_ptr,
            c_swiz_ptr,
            cr,
            c_pad_rows,
            norm_eps,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            st_ptr,
        )
    return True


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
            and residual.is_contiguous()
            and not torch.compiler.is_compiling()
        )
        d26_mode = (
            _d26_prefill_mhc_prenorm_mode()
            if (
                stream is None
                and defer_coefficients_out is None
                and rows > 0
                and not _d26_dbo_enabled()
                and current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
            )
            else "off"
        )
        if (
            d26_mode in ("fused", "fused_hilo")
            and D26_FUSED_MIN_ROWS_SINGLE_CHUNK <= rows <= D26_FUSED_MAX_ROWS
            and residual.ndim == 3
            and residual.shape[1] == HC
            and residual.shape[-1] % (2 * VEC * 32) == 0
        ):
            fused_res = mhc_post_pre_fused_d26(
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
                pre_mix,
                norm_weight,
                norm_eps,
                capture_aux,
                bf16_1x=(d26_mode == "fused"),
                residual_out=residual if use_inplace else None,
                mxfp8_mode=mxfp8_mode,
                mxfp8_out=mxfp8_out,
            )
            if fused_res is not None:
                return fused_res
        fallback_inplace = use_inplace and (
            stream is not None
            or _d21_mhc_post_opt_enabled()
            or _d23_mhc_opt_enabled()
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
            residual_out=residual if fallback_inplace else None,
            mxfp8_mode=mxfp8_mode,
            mxfp8_out=mxfp8_out,
        )
        if (
            d26_mode == "tail_p2"
            and rows <= D26_TAIL_P2_MAX_ROWS
            and streams.ndim == 3
            and streams.shape[1] == HC
            and streams.shape[-1] % MMA_SLICE == 0
        ):
            pdl_res = mhc_prenorm_mma_pdl(
                streams,
                fn,
                hc_scale,
                hc_base,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                sinkhorn_repeat,
            )
            if pdl_res is not None:
                post, comb, pre = pdl_res
                return streams, post.unsqueeze(-1), comb, layer_input, pre, aux
        if stream is not None and defer_coefficients_out is not None and rows > 0:
            hidden = streams.shape[-1]
            device = streams.device
            post = torch.empty((rows, HC), dtype=torch.float32, device=device)
            comb = torch.empty((rows, HC, HC), dtype=torch.float32, device=device)
            pre = torch.empty((rows, HC), dtype=torch.float32, device=device)
            groups = (rows + ROW_GROUP - 1) // ROW_GROUP
            mma = _uses_mma(HC, hidden)
            d20_atomic, d20_slice, _ = (
                _d20_mhc_coeff_plan(device.index, hidden, groups)
                if mma
                else (False, 0, 0)
            )
            if d20_atomic:
                partials = None
            else:
                slice_cols = (
                    d20_slice
                    if d20_slice > 0
                    else (_mma_slice(device.index, hidden) if mma else SLICE)
                )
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
