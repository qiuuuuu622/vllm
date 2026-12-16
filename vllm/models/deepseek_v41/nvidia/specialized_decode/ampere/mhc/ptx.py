# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Inline-PTX and CuTe DSL primitives of the SM80/SM12x mHC kernels."""

import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from vllm.cute_utils.codecs import bits_from_f32, f32_from_bits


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
def issue_words_nc(
    address: Int64, count: int, offset: int = 0, *, loc=None, ip=None
) -> list:
    """`count` (2 or 4) consecutive read-only 32-bit words pinned where
    written (`has_side_effects=True`) so LLVM/ptxas cannot hoist the load above
    `barrier()` or `griddepcontrol_wait()` into a higher-register region.
    Optional compile-time byte `offset` folds into PTX `[addr+offset]` so LLVM
    LICM cannot materialize and hoist separate 64-bit pointers across loops."""
    registers = ", ".join(f"${i}" for i in range(count))
    addr_expr = f"[${count}+{offset}]" if offset else f"[${count}]"
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * count),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.v{count}.u32 {{{registers}}}, {addr_expr};",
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
def issue_words_cs(
    address: Int64, count: int, offset: int = 0, *, loc=None, ip=None
) -> list:
    """`count` (2 or 4) consecutive 32-bit words with cache-streaming
    (evict-first) hint, pinned where written (`has_side_effects=True`) so
    LLVM/ptxas cannot hoist above `barrier()` or `griddepcontrol_wait()`.
    Optional compile-time byte `offset` folds into PTX `[addr+offset]`."""
    registers = ", ".join(f"${i}" for i in range(count))
    addr_expr = f"[${count}+{offset}]" if offset else f"[${count}]"
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * count),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"ld.global.cs.v{count}.u32 {{{registers}}}, {addr_expr};",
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
def issue_weights4(address: Int64, offset: int = 0, *, loc=None, ip=None) -> list:
    """Four FP32 weights in one coalesced read-only vector load, pinned where
    written so the batch stays in flight while the first row group stages.
    Optional compile-time byte `offset` folds into PTX `[addr+offset]`."""
    addr_expr = f"[$4+{offset}]" if offset else "[$4]"
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"ld.global.nc.v4.f32 {{$0, $1, $2, $3}}, {addr_expr};",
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
def store_words_cs(
    address: Int64, words: list, offset: int = 0, *, loc=None, ip=None
) -> None:
    """Store 2 or 4 consecutive 32-bit words with cache-streaming (evict-first)
    hint. Optional compile-time byte `offset` folds into PTX `[addr+offset]`."""
    count = len(words)
    registers = ", ".join(f"${i + 1}" for i in range(count))
    addr_expr = f"[$0+{offset}]" if offset else "[$0]"
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            *(Uint32(word).ir_value(loc=loc, ip=ip) for word in words),
        ],
        f"st.global.cs.v{count}.u32 {addr_expr}, {{{registers}}};",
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
def shfl_idx_u32(value: Uint32, source_lane: Int32, *, loc=None, ip=None) -> Uint32:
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
