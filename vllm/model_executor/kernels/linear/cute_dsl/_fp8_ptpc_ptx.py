# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inline PTX primitives for SM89/SM120 FP8 W8A8 CuTeDSL GEMM kernels."""

from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _asm(result, operands, text, constraints, side_effects, loc, ip):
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
    return [
        wrap(llvm.extractvalue(kind, loaded, [i], loc=loc, ip=ip)) for i in range(count)
    ]


@dsl_user_op
def cp_async_cg_16(smem: Int32, gmem: Int64, *, loc=None, ip=None) -> None:
    """16-byte L1-bypassed async copy from global to shared memory."""
    _asm(
        None,
        [Int32(smem).ir_value(loc=loc, ip=ip), Int64(gmem).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        True,
        loc,
        ip,
    )


@dsl_user_op
def cp_async_ca_16_pred(
    smem: Int32, gmem: Int64, size: Int32, *, loc=None, ip=None
) -> None:
    """16-byte L1-cached async copy with zero-fill when `size == 0`."""
    _asm(
        None,
        [
            Int32(smem).ir_value(loc=loc, ip=ip),
            Int64(gmem).ir_value(loc=loc, ip=ip),
            Int32(size).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def ldmatrix_x4(smem: Int32, *, loc=None, ip=None) -> list:
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(smem).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc,
        ip,
    )
    return _words(loaded, 4, T.i32(), Uint32, loc, ip)


@dsl_user_op
def ldmatrix_x2(smem: Int32, *, loc=None, ip=None) -> list:
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int32(smem).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        True,
        loc,
        ip,
    )
    return _words(loaded, 2, T.i32(), Uint32, loc, ip)


@dsl_user_op
def mma_e4m3(c: list, a: list, b: list, *, loc=None, ip=None) -> list:
    """`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`."""
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (*a, *b)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in c],
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc,
        ip,
    )
    return _words(loaded, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def load_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            True,
            loc,
            ip,
        )
    )


@dsl_user_op
def load_global_v4_f32(addr: Int64, *, loc=None, ip=None) -> list:
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return _words(loaded, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def load_global_v2_u32(addr: Int64, *, loc=None, ip=None) -> list:
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        True,
        loc,
        ip,
    )
    return _words(loaded, 2, T.i32(), Uint32, loc, ip)


@dsl_user_op
def load_partials(addr: Int64, *, loc=None, ip=None) -> list:
    loaded = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        True,
        loc,
        ip,
    )
    return _words(loaded, 4, T.f32(), Float32, loc, ip)


@dsl_user_op
def store_partials(addr: Int64, values: list, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        True,
        loc,
        ip,
    )


@dsl_user_op
def store_pair(addr: Int64, low: Uint32, high: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(low).ir_value(loc=loc, ip=ip),
            Uint32(high).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def fp32x2_to_f16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    out = _asm(
        T.i32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "cvt.rn.f16x2.f32 $0, $2, $1;",
        "=r,f,f",
        False,
        loc,
        ip,
    )
    return Uint32(out)


@dsl_user_op
def f16x2_to_fp32x2(word: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    out = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $2; "
        "cvt.f32.f16 $0, lo; cvt.f32.f16 $1, hi; }",
        "=f,=f,r",
        False,
        loc,
        ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )
