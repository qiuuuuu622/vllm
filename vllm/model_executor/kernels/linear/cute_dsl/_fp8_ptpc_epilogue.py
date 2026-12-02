# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-token/channel scaling, optional bias, and PTPC output conversion."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int64

from vllm.cute_utils.cvt import bf16x2_to_fp32x2, fp32x2_to_bf16x2

from ._fp8_ptpc_ptx import (
    f16x2_to_fp32x2,
    fp32x2_to_f16x2,
    load_global_f32,
    load_global_v2_u32,
    load_global_v4_f32,
    store_pair,
)


@cute.jit
def scale_and_store(
    layout: cutlass.Constexpr,
    sums,
    r,
    col,
    sa_ptr,
    sb_ptr,
    bias_ptr,
    y_ptr,
    y_stride,
    sa_is_vec,
    sb_is_vec,
):
    sa_off = Int64(r) * 4 if sa_is_vec != 0 else Int64(0)
    sa = load_global_f32(sa_ptr + sa_off)
    v0 = Float32(0.0)
    v1 = Float32(0.0)
    v2 = Float32(0.0)
    v3 = Float32(0.0)
    if sb_is_vec != 0:
        sb = load_global_v4_f32(sb_ptr + Int64(col) * 4)
        v0 = sums[0] * sa * sb[0]
        v1 = sums[1] * sa * sb[1]
        v2 = sums[2] * sa * sb[2]
        v3 = sums[3] * sa * sb[3]
    else:
        sc = sa * load_global_f32(sb_ptr)
        v0 = sums[0] * sc
        v1 = sums[1] * sc
        v2 = sums[2] * sc
        v3 = sums[3] * sc

    if cutlass.const_expr(layout.has_bias):
        bw = load_global_v2_u32(bias_ptr + Int64(col) * 2)
        if cutlass.const_expr(layout.is_bf16):
            b0, b1 = bf16x2_to_fp32x2(bw[0])
            b2, b3 = bf16x2_to_fp32x2(bw[1])
        else:
            b0, b1 = f16x2_to_fp32x2(bw[0])
            b2, b3 = f16x2_to_fp32x2(bw[1])
        v0 = v0 + b0
        v1 = v1 + b1
        v2 = v2 + b2
        v3 = v3 + b3

    if cutlass.const_expr(layout.is_bf16):
        lo = fp32x2_to_bf16x2(v0, v1)
        hi = fp32x2_to_bf16x2(v2, v3)
    else:
        lo = fp32x2_to_f16x2(v0, v1)
        hi = fp32x2_to_f16x2(v2, v3)
    store_pair(y_ptr + (Int64(r) * Int64(y_stride) + Int64(col)) * 2, lo, hi)
