# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Asynchronous operand staging for the SM120 PTPC mainloop."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from ._fp8_ptpc_layout import K_TILE, TILE_N
from ._fp8_ptpc_ptx import cp_async_ca_16_pred, cp_async_cg_16


@cute.jit
def issue_b(
    layout: cutlass.Constexpr,
    base_smem,
    b_ptr,
    warp_n0,
    k_split_base,
    wk,
    g,
    q,
    b_warp_smem_base,
    b_smem_off0,
    b_smem_off1,
    stage_idx,
    k_iter,
):
    st_base = base_smem + stage_idx * layout.stage_bytes
    k_col = k_split_base + k_iter * layout.cta_k + wk * K_TILE + q * 16
    for bt in cutlass.range_constexpr(layout.b_tiles_n):
        r0 = warp_n0 + bt * TILE_N + g
        g0 = b_ptr + Int64(r0) * Int64(layout.k) + Int64(k_col)
        g1 = g0 + Int64(8 * layout.k)
        s_tile = st_base + b_warp_smem_base + bt * 1024
        cp_async_cg_16(s_tile + b_smem_off0, g0)
        cp_async_cg_16(s_tile + b_smem_off1, g1)


@cute.jit
def issue_a(
    layout: cutlass.Constexpr,
    base_smem,
    a_ptr,
    a_stride,
    rows,
    tid,
    k_split_base,
    stage_idx,
    k_iter,
):
    st_a_base = base_smem + stage_idx * layout.stage_bytes + layout.b_stage_bytes
    k_base = k_split_base + k_iter * layout.cta_k
    for it in cutlass.range_constexpr(layout.a_trips):
        v = tid + it * layout.threads
        if v < layout.a_vecs_per_stage:
            c4 = v % 4
            rem = v // 4
            r = rem % layout.x_rows
            aw = rem // layout.x_rows
            swiz_c = c4 ^ ((r & 7) >> 1)
            s_addr = st_a_base + (aw * layout.x_rows + r) * 64 + swiz_c * 16
            g_addr = a_ptr
            sz = Int32(0)
            if r < rows:
                g_addr = (
                    a_ptr
                    + Int64(r) * Int64(a_stride)
                    + Int64(k_base + aw * K_TILE + c4 * 16)
                )
                sz = Int32(16)
            cp_async_ca_16_pred(s_addr, g_addr, sz)
