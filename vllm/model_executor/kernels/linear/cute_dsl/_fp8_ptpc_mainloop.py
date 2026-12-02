# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 PTPC MMA pipeline and ordered Split-K reduction."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from vllm.cute_utils.codecs import store_u32, ticket

from ._fp8_ptpc_epilogue import scale_and_store
from ._fp8_ptpc_layout import TILE_M, TILE_N
from ._fp8_ptpc_pipeline import issue_a, issue_b
from ._fp8_ptpc_ptx import (
    ldmatrix_x2,
    ldmatrix_x4,
    load_partials,
    mma_e4m3,
    store_partials,
)

_SmemAllocator = getattr(
    getattr(cutlass, "memory", None), "SmemAllocator", cutlass.utils.SmemAllocator
)


@cute.kernel
def fp8_ptpc_mainloop(
    layout: cutlass.Constexpr,
    a_ptr: Int64,
    b_ptr: Int64,
    sa_ptr: Int64,
    sb_ptr: Int64,
    bias_ptr: Int64,
    y_ptr: Int64,
    partials: Int64,
    counters: Int64,
    rows: Int32,
    a_stride: Int32,
    y_stride: Int32,
    sa_is_vec: Int32,
    sb_is_vec: Int32,
    Storage: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    n_blk, split, _ = cute.arch.block_idx()
    warp = tid // 32
    lane = tid % 32
    wn = warp % layout.warps_n
    wk = warp // layout.warps_n
    g = lane // 4
    q = lane % 4

    smem = _SmemAllocator()
    storage = smem.allocate(Storage)
    base_smem = Int32(storage.buf.data_ptr().toint())

    b_swiz_q = q ^ (g >> 1)
    b_smem_off0 = g * 64 + b_swiz_q * 16
    b_smem_off1 = (g + 8) * 64 + b_swiz_q * 16
    b_warp_smem_base = warp * (layout.b_tiles_n * 1024)

    ldm_b_row = lane % 16
    ldm_b_sub = lane // 16
    ldm_b_off_kh0 = ldm_b_row * 64 + (ldm_b_sub ^ ((ldm_b_row & 7) >> 1)) * 16
    ldm_b_off_kh1 = ldm_b_row * 64 + ((2 + ldm_b_sub) ^ ((ldm_b_row & 7) >> 1)) * 16

    ldm_a_row = lane % 8
    ldm_a_sub = (lane // 8) % 2
    ldm_a_off_kh0 = ldm_a_row * 64 + (ldm_a_sub ^ (ldm_a_row >> 1)) * 16
    ldm_a_off_kh1 = ldm_a_row * 64 + ((2 + ldm_a_sub) ^ (ldm_a_row >> 1)) * 16

    n0 = n_blk * layout.cta_n
    warp_n0 = n0 + wn * (layout.b_tiles_n * TILE_N)
    k_split_base = split * (layout.k_iters * layout.cta_k)

    acc = cute.make_rmem_tensor(
        cute.make_layout((layout.b_tiles_n, layout.x_tiles, 4)), Float32
    )
    acc.fill(0.0)

    prefetch_stages = min(layout.stages - 1, layout.k_iters)
    if cutlass.const_expr(layout.pdl):
        issue_b(
            layout,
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
            Int32(0),
            Int32(0),
        )
        cute.arch.griddepcontrol_wait()
        issue_a(
            layout,
            base_smem,
            a_ptr,
            a_stride,
            rows,
            tid,
            k_split_base,
            Int32(0),
            Int32(0),
        )
        cute.arch.cp_async_commit_group()
        for s in cutlass.range_constexpr(1, prefetch_stages):
            issue_b(
                layout,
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
                Int32(s),
                Int32(s),
            )
            issue_a(
                layout,
                base_smem,
                a_ptr,
                a_stride,
                rows,
                tid,
                k_split_base,
                Int32(s),
                Int32(s),
            )
            cute.arch.cp_async_commit_group()
    else:
        for s in cutlass.range_constexpr(prefetch_stages):
            issue_b(
                layout,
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
                Int32(s),
                Int32(s),
            )
            issue_a(
                layout,
                base_smem,
                a_ptr,
                a_stride,
                rows,
                tid,
                k_split_base,
                Int32(s),
                Int32(s),
            )
            cute.arch.cp_async_commit_group()

    for ki in range(layout.k_iters):
        next_ki = ki + prefetch_stages
        if next_ki < layout.k_iters:
            next_st = next_ki % layout.stages
            issue_b(
                layout,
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
                next_st,
                next_ki,
            )
            issue_a(
                layout,
                base_smem,
                a_ptr,
                a_stride,
                rows,
                tid,
                k_split_base,
                next_st,
                next_ki,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(prefetch_stages)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        cur_st = ki % layout.stages
        st_base = base_smem + cur_st * layout.stage_bytes
        st_a_base = st_base + layout.b_stage_bytes + wk * layout.x_rows * 64

        for bt in cutlass.range_constexpr(layout.b_tiles_n):
            b_s = st_base + b_warp_smem_base + bt * 1024
            a0_frag = ldmatrix_x4(b_s + ldm_b_off_kh0)
            a1_frag = ldmatrix_x4(b_s + ldm_b_off_kh1)
            for xt in cutlass.range_constexpr(layout.x_tiles):
                a_s = st_a_base + xt * TILE_M * 64
                b0_frag = ldmatrix_x2(a_s + ldm_a_off_kh0)
                b1_frag = ldmatrix_x2(a_s + ldm_a_off_kh1)
                c = [acc[bt, xt, j] for j in range(4)]
                c = mma_e4m3(c, a0_frag, b0_frag)
                c = mma_e4m3(c, a1_frag, b1_frag)
                for j in cutlass.range_constexpr(4):
                    acc[bt, xt, j] = c[j]

        cute.arch.barrier()

    red = storage.buf.get_tensor(
        cute.make_layout(
            (layout.warps_k, layout.x_rows, layout.cta_n),
            stride=(layout.x_rows * layout.red_stride, layout.red_stride, 1),
        ),
        dtype=Float32,
    )
    for bt in cutlass.range_constexpr(layout.b_tiles_n):
        n_local = (wn * layout.b_tiles_n + bt) * TILE_N
        for xt in cutlass.range_constexpr(layout.x_tiles):
            for j in cutlass.range_constexpr(4):
                x_r = xt * TILE_M + 2 * q + (j % 2)
                red[wk, x_r, n_local + g + 8 * (j // 2)] = acc[bt, xt, j]
    cute.arch.barrier()

    quads = layout.cta_n // 4
    total = layout.x_rows * quads
    trips = (total + layout.threads - 1) // layout.threads

    if cutlass.const_expr(layout.splits == 1):
        for it in cutlass.range_constexpr(trips):
            c = tid + it * layout.threads
            r = c // quads
            v = (c % quads) * 4
            if c < total and r < rows:
                sums = [red[0, r, v + e] for e in range(4)]
                for w in cutlass.range_constexpr(1, layout.warps_k):
                    for e in cutlass.range_constexpr(4):
                        sums[e] = sums[e] + red[w, r, v + e]
                scale_and_store(
                    layout,
                    sums,
                    r,
                    n0 + v,
                    sa_ptr,
                    sb_ptr,
                    bias_ptr,
                    y_ptr,
                    y_stride,
                    sa_is_vec,
                    sb_is_vec,
                )
    else:
        for it in cutlass.range_constexpr(trips):
            c = tid + it * layout.threads
            r = c // quads
            v = (c % quads) * 4
            if c < total and r < rows:
                sums = [red[0, r, v + e] for e in range(4)]
                for w in cutlass.range_constexpr(1, layout.warps_k):
                    for e in cutlass.range_constexpr(4):
                        sums[e] = sums[e] + red[w, r, v + e]
                store_partials(
                    partials
                    + ((Int64(split) * layout.x_rows + r) * layout.n + Int64(n0 + v))
                    * 4,
                    sums,
                )
        last = storage.last.get_tensor(cute.make_layout(1))
        cute.arch.fence_acq_rel_gpu()
        cute.arch.barrier()
        counter = counters + Int64(n_blk) * 4
        if tid == 0:
            last[0] = Int32(0)
            if ticket(counter) == Uint32(layout.splits - 1):
                last[0] = Int32(1)
        cute.arch.barrier()
        if last[0] == 1:
            cute.arch.fence_acq_rel_gpu()
            split_bytes = layout.x_rows * layout.n * 4
            for it in cutlass.range_constexpr(trips):
                c = tid + it * layout.threads
                r = c // quads
                v = (c % quads) * 4
                if c < total and r < rows:
                    base = partials + (Int64(r) * layout.n + Int64(n0 + v)) * 4
                    loaded = [
                        load_partials(base + Int64(s * split_bytes))
                        for s in range(layout.splits)
                    ]
                    sums = loaded[0]
                    for s in cutlass.range_constexpr(1, layout.splits):
                        for e in cutlass.range_constexpr(4):
                            sums[e] = sums[e] + loaded[s][e]
                    scale_and_store(
                        layout,
                        sums,
                        r,
                        n0 + v,
                        sa_ptr,
                        sb_ptr,
                        bias_ptr,
                        y_ptr,
                        y_stride,
                        sa_is_vec,
                        sb_is_vec,
                    )
            cute.arch.barrier()
            if tid == 0:
                store_u32(counter, Uint32(0))

    if cutlass.const_expr(layout.pdl):
        cute.arch.griddepcontrol_launch_dependents()
