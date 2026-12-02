# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL kernel for SM120 small-M W8A8 FP8 per-token / per-channel Split-K GEMM."""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from vllm.cute_utils.codecs import store_u32, ticket
from vllm.cute_utils.cvt import bf16x2_to_fp32x2, fp32x2_to_bf16x2

from ._fp8_ptpc_ptx import (
    cp_async_ca_16_pred,
    cp_async_cg_16,
    f16x2_to_fp32x2,
    fp32x2_to_f16x2,
    ldmatrix_x2,
    ldmatrix_x4,
    load_global_f32,
    load_global_v2_u32,
    load_global_v4_f32,
    load_partials,
    mma_e4m3,
    store_pair,
    store_partials,
)

TILE_N = 16
TILE_M = 8
K_TILE = 64

_SmemAllocator = getattr(
    getattr(cutlass, "memory", None), "SmemAllocator", cutlass.utils.SmemAllocator
)


@dataclass(frozen=True)
class PtpcConfig:
    warps_n: int
    warps_k: int
    splits: int
    stages: int = 3
    b_tiles_n: int = 1


class Fp8PtpcGemm:
    """Compute `Y [M, N] = (As * A) @ (Bs * B)^T + bias` for small `M`."""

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

    @cute.jit
    def __call__(
        self,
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
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            buf: cute.struct.Align[cute.struct.MemRange[Uint32, self.buf_words], 16]
            last: cute.struct.MemRange[Int32, 1]

        self.kernel(
            a_ptr,
            b_ptr,
            sa_ptr,
            sb_ptr,
            bias_ptr,
            y_ptr,
            partials,
            counters,
            rows,
            a_stride,
            y_stride,
            sa_is_vec,
            sb_is_vec,
            Storage,
        ).launch(
            grid=(self.n_blocks, self.splits, 1),
            block=[self.threads, 1, 1],
            smem=Storage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.jit
    def _issue_b(
        self,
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
        st_base = base_smem + stage_idx * self.stage_bytes
        k_col = k_split_base + k_iter * self.cta_k + wk * K_TILE + q * 16
        for bt in cutlass.range_constexpr(self.b_tiles_n):
            r0 = warp_n0 + bt * TILE_N + g
            g0 = b_ptr + Int64(r0) * Int64(self.k) + Int64(k_col)
            g1 = g0 + Int64(8 * self.k)
            s_tile = st_base + b_warp_smem_base + bt * 1024
            cp_async_cg_16(s_tile + b_smem_off0, g0)
            cp_async_cg_16(s_tile + b_smem_off1, g1)

    @cute.jit
    def _issue_a(
        self,
        base_smem,
        a_ptr,
        a_stride,
        rows,
        tid,
        k_split_base,
        stage_idx,
        k_iter,
    ):
        st_a_base = base_smem + stage_idx * self.stage_bytes + self.b_stage_bytes
        k_base = k_split_base + k_iter * self.cta_k
        for it in cutlass.range_constexpr(self.a_trips):
            v = tid + it * self.threads
            if v < self.a_vecs_per_stage:
                c4 = v % 4
                rem = v // 4
                r = rem % self.x_rows
                aw = rem // self.x_rows
                swiz_c = c4 ^ ((r & 7) >> 1)
                s_addr = st_a_base + (aw * self.x_rows + r) * 64 + swiz_c * 16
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

    @cute.jit
    def _scale_and_store(
        self,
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

        if cutlass.const_expr(self.has_bias):
            bw = load_global_v2_u32(bias_ptr + Int64(col) * 2)
            if cutlass.const_expr(self.is_bf16):
                b0, b1 = bf16x2_to_fp32x2(bw[0])
                b2, b3 = bf16x2_to_fp32x2(bw[1])
            else:
                b0, b1 = f16x2_to_fp32x2(bw[0])
                b2, b3 = f16x2_to_fp32x2(bw[1])
            v0 = v0 + b0
            v1 = v1 + b1
            v2 = v2 + b2
            v3 = v3 + b3

        if cutlass.const_expr(self.is_bf16):
            lo = fp32x2_to_bf16x2(v0, v1)
            hi = fp32x2_to_bf16x2(v2, v3)
        else:
            lo = fp32x2_to_f16x2(v0, v1)
            hi = fp32x2_to_f16x2(v2, v3)
        store_pair(y_ptr + (Int64(r) * Int64(y_stride) + Int64(col)) * 2, lo, hi)

    @cute.kernel
    def kernel(
        self,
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
        wn = warp % self.warps_n
        wk = warp // self.warps_n
        g = lane // 4
        q = lane % 4

        smem = _SmemAllocator()
        storage = smem.allocate(Storage)
        base_smem = Int32(storage.buf.data_ptr().toint())

        b_swiz_q = q ^ (g >> 1)
        b_smem_off0 = g * 64 + b_swiz_q * 16
        b_smem_off1 = (g + 8) * 64 + b_swiz_q * 16
        b_warp_smem_base = warp * (self.b_tiles_n * 1024)

        ldm_b_row = lane % 16
        ldm_b_sub = lane // 16
        ldm_b_off_kh0 = ldm_b_row * 64 + (ldm_b_sub ^ ((ldm_b_row & 7) >> 1)) * 16
        ldm_b_off_kh1 = ldm_b_row * 64 + ((2 + ldm_b_sub) ^ ((ldm_b_row & 7) >> 1)) * 16

        ldm_a_row = lane % 8
        ldm_a_sub = (lane // 8) % 2
        ldm_a_off_kh0 = ldm_a_row * 64 + (ldm_a_sub ^ (ldm_a_row >> 1)) * 16
        ldm_a_off_kh1 = ldm_a_row * 64 + ((2 + ldm_a_sub) ^ (ldm_a_row >> 1)) * 16

        n0 = n_blk * self.cta_n
        warp_n0 = n0 + wn * (self.b_tiles_n * TILE_N)
        k_split_base = split * (self.k_iters * self.cta_k)

        acc = cute.make_rmem_tensor(
            cute.make_layout((self.b_tiles_n, self.x_tiles, 4)), Float32
        )
        acc.fill(0.0)

        prefetch_stages = min(self.stages - 1, self.k_iters)
        if cutlass.const_expr(self.pdl):
            self._issue_b(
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
            self._issue_a(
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
                self._issue_b(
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
                self._issue_a(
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
                self._issue_b(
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
                self._issue_a(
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

        for ki in range(self.k_iters):
            next_ki = ki + prefetch_stages
            if next_ki < self.k_iters:
                next_st = next_ki % self.stages
                self._issue_b(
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
                self._issue_a(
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

            cur_st = ki % self.stages
            st_base = base_smem + cur_st * self.stage_bytes
            st_a_base = st_base + self.b_stage_bytes + wk * self.x_rows * 64

            for bt in cutlass.range_constexpr(self.b_tiles_n):
                b_s = st_base + b_warp_smem_base + bt * 1024
                a0_frag = ldmatrix_x4(b_s + ldm_b_off_kh0)
                a1_frag = ldmatrix_x4(b_s + ldm_b_off_kh1)
                for xt in cutlass.range_constexpr(self.x_tiles):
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
                (self.warps_k, self.x_rows, self.cta_n),
                stride=(self.x_rows * self.red_stride, self.red_stride, 1),
            ),
            dtype=Float32,
        )
        for bt in cutlass.range_constexpr(self.b_tiles_n):
            n_local = (wn * self.b_tiles_n + bt) * TILE_N
            for xt in cutlass.range_constexpr(self.x_tiles):
                for j in cutlass.range_constexpr(4):
                    x_r = xt * TILE_M + 2 * q + (j % 2)
                    red[wk, x_r, n_local + g + 8 * (j // 2)] = acc[bt, xt, j]
        cute.arch.barrier()

        quads = self.cta_n // 4
        total = self.x_rows * quads
        trips = (total + self.threads - 1) // self.threads

        if cutlass.const_expr(self.splits == 1):
            for it in cutlass.range_constexpr(trips):
                c = tid + it * self.threads
                r = c // quads
                v = (c % quads) * 4
                if c < total and r < rows:
                    sums = [red[0, r, v + e] for e in range(4)]
                    for w in cutlass.range_constexpr(1, self.warps_k):
                        for e in cutlass.range_constexpr(4):
                            sums[e] = sums[e] + red[w, r, v + e]
                    self._scale_and_store(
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
                c = tid + it * self.threads
                r = c // quads
                v = (c % quads) * 4
                if c < total and r < rows:
                    sums = [red[0, r, v + e] for e in range(4)]
                    for w in cutlass.range_constexpr(1, self.warps_k):
                        for e in cutlass.range_constexpr(4):
                            sums[e] = sums[e] + red[w, r, v + e]
                    store_partials(
                        partials
                        + ((Int64(split) * self.x_rows + r) * self.n + Int64(n0 + v))
                        * 4,
                        sums,
                    )
            last = storage.last.get_tensor(cute.make_layout(1))
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier()
            counter = counters + Int64(n_blk) * 4
            if tid == 0:
                last[0] = Int32(0)
                if ticket(counter) == Uint32(self.splits - 1):
                    last[0] = Int32(1)
            cute.arch.barrier()
            if last[0] == 1:
                cute.arch.fence_acq_rel_gpu()
                split_bytes = self.x_rows * self.n * 4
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
                        self._scale_and_store(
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

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
