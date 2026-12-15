# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""StatsFinish kernels: reduce the per-slice statistics into coefficients."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from .ptx import (
    fma,
    load_f32,
    rcp,
    shfl_idx_f32,
    store_f32,
)
from .common import (
    COEF_THREADS,
    HC,
    MIXES,
    ROW_GROUP,
    STATS,
    _finish_row_group,
    column_sum,
    sigmoid,
    warp_sum,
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
