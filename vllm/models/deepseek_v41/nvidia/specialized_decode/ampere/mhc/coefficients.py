# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Scalar coefficient kernel: RMS statistics and the mixing coefficients."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from vllm.cute_utils.codecs import store_u32
from .ptx import (
    fence_gpu,
    fma,
    issue_weights4,
    issue_words_nc,
    load_weights4,
    load_words_nc,
    pack,
    store_f32,
    ticket,
    unpack,
)
from .common import (
    COEF_THREADS,
    COEF_WARPS,
    HC,
    MIXES,
    MIXES_PER_WARP,
    ROW_GROUP,
    SLICE,
    STATS,
    _finish_row_group,
    _sum_strided_partials,
    transpose_sum,
)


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
                xs = unpack(issue_words_nc(x + (Int64(row) * hidden + column) * 2, 2))
                q = issue_weights4(post + Int64(row) * (HC * 4))
                c = [
                    issue_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                    for k in range(HC)
                ]
            else:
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
