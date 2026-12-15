# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""MMA coefficient kernels, with plain and atomic cross-CTA accumulation."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from vllm.cute_utils.codecs import store_u32
from .ptx import (
    bf16_high,
    bf16_low,
    fence_gpu,
    fma,
    issue_weights4,
    issue_words_nc,
    load_f32_cg,
    load_weights4,
    load_words_nc,
    mma_bf16,
    pack,
    pack_bf16x2,
    red_add_f32,
    store_f32,
    store_f32_cg,
    ticket,
    unpack,
)
from .common import (
    COEF_THREADS,
    COEF_WARPS,
    HC,
    MIXES,
    MMA_N_TILES,
    MMA_ROW_THREADS,
    MMA_SLICE,
    ROW_GROUP,
    STATS,
    VEC,
    _weight_swizzle_col,
    warp_sum,
)
from .coefficients import (
    Coefficients,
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
                xs = unpack(issue_words_nc(x + (Int64(row) * hidden + column) * 2, 4))
                q = issue_weights4(post + Int64(row) * (HC * 4))
                c = [
                    issue_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                    for k in range(HC)
                ]
            else:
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
                        x,
                        residual,
                        post,
                        comb,
                        row,
                        cta * self.slice_cols + 4 * row_tid,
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
