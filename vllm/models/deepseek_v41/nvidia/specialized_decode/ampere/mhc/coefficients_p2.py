# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Phase-2 coefficient kernel with prepacked weights and split accumulation."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from .ptx import (
    bf16_high,
    bf16_low,
    fence_gpu,
    fma,
    issue_weights4,
    issue_words_nc,
    load_f32,
    load_f32_cg,
    load_words_nc,
    mma_bf16,
    pack_bf16x2,
    pack_f32x2_u64,
    rcp,
    red_add_f32,
    selp_even_u32,
    shfl_idx_f32,
    shfl_idx_u32,
    store_f32,
    store_f32_cg,
    store_u32_cg,
    ticket,
    unpack,
    unpack_u64_f32x2,
)
from .common import (
    COEF_THREADS,
    COEF_WARPS,
    HC,
    MMA_N_TILES,
    MMA_ROW_THREADS,
    MMA_SLICE,
    ROW_GROUP,
    VEC,
    column_sum,
    sigmoid,
    warp_sum,
)
from .coefficients import (
    Coefficients,
)
from .coefficients_mma import (
    CoefficientsMma,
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
        bf16_1x: bool = False,
    ):
        Coefficients.__init__(self, hidden, HC, has_post)
        assert slice_cols in (32, 64, MMA_SLICE, 256)
        assert hidden % slice_cols == 0
        assert not (slice_cols == 256 and not prepacked)
        assert not (bf16_1x and not prepacked)
        self.slice_cols = slice_cols
        self.prepacked = prepacked
        self.use_pdl = use_pdl
        self.bf16_1x = bf16_1x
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
        hi0 = selp_even_u32(shfl_idx_u32(hi_p0, src0), shfl_idx_u32(hi_p1, src0), t)
        hi1 = selp_even_u32(shfl_idx_u32(hi_p0, src1), shfl_idx_u32(hi_p1, src1), t)
        lo0 = selp_even_u32(shfl_idx_u32(lo_p0, src0), shfl_idx_u32(lo_p1, src0), t)
        lo1 = selp_even_u32(shfl_idx_u32(lo_p0, src1), shfl_idx_u32(lo_p1, src1), t)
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
            # 3-stage software-pipelined B-fragment ring buffer keeps peak
            # registers low while overlapping `kt=0..2` with group-0 staging
            # and `kt+3` with `kt` MMAs.
            words_per_tile = 2 if self.bf16_1x else 4
            elem_bytes = 8 if self.bf16_1x else 16
            n_terms = 1 if self.bf16_1x else 2
            warp_tile_base = (
                fn
                + (
                    (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                    + lane
                )
                * elem_bytes
            )
            b_pipe = cute.make_rmem_tensor(
                cute.make_layout((P2_S256_PIPE_STAGES, MMA_N_TILES, words_per_tile)),
                Uint32,
            )
            for kt_p in cutlass.range_constexpr(P2_S256_PIPE_STAGES):
                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_idx = kt_p * MMA_N_TILES + nt
                    words = issue_words_nc(
                        warp_tile_base,
                        words_per_tile,
                        tile_idx * (32 * elem_bytes),
                    )
                    for q in cutlass.range_constexpr(words_per_tile):
                        b_pipe[kt_p, nt, q] = words[q]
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
                            words = issue_words_nc(
                                warp_tile_base,
                                words_per_tile,
                                tile_idx * (32 * elem_bytes),
                            )
                            for q in cutlass.range_constexpr(words_per_tile):
                                b_pipe[kt_p, nt, q] = words[q]

                acc = cute.make_rmem_tensor(
                    cute.make_layout((MMA_N_TILES, n_terms, 4)), Float32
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
                        c0 = mma_bf16([acc[nt, 0, e] for e in range(4)], a, hi)
                        for e in cutlass.range_constexpr(4):
                            acc[nt, 0, e] = c0[e]
                        if cutlass.const_expr(not self.bf16_1x):
                            lo = [b_pipe[slot, nt, 2], b_pipe[slot, nt, 3]]
                            c1 = mma_bf16([acc[nt, 1, e] for e in range(4)], a, lo)
                            for e in cutlass.range_constexpr(4):
                                acc[nt, 1, e] = c1[e]
                    if cutlass.const_expr(kt + P2_S256_PIPE_STAGES < self.k_tiles):
                        nxt_kt = kt + P2_S256_PIPE_STAGES
                        for nt in cutlass.range_constexpr(MMA_N_TILES):
                            tile_idx = nxt_kt * MMA_N_TILES + nt
                            words = issue_words_nc(
                                warp_tile_base,
                                words_per_tile,
                                tile_idx * (32 * elem_bytes),
                            )
                            for q in cutlass.range_constexpr(words_per_tile):
                                b_pipe[slot, nt, q] = words[q]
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
        elif cutlass.const_expr(self.prepacked and self.bf16_1x):
            # 32/64/128-col single-BF16 pre-packed persistent-weight path
            # (`0.98 MB` weight read, 1 MMA term, zero `w_lo` / `acc[:, 1]` regs).
            w_hi = cute.make_rmem_tensor(
                cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
            )
            warp_tile_base = (
                fn
                + (
                    (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                    + lane
                )
                * 8
            )
            for kt in cutlass.range_constexpr(self.k_tiles):
                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_idx = kt * MMA_N_TILES + nt
                    pair = issue_words_nc(warp_tile_base, 2, tile_idx * (32 * 8))
                    w_hi[kt, nt, 0] = pair[0]
                    w_hi[kt, nt, 1] = pair[1]
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            self.stage_group(
                sValues, x, residual, post, comb, cta, group0, rows, tid, local
            )
            cute.arch.barrier()

            for i in cutlass.range(my_groups, unroll=1):
                group = g_start + (cta + i) % my_groups
                first = group * ROW_GROUP
                acc = cute.make_rmem_tensor(
                    cute.make_layout((MMA_N_TILES, 1, 4)), Float32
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
                        c = mma_bf16([acc[nt, 0, e] for e in range(4)], a, hi)
                        for e in cutlass.range_constexpr(4):
                            acc[nt, 0, e] = c[e]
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
            # 32/64/128-col dual-BF16 `(hi, lo)` persistent-weight path (`k_tiles` in 1, 2, 4):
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
                warp_tile_base = (
                    fn
                    + (
                        (Int64(cta) * COEF_WARPS + warp)
                        * (self.k_tiles * MMA_N_TILES * 32)
                        + lane
                    )
                    * 16
                )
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
                                + (Int64(mix) * self.width + warp_k_base + kt * 16) * 4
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
                                + (Int64(mix) * self.width + warp_k_base + kt * 16) * 4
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
                            c = mma_bf16([acc[nt, term, e] for e in range(4)], a, b)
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
            if cutlass.const_expr(self.bf16_1x):
                sWarpMixes[tile_base + g * 4 + t] = pack_f32x2_u64(
                    acc[nt, 0, 0],
                    acc[nt, 0, 1],
                )
                sWarpMixes[tile_base + (g + 8) * 4 + t] = pack_f32x2_u64(
                    acc[nt, 0, 2],
                    acc[nt, 0, 3],
                )
            else:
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
        `slice_cols` in 32, 64, 128) so loads overlap with `fence_gpu + ticket`."""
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
        if cutlass.const_expr(self.slice_cols == 32):
            row_tid = tid % MMA_ROW_THREADS
            j = row_tid // 4
            vec = row_tid % 4
            col = cta * self.slice_cols + VEC * vec
            return [
                issue_words_nc(
                    residual + ((Int64(row) * HC + j) * self.hidden + col) * 2, 4
                )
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
        elif cutlass.const_expr(self.slice_cols == 32):
            row_tid = tid % MMA_ROW_THREADS
            j = row_tid // 4
            vec = row_tid % 4
            for w in cutlass.range_constexpr(4):
                sValues[
                    local * self.row_words
                    + j * (self.slice_cols // 2)
                    + 4 * vec
                    + w
                ] = words[0][w]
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
        """Stage a row group into `sValues` (`slice_cols` in 32, 64, 128, 256, `0 BC_ST`)."""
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
        elif cutlass.const_expr(self.slice_cols == 32):
            row_tid = tid % MMA_ROW_THREADS
            if cutlass.const_expr(not self.has_post):
                # 32-col slice without post-mix: 16 threads/row = 4 streams x
                # 4 128-bit vectors -> exactly ONE coalesced v4.u32 per thread.
                j = row_tid // 4
                vec = row_tid % 4
                col = cta * self.slice_cols + VEC * vec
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
            post_addr = accum_group + (P2_ACCUM_PREPOST_OFFSET + local * 8 + HC + e) * 4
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
            store_f32(pre_out + (Int64(row) * HC + e) * 4, sigmoid(pre_logit) + pre_eps)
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
