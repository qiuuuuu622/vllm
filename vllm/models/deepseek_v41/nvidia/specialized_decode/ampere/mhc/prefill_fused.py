# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Fused prefill kernels: post plus prenorm GEMM, and collapse-norm-stats."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from vllm.cute_utils.codecs import bits_from_f32, f32_from_bits, store_u8, store_u32
from .ptx import (
    bf16_high,
    bf16_low,
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fma,
    issue_weights4,
    issue_words_cs,
    issue_words_nc,
    load_f32,
    load_f32_cg,
    load_words_nc,
    mma_bf16,
    pack,
    pack_f32x2_u64,
    pow2_ceil_ue8m0_b12x,
    rcp,
    red_add_f32,
    shfl_idx_f32,
    shfl_idx_u32,
    store_f32,
    store_f32_cg,
    store_words,
    store_words_cs,
    ue8m0_to_inv_scale_b12x,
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
    QUANT_B12X_SWIZZLED,
    QUANT_HUMMING_COMPACT,
    QUANT_NONE,
    ROW_GROUP,
    VEC,
    _mxfp8_scale_offset_128x4,
    _post_pair,
    _tree_sum,
    column_sum,
    sigmoid,
    warp_sum,
)
from .coefficients_p2 import (
    P2_ACCUM_GROUP_FLOATS,
    P2_ACCUM_PREPOST_OFFSET,
    P2_ACCUM_SQ_OFFSET,
    P2_WARP_MIX_PAIRS,
)


class PostPrenormFusedMma:
    """D26-A SM120 fused mHC post-mix + collapse-partial + BF16-MMA prenorm GEMM.

    Eliminates the `41.94 MB` L2 re-read of `residual_out` between
    `PostCollapseV2Prefetch` and `deep_gemm::sm120_tf32_hc_prenorm_gemm_impl`
    on `chunk <= 1024` Prefill boundaries:
    1. Computes BF16-rounded `r'[j] = post[j] * x + sum_k comb[k, j] * r[k]`
       in registers, streams `residual_out` via `st.global.cs.v4.u32`
       (evict-first, race-free in-place, 0-ULP bit-exact to `PostCollapseV2`),
       writes L2-hot `collapsed = bf16(sum_j pre[j] * r'[j])` (`10.49 MB` at
       `M=1024`, 4x smaller than `residual_out`), and stages `r'` directly
       into `sValues` (`0 BC_ST`).
    2. Runs `mma.sync.m16n8k16` BF16 Tensor Core projection against pre-packed
       `fn` (`hi + lo` 16-bit mantissa when `bf16_1x=False`, or single-BF16
       `hi` when `bf16_1x=True`) plus `sqrsum`, then reduces across 8 warps
       with zero-BC `STS.64`/`LDS.64` and `red.relaxed.gpu.global.add.f32`
       into L2-hot `_prenorm_accum_buf` (`128 KB`).
    3. Drops `fence.acq_rel.gpu`, `ticket` atomics, and in-kernel Sinkhorn
       (`2` barriers/group instead of `3`), delegating deterministic RMSNorm,
       optional MXFP8 quantization, Sinkhorn, and `accum` self-reset to the
       PDL-chained `CollapseNormStatsFinish` kernel.
    """

    def __init__(
        self,
        hidden: int,
        write_aux: bool = False,
        slice_cols: int = MMA_SLICE,
        bf16_1x: bool = False,
        min_blocks: int = 2,
        late_pdl: bool = False,
        weight_mode: str = "stream",
    ):
        assert slice_cols == MMA_SLICE
        assert hidden % (2 * VEC * 32) == 0 and hidden % slice_cols == 0
        assert weight_mode in ("stream", "persist")
        self.hidden = hidden
        self.write_aux = write_aux
        self.slice_cols = slice_cols
        self.bf16_1x = bf16_1x
        self.min_blocks = min_blocks
        self.late_pdl = late_pdl
        self.weight_mode = weight_mode
        self.ctas = hidden // slice_cols
        self.warp_k = HC * slice_cols // COEF_WARPS
        self.word_cols = self.warp_k // 2
        self.k_tiles = self.warp_k // 16
        self.row_words = HC * slice_cols // 2 + 4

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        fn: Int64,
        residual_out: Int64,
        collapsed: Int64,
        aux: Int64,
        accum: Int64,
        rows: Int32,
        m_tiles: Int32,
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

        self.kernel(
            x,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            fn,
            residual_out,
            collapsed,
            aux,
            accum,
            rows,
            Storage,
        ).launch(
            grid=(self.ctas, m_tiles, 1),
            block=[COEF_THREADS, 1, 1],
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _stage_post_group(
        self,
        sValues: cute.Tensor,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        residual_out: Int64,
        collapsed: Int64,
        aux: Int64,
        cta: Int32,
        group: Int32,
        rows: Int32,
        tid: Int32,
        local: Int32,
    ):
        """Load one 16-row x 128-col tile, compute bit-exact post-mix + collapse,
        stream `residual_out` via `.cs`, store L2-hot `collapsed`, and stage `r'`
        into `sValues` (`0 BC_ST`). Predicates global I/O on `raw_row < rows` for
        race-free in-place `residual_out = residual` on unaligned `rows`."""
        raw_row = group * ROW_GROUP + local
        vec = tid % MMA_ROW_THREADS
        col = cta * self.slice_cols + VEC * vec
        if raw_row < rows:
            hidden = self.hidden
            row_res = Int64(raw_row) * (HC * hidden * 2) + Int64(col) * 2
            row_x = (Int64(raw_row) * hidden + col) * 2
            words = [
                issue_words_cs(residual + row_res + j * hidden * 2, 4)
                for j in range(HC)
            ]
            xs_w = issue_words_cs(x + row_x, 4)
            p = issue_weights4(pre + Int64(raw_row) * Int64(pre_stride) * 4)
            q = issue_weights4(post + Int64(raw_row) * (HC * 4))
            c = [
                issue_weights4(comb + (Int64(raw_row) * HC + k) * (HC * 4))
                for k in range(HC)
            ]
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            c4 = Float32(0.0)
            c5 = Float32(0.0)
            c6 = Float32(0.0)
            c7 = Float32(0.0)
            m0 = Float32(0.0)
            m1 = Float32(0.0)
            m2 = Float32(0.0)
            m3 = Float32(0.0)
            m4 = Float32(0.0)
            m5 = Float32(0.0)
            m6 = Float32(0.0)
            m7 = Float32(0.0)
            s_row_base = local * self.row_words + 4 * vec
            for j in cutlass.range_constexpr(HC):
                p_j = p[j]
                q_j = q[j]
                c0j = c[0][j]
                c1j = c[1][j]
                c2j = c[2][j]
                c3j = c[3][j]

                ow0, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    bf16_low(xs_w[0]),
                    bf16_high(xs_w[0]),
                    words[0][0],
                    words[1][0],
                    words[2][0],
                    words[3][0],
                )
                if cutlass.const_expr(j == 0):
                    c0 = p_j * s0
                    c1 = p_j * s1
                else:
                    c0 = fma(p_j, s0, c0)
                    c1 = fma(p_j, s1, c1)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(j == 0):
                        m0 = s0
                        m1 = s1
                    else:
                        m0 = m0 + s0
                        m1 = m1 + s1

                ow1, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    bf16_low(xs_w[1]),
                    bf16_high(xs_w[1]),
                    words[0][1],
                    words[1][1],
                    words[2][1],
                    words[3][1],
                )
                if cutlass.const_expr(j == 0):
                    c2 = p_j * s0
                    c3 = p_j * s1
                else:
                    c2 = fma(p_j, s0, c2)
                    c3 = fma(p_j, s1, c3)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(j == 0):
                        m2 = s0
                        m3 = s1
                    else:
                        m2 = m2 + s0
                        m3 = m3 + s1

                ow2, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    bf16_low(xs_w[2]),
                    bf16_high(xs_w[2]),
                    words[0][2],
                    words[1][2],
                    words[2][2],
                    words[3][2],
                )
                if cutlass.const_expr(j == 0):
                    c4 = p_j * s0
                    c5 = p_j * s1
                else:
                    c4 = fma(p_j, s0, c4)
                    c5 = fma(p_j, s1, c5)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(j == 0):
                        m4 = s0
                        m5 = s1
                    else:
                        m4 = m4 + s0
                        m5 = m5 + s1

                ow3, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    bf16_low(xs_w[3]),
                    bf16_high(xs_w[3]),
                    words[0][3],
                    words[1][3],
                    words[2][3],
                    words[3][3],
                )
                if cutlass.const_expr(j == 0):
                    c6 = p_j * s0
                    c7 = p_j * s1
                else:
                    c6 = fma(p_j, s0, c6)
                    c7 = fma(p_j, s1, c7)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(j == 0):
                        m6 = s0
                        m7 = s1
                    else:
                        m6 = m6 + s0
                        m7 = m7 + s1

                store_words_cs(
                    residual_out + row_res + j * hidden * 2, [ow0, ow1, ow2, ow3]
                )
                s_stream = s_row_base + j * (self.slice_cols // 2)
                sValues[s_stream] = ow0
                sValues[s_stream + 1] = ow1
                sValues[s_stream + 2] = ow2
                sValues[s_stream + 3] = ow3
            if cutlass.const_expr(self.write_aux):
                inv_hc = Float32(1.0 / HC)
                store_words_cs(
                    aux + row_x,
                    pack(
                        [
                            m0 * inv_hc,
                            m1 * inv_hc,
                            m2 * inv_hc,
                            m3 * inv_hc,
                            m4 * inv_hc,
                            m5 * inv_hc,
                            m6 * inv_hc,
                            m7 * inv_hc,
                        ]
                    ),
                )
            store_words(
                collapsed + row_x,
                pack([c0, c1, c2, c3, c4, c5, c6, c7]),
            )
        else:
            s_row_base = local * self.row_words + 4 * vec
            for j in cutlass.range_constexpr(HC):
                s_stream = s_row_base + j * (self.slice_cols // 2)
                sValues[s_stream] = Uint32(0)
                sValues[s_stream + 1] = Uint32(0)
                sValues[s_stream + 2] = Uint32(0)
                sValues[s_stream + 3] = Uint32(0)

    @cute.jit
    def _mma_bf16_1x_and_store(
        self,
        sValues: cute.Tensor,
        sWarpMixes: cute.Tensor,
        sWarpSq: cute.Tensor,
        w_hi: cute.Tensor,
        a0: Int32,
        warp: Int32,
        g: Int32,
        t: Int32,
    ):
        """Run single-BF16 `mma.sync.m16n8k16` + `sqrsum` and write zero-BC
        warp partials into `sWarpMixes` / `sWarpSq`."""
        acc = cute.make_rmem_tensor(cute.make_layout((MMA_N_TILES, 4)), Float32)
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
                c = mma_bf16([acc[nt, e] for e in range(4)], a, hi)
                for e in cutlass.range_constexpr(4):
                    acc[nt, e] = c[e]
            for r in cutlass.range_constexpr(2):
                for v in unpack([a[r], a[r + 2]]):
                    squares[r] = fma(v, v, squares[r])

        for nt in cutlass.range_constexpr(MMA_N_TILES):
            tile_base = (warp * MMA_N_TILES + nt) * 64
            sWarpMixes[tile_base + g * 4 + t] = pack_f32x2_u64(acc[nt, 0], acc[nt, 1])
            sWarpMixes[tile_base + (g + 8) * 4 + t] = pack_f32x2_u64(
                acc[nt, 2], acc[nt, 3]
            )
        for r in cutlass.range_constexpr(2):
            total_sq = warp_sum(squares[r], 4)
            if t == 0:
                sWarpSq[warp * ROW_GROUP + g + 8 * r] = total_sq

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        fn: Int64,
        residual_out: Int64,
        collapsed: Int64,
        aux: Int64,
        accum: Int64,
        rows: Int32,
        Storage: cutlass.Constexpr,
    ):
        if not cutlass.const_expr(self.late_pdl):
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

        groups = (rows + ROW_GROUP - 1) // ROW_GROUP
        g_start = (m_tile * groups) // m_tiles
        g_end = ((m_tile + 1) * groups) // m_tiles
        my_groups = g_end - g_start

        stream = warp // 2
        half = warp % 2
        local = tid // MMA_ROW_THREADS
        a0 = (
            g * self.row_words
            + stream * (self.slice_cols // 2)
            + half * self.word_cols
            + t
        )

        if cutlass.const_expr(self.bf16_1x):
            warp_tile_base = (
                fn
                + (
                    (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                    + lane
                )
                * 8
            )
            if cutlass.const_expr(self.weight_mode == "persist"):
                w_hi_persist = cute.make_rmem_tensor(
                    cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
                )
                for kt in cutlass.range_constexpr(self.k_tiles):
                    for nt in cutlass.range_constexpr(MMA_N_TILES):
                        tile_idx = kt * MMA_N_TILES + nt
                        pair = issue_words_nc(
                            warp_tile_base + Int64(tile_idx) * (32 * 8), 2
                        )
                        w_hi_persist[kt, nt, 0] = pair[0]
                        w_hi_persist[kt, nt, 1] = pair[1]
                cute.arch.griddepcontrol_wait()

                for i in cutlass.range(my_groups, unroll=1):
                    group = g_start + i
                    first = group * ROW_GROUP
                    self._stage_post_group(
                        sValues,
                        x,
                        residual,
                        post,
                        comb,
                        pre,
                        pre_stride,
                        residual_out,
                        collapsed,
                        aux,
                        cta,
                        group,
                        rows,
                        tid,
                        local,
                    )
                    cute.arch.barrier()
                    self._mma_bf16_1x_and_store(
                        sValues, sWarpMixes, sWarpSq, w_hi_persist, a0, warp, g, t
                    )
                    self._reduce_and_advance(
                        sWarpMixes,
                        sWarpSq,
                        accum,
                        my_groups,
                        i,
                        group,
                        first,
                        rows,
                        tid,
                    )
            else:
                # Default 0-spill streaming path: keep `w_hi` completely disjoint
                # from `_stage_post_group`'s live range (`0` extra SMEM, `29.4 KB`
                # total) and overlap all 12 coalesced `ld.global.nc.v2.u32` loads
                # (L2 on group 0, L1-hot on groups 1+) with the staging barrier.
                cute.arch.griddepcontrol_wait()

                for i in cutlass.range(my_groups, unroll=1):
                    group = g_start + i
                    first = group * ROW_GROUP
                    self._stage_post_group(
                        sValues,
                        x,
                        residual,
                        post,
                        comb,
                        pre,
                        pre_stride,
                        residual_out,
                        collapsed,
                        aux,
                        cta,
                        group,
                        rows,
                        tid,
                        local,
                    )
                    w_hi = cute.make_rmem_tensor(
                        cute.make_layout((self.k_tiles, MMA_N_TILES, 2)), Uint32
                    )
                    for kt in cutlass.range_constexpr(self.k_tiles):
                        for nt in cutlass.range_constexpr(MMA_N_TILES):
                            tile_idx = kt * MMA_N_TILES + nt
                            pair = issue_words_nc(
                                warp_tile_base + Int64(tile_idx) * (32 * 8), 2
                            )
                            w_hi[kt, nt, 0] = pair[0]
                            w_hi[kt, nt, 1] = pair[1]
                    cute.arch.barrier()
                    self._mma_bf16_1x_and_store(
                        sValues, sWarpMixes, sWarpSq, w_hi, a0, warp, g, t
                    )
                    self._reduce_and_advance(
                        sWarpMixes,
                        sWarpSq,
                        accum,
                        my_groups,
                        i,
                        group,
                        first,
                        rows,
                        tid,
                    )
        else:
            # Dual-BF16 (`hi + lo`) 0-spill 2-stage pipelined streaming path:
            # overlaps `kt = 0..1` (`6 x ld.global.nc.v4.u32`, 24 regs) with the
            # staging barrier and `kt + 2` with `kt`'s 6 MMAs (`0` regs live
            # across `_stage_post_group`, `0` extra SMEM).
            warp_tile_base = (
                fn
                + (
                    (Int64(cta) * COEF_WARPS + warp) * (self.k_tiles * MMA_N_TILES * 32)
                    + lane
                )
                * 16
            )
            cute.arch.griddepcontrol_wait()

            for i in cutlass.range(my_groups, unroll=1):
                group = g_start + i
                first = group * ROW_GROUP
                self._stage_post_group(
                    sValues,
                    x,
                    residual,
                    post,
                    comb,
                    pre,
                    pre_stride,
                    residual_out,
                    collapsed,
                    aux,
                    cta,
                    group,
                    rows,
                    tid,
                    local,
                )
                b_pipe = cute.make_rmem_tensor(
                    cute.make_layout((2, MMA_N_TILES, 4)), Uint32
                )
                for kt_p in cutlass.range_constexpr(2):
                    for nt in cutlass.range_constexpr(MMA_N_TILES):
                        tile_idx = kt_p * MMA_N_TILES + nt
                        quad = issue_words_nc(
                            warp_tile_base + Int64(tile_idx) * (32 * 16), 4
                        )
                        for q in cutlass.range_constexpr(4):
                            b_pipe[kt_p, nt, q] = quad[q]
                cute.arch.barrier()

                acc = cute.make_rmem_tensor(
                    cute.make_layout((MMA_N_TILES, 2, 4)), Float32
                )
                acc.fill(0.0)
                squares = cute.make_rmem_tensor(cute.make_layout(2), Float32)
                squares.fill(0.0)
                for kt in cutlass.range_constexpr(self.k_tiles):
                    slot = kt % 2
                    a = [
                        sValues[a0 + r * 8 * self.row_words + kt * 8 + w * 4]
                        for w in range(2)
                        for r in range(2)
                    ]
                    for nt in cutlass.range_constexpr(MMA_N_TILES):
                        hi = [b_pipe[slot, nt, 0], b_pipe[slot, nt, 1]]
                        lo = [b_pipe[slot, nt, 2], b_pipe[slot, nt, 3]]
                        for term, b in ((0, hi), (1, lo)):
                            c = mma_bf16([acc[nt, term, e] for e in range(4)], a, b)
                            for e in cutlass.range_constexpr(4):
                                acc[nt, term, e] = c[e]
                    if cutlass.const_expr(kt + 2 < self.k_tiles):
                        nxt_kt = kt + 2
                        for nt in cutlass.range_constexpr(MMA_N_TILES):
                            tile_idx = nxt_kt * MMA_N_TILES + nt
                            quad = issue_words_nc(
                                warp_tile_base + Int64(tile_idx) * (32 * 16), 4
                            )
                            for q in cutlass.range_constexpr(4):
                                b_pipe[slot, nt, q] = quad[q]
                    for r in cutlass.range_constexpr(2):
                        for v in unpack([a[r], a[r + 2]]):
                            squares[r] = fma(v, v, squares[r])

                for nt in cutlass.range_constexpr(MMA_N_TILES):
                    tile_base = (warp * MMA_N_TILES + nt) * 64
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
                self._reduce_and_advance(
                    sWarpMixes,
                    sWarpSq,
                    accum,
                    my_groups,
                    i,
                    group,
                    first,
                    rows,
                    tid,
                )

    @cute.jit
    def _reduce_and_advance(
        self,
        sWarpMixes: cute.Tensor,
        sWarpSq: cute.Tensor,
        accum: Int64,
        my_groups: Int32,
        i: Int32,
        group: Int32,
        first: Int32,
        rows: Int32,
        tid: Int32,
    ):
        """Zero-BC `LDS.64` 8-warp reduction -> L2 `red_add_f32` (`2` barriers/group
        paired with caller's staging barrier, zero `fence_gpu`, zero `ticket`)."""
        cute.arch.barrier()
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

        if cutlass.const_expr(self.late_pdl):  # noqa: SIM102
            if i == my_groups - 1:
                cute.arch.griddepcontrol_launch_dependents()


class CollapseNormStatsFinish:
    """D26-A SM120 PDL-chained RMSNorm (+ optional bit-exact MXFP8) + fused Sinkhorn.

    Pairs with `PostPrenormFusedMma`:
    - Reads L2-hot `collapsed [rows, hidden]` (`10.49 MB` at `M=1024`), runs the
      exact deterministic 10-warp tree-sum RMSNorm + optional MXFP8 quantization
      of `PostCollapseV2Prefetch` (`0-ULP` bit-exact `layer_input` & `mxfp8`).
    - In the same CTA (Warp 0, all 32 lanes convergent, predicated stores on
      lanes `0..15`), reads and self-resets L2-hot `_prenorm_accum_buf` (`100 B/row`)
      and finishes `sigmoid` + 20-step Sinkhorn, eliminating `StatsFinishV2`.
    """

    def __init__(
        self,
        hidden: int,
        quant_mode: int = QUANT_NONE,
        min_blocks: int = 2,
        pack_scales_u32: bool = False,
    ):
        assert quant_mode in (QUANT_NONE, QUANT_B12X_SWIZZLED, QUANT_HUMMING_COMPACT)
        assert hidden % (2 * VEC * 32) == 0
        self.hidden = hidden
        self.width = HC * hidden
        self.threads = hidden // (2 * VEC)
        self.warps = self.threads // 32
        self.quant_mode = quant_mode
        self.min_blocks = min_blocks
        self.pack_scales_u32 = pack_scales_u32

    @cute.jit
    def __call__(
        self,
        collapsed: Int64,
        weight: Int64,
        accum: Int64,
        scale: Int64,
        base: Int64,
        layer_input: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        norm_eps: Float32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            collapsed,
            weight,
            accum,
            scale,
            base,
            layer_input,
            post_out,
            comb_out,
            pre_out,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            norm_eps,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            post_mult,
            iterations,
            Storage,
        ).launch(
            grid=(rows, 1, 1),
            block=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        collapsed: Int64,
        weight: Int64,
        accum: Int64,
        scale: Int64,
        base: Int64,
        layer_input: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        norm_eps: Float32,
        rms_eps: Float32,
        pre_eps: Float32,
        sinkhorn_eps: Float32,
        post_mult: Float32,
        iterations: Int32,
        Storage: cutlass.Constexpr,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        hidden = self.hidden
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))

        col0 = Int64(tid) * (VEC * 2)
        col1 = Int64(tid + Int32(self.threads)) * (VEC * 2)
        w0_raw = load_words_nc(weight + col0, 4)
        w1_raw = load_words_nc(weight + col1, 4)

        cute.arch.griddepcontrol_wait()

        row_base = Int64(row) * (hidden * 2)
        c0_w = issue_words_nc(collapsed + row_base + col0, 4)
        c1_w = issue_words_nc(collapsed + row_base + col1, 4)

        c0_vals = unpack(c0_w)
        c1_vals = unpack(c1_w)
        squares = Float32(0.0)
        for e in cutlass.range_constexpr(VEC):
            squares = fma(c0_vals[e], c0_vals[e], squares)
        for e in cutlass.range_constexpr(VEC):
            squares = fma(c1_vals[e], c1_vals[e], squares)

        squares = warp_sum(squares, 32)
        if tid % 32 == 0:
            sSums[tid // 32] = squares
        cute.arch.barrier()
        total = _tree_sum([sSums[i] for i in range(self.warps)])
        inverse_rms = cute.math.rsqrt(total / Float32(hidden) + norm_eps)

        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
        for chunk in cutlass.range_constexpr(2):
            vec_col = tid + Int32(chunk * self.threads)
            col_bytes = col0 if chunk == 0 else col1
            w = unpack(w0_raw if chunk == 0 else w1_raw)
            c_vals = (
                unpack(c0_w if chunk == 0 else c1_w)
                if cutlass.const_expr(self.pack_scales_u32)
                else (c0_vals if chunk == 0 else c1_vals)
            )
            normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
            norm_words = pack(normed)
            store_words_cs(layer_input + row_base + col_bytes, norm_words)
            if cutlass.const_expr(self.quant_mode != QUANT_NONE):
                qvals = unpack(norm_words)
                max_abs = fabs_f32(qvals[0])
                for e in cutlass.range_constexpr(1, VEC):
                    max_abs = cute.arch.fmax(max_abs, fabs_f32(qvals[e]))
                max_abs = cute.arch.fmax(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1)
                )
                max_abs = cute.arch.fmax(
                    max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2)
                )
                if cutlass.const_expr(self.quant_mode == QUANT_B12X_SWIZZLED):
                    scale_byte = pow2_ceil_ue8m0_b12x(
                        max_abs * Float32(1.0 / 448.0), max_abs
                    )
                    inv_scale = ue8m0_to_inv_scale_b12x(scale_byte)
                else:
                    raw = cute.arch.fmax(
                        div_rn_f32(max_abs, Float32(448.0)), Float32(1e-30)
                    )
                    bits = (bits_from_f32(raw) + Uint32(0x007FFFFF)) & Uint32(
                        0x7F800000
                    )
                    scale_byte = bits >> Uint32(23)
                    inv_scale = div_rn_f32(Float32(1.0), f32_from_bits(bits))
                w0 = cvt_f32x4_to_e4m3x4(
                    qvals[0] * inv_scale,
                    qvals[1] * inv_scale,
                    qvals[2] * inv_scale,
                    qvals[3] * inv_scale,
                )
                w1 = cvt_f32x4_to_e4m3x4(
                    qvals[4] * inv_scale,
                    qvals[5] * inv_scale,
                    qvals[6] * inv_scale,
                    qvals[7] * inv_scale,
                )
                store_words_cs(
                    mxfp8_codes + Int64(row) * hidden + Int64(vec_col) * VEC, [w0, w1]
                )
                if cutlass.const_expr(
                    self.pack_scales_u32
                    and self.threads % 16 == 0
                    and (self.hidden // 32) % 4 == 0
                ):
                    # Pack 4 consecutive group_k UE8M0 scale bytes (lanes 0/4/8/12
                    # or 16/20/24/28) via convergent warp shfl_sync into one
                    # little-endian u32 store; fall back to store_u8 if the base
                    # address is ever not 4-byte aligned.
                    lane = tid % Int32(32)
                    quad_base = (lane // Int32(16)) * Int32(16)
                    s0 = scale_byte & Uint32(0xFF)
                    s1 = shfl_idx_u32(s0, quad_base + Int32(4))
                    s2 = shfl_idx_u32(s0, quad_base + Int32(8))
                    s3 = shfl_idx_u32(s0, quad_base + Int32(12))
                    if tid % Int32(16) == Int32(0):
                        group_k = vec_col // Int32(4)
                        packed_scales = (
                            s0
                            | (s1 << Uint32(8))
                            | (s2 << Uint32(16))
                            | (s3 << Uint32(24))
                        )
                        if cutlass.const_expr(
                            self.quant_mode == QUANT_HUMMING_COMPACT
                        ):
                            compact_addr = (
                                mxfp8_scales_compact
                                + Int64(row) * groups_k
                                + Int64(group_k)
                            )
                            if (compact_addr & Int64(3)) == Int64(0):
                                store_u32(compact_addr, packed_scales)
                            else:
                                store_u8(compact_addr, s0)
                                store_u8(compact_addr + Int64(1), s1)
                                store_u8(compact_addr + Int64(2), s2)
                                store_u8(compact_addr + Int64(3), s3)
                        swiz_off = _mxfp8_scale_offset_128x4(row, group_k, k_tiles)
                        swiz_addr = mxfp8_scales_swizzled + Int64(swiz_off)
                        if (swiz_addr & Int64(3)) == Int64(0):
                            store_u32(swiz_addr, packed_scales)
                        else:
                            store_u8(swiz_addr, s0)
                            store_u8(swiz_addr + Int64(1), s1)
                            store_u8(swiz_addr + Int64(2), s2)
                            store_u8(swiz_addr + Int64(3), s3)
                else:
                    if tid % 4 == 0:
                        group_k = vec_col // Int32(4)
                        if cutlass.const_expr(
                            self.quant_mode == QUANT_HUMMING_COMPACT
                        ):
                            store_u8(
                                mxfp8_scales_compact
                                + Int64(row) * groups_k
                                + Int64(group_k),
                                scale_byte,
                            )
                        swiz_off = _mxfp8_scale_offset_128x4(row, group_k, k_tiles)
                        store_u8(mxfp8_scales_swizzled + Int64(swiz_off), scale_byte)

        if cutlass.const_expr(self.quant_mode != QUANT_NONE):
            if mxfp8_pad_rows > rows:
                vecs_per_row = Int32(hidden // VEC)
                total_pad_vecs = (mxfp8_pad_rows - rows) * vecs_per_row
                vidx = row * Int32(self.threads) + tid
                vstride = rows * Int32(self.threads)
                while vidx < total_pad_vecs:
                    p_row = rows + vidx // vecs_per_row
                    p_vec = vidx % vecs_per_row
                    store_words(
                        mxfp8_codes + Int64(p_row) * hidden + Int64(p_vec) * VEC,
                        [Uint32(0), Uint32(0)],
                    )
                    vidx = vidx + vstride
            padded_rows = ((rows + Int32(127)) // Int32(128)) * Int32(128)
            pad_words = (padded_rows - rows) * Int32(k_tiles)
            word = row * Int32(self.threads) + tid
            stride_words = rows * Int32(self.threads)
            while word < pad_words:
                pad_row = rows + word // Int32(k_tiles)
                tile_k = word % Int32(k_tiles)
                pad_off = _mxfp8_scale_offset_128x4(pad_row, tile_k * Int32(4), k_tiles)
                fill_val = Uint32(0)
                if pad_row < mxfp8_pad_rows:
                    fill_val = Uint32(0x7F7F7F7F)
                store_u32(mxfp8_scales_swizzled + Int64(pad_off), fill_val)
                word = word + stride_words

        # Warp 0 finishes this row's Sinkhorn + self-resets `_prenorm_accum_buf`
        # (warp-uniform branch; all 32 lanes execute shuffles/votes convergently).
        if tid < Int32(32):
            e = tid % Int32(16)
            is_active = tid < Int32(16)
            group = row // Int32(ROW_GROUP)
            local = row % Int32(ROW_GROUP)
            accum_group = accum + Int64(group) * (P2_ACCUM_GROUP_FLOATS * 4)

            sc_comb = load_f32(scale + 8)
            b_comb = load_f32(base + Int64(2 * HC + e) * 4)

            comb_dot = Float32(0.0)
            if is_active:
                comb_addr = accum_group + Int64(local * 16 + e) * 4
                comb_dot = load_f32_cg(comb_addr)
                store_f32_cg(comb_addr, Float32(0.0))

            sq = Float32(0.0)
            if is_active and e == Int32(0):
                sq_addr = accum_group + Int64(P2_ACCUM_SQ_OFFSET + local) * 4
                sq = load_f32_cg(sq_addr)
                store_f32_cg(sq_addr, Float32(0.0))

            pre_dot = Float32(0.0)
            post_dot = Float32(0.0)
            if is_active and e < Int32(HC):
                pre_addr = (
                    accum_group + Int64(P2_ACCUM_PREPOST_OFFSET + local * 8 + e) * 4
                )
                post_addr = (
                    accum_group
                    + Int64(P2_ACCUM_PREPOST_OFFSET + local * 8 + HC + e) * 4
                )
                pre_dot = load_f32_cg(pre_addr)
                post_dot = load_f32_cg(post_addr)
                store_f32_cg(pre_addr, Float32(0.0))
                store_f32_cg(post_addr, Float32(0.0))

            sq = shfl_idx_f32(sq, Int32(0))
            hc_inv_rms = cute.math.rsqrt(sq / Float32(self.width) + rms_eps)

            if is_active and e < Int32(HC):
                pre_logit = fma(
                    pre_dot * hc_inv_rms,
                    load_f32(scale),
                    load_f32(base + Int64(e) * 4),
                )
                post_logit = fma(
                    post_dot * hc_inv_rms,
                    load_f32(scale + 4),
                    load_f32(base + Int64(HC + e) * 4),
                )
                store_f32(
                    pre_out + (Int64(row) * HC + e) * 4,
                    sigmoid(pre_logit) + pre_eps,
                )
                store_f32(
                    post_out + (Int64(row) * HC + e) * 4,
                    sigmoid(post_logit) * post_mult,
                )

            val = fma(comb_dot * hc_inv_rms, sc_comb, b_comb)
            top = cute.arch.fmax(val, cute.arch.shuffle_sync_bfly(val, offset=1))
            top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, offset=2))
            val = cute.math.exp(val - top, fastmath=False)
            val = val * rcp(warp_sum(val, 4)) + sinkhorn_eps
            val = val * rcp(column_sum(val) + sinkhorn_eps)
            repeats = (iterations - 1) * Int32(
                cute.arch.vote_any_sync(hc_inv_rms >= Float32(0.0))
            )
            for _ in cutlass.range(repeats, unroll=1):
                val = val * rcp(warp_sum(val, 4) + sinkhorn_eps)
                val = val * rcp(column_sum(val) + sinkhorn_eps)
            if is_active:
                store_f32(comb_out + (Int64(row) * HC * HC + e) * 4, val)
