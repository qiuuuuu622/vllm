# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""PostCollapse kernels: the mHC post mix, collapse and next-layer pre mix."""

from typing import Any
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from vllm.cute_utils.codecs import bits_from_f32, f32_from_bits, store_u8, store_u32
from .ptx import (
    bf16_high,
    bf16_low,
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fma,
    issue_words_nc,
    load_f32,
    load_weights4,
    load_words_nc,
    pack,
    pow2_ceil_ue8m0_b12x,
    rounded,
    store_words,
    ue8m0_to_inv_scale_b12x,
    unpack,
)
from .common import (
    HC,
    QUANT_B12X_SWIZZLED,
    QUANT_HUMMING_COMPACT,
    QUANT_NONE,
    VEC,
    _post_collapse_min_blocks,
    _mxfp8_scale_offset_128x4,
    _post_pair,
    _tree_sum,
    warp_sum,
)


class PostCollapse:
    """Post-mix, collapse and RMSNorm of one row per CTA; see the module
    docstring and `reference.mhc_post_collapse`."""

    def __init__(
        self,
        hidden: int,
        has_post: bool,
        write_aux: bool,
        vecs_per_thread: int = 1,
        quant_mode: int = QUANT_NONE,
        min_blocks: int | None = None,
    ):
        assert vecs_per_thread in (1, 2)
        assert quant_mode in (QUANT_NONE, QUANT_B12X_SWIZZLED, QUANT_HUMMING_COMPACT)
        assert hidden % (vecs_per_thread * VEC * 32) == 0
        assert hidden // (vecs_per_thread * VEC) <= 1024
        self.hidden = hidden
        self.vecs_per_thread = vecs_per_thread
        self.threads = hidden // (vecs_per_thread * VEC)
        self.warps = self.threads // 32
        self.has_post = has_post
        self.write_aux = write_aux
        self.quant_mode = quant_mode
        self.min_blocks = (
            _post_collapse_min_blocks(vecs_per_thread, self.threads, quant_mode)
            if min_blocks is None
            else int(min_blocks)
        )
        self.use_smem_means = (
            vecs_per_thread == 1 and has_post and write_aux and self.threads <= 768
        )
        self.means_smem_elems = self.threads * VEC if self.use_smem_means else 1

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]
            means: cute.struct.MemRange[Float32, self.means_smem_elems]

        self.kernel(
            x,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            eps,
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
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        # The next kernel (a projection under PDL) may start loading its
        # weights now; it waits for this one before reading the layer input.
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))
        sMeans = (
            storage.means.get_tensor(cute.make_layout(self.means_smem_elems))
            if cutlass.const_expr(self.use_smem_means)
            else None
        )
        if cutlass.const_expr(self.vecs_per_thread == 1):
            loaded = self.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )
            # Under PDL the sublayer output is the previous kernel's.
            cute.arch.griddepcontrol_wait()
            xs = None
            if cutlass.const_expr(self.has_post):
                xs = issue_words_nc(
                    x + Int64(row) * (self.hidden * 2) + Int64(tid) * (VEC * 2), 4
                )
            self.finish_row(
                xs,
                loaded,
                residual_out,
                layer_input,
                aux,
                eps,
                sSums,
                row,
                tid,
                mxfp8_codes,
                mxfp8_scales_compact,
                mxfp8_scales_swizzled,
                rows,
                sMeans,
                mxfp8_pad_rows,
            )
        else:
            self.run_multi_vec(
                x,
                residual,
                post,
                comb,
                pre,
                pre_stride,
                weight,
                residual_out,
                layer_input,
                aux,
                eps,
                sSums,
                row,
                tid,
                mxfp8_codes,
                mxfp8_scales_compact,
                mxfp8_scales_swizzled,
                rows,
                mxfp8_pad_rows,
            )

    @cute.jit
    def run_multi_vec(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        eps: Float32,
        sSums: cute.Tensor,
        row: Int32,
        tid: Int32,
        mxfp8_codes: Any = None,
        mxfp8_scales_compact: Any = None,
        mxfp8_scales_swizzled: Any = None,
        rows: Any = None,
        mxfp8_pad_rows: Any = None,
    ):
        """Two 16-byte vectors per thread (`threads = hidden // 16`), keeping
        peak registers low enough for 2 CTAs/SM (`96 regs`, 0 spills) while
        halving block-reduction warps and optionally emitting bit-exact MXFP8."""
        hidden = self.hidden
        p = load_weights4(pre + Int64(row) * Int64(pre_stride) * 4)
        q: Any = None
        c: Any = None
        if cutlass.const_expr(self.has_post):
            q = load_weights4(post + Int64(row) * (HC * 4))
            c = [
                load_weights4(comb + (Int64(row) * HC + k) * (HC * 4))
                for k in range(HC)
            ]
        col0 = Int64(tid) * (VEC * 2)
        streams0 = Int64(row) * (HC * hidden * 2) + col0
        words0: Any = None
        if cutlass.const_expr(self.has_post):
            words0 = [
                load_words_nc(residual + streams0 + j * hidden * 2, 4)
                for j in range(HC)
            ]
        cute.arch.griddepcontrol_wait()

        squares = Float32(0.0)
        collapsed_chunks = []
        for chunk in cutlass.range_constexpr(self.vecs_per_thread):
            column = Int64(tid + chunk * self.threads) * (VEC * 2)
            streams = Int64(row) * (HC * hidden * 2) + column
            if cutlass.const_expr(self.has_post):
                words = (
                    words0
                    if chunk == 0
                    else [
                        load_words_nc(residual + streams + j * hidden * 2, 4)
                        for j in range(HC)
                    ]
                )
                xs = unpack(load_words_nc(x + Int64(row) * (hidden * 2) + column, 4))
                collapsed = [Float32(0.0)] * VEC
                means = [Float32(0.0)] * VEC
                for j in cutlass.range_constexpr(HC):
                    values = [q[j] * xs[e] for e in range(VEC)]
                    for k in cutlass.range_constexpr(HC):
                        rk = unpack(words[k])
                        ckj = c[k][j]
                        values = [fma(ckj, rk[e], values[e]) for e in range(VEC)]
                    out_words, stream_vals = rounded(values)
                    store_words(residual_out + streams + j * hidden * 2, out_words)
                    if cutlass.const_expr(self.write_aux):
                        if cutlass.const_expr(j == 0):
                            means = [stream_vals[e] for e in range(VEC)]
                        else:
                            means = [means[e] + stream_vals[e] for e in range(VEC)]
                    if cutlass.const_expr(j == 0):
                        collapsed = [p[0] * stream_vals[e] for e in range(VEC)]
                    else:
                        collapsed = [
                            fma(p[j], stream_vals[e], collapsed[e]) for e in range(VEC)
                        ]
                if cutlass.const_expr(self.write_aux):
                    means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                    store_words(aux + Int64(row) * (hidden * 2) + column, pack(means))
            else:
                # Layer-0 stream-0 fast path (`pre_stride == 0` -> p = [1,0,0,0]):
                # avoids loading 3 redundant zero-weighted residual streams while
                # keeping only scalar Float32 variables across the runtime branch
                # for CuTe DSL MLIR lowering.
                if cutlass.const_expr(not self.write_aux):
                    s0 = unpack(load_words_nc(residual + streams, 4))
                    c0 = p[0] * s0[0]
                    c1 = p[0] * s0[1]
                    c2 = p[0] * s0[2]
                    c3 = p[0] * s0[3]
                    c4 = p[0] * s0[4]
                    c5 = p[0] * s0[5]
                    c6 = p[0] * s0[6]
                    c7 = p[0] * s0[7]
                    if pre_stride != Int32(0):
                        for j in cutlass.range_constexpr(1, HC):
                            sj = unpack(
                                load_words_nc(residual + streams + j * hidden * 2, 4)
                            )
                            c0 = fma(p[j], sj[0], c0)
                            c1 = fma(p[j], sj[1], c1)
                            c2 = fma(p[j], sj[2], c2)
                            c3 = fma(p[j], sj[3], c3)
                            c4 = fma(p[j], sj[4], c4)
                            c5 = fma(p[j], sj[5], c5)
                            c6 = fma(p[j], sj[6], c6)
                            c7 = fma(p[j], sj[7], c7)
                    collapsed = [c0, c1, c2, c3, c4, c5, c6, c7]
                else:
                    words = [
                        load_words_nc(residual + streams + j * hidden * 2, 4)
                        for j in range(HC)
                    ]
                    collapsed = [Float32(0.0)] * VEC
                    means = [Float32(0.0)] * VEC
                    for j in cutlass.range_constexpr(HC):
                        stream_vals = unpack(words[j])
                        if cutlass.const_expr(j == 0):
                            means = [stream_vals[e] for e in range(VEC)]
                            collapsed = [p[0] * stream_vals[e] for e in range(VEC)]
                        else:
                            means = [means[e] + stream_vals[e] for e in range(VEC)]
                            collapsed = [
                                fma(p[j], stream_vals[e], collapsed[e])
                                for e in range(VEC)
                            ]
                    means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                    store_words(aux + Int64(row) * (hidden * 2) + column, pack(means))
            c_words, c_vals = rounded(collapsed)
            collapsed_chunks.append(c_words)
            for e in cutlass.range_constexpr(VEC):
                squares = fma(c_vals[e], c_vals[e], squares)

        squares = warp_sum(squares, 32)
        if tid % 32 == 0:
            sSums[tid // 32] = squares
        cute.arch.barrier()
        total = _tree_sum([sSums[i] for i in range(self.warps)])
        inverse_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
        for chunk in cutlass.range_constexpr(self.vecs_per_thread):
            vec_col = tid + Int32(chunk * self.threads)
            column = Int64(vec_col) * (VEC * 2)
            w = unpack(load_words_nc(weight + column, 4))
            c_vals = unpack(collapsed_chunks[chunk])
            normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
            norm_words = pack(normed)
            store_words(layer_input + Int64(row) * (hidden * 2) + column, norm_words)
            if cutlass.const_expr(self.quant_mode != QUANT_NONE):
                self._emit_mxfp8_vec(
                    norm_words,
                    mxfp8_codes,
                    mxfp8_scales_compact,
                    mxfp8_scales_swizzled,
                    row,
                    vec_col,
                    tid,
                )
        if cutlass.const_expr(self.quant_mode != QUANT_NONE):
            self._pad_mxfp8_tail(
                mxfp8_codes,
                mxfp8_scales_swizzled,
                row,
                tid,
                rows,
                mxfp8_pad_rows,
            )

    @cute.jit
    def load_row(
        self,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        row: Int32,
        tid: Int32,
    ) -> tuple:
        """Issue the four residual-stream vector loads early when `has_post`
        (needed before writing `residual_out` for in-place safety); when
        `not has_post`, stream one stream at a time in `finish_row`. The 10 KB
        `weight` is pinned after the RMS barrier via `issue_words_nc`."""
        hidden = self.hidden
        if cutlass.const_expr(self.has_post):
            streams = Int64(row) * (HC * hidden * 2) + Int64(tid) * (VEC * 2)
            words: Any = [
                load_words_nc(residual + streams + j * hidden * 2, 4) for j in range(HC)
            ]
        else:
            words = residual
        return weight, words, pre, pre_stride, post, comb

    @cute.jit
    def finish_row(
        self,
        xs,
        loaded: tuple,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        eps: Float32,
        sSums: cute.Tensor,
        row: Int32,
        tid: Int32,
        mxfp8_codes: Any = None,
        mxfp8_scales_compact: Any = None,
        mxfp8_scales_swizzled: Any = None,
        rows: Any = None,
        sMeans: Any = None,
        mxfp8_pad_rows: Any = None,
    ):
        """The post-mix (with `xs` packed as 4 BF16x2 words or unpacked as 8
        FP32 values), stored streams, stream mean, collapse, RMSNorm, and
        optional bit-exact MXFP8 quantization within <=48 regs (2 CTAs/SM)."""
        hidden = self.hidden
        weight, words, pre, pre_stride, post, comb = loaded
        pre_row = pre + Int64(row) * Int64(pre_stride) * 4

        if cutlass.const_expr(self.has_post):
            post_row = post + Int64(row) * (HC * 4)
            comb_row = comb + Int64(row) * (HC * HC * 4)
            res_out_base = (
                residual_out + Int64(row) * (HC * hidden * 2) + Int64(tid) * (VEC * 2)
            )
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
            # Runtime non-unrolled loop over output stream j = 0..3 stops
            # LLVM/ptxas from hoisting all 24 pre/post/comb loads at once
            # and keeps peak live GPRs ~39-44 (<48 -> 2 CTAs/SM, 0 spills).
            for j in cutlass.range(HC, unroll=1):
                p_j = load_f32(pre_row + Int64(j) * 4)
                q_j = load_f32(post_row + Int64(j) * 4)
                c0j = load_f32(comb_row + Int64(j) * 4)
                c1j = load_f32(comb_row + Int64(HC + j) * 4)
                c2j = load_f32(comb_row + Int64(2 * HC + j) * 4)
                c3j = load_f32(comb_row + Int64(3 * HC + j) * 4)
                is_first = j == Int32(0)

                # Pair 0
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[0])
                    x1 = bf16_high(xs[0])
                else:
                    x0 = xs[0]
                    x1 = xs[1]
                ow0, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    x0,
                    x1,
                    words[0][0],
                    words[1][0],
                    words[2][0],
                    words[3][0],
                )
                if is_first:
                    c0 = p_j * s0
                    c1 = p_j * s1
                else:
                    c0 = fma(p_j, s0, c0)
                    c1 = fma(p_j, s1, c1)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[tid] = s0
                            sMeans[self.threads + tid] = s1
                        else:
                            sMeans[tid] = sMeans[tid] + s0
                            sMeans[self.threads + tid] = sMeans[self.threads + tid] + s1
                    else:
                        if is_first:
                            m0 = s0
                            m1 = s1
                        else:
                            m0 = m0 + s0
                            m1 = m1 + s1

                # Pair 1
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[1])
                    x1 = bf16_high(xs[1])
                else:
                    x0 = xs[2]
                    x1 = xs[3]
                ow1, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    x0,
                    x1,
                    words[0][1],
                    words[1][1],
                    words[2][1],
                    words[3][1],
                )
                if is_first:
                    c2 = p_j * s0
                    c3 = p_j * s1
                else:
                    c2 = fma(p_j, s0, c2)
                    c3 = fma(p_j, s1, c3)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[2 * self.threads + tid] = s0
                            sMeans[3 * self.threads + tid] = s1
                        else:
                            sMeans[2 * self.threads + tid] = (
                                sMeans[2 * self.threads + tid] + s0
                            )
                            sMeans[3 * self.threads + tid] = (
                                sMeans[3 * self.threads + tid] + s1
                            )
                    else:
                        if is_first:
                            m2 = s0
                            m3 = s1
                        else:
                            m2 = m2 + s0
                            m3 = m3 + s1

                # Pair 2
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[2])
                    x1 = bf16_high(xs[2])
                else:
                    x0 = xs[4]
                    x1 = xs[5]
                ow2, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    x0,
                    x1,
                    words[0][2],
                    words[1][2],
                    words[2][2],
                    words[3][2],
                )
                if is_first:
                    c4 = p_j * s0
                    c5 = p_j * s1
                else:
                    c4 = fma(p_j, s0, c4)
                    c5 = fma(p_j, s1, c5)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[4 * self.threads + tid] = s0
                            sMeans[5 * self.threads + tid] = s1
                        else:
                            sMeans[4 * self.threads + tid] = (
                                sMeans[4 * self.threads + tid] + s0
                            )
                            sMeans[5 * self.threads + tid] = (
                                sMeans[5 * self.threads + tid] + s1
                            )
                    else:
                        if is_first:
                            m4 = s0
                            m5 = s1
                        else:
                            m4 = m4 + s0
                            m5 = m5 + s1

                # Pair 3
                if cutlass.const_expr(len(xs) == VEC // 2):
                    x0 = bf16_low(xs[3])
                    x1 = bf16_high(xs[3])
                else:
                    x0 = xs[6]
                    x1 = xs[7]
                ow3, s0, s1 = _post_pair(
                    q_j,
                    c0j,
                    c1j,
                    c2j,
                    c3j,
                    x0,
                    x1,
                    words[0][3],
                    words[1][3],
                    words[2][3],
                    words[3][3],
                )
                if is_first:
                    c6 = p_j * s0
                    c7 = p_j * s1
                else:
                    c6 = fma(p_j, s0, c6)
                    c7 = fma(p_j, s1, c7)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(sMeans is not None):
                        if is_first:
                            sMeans[6 * self.threads + tid] = s0
                            sMeans[7 * self.threads + tid] = s1
                        else:
                            sMeans[6 * self.threads + tid] = (
                                sMeans[6 * self.threads + tid] + s0
                            )
                            sMeans[7 * self.threads + tid] = (
                                sMeans[7 * self.threads + tid] + s1
                            )
                    else:
                        if is_first:
                            m6 = s0
                            m7 = s1
                        else:
                            m6 = m6 + s0
                            m7 = m7 + s1

                store_words(
                    res_out_base + Int64(j) * Int64(hidden * 2),
                    [ow0, ow1, ow2, ow3],
                )

            collapsed = [c0, c1, c2, c3, c4, c5, c6, c7]
            if cutlass.const_expr(self.write_aux):
                if cutlass.const_expr(sMeans is not None):
                    means = [
                        sMeans[e * self.threads + tid] * Float32(1.0 / HC)
                        for e in range(VEC)
                    ]
                else:
                    means = [
                        m * Float32(1.0 / HC) for m in (m0, m1, m2, m3, m4, m5, m6, m7)
                    ]
                store_words(
                    aux + Int64(row) * (hidden * 2) + Int64(tid) * (VEC * 2),
                    pack(means),
                )
        else:
            # has_post=False (Layer 0): stream one input stream at a time (4 regs vs 16).
            res_base = words + Int64(row) * (HC * hidden * 2) + Int64(tid) * (VEC * 2)
            collapsed = [Float32(0.0)] * VEC
            means = [Float32(0.0)] * VEC
            for j in cutlass.range_constexpr(HC):
                p_j = load_f32(pre_row + j * 4)
                wj = load_words_nc(res_base + j * hidden * 2, 4)
                for wi in cutlass.range_constexpr(VEC // 2):
                    s0 = bf16_low(wj[wi])
                    s1 = bf16_high(wj[wi])
                    if cutlass.const_expr(self.write_aux):
                        if cutlass.const_expr(j == 0):
                            means[2 * wi] = s0
                            means[2 * wi + 1] = s1
                        else:
                            means[2 * wi] = means[2 * wi] + s0
                            means[2 * wi + 1] = means[2 * wi + 1] + s1
                    if cutlass.const_expr(j == 0):
                        collapsed[2 * wi] = p_j * s0
                        collapsed[2 * wi + 1] = p_j * s1
                    else:
                        collapsed[2 * wi] = fma(p_j, s0, collapsed[2 * wi])
                        collapsed[2 * wi + 1] = fma(p_j, s1, collapsed[2 * wi + 1])
            if cutlass.const_expr(self.write_aux):
                means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                store_words(
                    aux + Int64(row) * (hidden * 2) + Int64(tid) * (VEC * 2),
                    pack(means),
                )

        c_words, c_vals = rounded(collapsed)
        squares = Float32(0.0)
        for e in cutlass.range_constexpr(VEC):
            squares = fma(c_vals[e], c_vals[e], squares)

        squares = warp_sum(squares, 32)
        if tid % 32 == 0:
            sSums[tid // 32] = squares
        cute.arch.barrier()
        total = _tree_sum([sSums[i] for i in range(self.warps)])
        inverse_rms = cute.math.rsqrt(total / Float32(hidden) + eps)
        # Pin weight load strictly after barrier() so its 4 vector regs never
        # overlap the post-mix peak register region.
        col_post = Int64(tid) * (VEC * 2)
        w = unpack(issue_words_nc(weight + col_post, 4))
        c_vals = unpack(c_words)
        normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
        norm_words = pack(normed)
        store_words(layer_input + Int64(row) * (hidden * 2) + col_post, norm_words)

        if cutlass.const_expr(self.quant_mode != QUANT_NONE):
            self._emit_mxfp8_vec(
                norm_words,
                mxfp8_codes,
                mxfp8_scales_compact,
                mxfp8_scales_swizzled,
                row,
                tid,
                tid,
            )
            self._pad_mxfp8_tail(
                mxfp8_codes,
                mxfp8_scales_swizzled,
                row,
                tid,
                rows,
                mxfp8_pad_rows,
            )

    @cute.jit
    def _emit_mxfp8_vec(
        self,
        norm_words: list,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        row: Int32,
        vec_col: Int32,
        tid: Int32,
    ):
        """Quantize one 8-element BF16 vector (`norm_words` at `vec_col`) to
        MXFP8 in registers (4 consecutive lanes = 32 elements = 1 UE8M0 group)."""
        hidden = self.hidden
        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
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
            scale_byte = pow2_ceil_ue8m0_b12x(max_abs * Float32(1.0 / 448.0), max_abs)
            inv_scale = ue8m0_to_inv_scale_b12x(scale_byte)
        else:
            raw = cute.arch.fmax(div_rn_f32(max_abs, Float32(448.0)), Float32(1e-30))
            bits = (bits_from_f32(raw) + Uint32(0x007FFFFF)) & Uint32(0x7F800000)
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
        store_words(
            mxfp8_codes + Int64(row) * hidden + Int64(vec_col) * VEC,
            [w0, w1],
        )
        if tid % 4 == 0:
            group = vec_col // Int32(4)
            if cutlass.const_expr(self.quant_mode == QUANT_HUMMING_COMPACT):
                store_u8(
                    mxfp8_scales_compact + Int64(row) * groups_k + Int64(group),
                    scale_byte,
                )
            swiz_off = _mxfp8_scale_offset_128x4(row, group, k_tiles)
            store_u8(mxfp8_scales_swizzled + Int64(swiz_off), scale_byte)

    @cute.jit
    def _pad_mxfp8_tail(
        self,
        mxfp8_codes: Int64,
        mxfp8_scales_swizzled: Int64,
        row: Int32,
        tid: Int32,
        rows: Int32,
        mxfp8_pad_rows: Int32,
    ):
        """Zero-pad optional OPT16 M16 code tail `[rows, mxfp8_pad_rows)` and
        pad trailing `F8_128x4` swizzled scale rows `[rows, align_up(rows, 128))`
        (`0x7F7F7F7F` for `[rows, mxfp8_pad_rows)` and `0` beyond)."""
        hidden = self.hidden
        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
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


class PostCollapseV2Prefetch:
    """D21 SM120 PostCollapse (`vecs_per_thread=2`, `min_blocks=2`, `REG:78`, `LOCAL:0`).

    Issues both chunk-0 and chunk-1 residual + x loads before chunk-0 post-mix
    and global stores (overlapping GDDR7/L2 latency of chunk 1 with chunk 0
    compute/stores and guaranteeing race-free in-place `residual_out=residual`),
    achieves 2 CTAs/SM with zero spills for all `quant_mode in (0, 1, 2)`, and
    prefetches both norm-weight chunks before the RMSNorm epilogue loop.
    """

    def __init__(
        self,
        hidden: int,
        quant_mode: int = QUANT_NONE,
        min_blocks: int = 2,
        write_aux: bool = False,
        write_residual: bool = True,
    ):
        assert quant_mode in (QUANT_NONE, QUANT_B12X_SWIZZLED, QUANT_HUMMING_COMPACT)
        assert hidden % (2 * VEC * 32) == 0
        self.hidden = hidden
        self.threads = hidden // (2 * VEC)
        self.warps = self.threads // 32
        self.quant_mode = quant_mode
        self.min_blocks = min_blocks
        self.write_aux = write_aux
        self.write_residual = write_residual
        self.num_x_extras = 0

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            x,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            eps,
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
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))
        self._run_post_collapse_body(
            x,
            Int64(0),
            Int64(0),
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            eps,
            sSums,
            row,
            tid,
        )

    @cute.jit
    def _run_post_collapse_body(
        self,
        x: Int64,
        x_extra1: Int64,
        x_extra2: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        sSums: cute.Tensor,
        row: Int32,
        tid: Int32,
    ):
        hidden = self.hidden
        p = load_weights4(pre + Int64(row) * Int64(pre_stride) * 4)
        q = load_weights4(post + Int64(row) * (HC * 4))
        c = [load_weights4(comb + (Int64(row) * HC + k) * (HC * 4)) for k in range(HC)]

        col0 = Int64(tid) * (VEC * 2)
        col1 = Int64(tid + Int32(self.threads)) * (VEC * 2)
        row_res = Int64(row) * (HC * hidden * 2)
        row_x = Int64(row) * (hidden * 2)
        s0 = row_res + col0
        s1 = row_res + col1

        words0 = [load_words_nc(residual + s0 + j * hidden * 2, 4) for j in range(HC)]
        cute.arch.griddepcontrol_wait()
        xs0_w = issue_words_nc(x + row_x + col0, 4)
        x1_0_w: Any = None
        x2_0_w: Any = None
        if cutlass.const_expr(self.num_x_extras >= 1):
            x1_0_w = issue_words_nc(x_extra1 + row_x + col0, 4)
        if cutlass.const_expr(self.num_x_extras >= 2):
            x2_0_w = issue_words_nc(x_extra2 + row_x + col0, 4)
        words1 = [issue_words_nc(residual + s1 + j * hidden * 2, 4) for j in range(HC)]
        xs1_w = issue_words_nc(x + row_x + col1, 4)

        squares = Float32(0.0)
        collapsed_chunks = []
        for chunk in cutlass.range_constexpr(2):
            col_bytes = col0 if chunk == 0 else col1
            streams = s0 if chunk == 0 else s1
            words = words0 if chunk == 0 else words1
            if cutlass.const_expr(chunk == 0):
                xs = unpack(xs0_w)
                if cutlass.const_expr(self.num_x_extras >= 1):
                    e1 = unpack(x1_0_w)
                    xs = [xs[i] + e1[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras >= 2):
                    e2 = unpack(x2_0_w)
                    xs = [xs[i] + e2[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras > 0):
                    _, xs = rounded(xs)
            else:
                xs = unpack(xs1_w)
                if cutlass.const_expr(self.num_x_extras >= 1):
                    e1 = unpack(issue_words_nc(x_extra1 + row_x + col1, 4))
                    xs = [xs[i] + e1[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras >= 2):
                    e2 = unpack(issue_words_nc(x_extra2 + row_x + col1, 4))
                    xs = [xs[i] + e2[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras > 0):
                    _, xs = rounded(xs)
            collapsed = [Float32(0.0)] * VEC
            means = [Float32(0.0)] * VEC
            for j in cutlass.range_constexpr(HC):
                values = [q[j] * xs[e] for e in range(VEC)]
                for k in cutlass.range_constexpr(HC):
                    rk = unpack(words[k])
                    ckj = c[k][j]
                    values = [fma(ckj, rk[e], values[e]) for e in range(VEC)]
                out_words, stream_vals = rounded(values)
                if cutlass.const_expr(self.write_residual):
                    store_words(residual_out + streams + j * hidden * 2, out_words)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(j == 0):
                        means = [stream_vals[e] for e in range(VEC)]
                    else:
                        means = [means[e] + stream_vals[e] for e in range(VEC)]
                if cutlass.const_expr(j == 0):
                    collapsed = [p[0] * stream_vals[e] for e in range(VEC)]
                else:
                    collapsed = [
                        fma(p[j], stream_vals[e], collapsed[e]) for e in range(VEC)
                    ]
            if cutlass.const_expr(self.write_aux):
                means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                store_words(aux + Int64(row) * (hidden * 2) + col_bytes, pack(means))
            c_words, c_vals = rounded(collapsed)
            collapsed_chunks.append(c_words)
            for e in cutlass.range_constexpr(VEC):
                squares = fma(c_vals[e], c_vals[e], squares)

        squares = warp_sum(squares, 32)
        if tid % 32 == 0:
            sSums[tid // 32] = squares
        cute.arch.barrier()
        total = _tree_sum([sSums[i] for i in range(self.warps)])
        inverse_rms = cute.math.rsqrt(total / Float32(hidden) + eps)

        groups_k = hidden // 32
        k_tiles = (groups_k + 3) // 4
        w0_raw = load_words_nc(weight + col0, 4)
        w1_raw = load_words_nc(weight + col1, 4)

        for chunk in cutlass.range_constexpr(2):
            vec_col = tid + Int32(chunk * self.threads)
            col_bytes = col0 if chunk == 0 else col1
            w = unpack(w0_raw if chunk == 0 else w1_raw)
            c_vals = unpack(collapsed_chunks[chunk])
            normed = [c_vals[e] * inverse_rms * w[e] for e in range(VEC)]
            norm_words = pack(normed)
            store_words(layer_input + Int64(row) * (hidden * 2) + col_bytes, norm_words)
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
                store_words(
                    mxfp8_codes + Int64(row) * hidden + Int64(vec_col) * VEC, [w0, w1]
                )
                if tid % 4 == 0:
                    group = vec_col // Int32(4)
                    if cutlass.const_expr(self.quant_mode == QUANT_HUMMING_COMPACT):
                        store_u8(
                            mxfp8_scales_compact + Int64(row) * groups_k + Int64(group),
                            scale_byte,
                        )
                    swiz_off = _mxfp8_scale_offset_128x4(row, group, k_tiles)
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


class PostCollapseV2PrefetchExtras(PostCollapseV2Prefetch):
    """SM120 `PostCollapseV2Prefetch` fusing 1 or 2 BF16 wave-combine /
    split-shared-expert extra input tensors directly into the post-mix load
    (0-ULP bit-exact to `_add_wave_combine_outputs_kernel` + `PostCollapse`),
    eliminating the standalone Triton add launch and `[M, hidden]` BF16
    write-then-re-read round-trip while staying <=96 regs (2 CTAs/SM)."""

    def __init__(
        self,
        hidden: int,
        num_x_extras: int = 1,
        quant_mode: int = QUANT_NONE,
        min_blocks: int = 2,
        write_aux: bool = False,
        write_residual: bool = True,
    ):
        assert num_x_extras in (1, 2)
        super().__init__(
            hidden,
            quant_mode=quant_mode,
            min_blocks=min_blocks,
            write_aux=write_aux,
            write_residual=write_residual,
        )
        self.num_x_extras = int(num_x_extras)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        x_extra1: Int64,
        x_extra2: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.warps]

        self.kernel(
            x,
            x_extra1,
            x_extra2,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            eps,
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
        x: Int64,
        x_extra1: Int64,
        x_extra2: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        mxfp8_codes: Int64,
        mxfp8_scales_compact: Int64,
        mxfp8_scales_swizzled: Int64,
        rows: Int32,
        mxfp8_pad_rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.warps))
        self._run_post_collapse_body(
            x,
            x_extra1,
            x_extra2,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            mxfp8_codes,
            mxfp8_scales_compact,
            mxfp8_scales_swizzled,
            rows,
            mxfp8_pad_rows,
            eps,
            sSums,
            row,
            tid,
        )


class PostOnlyV2Prefetch:
    """D24 SM120 standalone mHC post-mix (`vecs_per_thread=2`, `min_blocks=2`,
    zero shared memory, optional fused stream-mean `write_aux`).

    Mirrors the post-mix prologue of `PostCollapseV2Prefetch` so Engram
    layers, Target final `_collapse`, Boundary Encoder L19->L20, DSpark final
    layer, and `mhc_shifted_post_pre` stream fallback run on CuTe DSL instead
    of TileLang `mhc_post_tilelang`. Issuing both chunk-0 and chunk-1 loads
    before any global stores keeps in-place `residual_out=residual` race-free.
    """

    def __init__(
        self,
        hidden: int,
        min_blocks: int = 2,
        write_aux: bool = False,
    ):
        assert hidden % (2 * VEC * 32) == 0
        self.hidden = hidden
        self.threads = hidden // (2 * VEC)
        self.min_blocks = min_blocks
        self.write_aux = write_aux
        self.num_x_extras = 0

    @cute.jit
    def __call__(
        self,
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        residual_out: Int64,
        aux: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            residual,
            post,
            comb,
            residual_out,
            aux,
            rows,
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
        x: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        residual_out: Int64,
        aux: Int64,
        rows: Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        self._run_post_only_body(
            x,
            Int64(0),
            Int64(0),
            residual,
            post,
            comb,
            residual_out,
            aux,
            row,
            tid,
        )

    @cute.jit
    def _run_post_only_body(
        self,
        x: Int64,
        x_extra1: Int64,
        x_extra2: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        residual_out: Int64,
        aux: Int64,
        row: Int32,
        tid: Int32,
    ):
        hidden = self.hidden
        q = load_weights4(post + Int64(row) * (HC * 4))
        c = [load_weights4(comb + (Int64(row) * HC + k) * (HC * 4)) for k in range(HC)]

        col0 = Int64(tid) * (VEC * 2)
        col1 = Int64(tid + Int32(self.threads)) * (VEC * 2)
        row_res = Int64(row) * (HC * hidden * 2)
        row_x = Int64(row) * (hidden * 2)
        s0 = row_res + col0
        s1 = row_res + col1

        words0 = [load_words_nc(residual + s0 + j * hidden * 2, 4) for j in range(HC)]
        cute.arch.griddepcontrol_wait()
        xs0_w = issue_words_nc(x + row_x + col0, 4)
        x1_0_w: Any = None
        x2_0_w: Any = None
        if cutlass.const_expr(self.num_x_extras >= 1):
            x1_0_w = issue_words_nc(x_extra1 + row_x + col0, 4)
        if cutlass.const_expr(self.num_x_extras >= 2):
            x2_0_w = issue_words_nc(x_extra2 + row_x + col0, 4)
        words1 = [issue_words_nc(residual + s1 + j * hidden * 2, 4) for j in range(HC)]
        xs1_w = issue_words_nc(x + row_x + col1, 4)

        for chunk in cutlass.range_constexpr(2):
            col_bytes = col0 if chunk == 0 else col1
            streams = s0 if chunk == 0 else s1
            words = words0 if chunk == 0 else words1
            if cutlass.const_expr(chunk == 0):
                xs = unpack(xs0_w)
                if cutlass.const_expr(self.num_x_extras >= 1):
                    e1 = unpack(x1_0_w)
                    xs = [xs[i] + e1[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras >= 2):
                    e2 = unpack(x2_0_w)
                    xs = [xs[i] + e2[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras > 0):
                    _, xs = rounded(xs)
            else:
                xs = unpack(xs1_w)
                if cutlass.const_expr(self.num_x_extras >= 1):
                    e1 = unpack(issue_words_nc(x_extra1 + row_x + col1, 4))
                    xs = [xs[i] + e1[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras >= 2):
                    e2 = unpack(issue_words_nc(x_extra2 + row_x + col1, 4))
                    xs = [xs[i] + e2[i] for i in range(VEC)]
                if cutlass.const_expr(self.num_x_extras > 0):
                    _, xs = rounded(xs)
            means = [Float32(0.0)] * VEC
            for j in cutlass.range_constexpr(HC):
                values = [q[j] * xs[e] for e in range(VEC)]
                for k in cutlass.range_constexpr(HC):
                    rk = unpack(words[k])
                    ckj = c[k][j]
                    values = [fma(ckj, rk[e], values[e]) for e in range(VEC)]
                out_words, stream_vals = rounded(values)
                store_words(residual_out + streams + j * hidden * 2, out_words)
                if cutlass.const_expr(self.write_aux):
                    if cutlass.const_expr(j == 0):
                        means = [stream_vals[e] for e in range(VEC)]
                    else:
                        means = [means[e] + stream_vals[e] for e in range(VEC)]
            if cutlass.const_expr(self.write_aux):
                means = [means[e] * Float32(1.0 / HC) for e in range(VEC)]
                store_words(aux + Int64(row) * (hidden * 2) + col_bytes, pack(means))


class PostOnlyV2PrefetchExtras(PostOnlyV2Prefetch):
    """SM120 `PostOnlyV2Prefetch` fusing 1 or 2 BF16 wave-combine /
    split-shared-expert extra input tensors directly into standalone mHC
    post-mix (Engram, Boundary Encoder, final-layer fallback)."""

    def __init__(
        self,
        hidden: int,
        num_x_extras: int = 1,
        min_blocks: int = 2,
        write_aux: bool = False,
    ):
        assert num_x_extras in (1, 2)
        super().__init__(hidden, min_blocks=min_blocks, write_aux=write_aux)
        self.num_x_extras = int(num_x_extras)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        x_extra1: Int64,
        x_extra2: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        residual_out: Int64,
        aux: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            x_extra1,
            x_extra2,
            residual,
            post,
            comb,
            residual_out,
            aux,
            rows,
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
        x: Int64,
        x_extra1: Int64,
        x_extra2: Int64,
        residual: Int64,
        post: Int64,
        comb: Int64,
        residual_out: Int64,
        aux: Int64,
        rows: Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        self._run_post_only_body(
            x,
            x_extra1,
            x_extra2,
            residual,
            post,
            comb,
            residual_out,
            aux,
            row,
            tid,
        )
