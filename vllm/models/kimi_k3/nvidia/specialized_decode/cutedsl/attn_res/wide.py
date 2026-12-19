# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SM-matched multi-row Pre-PDL WideAttnRes for B300 (M=65..768).

Replaces the 7*M-CTA ClusterAttnRes launch (23-36 waves at M=480..768) with a
single-wave persistent grid of `min(M, num_sms)` CTAs (148 on B300) and 448
threads (14 warps, 16 BF16 columns = 2 x 16B vectors per thread, zero cluster
DSMEM exchanges):

- Part A (`slots=0` ordinary delta or `slots>=1` Lamport mailbox):
  1. Load `norm * query` and `out_norm` weights once per CTA (amortized across
     all persistent rows).
  2. Pre-PDL multi-row phase: pre-load and online-softmax-reduce immutable
     `blocks[token, 0..nb-1, :]` (`nb <= 8`, chunked `NC=4`) for up to `k_pre=6`
     rows per CTA (100% of rows up to `M=888`, covering `M=65..768`) into
     bank-conflict-free SMEM.
  3. Issue `griddepcontrol.wait` (`slots=0`) or start Lamport polling
     immediately (`slots>=1`), then run the persistent post loop with a single
     14-warp block reduction per row (two only for `final=True`).

- Part B (`twoshot=True`, FP32-exact wide o_proj TwoShot AR + WideAttnRes):
  1. Wait on cuBLAS `o_proj` local partial (`griddepcontrol.wait`).
  2. Phase 1: push all owned rows' sanitized BF16 partials to peers' `recv`
     slots across NVLink (`TwoShot` first shot).
  3. Phase 2: while NVLink peer pushes are in flight, pre-load and pre-reduce
     immutable `blocks[0..nb-1]` for up to `k_pre=6` rows per CTA.
  4. Phase 3: all 4 (TP8) or 8 (TP16) subgroups cooperatively poll 2 ranks
     each from `recv`, re-arm `recv`, reduce in deterministic FP32 tree order
     (strictly avoiding hardware NVLS BF16 in-switch reduction), round once to
     BF16, and broadcast via `multimem.st` into `gather`.
  5. Phase 4: poll `gather`, finalize AttnRes + output RMSNorm, and re-arm
     `gather`.
"""

from functools import cache
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from ..common.host import (
    architecture,
    check_residency,
    dynamic_fake,
    dynamic_view,
    fake,
    stream,
    to_cute,
)
from ..common.mailbox import poll, rearm
from ..common.primitives import (
    add_rn,
    alloc,
    at,
    attn_res_rstd,
    bf16x2,
    bits_float,
    float_bits,
    fma,
    launch,
    load_words,
    multicast_words,
    no_neg_zero,
    pack_pair,
    rcp_approx,
    rms_norm_rstd,
    scatter_reduce,
    smem_words,
    store_relaxed,
    store_shared_words,
    store_words,
    unpack_bf16,
    zeros,
)

WIDE_ATTN_RES_HIDDEN = 7168
WIDE_ATTN_RES_HALF = 3584  # 448 * 8
WIDE_ATTN_RES_THREADS = 448  # 14 warps x 32 lanes, 16 BF16 cols per thread
WIDE_ATTN_RES_WARPS = 14
WIDE_ATTN_RES_MIN_M = 65
WIDE_ATTN_RES_MAX_M = 768
WIDE_ATTN_RES_K_PRE = 6  # covers 6 * 148 = 888 rows (>= 768) in 168 KiB SMEM
WIDE_ATTN_RES_BLOCK_CHUNK = 4  # <= 2 chunks for nb <= 8, max 32 Uint32 block regs
WIDE_ATTN_RES_DEFAULT_SMS = 148


def wide_attn_res_sm_count(device) -> int:
    """Persistent CTA cap matched to the device's SM count (148 on B300)."""
    dev = torch.device(device)
    if dev.type == "cuda":
        return int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return WIDE_ATTN_RES_DEFAULT_SMS


def wide_attn_res_eligible_batch(batch: int) -> bool:
    """Whether `batch` lies in WideAttnRes's M=65..768 operating window."""
    return WIDE_ATTN_RES_MIN_M <= int(batch) <= WIDE_ATTN_RES_MAX_M


def row_ptr64(tensor, token, col):
    """64-bit pointer to `tensor[token, col]`."""
    return tensor.iterator + Int64(token) * Int64(tensor.stride[0]) + Int64(col)


def block_ptr64(blocks, token, block, col):
    """64-bit pointer to `blocks[token, block, col]`."""
    return (
        blocks.iterator
        + Int64(token) * Int64(blocks.stride[0])
        + Int64(block) * Int64(blocks.stride[1])
        + Int64(col)
    )


@cute.jit
def unpack8_into(words, out, offset: cutlass.Constexpr[int]):
    """Unpack 4 packed BF16x2 Uint32 words into 8 FP32 elements of `out`."""
    for j in cutlass.range_constexpr(4):
        lo, hi = unpack_bf16(words[j])
        out[offset + 2 * j] = lo
        out[offset + 2 * j + 1] = hi


@cute.jit
def dot16(a, b):
    """Two-chain FP32 FMA dot product over 16 elements."""
    s0, s1 = Float32(0), Float32(0)
    for i in cutlass.range_constexpr(8):
        s0 = fma(a[2 * i], b[2 * i], s0)
        s1 = fma(a[2 * i + 1], b[2 * i + 1], s1)
    return add_rn(s0, s1)


class WideAttnRes:
    """Persistent SM-matched (148-CTA on B300) multi-row Pre-PDL AttnRes kernel.

    Supports ordinary tensor input (`slots=0`), Lamport mailbox input
    (`slots>=1`), and fused FP32-exact TwoShot AllReduce (`twoshot=True`,
    TP8/TP16, strictly avoiding hardware NVLS BF16 in-switch reduction).
    """

    def __init__(
        self,
        nb: int,
        *,
        max_ctas: int = WIDE_ATTN_RES_DEFAULT_SMS,
        slots: int = 0,
        has_delta: bool = True,
        write: int = -1,
        final: bool = False,
        k_pre: int = WIDE_ATTN_RES_K_PRE,
        twoshot: bool = False,
        tp: int = 8,
    ):
        if not 0 <= nb <= 8:
            raise ValueError(f"WideAttnRes supports 0 <= nb <= 8, got {nb}")
        if max_ctas < 1:
            raise ValueError(f"WideAttnRes max_ctas must be >= 1, got {max_ctas}")
        if slots < 0:
            raise ValueError(f"WideAttnRes slots must be >= 0, got {slots}")
        if write < -1:
            raise ValueError(f"WideAttnRes write must be >= -1, got {write}")
        if k_pre < 0:
            raise ValueError(f"WideAttnRes k_pre must be >= 0, got {k_pre}")
        if twoshot and slots > 0:
            raise ValueError("WideAttnRes cannot combine twoshot with slots > 0")
        if twoshot and tp not in (8, 16):
            raise ValueError(f"WideAttnRes twoshot requires TP in (8, 16), got {tp}")

        self.nb = nb
        self.max_ctas = max_ctas
        self.slots = slots
        self.has_delta = has_delta
        self.write = write
        self.final = final
        self.k_pre = k_pre if nb > 0 else 0
        self.twoshot = twoshot
        self.tp = tp
        self.npost = (2 if final else 4) if nb > 0 else 1
        self.kpost = 1 << max(self.npost - 1, 0).bit_length()
        if twoshot:
            self.shard_dim = WIDE_ATTN_RES_HIDDEN // tp
            self.w_vecs = self.shard_dim // 8  # 112 (TP8) or 56 (TP16)
            self.n_subs = WIDE_ATTN_RES_THREADS // self.w_vecs  # 4 (TP8) or 8 (TP16)
            assert self.n_subs * self.w_vecs == WIDE_ATTN_RES_THREADS
            assert tp == self.n_subs * 2
        else:
            self.shard_dim = 0
            self.w_vecs = 0
            self.n_subs = 0

    def smem_bytes(self) -> int:
        """Exact logical SMEM footprint in bytes (<= 184 KiB for B300)."""
        total = (WIDE_ATTN_RES_WARPS * 16 + 16 + max(1, self.k_pre) * 2) * 4
        if self.k_pre > 0:
            total += self.k_pre * WIDE_ATTN_RES_HIDDEN * 4
        if self.twoshot:
            total += self.n_subs * 8 * self.w_vecs * 4
        return total

    @cute.jit
    def __call__(self, *args):
        grid_ctas = cutlass.min(Int32(self.max_ctas), Int32(args[1].shape[0]))
        launch(
            self.kernel,
            args,
            grid_ctas,
            WIDE_ATTN_RES_THREADS,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def setup(self, smem):
        warp_buf = alloc(smem, Float32, (WIDE_ATTN_RES_WARPS, 16))
        total_buf = alloc(smem, Float32, 16)
        scal_buf = alloc(smem, Float32, (max(1, self.k_pre), 2))
        if cutlass.const_expr(self.k_pre > 0):
            mix_smem = alloc(
                smem, Float32, (self.k_pre, 4, WIDE_ATTN_RES_THREADS, 4)
            )
        else:
            mix_smem = alloc(smem, Float32, (1, 1, 1, 1))
        if cutlass.const_expr(self.twoshot):
            ts_smem = alloc(smem, Float32, (self.n_subs, 8, self.w_vecs))
        else:
            ts_smem = alloc(smem, Float32, (1, 1, 1))
        return warp_buf, total_buf, scal_buf, mix_smem, ts_smem

    @cute.jit
    def block_reduce(
        self,
        values,
        count: cutlass.Constexpr[int],
        kpad: cutlass.Constexpr[int],
        warp_buf,
        total_buf,
        tid,
    ):
        """CTA-wide FP32 sum of `count` per-thread partials across 14 warps."""
        lane, warp = tid % 32, tid // 32
        reduced, index = scatter_reduce(values, lane, kpad)
        if (lane & (32 // kpad - 1)) == 0 and index < count:
            warp_buf[warp, index] = reduced
        cute.arch.sync_threads()
        if tid < count:
            s0, s1 = Float32(0), Float32(0)
            for w in cutlass.range_constexpr(WIDE_ATTN_RES_WARPS):
                if cutlass.const_expr(w % 2 == 0):
                    s0 = add_rn(s0, warp_buf[w, tid])
                else:
                    s1 = add_rn(s1, warp_buf[w, tid])
            total_buf[tid] = add_rn(s0, s1)
        cute.arch.sync_threads()

    @cute.jit
    def load_weights(self, norm, query, out_norm, col0, col1):
        """Load persistent weights once per CTA (amortized across rows)."""
        q_w = cute.make_rmem_tensor(16, Float32)
        if cutlass.const_expr(self.nb > 0):
            nw0 = load_words(norm.iterator + col0, count=4)
            nw1 = load_words(norm.iterator + col1, count=4)
            qw0 = load_words(query.iterator + col0, count=4)
            qw1 = load_words(query.iterator + col1, count=4)
            for j in cutlass.range_constexpr(4):
                nlo, nhi = unpack_bf16(nw0[j])
                qlo, qhi = unpack_bf16(qw0[j])
                q_w[2 * j] = nlo * qlo
                q_w[2 * j + 1] = nhi * qhi
                nlo1, nhi1 = unpack_bf16(nw1[j])
                qlo1, qhi1 = unpack_bf16(qw1[j])
                q_w[8 + 2 * j] = nlo1 * qlo1
                q_w[8 + 2 * j + 1] = nhi1 * qhi1
        else:
            q_w.fill(0)
        out_norm_w = cute.make_rmem_tensor(8, Uint32)
        ow0 = load_words(out_norm.iterator + col0, count=4)
        ow1 = load_words(out_norm.iterator + col1, count=4)
        for j in cutlass.range_constexpr(4):
            out_norm_w[j] = ow0[j]
            out_norm_w[4 + j] = ow1[j]
        return q_w, out_norm_w

    @cute.jit
    def pre_row(
        self,
        blocks,
        q_w,
        eps: Float32,
        token,
        col0,
        col1,
        mix,
        scal,
        warp_buf,
        total_buf,
        tid,
    ):
        """Stream `blocks[token, 0..nb-1]` once in `NC=4` chunks into `(mix, scal)`."""
        mix.fill(0)
        scal[0] = Float32(0)
        scal[1] = Float32(0)
        if cutlass.const_expr(self.nb > 0):
            num_chunks: cutlass.Constexpr = (
                self.nb + WIDE_ATTN_RES_BLOCK_CHUNK - 1
            ) // WIDE_ATTN_RES_BLOCK_CHUNK
            for ci in cutlass.range_constexpr(num_chunks):
                start: cutlass.Constexpr = ci * WIDE_ATTN_RES_BLOCK_CHUNK
                an: cutlass.Constexpr = min(
                    WIDE_ATTN_RES_BLOCK_CHUNK, self.nb - start
                )
                nvals: cutlass.Constexpr = 2 * an
                kpad: cutlass.Constexpr = 1 << max(nvals - 1, 0).bit_length()
                chunk_w = cute.make_rmem_tensor((an, 8), Uint32)
                # Issue all streaming block loads in this chunk before ALU work.
                for b in cutlass.range_constexpr(an):
                    src_idx: cutlass.Constexpr = start + b
                    w0 = load_words(
                        block_ptr64(blocks, token, src_idx, col0),
                        count=4,
                        mutable=True,
                        cache_policy="cs",
                    )
                    w1 = load_words(
                        block_ptr64(blocks, token, src_idx, col1),
                        count=4,
                        mutable=True,
                        cache_policy="cs",
                    )
                    for j in cutlass.range_constexpr(4):
                        chunk_w[b, j] = w0[j]
                        chunk_w[b, 4 + j] = w1[j]
                values = zeros(kpad, Float32)
                for b in cutlass.range_constexpr(an):
                    v = cute.make_rmem_tensor(16, Float32)
                    unpack8_into(
                        (chunk_w[b, 0], chunk_w[b, 1], chunk_w[b, 2], chunk_w[b, 3]),
                        v,
                        0,
                    )
                    unpack8_into(
                        (chunk_w[b, 4], chunk_w[b, 5], chunk_w[b, 6], chunk_w[b, 7]),
                        v,
                        8,
                    )
                    values[b] = dot16(v, v)
                    values[an + b] = dot16(v, q_w)
                self.block_reduce(values, nvals, kpad, warp_buf, total_buf, tid)
                logits = cute.make_rmem_tensor(an, Float32)
                for b in cutlass.range_constexpr(an):
                    logits[b] = total_buf[an + b] * attn_res_rstd(total_buf[b], eps)
                chunk_max = logits[0]
                for b in cutlass.range_constexpr(1, an):
                    chunk_max = cute.arch.fmax(chunk_max, logits[b])
                if cutlass.const_expr(ci == 0):
                    maximum = chunk_max
                    exp_sum = Float32(0)
                else:
                    old_max = scal[0]
                    maximum = cute.arch.fmax(old_max, chunk_max)
                    corr = cute.math.exp(old_max - maximum, fastmath=True)
                    exp_sum = scal[1] * corr
                    for i in cutlass.range_constexpr(16):
                        mix[i] = mix[i] * corr
                for b in cutlass.range_constexpr(an):
                    e = cute.math.exp(logits[b] - maximum, fastmath=True)
                    exp_sum = exp_sum + e
                    v = cute.make_rmem_tensor(16, Float32)
                    unpack8_into(
                        (chunk_w[b, 0], chunk_w[b, 1], chunk_w[b, 2], chunk_w[b, 3]),
                        v,
                        0,
                    )
                    unpack8_into(
                        (chunk_w[b, 4], chunk_w[b, 5], chunk_w[b, 6], chunk_w[b, 7]),
                        v,
                        8,
                    )
                    for i in cutlass.range_constexpr(16):
                        mix[i] = fma(e, v[i], mix[i])
                scal[0] = maximum
                scal[1] = exp_sum

    @cute.jit
    def stash_mix(self, mix_smem, scal_buf, mix, scal, r, tid):
        for chunk in cutlass.range_constexpr(4):
            words = (
                float_bits(mix[chunk * 4]),
                float_bits(mix[chunk * 4 + 1]),
                float_bits(mix[chunk * 4 + 2]),
                float_bits(mix[chunk * 4 + 3]),
            )
            store_shared_words(at(mix_smem, r, chunk, tid, 0), words)
        if tid == 0:
            scal_buf[r, 0] = scal[0]
            scal_buf[r, 1] = scal[1]

    @cute.jit
    def load_stashed_mix(self, mix_smem, scal_buf, mix, scal, r, tid):
        for chunk in cutlass.range_constexpr(4):
            words = smem_words(at(mix_smem, r, chunk, tid, 0))
            for i in cutlass.range_constexpr(4):
                mix[chunk * 4 + i] = bits_float(words[i])
        scal[0] = scal_buf[r, 0]
        scal[1] = scal_buf[r, 1]

    @cute.jit
    def twoshot_push(self, local_partial, recv, peers, rank, m, cta, grid_x, tid):
        """Phase 1: push sanitized BF16 partials for all owned tokens to peer recv."""
        owner0 = tid // self.w_vecs
        owner1 = owner0 + self.n_subs
        local_col = (tid % self.w_vecs) * 8
        col0 = tid * 8
        col1 = WIDE_ATTN_RES_HALF + col0
        peer0 = Int64(peers[owner0])
        peer1 = Int64(peers[owner1])
        cap: cutlass.Constexpr = recv.shape[1]
        width: cutlass.Constexpr = recv.shape[2]
        rank_base = Int64(rank) * Int64(cap * width) + Int64(local_col)
        token = cta
        while token < m:
            w0 = load_words(
                row_ptr64(local_partial, token, col0),
                count=4,
                mutable=True,
                cache_policy="cs",
            )
            w1 = load_words(
                row_ptr64(local_partial, token, col1),
                count=4,
                mutable=True,
                cache_policy="cs",
            )
            s0 = (
                no_neg_zero(w0[0]),
                no_neg_zero(w0[1]),
                no_neg_zero(w0[2]),
                no_neg_zero(w0[3]),
            )
            s1 = (
                no_neg_zero(w1[0]),
                no_neg_zero(w1[1]),
                no_neg_zero(w1[2]),
                no_neg_zero(w1[3]),
            )
            byte_off = (rank_base + Int64(token) * Int64(width)) * Int64(2)
            store_relaxed(peer0 + byte_off, s0)
            store_relaxed(peer1 + byte_off, s1)
            token = token + grid_x
        cute.arch.sync_threads()

    @cute.jit
    def twoshot_reduce(
        self, recv, gather, gather_mc, ts_smem, rank, m, cta, grid_x, tid
    ):
        """Phase 3: poll peer recv, re-arm recv, deterministic FP32 tree sum,
        round once to BF16 (no -0.0), and multicast store into gather."""
        sub = tid // self.w_vecs
        vec = tid % self.w_vecs
        r0 = sub * 2
        local_col = vec * 8
        cap: cutlass.Constexpr = recv.shape[1]
        width: cutlass.Constexpr = recv.shape[2]
        slot_stride: cutlass.Constexpr = cap * width
        token = cta
        while token < m:
            base = (
                recv.iterator
                + Int64(r0) * Int64(slot_stride)
                + Int64(token) * Int64(width)
                + Int64(local_col)
            )
            got = poll(base, slot_stride, 2)
            rearm(base)
            rearm(base + slot_stride)
            for j in cutlass.range_constexpr(4):
                a0, a1 = unpack_bf16(got[0, j])
                b0, b1 = unpack_bf16(got[1, j])
                ts_smem[sub, 2 * j, vec] = add_rn(a0, b0)
                ts_smem[sub, 2 * j + 1, vec] = add_rn(a1, b1)
            cute.arch.sync_threads()
            if sub == 0:
                reduced = cute.make_rmem_tensor(8, Float32)
                for e in cutlass.range_constexpr(8):
                    s01 = add_rn(ts_smem[0, e, vec], ts_smem[1, e, vec])
                    s23 = add_rn(ts_smem[2, e, vec], ts_smem[3, e, vec])
                    if cutlass.const_expr(self.n_subs == 4):
                        reduced[e] = add_rn(s01, s23)
                    else:
                        s45 = add_rn(ts_smem[4, e, vec], ts_smem[5, e, vec])
                        s67 = add_rn(ts_smem[6, e, vec], ts_smem[7, e, vec])
                        reduced[e] = add_rn(add_rn(s01, s23), add_rn(s45, s67))
                words = (
                    pack_pair(reduced[0], reduced[1], policy="latent"),
                    pack_pair(reduced[2], reduced[3], policy="latent"),
                    pack_pair(reduced[4], reduced[5], policy="latent"),
                    pack_pair(reduced[6], reduced[7], policy="latent"),
                )
                col = Int64(rank) * Int64(width) + Int64(local_col)
                gather_off = Int64(token) * Int64(WIDE_ATTN_RES_HIDDEN) + col
                multicast_words(gather_mc + gather_off * Int64(2), words)
            cute.arch.sync_threads()
            token = token + grid_x

    @cute.jit
    def post_row(
        self,
        source,
        prefix,
        blocks,
        q_w,
        out_norm_w,
        output,
        eps: Float32,
        out_eps: Float32,
        aux,
        mix,
        scal,
        warp_buf,
        total_buf,
        token,
        col0,
        col1,
        tid,
    ):
        """Consume delta/mailbox/gather, update prefix/aux/block, write output."""
        old = cute.make_rmem_tensor(16, Float32)
        if cutlass.const_expr(self.has_delta):
            pw0 = load_words(row_ptr64(prefix, token, col0), count=4, mutable=True)
            pw1 = load_words(row_ptr64(prefix, token, col1), count=4, mutable=True)
            unpack8_into(pw0, old, 0)
            unpack8_into(pw1, old, 8)
        cur = cute.make_rmem_tensor(16, Float32)
        if cutlass.const_expr(self.twoshot or self.slots == 1):
            base0 = (
                source.iterator
                + Int64(token) * Int64(WIDE_ATTN_RES_HIDDEN)
                + Int64(col0)
            )
            got = poll(base0, WIDE_ATTN_RES_HALF, 2)
            unpack8_into((got[0, 0], got[0, 1], got[0, 2], got[0, 3]), cur, 0)
            unpack8_into((got[1, 0], got[1, 1], got[1, 2], got[1, 3]), cur, 8)
        elif cutlass.const_expr(self.slots > 1):
            cur.fill(0)
            slot_stride: cutlass.Constexpr = source.shape[1] * WIDE_ATTN_RES_HIDDEN
            base0 = (
                source.iterator
                + Int64(token) * Int64(WIDE_ATTN_RES_HIDDEN)
                + Int64(col0)
            )
            got0 = poll(base0, slot_stride, self.slots)
            got1 = poll(base0 + WIDE_ATTN_RES_HALF, slot_stride, self.slots)
            for slot in cutlass.range_constexpr(self.slots):
                part = cute.make_rmem_tensor(16, Float32)
                unpack8_into(
                    (got0[slot, 0], got0[slot, 1], got0[slot, 2], got0[slot, 3]),
                    part,
                    0,
                )
                unpack8_into(
                    (got1[slot, 0], got1[slot, 1], got1[slot, 2], got1[slot, 3]),
                    part,
                    8,
                )
                for i in cutlass.range_constexpr(16):
                    cur[i] = add_rn(cur[i], part[i])
            for j in cutlass.range_constexpr(8):
                w = bf16x2(cur[2 * j], cur[2 * j + 1])
                rlo, rhi = unpack_bf16(w)
                cur[2 * j] = rlo
                cur[2 * j + 1] = rhi
        else:
            dw0 = load_words(
                row_ptr64(source, token, col0),
                count=4,
                mutable=True,
                cache_policy="cs",
            )
            dw1 = load_words(
                row_ptr64(source, token, col1),
                count=4,
                mutable=True,
                cache_policy="cs",
            )
            unpack8_into(dw0, cur, 0)
            unpack8_into(dw1, cur, 8)

        new_words = cute.make_rmem_tensor(8, Uint32)
        new_v = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(8):
            lo, hi = cur[2 * j], cur[2 * j + 1]
            if cutlass.const_expr(self.has_delta):
                lo = add_rn(old[2 * j], lo)
                hi = add_rn(old[2 * j + 1], hi)
            w = bf16x2(lo, hi)
            new_words[j] = w
            rlo, rhi = unpack_bf16(w)
            new_v[2 * j] = rlo
            new_v[2 * j + 1] = rhi

        row0 = (new_words[0], new_words[1], new_words[2], new_words[3])
        row1 = (new_words[4], new_words[5], new_words[6], new_words[7])
        store_words(row_ptr64(prefix, token, col0), row0)
        store_words(row_ptr64(prefix, token, col1), row1)
        for stream_out in aux:
            store_words(row_ptr64(stream_out, token, col0), row0)
            store_words(row_ptr64(stream_out, token, col1), row1)
        if cutlass.const_expr(self.write >= 0):
            store_words(block_ptr64(blocks, token, self.write, col0), row0)
            store_words(block_ptr64(blocks, token, self.write, col1), row1)

        values = zeros(self.kpost, Float32)
        values[0] = dot16(new_v, new_v)
        if cutlass.const_expr(self.nb > 0):
            values[1] = dot16(new_v, q_w)
            if cutlass.const_expr(not self.final):
                values[2] = dot16(mix, new_v)
                values[3] = dot16(mix, mix)
        self.block_reduce(values, self.npost, self.kpost, warp_buf, total_buf, tid)

        out_norm = cute.make_rmem_tensor(16, Float32)
        unpack8_into(
            (out_norm_w[0], out_norm_w[1], out_norm_w[2], out_norm_w[3]),
            out_norm,
            0,
        )
        unpack8_into(
            (out_norm_w[4], out_norm_w[5], out_norm_w[6], out_norm_w[7]),
            out_norm,
            8,
        )
        result = cute.make_rmem_tensor(16, Float32)
        if cutlass.const_expr(self.nb == 0):
            if cutlass.const_expr(self.final):
                scale = rms_norm_rstd(total_buf[0], out_eps)
            else:
                scale = attn_res_rstd(total_buf[0], out_eps)
            for i in cutlass.range_constexpr(16):
                result[i] = new_v[i] * scale * out_norm[i]
        else:
            maximum, exp_sum = scal[0], scal[1]
            ss, dot_v = total_buf[0], total_buf[1]
            logit = dot_v * attn_res_rstd(ss, eps)
            top = cute.arch.fmax(maximum, logit)
            alpha = cute.math.exp(maximum - top, fastmath=True)
            ep = cute.math.exp(logit - top, fastmath=True)
            denominator = fma(alpha, exp_sum, ep)
            if cutlass.const_expr(self.final):
                inverse = rcp_approx(denominator)
                for j in cutlass.range_constexpr(8):
                    lo = fma(ep, new_v[2 * j], alpha * mix[2 * j]) * inverse
                    hi = fma(ep, new_v[2 * j + 1], alpha * mix[2 * j + 1]) * inverse
                    w = bf16x2(lo, hi)
                    rlo, rhi = unpack_bf16(w)
                    result[2 * j] = rlo
                    result[2 * j + 1] = rhi
                fin = zeros(1, Float32)
                fin[0] = dot16(result, result)
                self.block_reduce(fin, 1, 1, warp_buf, total_buf, tid)
                scale = rms_norm_rstd(total_buf[0], out_eps)
                for i in cutlass.range_constexpr(16):
                    result[i] = result[i] * scale * out_norm[i]
            else:
                a2, t3 = alpha * alpha, total_buf[3]
                ae2 = Float32(2) * alpha * ep
                quad = cute.arch.fmax(
                    Float32(0), fma(a2, t3, fma(ae2, total_buf[2], ep * ep * ss))
                )
                scale = attn_res_rstd(quad, out_eps, denominator)
                ca, cp = alpha * scale, ep * scale
                for i in cutlass.range_constexpr(16):
                    result[i] = fma(ca, mix[i], cp * new_v[i]) * out_norm[i]

        out_w = cute.make_rmem_tensor(8, Uint32)
        for j in cutlass.range_constexpr(8):
            out_w[j] = bf16x2(result[2 * j], result[2 * j + 1])
        store_words(
            row_ptr64(output, token, col0),
            (out_w[0], out_w[1], out_w[2], out_w[3]),
        )
        store_words(
            row_ptr64(output, token, col1),
            (out_w[4], out_w[5], out_w[6], out_w[7]),
        )

        if cutlass.const_expr(self.twoshot or self.slots == 1):
            base0 = (
                source.iterator
                + Int64(token) * Int64(WIDE_ATTN_RES_HIDDEN)
                + Int64(col0)
            )
            rearm(base0)
            rearm(base0 + WIDE_ATTN_RES_HALF)
        elif cutlass.const_expr(self.slots > 1):
            slot_stride: cutlass.Constexpr = source.shape[1] * WIDE_ATTN_RES_HIDDEN
            base0 = (
                source.iterator
                + Int64(token) * Int64(WIDE_ATTN_RES_HIDDEN)
                + Int64(col0)
            )
            for slot in cutlass.range_constexpr(self.slots):
                rearm(base0 + Int64(slot) * Int64(slot_stride))
                rearm(base0 + Int64(slot) * Int64(slot_stride) + WIDE_ATTN_RES_HALF)

    @cute.jit
    def run_pre_batch(
        self,
        blocks,
        q_w,
        eps: Float32,
        m,
        cta,
        grid_x,
        col0,
        col1,
        mix,
        scal,
        warp_buf,
        total_buf,
        scal_buf,
        mix_smem,
        tid,
    ):
        """Pre-reduce up to `k_pre` rows per CTA into SMEM before PDL wait."""
        if cutlass.const_expr(self.k_pre > 0):
            n_rows = (m - cta + grid_x - Int32(1)) // grid_x
            pre_rows = cutlass.min(Int32(self.k_pre), n_rows)
            r = Int32(0)
            token = cta
            while r < pre_rows:
                self.pre_row(
                    blocks,
                    q_w,
                    eps,
                    token,
                    col0,
                    col1,
                    mix,
                    scal,
                    warp_buf,
                    total_buf,
                    tid,
                )
                self.stash_mix(mix_smem, scal_buf, mix, scal, r, tid)
                r = r + Int32(1)
                token = token + grid_x
            cute.arch.sync_threads()

    @cute.jit
    def run_post_loop(
        self,
        source,
        prefix,
        blocks,
        q_w,
        out_norm_w,
        output,
        eps: Float32,
        out_eps: Float32,
        aux,
        m,
        cta,
        grid_x,
        col0,
        col1,
        mix,
        scal,
        warp_buf,
        total_buf,
        scal_buf,
        mix_smem,
        tid,
    ):
        """Persistent row loop consuming delta/mailbox/gather into AttnRes."""
        r = Int32(0)
        token = cta
        while token < m:
            if cutlass.const_expr(self.nb > 0):
                if r < Int32(self.k_pre):
                    self.load_stashed_mix(mix_smem, scal_buf, mix, scal, r, tid)
                else:
                    self.pre_row(
                        blocks,
                        q_w,
                        eps,
                        token,
                        col0,
                        col1,
                        mix,
                        scal,
                        warp_buf,
                        total_buf,
                        tid,
                    )
            self.post_row(
                source,
                prefix,
                blocks,
                q_w,
                out_norm_w,
                output,
                eps,
                out_eps,
                aux,
                mix,
                scal,
                warp_buf,
                total_buf,
                token,
                col0,
                col1,
                tid,
            )
            r = r + Int32(1)
            token = token + grid_x

    @cute.kernel
    def kernel(self, args):
        primary, prefix, blocks, norm, query, out_norm, output, eps, out_eps = args[0:9]
        cta, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        tid, _, _ = cute.arch.thread_idx()
        m = Int32(prefix.shape[0])
        col0 = tid * 8
        col1 = WIDE_ATTN_RES_HALF + col0

        warp_buf, total_buf, scal_buf, mix_smem, ts_smem = self.setup(
            cutlass.memory.SmemAllocator()
        )
        q_w, out_norm_w = self.load_weights(norm, query, out_norm, col0, col1)
        mix = cute.make_rmem_tensor(16, Float32)
        scal = cute.make_rmem_tensor(2, Float32)

        if cutlass.const_expr(self.twoshot):
            recv, peers, gather, gather_mc, rank = args[9:14]
            aux = args[14:]
            # Wait for cuBLAS o_proj local partial before Phase 1 NVLink push.
            cute.arch.griddepcontrol_wait()
            self.twoshot_push(primary, recv, peers, rank, m, cta, grid_x, tid)
            # Phase 2: pre-reduce immutable blocks while peer pushes transit NVLink.
            self.run_pre_batch(
                blocks,
                q_w,
                eps,
                m,
                cta,
                grid_x,
                col0,
                col1,
                mix,
                scal,
                warp_buf,
                total_buf,
                scal_buf,
                mix_smem,
                tid,
            )
            # Phase 3: deterministic FP32 reduction + multicast into gather.
            self.twoshot_reduce(
                recv, gather, gather_mc, ts_smem, rank, m, cta, grid_x, tid
            )
            # Phase 4: poll gather, finalize AttnRes, and re-arm gather.
            self.run_post_loop(
                gather,
                prefix,
                blocks,
                q_w,
                out_norm_w,
                output,
                eps,
                out_eps,
                aux,
                m,
                cta,
                grid_x,
                col0,
                col1,
                mix,
                scal,
                warp_buf,
                total_buf,
                scal_buf,
                mix_smem,
                tid,
            )
        else:
            aux = args[9:]
            # Pre-PDL phase: pre-load & pre-reduce immutable saved blocks before
            # waiting on delta (slots=0) or polling the Lamport mailbox (slots>0).
            self.run_pre_batch(
                blocks,
                q_w,
                eps,
                m,
                cta,
                grid_x,
                col0,
                col1,
                mix,
                scal,
                warp_buf,
                total_buf,
                scal_buf,
                mix_smem,
                tid,
            )
            if cutlass.const_expr(self.slots == 0):
                cute.arch.griddepcontrol_wait()
            self.run_post_loop(
                primary,
                prefix,
                blocks,
                q_w,
                out_norm_w,
                output,
                eps,
                out_eps,
                aux,
                m,
                cta,
                grid_x,
                col0,
                col1,
                mix,
                scal,
                warp_buf,
                total_buf,
                scal_buf,
                mix_smem,
                tid,
            )
            if cutlass.const_expr(self.write < 0):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.slots > 0):
                cute.arch.griddepcontrol_wait()


@cache
def compile_wide_consumer(
    nb: int,
    delta: bool,
    write: int,
    final: bool,
    slots: int,
    cap: int,
    max_ctas: int,
    arch: str,
    aux: bool = False,
    twoshot: bool = False,
    tp: int = 8,
):
    """Compile and cache a dynamic-M persistent `WideAttnRes` kernel."""
    row = dynamic_fake(2)
    weight = fake((WIDE_ATTN_RES_HIDDEN,), (1,))
    eps = cutlass.Float32(1e-6)
    source = (
        fake((slots, cap, WIDE_ATTN_RES_HIDDEN), (cap * WIDE_ATTN_RES_HIDDEN, 7168, 1))
        if slots
        else row
    )
    kernel = WideAttnRes(
        nb,
        max_ctas=max_ctas,
        slots=slots,
        has_delta=delta,
        write=write,
        final=final,
        twoshot=twoshot,
        tp=tp,
    )
    args: tuple = (source, row, dynamic_fake(3), weight, weight, weight, row, eps, eps)
    if twoshot:
        recv = fake((tp, cap, WIDE_ATTN_RES_HIDDEN // tp))
        peers = fake((tp,), None, torch.int64)
        gather = fake(
            (1, cap, WIDE_ATTN_RES_HIDDEN), (cap * WIDE_ATTN_RES_HIDDEN, 7168, 1)
        )
        args += (recv, peers, gather, Int64(0), Int32(0))
    args += (row,) * aux
    return cute.compile(kernel, *args, make_fake_stream(), options=f"--gpu-arch={arch}")


class PreparedWideAttnRes:
    """Prepared persistent WideAttnRes consumer for ordinary, Lamport mailbox,
    and FP32-exact TwoShot AR inputs across M=65..768."""

    def __init__(
        self,
        weights,
        key: tuple[int, bool, int, bool],
        eps: tuple[float, float],
        *,
        compile_ordinary: bool = True,
    ):
        self.device = weights[0].device
        self.views = tuple(to_cute(w.reshape(-1)) for w in weights)
        self.key = key
        self.eps = tuple(map(cutlass.Float32, eps))
        self.max_ctas = wide_attn_res_sm_count(self.device)
        self.code: Any = self._compile(0, 0) if compile_ordinary else None
        self.aux_code: Any = None
        self.ring: Any = None
        self.ring_aux: Any = None
        self.twoshot: Any = None
        self.twoshot_aux: Any = None

    def _compile(self, slots, cap, aux=False, twoshot=False, tp=8):
        arch = architecture(self.device)
        return compile_wide_consumer(
            *self.key, slots, cap, self.max_ctas, arch, aux, twoshot, tp
        )

    @classmethod
    def for_target(
        cls,
        target,
        *,
        final: bool = False,
        has_delta: bool = True,
        compile_ordinary: bool = True,
    ):
        if final:
            norm, query = target.output_attn_res_norm, target.output_attn_res_proj
            output, nb, write = target.norm, target.num_attn_res_blocks, -1
        else:
            norm = target.self_attention_res_norm
            query, output = target.self_attention_res_proj, target.input_layernorm
            nb = target.prev_valid_blocks
            write = target.block_write_idx if target.is_block_write_layer else -1
        weights = (norm.weight, query.weight, output.weight)
        eps = (norm.variance_epsilon, output.variance_epsilon)
        return cls(
            weights,
            (nb, has_delta, write, final),
            eps,
            compile_ordinary=compile_ordinary,
        )

    @classmethod
    def for_post_attn(cls, decoder, *, compile_ordinary: bool = True):
        """Post-attention AttnRes (after o_proj + AR or fused TwoShot AR)."""
        norm, out_norm = decoder.mlp_res_norm, decoder.post_attention_layernorm
        weights = (
            norm.weight,
            decoder.mlp_res_proj.weight.squeeze(0),
            out_norm.weight,
        )
        nb = decoder.prev_valid_blocks + decoder.is_block_write_layer
        has_delta = not decoder.is_block_write_layer
        eps = (norm.variance_epsilon, out_norm.variance_epsilon)
        return cls(
            weights,
            (nb, has_delta, -1, False),
            eps,
            compile_ordinary=compile_ordinary,
        )

    def bind_ring(self, mailbox):
        shape = tuple(mailbox.shape[:2])
        self.ring = self._compile(*shape), to_cute(mailbox), shape
        if self.aux_code is not None:
            self.ring_aux = self._compile(*shape, aux=True)

    def bind_twoshot(self, twoshot, parity: int):
        recv, peers, gather, gather_mc = twoshot.views(parity)
        cap, tp = int(recv.shape[1]), int(twoshot.tp)
        code = self._compile(0, cap, aux=False, twoshot=True, tp=tp)
        if self.device.type == "cuda":
            dev_idx = (
                self.device.index
                if self.device.index is not None
                else torch.accelerator.current_device_index()
            )
            check_residency(
                code,
                dev_idx,
                self.max_ctas,
                WIDE_ATTN_RES_THREADS,
                "WideAttnRes(twoshot)",
            )
        extra = (
            to_cute(recv),
            to_cute(peers),
            to_cute(gather),
            Int64(gather_mc),
            Int32(twoshot.rank),
        )
        self.twoshot = code, extra, (cap, tp)
        if self.aux_code is not None:
            self.twoshot_aux = self._compile(0, cap, aux=True, twoshot=True, tp=tp)

    def bind_aux(self):
        if self.code is not None:
            self.aux_code = self._compile(0, 0, aux=True)
        else:
            self.aux_code = True  # sentinel marking aux requested
        if self.ring is not None:
            self.ring_aux = self._compile(*self.ring[2], aux=True)
        if self.twoshot is not None:
            cap, tp = self.twoshot[2]
            self.twoshot_aux = self._compile(0, cap, aux=True, twoshot=True, tp=tp)

    def run(self, delta, prefix, blocks, out, aux=None):
        if prefix.shape[0] == 0:
            return out
        code = self.code if aux is None else self.aux_code
        return self._launch(code, dynamic_view(delta), prefix, blocks, out, aux=aux)

    def run_ring(self, prefix, blocks, out, aux=None):
        if prefix.shape[0] == 0:
            return out
        code = self.ring[0] if aux is None else self.ring_aux
        return self._launch(code, self.ring[1], prefix, blocks, out, aux=aux)

    def run_twoshot(self, local_partial, prefix, blocks, out, aux=None):
        if prefix.shape[0] == 0:
            return out
        code = self.twoshot[0] if aux is None else self.twoshot_aux
        return self._launch(
            code,
            dynamic_view(local_partial),
            prefix,
            blocks,
            out,
            extra=self.twoshot[1],
            aux=aux,
        )

    def _launch(self, code, source, prefix, blocks, out, *, extra=(), aux=None):
        rows = (prefix, blocks, out) + (() if aux is None else (aux,))
        prefix_v, blocks_v, out_v, *aux_v = map(dynamic_view, rows)
        args = (*self.views, out_v, *self.eps, *extra, *aux_v)
        code(source, prefix_v, blocks_v, *args, stream(self.device))
        return out
