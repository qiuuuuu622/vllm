# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduce-scatter / all-gather over symmetric memory for Kimi-K3's
sequence-parallel prefill on ROCm (TP8 MI350X/MI355X, xGMI).

Rank r owns rows [r*R, (r+1)*R) of a [T, N] tensor (R = T / world):

  rs_rows(x [T, N])     -> [R, N]     own rows of the sum over ranks
  rs_cols(x [T, N])     -> [T, N/W]   own column block of the sum, plus the
                                      per-row sum of squares of that block
  ag_rows(x_own [R, N]) -> [T, N]     every owner's rows
  allreduce_vec(v [T])  -> [T]        fp32 vector all-reduce

Reduce-scatters push (remote stores) from an ordinary local tensor into each
remote owner's (o != rank) slot of its symmetric buffer, skipping the local
self-copy into slow uncached symmetric memory. Each owner then sums all slots
locally in fp32 in a fixed order 0..W-1, reading slot `rank` directly from its
ordinary local tensor so every sum is bit-exact and independent of schedule.
All-gathers stage the own rows into the local symmetric buffer so peers can
pull them, then pull remote owners' rows via 16B-aligned prefetched loads while
copying this rank's own rows directly from ordinary HBM. Each collective is a
barrier (every peer is done with the buffer's previous contents), the copy
kernel on a fixed number of workgroups (the rest of the GPU stays free for
overlapped compute), a barrier, and the local reduction. Buffers are per name
and hold max_rows x max_width elements; callers pick names so that one buffer
is never used by two collectives at once.
"""

import math

import torch
import torch.distributed._symmetric_memory as symm_mem

from vllm.triton_utils import tl, triton

BR = 8
# Workgroups that sum the previous chunk beside rs_chunk's push.
_SUM_CTAS = 64
# Workgroups that copy this rank's own rows from ordinary HBM inside
# _pull_ag_rows_fast (finish in ~1-2 us at local HBM bandwidth).
_LOCAL_AG_CTAS = 8
# rs_chunk pushes its last chunk as Cr - Cr/_TAIL_DIV own rows, then the rest
# beside the first part's sum, when Cr >= _TAIL_MIN_CR. Below that the extra
# barrier costs what the hidden sum saves.
_TAIL_DIV = 4
_TAIL_MIN_CR = 768


def ctas_for_world(target: int, world: int) -> int:
    """Round CTA budget down (at least one step) to a positive multiple of
    lcm(world, world - 1), so both all-owner (world) and remote-only
    (world - 1) fast kernels bind every workgroup to a single peer."""
    if world <= 1:
        return max(1, target)
    step = math.lcm(world, world - 1)
    return max(step, (target // step) * step)


@triton.jit
def _peer(ptrs, p, ELEM: tl.constexpr):
    return tl.load(ptrs + p).to(tl.pointer_type(ELEM))


@triton.jit
def _push_rs_rows(
    src_ptr,
    src_stride,
    src_rows,
    dst_ptrs,
    dst_base,
    R,
    N,
    n_tiles,
    rank,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """dst[o] rows dst_base .. = src rows of remote owner o != rank (src rows
    o*R .., rows past src_rows read as 0); consecutive tiles go to different
    remote owners."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    peers: tl.constexpr = WORLD - 1
    n_ct = N // BC
    for t in range(pid, n_tiles, nprog):
        o = (rank + 1 + t % peers) % WORLD
        tt = t // peers
        rt = tt // n_ct
        ct = tt % n_ct
        rr = rt * BR + tl.arange(0, BR)
        c = ct * BC + tl.arange(0, BC)
        g = o * R + rr
        v = tl.load(
            src_ptr + g[:, None].to(tl.int64) * src_stride + c[None, :],
            mask=(g < src_rows)[:, None],
            other=0.0,
        )
        tl.store(
            _peer(dst_ptrs, o, tl.bfloat16)
            + (dst_base + rr)[:, None].to(tl.int64) * N
            + c[None, :],
            v,
        )


@triton.jit
def _push_loop(
    src_ptr,
    src_stride,
    src_rows,
    pb,
    o,
    dst_base,
    R,
    N,
    n_owner_tiles,
    peer_pid,
    peer_nprog,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Tiles peer_pid, peer_pid + peer_nprog, .. of one remote owner o: load
    the local rows, store them 16 bytes a lane, write-through, into o's buffer
    at pb. The next tile's load is issued before the current tile's store."""
    n_ct = N // BC
    rb = tl.arange(0, BR)
    cb = tl.arange(0, BC)
    if peer_pid < n_owner_tiles:
        rr = (peer_pid // n_ct) * BR + rb
        c = (peer_pid % n_ct) * BC + cb
        g = o * R + rr
        v = tl.load(
            src_ptr + g[:, None].to(tl.int64) * src_stride + c[None, :],
            mask=(g < src_rows)[:, None],
            other=0.0,
        )
        for tt in range(peer_pid, n_owner_tiles, peer_nprog):
            ttn = tt + peer_nprog
            rn = (ttn // n_ct) * BR + rb
            cn = (ttn % n_ct) * BC + cb
            gn = o * R + rn
            vn = tl.load(
                src_ptr + gn[:, None].to(tl.int64) * src_stride + cn[None, :],
                mask=((gn < src_rows) & (ttn < n_owner_tiles))[:, None],
                other=0.0,
            )
            dst = pb + (dst_base + rr)[:, None].to(tl.int64) * N + c[None, :]
            dst = tl.max_contiguous(tl.multiple_of(dst, [1, 16]), [1, BC])
            tl.store(dst, v, cache_modifier=".wt")
            v = vn
            rr = rn
            c = cn


@triton.jit
def _push_rs_rows_fast(
    src_ptr,
    src_stride,
    src_rows,
    dst_a32,
    dst_base,
    R,
    N,
    n_owner_tiles,
    rank,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """_push_rs_rows (same remote tiles, skipping o == rank) for a grid that is
    a multiple of WORLD - 1, so each workgroup's tiles all go to one remote
    owner and its peer pointer is loaded once. dst_a32[p] is peer p's buffer
    address / 32: the hints restore 16-byte alignment for write-through stores."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    peers: tl.constexpr = WORLD - 1
    p = pid % peers
    o = (rank + 1 + p) % WORLD
    pb = (tl.load(dst_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
    _push_loop(
        src_ptr,
        src_stride,
        src_rows,
        pb,
        o,
        dst_base,
        R,
        N,
        n_owner_tiles,
        pid // peers,
        nprog // peers,
        BR,
        BC,
    )


@triton.jit
def _push_sum_rs_fast(
    src_ptr,
    src_stride,
    src_rows,
    dst_a32,
    dst_base,
    R,
    N,
    n_owner_tiles,
    ctas,
    sum_buf,
    sum_local_ptr,
    sum_local_stride,
    sum_local_row0,
    sum_local_rows,
    sum_out,
    Cr,
    slot_stride,
    n_sum_tiles,
    n_sum_progs,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    BN: tl.constexpr,
):
    """Programs [0, ctas) run _push_rs_rows_fast (this chunk's remote push,
    skipping o == RANK); the rest run _sum_slots over the previous chunk's
    slots (Cr rows at sum_buf, reading slot `RANK` from ordinary HBM
    `sum_local_ptr`), which no peer touches while this chunk is pushed."""
    pid = tl.program_id(0)
    if pid < ctas:
        peers: tl.constexpr = WORLD - 1
        p = pid % peers
        o = (RANK + 1 + p) % WORLD
        pb = (tl.load(dst_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
        _push_loop(
            src_ptr,
            src_stride,
            src_rows,
            pb,
            o,
            dst_base,
            R,
            N,
            n_owner_tiles,
            pid // peers,
            ctas // peers,
            BR,
            BC,
        )
    else:
        n_cn = tl.cdiv(N, BN)
        sr = tl.arange(0, BR)
        sc = tl.arange(0, BN)
        for u in range(pid - ctas, n_sum_tiles, n_sum_progs):
            r2 = (u // n_cn) * BR + sr
            c2 = (u % n_cn) * BN + sc
            m = (r2[:, None] < Cr) & (c2[None, :] < N)
            off = r2[:, None].to(tl.int64) * N + c2[None, :]
            acc = tl.zeros([BR, BN], tl.float32)
            for s in tl.static_range(WORLD):
                if s == RANK:
                    gl = sum_local_row0 + r2
                    lm = (gl[:, None] < sum_local_rows) & m
                    v = tl.load(
                        sum_local_ptr
                        + gl[:, None].to(tl.int64) * sum_local_stride
                        + c2[None, :],
                        mask=lm,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    v = tl.load(sum_buf + s * slot_stride + off, mask=m, other=0.0).to(
                        tl.float32
                    )
                acc += v
            tl.store(sum_out + off, acc.to(tl.bfloat16), mask=m)


@triton.jit
def _push_rs_cols(
    src_ptr,
    src_stride,
    dst_ptrs,
    rank,
    T,
    CW,
    n_tiles,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """dst[o] slot `rank` ([T, CW] at rank*T) = src[:, o*CW:(o+1)*CW] for every
    remote owner o != rank; one tile spans the whole column block (BC >= CW)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    peers: tl.constexpr = WORLD - 1
    c = tl.arange(0, BC)
    cm = (c < CW)[None, :]
    for t in range(pid, n_tiles, nprog):
        o = (rank + 1 + t % peers) % WORLD
        rr = (t // peers) * BR + tl.arange(0, BR)
        v = tl.load(
            src_ptr + rr[:, None].to(tl.int64) * src_stride + (o * CW + c)[None, :],
            mask=cm,
            other=0.0,
        )
        tl.store(
            _peer(dst_ptrs, o, tl.bfloat16)
            + (rank * T + rr)[:, None].to(tl.int64) * CW
            + c[None, :],
            v,
            mask=cm,
        )


@triton.jit
def _push_rs_cols_fast(
    src_ptr,
    src_stride,
    dst_a32,
    rank,
    T,
    CW,
    n_rt,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Vectorized _push_rs_cols for a grid that is a multiple of WORLD - 1 and
    CW % 16 == 0. Each workgroup targets one remote peer o != rank with hoisted
    peer pointer, software-prefetched loads, and 16B-aligned write-through
    stores (CW boundary masked cleanly on 16-element boundaries)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    peers: tl.constexpr = WORLD - 1
    p = pid % peers
    o = (rank + 1 + p) % WORLD
    pb = (tl.load(dst_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
    peer_pid = pid // peers
    peer_nprog = nprog // peers
    rb = tl.arange(0, BR)
    c = tl.arange(0, BC)
    cm = (c < CW)[None, :]
    o_col = o * CW
    slot_off = rank * T
    if peer_pid < n_rt:
        rr = peer_pid * BR + rb
        v = tl.load(
            src_ptr + rr[:, None].to(tl.int64) * src_stride + (o_col + c)[None, :],
            mask=(rr < T)[:, None] & cm,
            other=0.0,
        )
        for rt in range(peer_pid, n_rt, peer_nprog):
            rtn = rt + peer_nprog
            rn = rtn * BR + rb
            vn = tl.load(
                src_ptr + rn[:, None].to(tl.int64) * src_stride + (o_col + c)[None, :],
                mask=(rn < T)[:, None] & cm,
                other=0.0,
            )
            dst = pb + (slot_off + rr)[:, None].to(tl.int64) * CW + c[None, :]
            dst = tl.max_contiguous(tl.multiple_of(dst, [1, 16]), [1, BC])
            tl.store(dst, v, mask=cm, cache_modifier=".wt")
            v = vn
            rr = rn


@triton.jit
def _sum_slots(
    buf_ptr,
    local_ptr,
    local_stride,
    local_row0,
    local_rows,
    local_col0,
    out_ptr,
    ss_ptr,
    rows,
    N,
    slot_stride,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    SUMSQ: tl.constexpr,
):
    """out[i, :] = sum over slots s=0..WORLD-1 in fp32, reading slot `RANK`
    directly from ordinary memory `local_ptr` instead of uncached symm mem;
    SUMSQ (one column tile only) also writes sum(out^2) per row."""
    rt = tl.program_id(0)
    rr = rt * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    m = (rr[:, None] < rows) & (c[None, :] < N)
    off = rr[:, None].to(tl.int64) * N + c[None, :]
    acc = tl.zeros([BR, BN], tl.float32)
    for s in tl.static_range(WORLD):
        if s == RANK:
            gl = local_row0 + rr
            lm = (gl[:, None] < local_rows) & m
            v = tl.load(
                local_ptr
                + gl[:, None].to(tl.int64) * local_stride
                + (local_col0 + c)[None, :],
                mask=lm,
                other=0.0,
            ).to(tl.float32)
        else:
            v = tl.load(buf_ptr + s * slot_stride + off, mask=m, other=0.0).to(
                tl.float32
            )
        acc += v
    y = acc.to(tl.bfloat16)
    tl.store(out_ptr + off, y, mask=m)
    if SUMSQ:
        yf = y.to(tl.float32)
        tl.store(ss_ptr + rr, tl.sum(yf * yf, axis=1), mask=rr < rows)


@triton.jit
def _pull_ag_rows(
    buf_ptrs,
    own_ptr,
    own_stride,
    out_ptr,
    rank,
    R,
    Cr,
    src0,
    N,
    n_tiles,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Fallback pull of owners' rows [src0, src0 + n_rows) into `out` in
    block-cyclic token order (chunk width Cr per owner; contiguous ag_rows sets
    Cr = R, src0 = 0). Reads o == rank from ordinary HBM `own_ptr`."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_ct = N // BC
    rb = tl.arange(0, BR)
    cb = tl.arange(0, BC)
    for t in range(pid, n_tiles, nprog):
        o = (rank + 1 + t) % WORLD
        tt = t // WORLD
        rt = tt // n_ct
        ct = tt % n_ct
        r_local0 = src0 + rt * BR
        c = ct * BC + cb
        if o == rank:
            v = tl.load(
                own_ptr
                + (r_local0 + rb)[:, None].to(tl.int64) * own_stride
                + c[None, :]
            )
        else:
            src = (o * R + r_local0 + rb)[:, None].to(tl.int64) * N + c[None, :]
            v = tl.load(_peer(buf_ptrs, o, tl.bfloat16) + src)
        chunk_j = r_local0 // Cr
        row_in_chunk = r_local0 % Cr
        dst_rr = (chunk_j * WORLD + o) * Cr + row_in_chunk + rb
        tl.store(out_ptr + dst_rr[:, None].to(tl.int64) * N + c[None, :], v)


@triton.jit
def _pull_ag_rows_fast(
    buf_a32,
    own_ptr,
    own_stride,
    out_ptr,
    rank,
    R,
    Cr,
    src0,
    n_rows,
    N,
    n_owner_tiles,
    ctas,
    local_ctas,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Vectorized pull of owners' rows [src0, src0 + n_rows) into `out` in
    block-cyclic token order. Programs [0, ctas) pull the WORLD - 1 remote
    peers via hoisted peer pointers and 16B-aligned prefetched loads
    (ctas % (WORLD - 1) == 0); programs [ctas, ctas + local_ctas) copy this
    rank's own rows directly from ordinary HBM `own_ptr`."""
    pid = tl.program_id(0)
    n_ct = N // BC
    rb = tl.arange(0, BR)
    cb = tl.arange(0, BC)
    if pid < ctas:
        peers: tl.constexpr = WORLD - 1
        p = pid % peers
        o = (rank + 1 + p) % WORLD
        pb = (tl.load(buf_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
        peer_pid = pid // peers
        peer_nprog = ctas // peers
        o_buf_base = o * R
        if peer_pid < n_owner_tiles:
            rt = peer_pid // n_ct
            ct = peer_pid % n_ct
            r_local0 = src0 + rt * BR
            c = ct * BC + cb
            src = (
                pb + (o_buf_base + r_local0 + rb)[:, None].to(tl.int64) * N + c[None, :]
            )
            src = tl.max_contiguous(tl.multiple_of(src, [1, 16]), [1, BC])
            v = tl.load(src)
            for tt in range(peer_pid, n_owner_tiles, peer_nprog):
                ttn = tt + peer_nprog
                rtn = ttn // n_ct
                ctn = ttn % n_ct
                rn_local0 = src0 + rtn * BR
                cn = ctn * BC + cb
                srcn = (
                    pb
                    + (o_buf_base + rn_local0 + rb)[:, None].to(tl.int64) * N
                    + cn[None, :]
                )
                srcn = tl.max_contiguous(tl.multiple_of(srcn, [1, 16]), [1, BC])
                vn = tl.load(srcn, mask=(rtn * BR + rb < n_rows)[:, None], other=0.0)
                chunk_j = r_local0 // Cr
                row_in_chunk = r_local0 % Cr
                dst_rr = (chunk_j * WORLD + o) * Cr + row_in_chunk + rb
                tl.store(out_ptr + dst_rr[:, None].to(tl.int64) * N + c[None, :], v)
                v = vn
                r_local0 = rn_local0
                c = cn
    else:
        lpid = pid - ctas
        for tt in range(lpid, n_owner_tiles, local_ctas):
            rt = tt // n_ct
            ct = tt % n_ct
            r_local0 = src0 + rt * BR
            c = ct * BC + cb
            v = tl.load(
                own_ptr
                + (r_local0 + rb)[:, None].to(tl.int64) * own_stride
                + c[None, :]
            )
            chunk_j = r_local0 // Cr
            row_in_chunk = r_local0 % Cr
            dst_rr = (chunk_j * WORLD + rank) * Cr + row_in_chunk + rb
            tl.store(out_ptr + dst_rr[:, None].to(tl.int64) * N + c[None, :], v)


@triton.jit
def _copy_rows(
    src_ptr, src_stride, dst_ptr, rows, N, BR: tl.constexpr, BC: tl.constexpr
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (r < rows)[:, None] & (c < N)[None, :]
    v = tl.load(src_ptr + r[:, None].to(tl.int64) * src_stride + c[None, :], mask=m)
    tl.store(dst_ptr + r[:, None].to(tl.int64) * N + c[None, :], v, mask=m)


@triton.jit
def _push_vec(
    src_ptr, dst_ptrs, T, RANK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    """dst[p] slot RANK ([T] fp32 at RANK*T) = src, for every remote peer p != RANK."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < T
    v = tl.load(src_ptr + i, mask=m)
    for p in tl.static_range(WORLD):
        if p != RANK:
            tl.store(_peer(dst_ptrs, p, tl.float32) + RANK * T + i, v, mask=m)


@triton.jit
def _sum_vec(
    buf_ptr,
    local_ptr,
    out_ptr,
    T,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < T
    acc = tl.zeros([BLOCK], tl.float32)
    for s in tl.static_range(WORLD):
        if s == RANK:
            acc += tl.load(local_ptr + i, mask=m, other=0.0)
        else:
            acc += tl.load(buf_ptr + s * T + i, mask=m, other=0.0)
    tl.store(out_ptr + i, acc, mask=m)


def _bc(n):
    for bc in (512, 256, 128, 64):
        if n % bc == 0:
            return bc
    raise ValueError(f"width {n} is not a multiple of 64")


class _Buf:
    def __init__(self, numel, dtype, dev, group_name):
        self.t = symm_mem.empty((numel,), device=dev, dtype=dtype)
        self.h = symm_mem.rendezvous(self.t, group_name)
        self.ptrs = torch.tensor(self.h.buffer_ptrs, device=dev, dtype=torch.int64)
        # Peer buffer addresses in 32-byte units for vectorized fast kernels
        # (None unless every peer buffer is 32-byte aligned).
        bp = list(self.h.buffer_ptrs)
        self.a32 = (
            torch.tensor([x // 32 for x in bp], device=dev, dtype=torch.int64)
            if all(x % 32 == 0 for x in bp)
            else None
        )


class SPCollectives:
    """Symmetric buffers are per name, each max_rows * max_width bf16 elements
    (max_rows * world fp32 for allreduce_vec).

    With `opt_barriers=True` (default), cross-rank quiescence is tracked per
    buffer by a monotonic barrier epoch on the collective stream: any full-world
    barrier issued after a buffer's last read/write proves every peer has
    retired its accesses to that buffer, so the pre-write barrier is elided.
    All barriers share one canonical symmetric-memory handle on the stream so
    cross-buffer ordering is total, and a stream switch invalidates all tracked
    epochs conservatively.
    """

    def __init__(
        self,
        group_name,
        rank,
        world,
        max_rows,
        dev,
        max_width=7168,
        opt_barriers: bool = True,
    ):
        self.group_name, self.rank, self.world, self.dev = group_name, rank, world, dev
        self.max_rows, self.max_width = max_rows, max_width
        self.opt_barriers = bool(opt_barriers)
        self.bufs: dict[str, _Buf] = {}
        # Per buffer name: the (R, k, N) of a completed rs_chunk sequence when
        # it was the buffer's last user (see rs_chunk); any other use clears it.
        self._last: dict[str, tuple[int, int, int]] = {}
        # Previous chunk's ordinary local partial kept alive for deferred
        # _push_sum_rs_fast local-slot reads when skipping o == rank self-copy.
        self._pending_local: dict[str, torch.Tensor] = {}
        # Staged ordinary local tensor kept for ag_pull / ag_pull_all so local
        # rows are copied from cached HBM instead of uncached symmetric memory.
        self._staged_own: dict[str, torch.Tensor] = {}
        self._epoch: int = 0
        self._dirty_epoch: dict[str, int] = {}
        self._stream_id: int | None = None
        self._sync_buf: _Buf | None = None

    def _current_stream_id(self) -> int:
        if self.dev.type == "cuda":
            return int(torch.cuda.current_stream(self.dev).cuda_stream)
        return 0

    def _check_stream(self) -> None:
        sid = self._current_stream_id()
        if self._stream_id is not None and sid != self._stream_id:
            # Stream switch: prior barriers on another stream do not order
            # work on this stream, so conservatively mark all buffers dirty.
            for name in self._dirty_epoch:
                self._dirty_epoch[name] = self._epoch
            self._last.clear()
        self._stream_id = sid

    def _buf(self, name, numel, dtype=torch.bfloat16, max_width=None):
        b = self.bufs.get(name)
        if b is None:
            width = self.max_width if max_width is None else max_width
            cap = max(
                numel,
                self.max_rows * (width if dtype == torch.bfloat16 else self.world),
            )
            b = self.bufs[name] = _Buf(cap, dtype, self.dev, self.group_name)
            # Conservatively mark freshly allocated buffers dirty once so the
            # first use still fences across ranks even if rendezvous does not
            # serialize the collective stream.
            self._dirty_epoch[name] = self._epoch
            if self._sync_buf is None:
                self._sync_buf = b
        assert b.t.numel() >= numel and b.t.dtype == dtype, (name, numel, b.t.numel())
        return b

    def _barrier(self, b):
        self._check_stream()
        target = self._sync_buf if (self.opt_barriers and self._sync_buf) else b
        target.h.barrier(channel=0)
        self._epoch += 1

    def _ensure_quiescent(self, *names_and_bufs: tuple[str, _Buf]) -> None:
        """Ensure every named buffer has no in-flight peer accesses."""
        self._check_stream()
        if not self.opt_barriers or any(
            self._dirty_epoch.get(name, self._epoch) >= self._epoch
            for name, _ in names_and_bufs
        ):
            self._barrier(names_and_bufs[0][1])

    def _mark_dirty(self, *names: str) -> None:
        for name in names:
            self._dirty_epoch[name] = self._epoch

    def rs_rows(self, x, name, ctas, rows=None, out=None):
        """x: [T, N] partial, any local tensor; T may be below `rows` (the
        padded row count), the missing rows count as 0."""
        N = x.shape[1]
        rows = x.shape[0] if rows is None else rows
        R = rows // self.world
        assert rows % (self.world * BR) == 0 and x.stride(1) == 1 and x.shape[0] <= rows
        self._last.pop(name, None)
        self._pending_local.pop(name, None)
        self._staged_own.pop(name, None)
        b = self._buf(name, rows * N)
        bc = _bc(N)
        if self.world > 1:
            self._ensure_quiescent((name, b))
            n_owner_tiles = (R // BR) * (N // bc)
            if b.a32 is not None and ctas > 0 and ctas % (self.world - 1) == 0:
                _push_rs_rows_fast[(ctas,)](
                    x,
                    x.stride(0),
                    x.shape[0],
                    b.a32,
                    self.rank * R,
                    R,
                    N,
                    n_owner_tiles,
                    self.rank,
                    WORLD=self.world,
                    BR=BR,
                    BC=bc,
                    num_warps=4,
                )
            else:
                _push_rs_rows[(ctas,)](
                    x,
                    x.stride(0),
                    x.shape[0],
                    b.ptrs,
                    self.rank * R,
                    R,
                    N,
                    n_owner_tiles * (self.world - 1),
                    self.rank,
                    WORLD=self.world,
                    BR=BR,
                    BC=bc,
                    num_warps=4,
                )
            self._barrier(b)
        out = (
            torch.empty(R, N, device=self.dev, dtype=torch.bfloat16)
            if out is None
            else out
        )
        _sum_slots[(R // BR, triton.cdiv(N, 512))](
            b.t,
            x,
            x.stride(0),
            self.rank * R,
            x.shape[0],
            0,
            out,
            out,
            R,
            N,
            R * N,
            RANK=self.rank,
            WORLD=self.world,
            BR=BR,
            BN=512,
            SUMSQ=False,
            num_warps=4,
        )
        if self.world > 1:
            self._mark_dirty(name)
        return out

    def rs_cols(self, x, name, ctas, out=None, ss=None):
        """-> (own column block [T, N / world] of the sum, fp32 per-row sum of
        squares of that block)."""
        T, N = x.shape
        CW = N // self.world
        assert T % BR == 0 and x.stride(1) == 1 and CW <= 1024
        self._last.pop(name, None)
        self._pending_local.pop(name, None)
        self._staged_own.pop(name, None)
        b = self._buf(name, T * N)
        bc = triton.next_power_of_2(CW)
        if self.world > 1:
            self._ensure_quiescent((name, b))
            n_rt = T // BR
            if (
                b.a32 is not None
                and ctas > 0
                and ctas % (self.world - 1) == 0
                and CW % 16 == 0
            ):
                _push_rs_cols_fast[(ctas,)](
                    x,
                    x.stride(0),
                    b.a32,
                    self.rank,
                    T,
                    CW,
                    n_rt,
                    WORLD=self.world,
                    BR=BR,
                    BC=bc,
                    num_warps=4,
                )
            else:
                _push_rs_cols[(ctas,)](
                    x,
                    x.stride(0),
                    b.ptrs,
                    self.rank,
                    T,
                    CW,
                    n_rt * (self.world - 1),
                    WORLD=self.world,
                    BR=BR,
                    BC=bc,
                    num_warps=4,
                )
            self._barrier(b)
        out = (
            torch.empty(T, CW, device=self.dev, dtype=torch.bfloat16)
            if out is None
            else out
        )
        ss = torch.empty(T, device=self.dev, dtype=torch.float32) if ss is None else ss
        _sum_slots[(T // BR, 1)](
            b.t,
            x,
            x.stride(0),
            0,
            T,
            self.rank * CW,
            out,
            ss,
            T,
            CW,
            T * CW,
            RANK=self.rank,
            WORLD=self.world,
            BR=BR,
            BN=bc,
            SUMSQ=True,
            num_warps=4,
        )
        if self.world > 1:
            self._mark_dirty(name)
        return out, ss

    def _launch_pull(
        self,
        b: _Buf,
        own: torch.Tensor | None,
        out: torch.Tensor,
        R: int,
        Cr: int,
        src0: int,
        n_rows: int,
        ctas: int,
    ) -> None:
        N = out.shape[1]
        bc = _bc(N)
        n_owner_tiles = (n_rows // BR) * (N // bc)
        if n_owner_tiles == 0:
            return
        if own is not None and own.shape == (R, N) and own.stride(1) == 1:
            own_ptr, own_stride = own, own.stride(0)
        else:
            own_ptr, own_stride = b.t[self.rank * R * N :], N
        if self.world == 1:
            self._stage(own_ptr[src0 : src0 + n_rows], out[src0 : src0 + n_rows])
            return
        if b.a32 is not None and ctas > 0 and ctas % (self.world - 1) == 0:
            local_ctas = min(_LOCAL_AG_CTAS, n_owner_tiles)
            _pull_ag_rows_fast[(ctas + local_ctas,)](
                b.a32,
                own_ptr,
                own_stride,
                out,
                self.rank,
                R,
                Cr,
                src0,
                n_rows,
                N,
                n_owner_tiles,
                ctas,
                local_ctas,
                WORLD=self.world,
                BR=BR,
                BC=bc,
                num_warps=4,
            )
            return
        _pull_ag_rows[(ctas,)](
            b.ptrs,
            own_ptr,
            own_stride,
            out,
            self.rank,
            R,
            Cr,
            src0,
            N,
            n_owner_tiles * self.world,
            WORLD=self.world,
            BR=BR,
            BC=bc,
            num_warps=4,
        )

    def ag_rows(self, x_own, name, ctas, out=None):
        """-> out [T, N], every owner's rows: own rows are copied into the
        local symmetric buffer for peers, then every rank pulls remote owners'
        rows into `out` and copies its own rows directly from `x_own`."""
        R, N = x_own.shape
        assert R % BR == 0 and x_own.stride(1) == 1
        T = R * self.world
        self._last.pop(name, None)
        self._pending_local.pop(name, None)
        self._staged_own.pop(name, None)
        b = self._buf(name, T * N)
        full = b.t[: T * N].view(T, N)
        out = (
            torch.empty(T, N, device=self.dev, dtype=torch.bfloat16)
            if out is None
            else out
        )
        if self.world > 1:
            self._ensure_quiescent((name, b))
            self._stage(x_own, full[self.rank * R : (self.rank + 1) * R])
            self._barrier(b)  # every owner's rows are in place
        self._launch_pull(b, x_own, out, R, R, 0, R, ctas)
        if self.world > 1:
            self._mark_dirty(name)
        return out

    @staticmethod
    def _stage(x, dst):
        rows, N = x.shape
        _copy_rows[(triton.cdiv(rows, 8), triton.cdiv(N, 512))](
            x, x.stride(0), dst, rows, N, BR=8, BC=512, num_warps=4
        )

    # Block-cyclic chunks: the batch is k chunks of C = T / k rows; rank r owns
    # rows [j C + r Cr, j C + (r+1) Cr) of chunk j (Cr = C / world), stored
    # locally as rows [j Cr, (j+1) Cr) of an [R, N] tensor.

    def rs_chunk(self, x, name, ctas, j, k, R, out):
        """x: chunk j's [<= C, N] partial in token order -> out[j Cr:(j+1) Cr]
        (own rows of the sum). Chunk 0 also waits until every peer is done with
        the buffer's previous contents, unless they came from a same-shape
        rs_chunk sequence. On the fast path chunk j's local sum runs inside
        chunk j+1's push launch (the last chunk sums its own), so `out` is
        complete only after the call for chunk k-1 and chunk j's `x` must stay
        unmodified until chunk j+1 finishes."""
        N = x.shape[1]
        Cr = R // k
        assert x.stride(1) == 1 and Cr % BR == 0
        self._staged_own.pop(name, None)
        b = self._buf(name, R * self.world * N)
        bc = _bc(N)
        if self.world == 1:
            _sum_slots[(Cr // BR, triton.cdiv(N, 512))](
                b.t,
                x,
                x.stride(0),
                0,
                x.shape[0],
                0,
                out[j * Cr : (j + 1) * Cr],
                out,
                Cr,
                N,
                R * N,
                RANK=0,
                WORLD=1,
                BR=BR,
                BN=512,
                SUMSQ=False,
                num_warps=4,
            )
            return
        key = (R, k, N)
        if j == 0:
            self._check_stream()
            prev_key = self._last.pop(name, None)
            needs_pre_barrier = prev_key != key and (
                not self.opt_barriers
                or self._dirty_epoch.get(name, self._epoch) >= self._epoch
            )
            if needs_pre_barrier:
                # Skipped either when an intervening full-world barrier already
                # drained every peer's reads of `name` (`opt_barriers=True`), or
                # right after a complete rs_chunk sequence of the same key
                # (R fixes the slot base): every peer summed its chunk-0 rows
                # before that sequence's final barrier, and the chunk >= 1 rows
                # it may still be summing are written only after the next
                # barrier. Every rank runs the same host sequence, so all skip
                # or none does. Needs k >= 2 for the same-key path.
                self._barrier(b)
        if b.a32 is not None and ctas > 0 and ctas % (self.world - 1) == 0:
            n_cs = triton.cdiv(N, 512)
            t = 0
            if j == k - 1 and j >= 1 and Cr >= _TAIL_MIN_CR:
                t = (Cr // _TAIL_DIV) // BR * BR
                t = t if BR <= t <= Cr - BR else 0
            H = Cr - t
            args = (
                x,
                x.stride(0),
                x.shape[0],
                b.a32,
                self.rank * R + j * Cr,
                Cr,
                N,
                (H // BR) * (N // bc),
            )
            if j == 0:
                _push_rs_rows_fast[(ctas,)](
                    *args, self.rank, WORLD=self.world, BR=BR, BC=bc, num_warps=4
                )
            else:
                prev_x = self._pending_local[name]
                n_sum = (Cr // BR) * n_cs
                S = min(_SUM_CTAS, n_sum)
                _push_sum_rs_fast[(ctas + S,)](
                    *args,
                    ctas,
                    b.t[(j - 1) * Cr * N :],
                    prev_x,
                    prev_x.stride(0),
                    self.rank * Cr,
                    prev_x.shape[0],
                    out[(j - 1) * Cr : j * Cr],
                    Cr,
                    R * N,
                    n_sum,
                    S,
                    RANK=self.rank,
                    WORLD=self.world,
                    BR=BR,
                    BC=bc,
                    BN=512,
                    num_warps=4,
                )
            self._barrier(b)
            if j < k - 1:
                self._pending_local[name] = x
            if t:
                # Tail rows [H, Cr) of every remote owner: the source view
                # starts H rows in, so owner o's row rr is x[o Cr + H + rr].
                # The peers' sums of rows [0, H) read rows this push does not
                # write.
                tx, tr = (x[H:], x.shape[0] - H) if x.shape[0] > H else (x, 0)
                n_sum = (H // BR) * n_cs
                S = min(_SUM_CTAS, n_sum)
                _push_sum_rs_fast[(ctas + S,)](
                    tx,
                    x.stride(0),
                    tr,
                    b.a32,
                    self.rank * R + j * Cr + H,
                    Cr,
                    N,
                    (t // BR) * (N // bc),
                    ctas,
                    b.t[j * Cr * N :],
                    x,
                    x.stride(0),
                    self.rank * Cr,
                    x.shape[0],
                    out[j * Cr : j * Cr + H],
                    H,
                    R * N,
                    n_sum,
                    S,
                    RANK=self.rank,
                    WORLD=self.world,
                    BR=BR,
                    BC=bc,
                    BN=512,
                    num_warps=4,
                )
                self._barrier(b)
            if j == k - 1:
                rows = t if t else Cr
                _sum_slots[(rows // BR, n_cs)](
                    b.t[(j * Cr + H) * N :] if t else b.t[j * Cr * N :],
                    x,
                    x.stride(0),
                    self.rank * Cr + (H if t else 0),
                    x.shape[0],
                    0,
                    out[j * Cr + H : (j + 1) * Cr] if t else out[j * Cr : (j + 1) * Cr],
                    out,
                    rows,
                    N,
                    R * N,
                    RANK=self.rank,
                    WORLD=self.world,
                    BR=BR,
                    BN=512,
                    SUMSQ=False,
                    num_warps=4,
                )
                self._pending_local.pop(name, None)
                if k >= 2:
                    self._last[name] = key
            self._mark_dirty(name)
            return
        if j == 0:
            self._pending_local.pop(name, None)
        else:
            assert name not in self._pending_local, (
                f"rs_chunk buffer {name!r} mixed fast and fallback CTA counts"
            )
        _push_rs_rows[(ctas,)](
            x,
            x.stride(0),
            x.shape[0],
            b.ptrs,
            self.rank * R + j * Cr,
            Cr,
            N,
            (Cr // BR) * (N // bc) * (self.world - 1),
            self.rank,
            WORLD=self.world,
            BR=BR,
            BC=bc,
            num_warps=4,
        )
        self._barrier(b)
        _sum_slots[(Cr // BR, triton.cdiv(N, 512))](
            b.t[j * Cr * N :],
            x,
            x.stride(0),
            self.rank * Cr,
            x.shape[0],
            0,
            out[j * Cr : (j + 1) * Cr],
            out,
            Cr,
            N,
            R * N,
            RANK=self.rank,
            WORLD=self.world,
            BR=BR,
            BN=512,
            SUMSQ=False,
            num_warps=4,
        )
        self._mark_dirty(name)
        if j == k - 1 and k >= 2:
            self._last[name] = key

    def ag_stage(self, x_own, name, max_width=None):
        """Own rows [R, N] into the local buffer for ag_pull / ag_pull_all."""
        R, N = x_own.shape
        self._last.pop(name, None)
        self._pending_local.pop(name, None)
        b = self._buf(name, R * self.world * N, max_width=max_width)
        if self.world > 1:
            self._ensure_quiescent((name, b))
            self._stage(
                x_own, b.t[self.rank * R * N : (self.rank + 1) * R * N].view(R, N)
            )
            self._barrier(b)
            self._mark_dirty(name)
        self._staged_own[name] = x_own

    def ag_stage_pair(
        self,
        x1_own,
        name1,
        x2_own,
        name2,
        max_width1=None,
        max_width2=None,
    ):
        """Stage two independent buffers behind a single shared barrier."""
        assert name1 != name2, (name1, name2)
        R1, N1 = x1_own.shape
        R2, N2 = x2_own.shape
        self._last.pop(name1, None)
        self._last.pop(name2, None)
        self._pending_local.pop(name1, None)
        self._pending_local.pop(name2, None)
        b1 = self._buf(name1, R1 * self.world * N1, max_width=max_width1)
        b2 = self._buf(name2, R2 * self.world * N2, max_width=max_width2)
        if self.world > 1:
            self._ensure_quiescent((name1, b1), (name2, b2))
            self._stage(
                x1_own,
                b1.t[self.rank * R1 * N1 : (self.rank + 1) * R1 * N1].view(R1, N1),
            )
            self._stage(
                x2_own,
                b2.t[self.rank * R2 * N2 : (self.rank + 1) * R2 * N2].view(R2, N2),
            )
            self._barrier(b1)
            self._mark_dirty(name1, name2)
        self._staged_own[name1] = x1_own
        self._staged_own[name2] = x2_own

    def ag_pull(self, name, out, j, k, R, ctas):
        """out[j C:(j+1) C] (token order) = every owner's local rows
        [j Cr, (j+1) Cr) staged by ag_stage."""
        N = out.shape[1]
        Cr = R // k
        assert Cr % BR == 0
        self._last.pop(name, None)
        b = self._buf(name, R * self.world * N)
        own = self._staged_own.get(name)
        self._launch_pull(b, own, out, R, Cr, j * Cr, Cr, ctas)
        if j == k - 1:
            self._staged_own.pop(name, None)
        if self.world > 1:
            self._mark_dirty(name)

    def ag_pull_all(self, name, out, k, R, ctas):
        """Pull all k block-cyclic chunks staged in `name` into `out` (token
        order) in a single kernel launch."""
        N = out.shape[1]
        Cr = R // k
        assert Cr % BR == 0
        self._last.pop(name, None)
        b = self._buf(name, R * self.world * N)
        own = self._staged_own.pop(name, None)
        self._launch_pull(b, own, out, R, Cr, 0, R, ctas)
        if self.world > 1:
            self._mark_dirty(name)

    def allreduce_vec(self, v, name, out=None):
        T = v.numel()
        self._last.pop(name, None)
        self._pending_local.pop(name, None)
        self._staged_own.pop(name, None)
        out = torch.empty_like(v) if out is None else out
        if self.world == 1:
            out.copy_(v)
            return out
        b = self._buf(name, T * self.world, torch.float32)
        self._ensure_quiescent((name, b))
        _push_vec[(triton.cdiv(T, 1024),)](
            v, b.ptrs, T, RANK=self.rank, WORLD=self.world, BLOCK=1024, num_warps=4
        )
        self._barrier(b)
        _sum_vec[(triton.cdiv(T, 1024),)](
            b.t,
            v,
            out,
            T,
            RANK=self.rank,
            WORLD=self.world,
            BLOCK=1024,
            num_warps=4,
        )
        self._mark_dirty(name)
        return out
