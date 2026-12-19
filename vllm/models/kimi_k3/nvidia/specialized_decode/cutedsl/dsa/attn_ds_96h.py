# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native 96-head `fp8_ds_mla` (656 B KV) sparse decode on B300 / SM100+ `tcgen05`.

Eliminates FlashMLA's 96 -> 128 head padding (+33.3% wasted Q/O HBM and TC/SFU),
split-KV reduction kernel, and per-layer `get_mla_metadata()` rebuilds under
Kimi-K3.1 DCP=8 decode (`M = 192..576`, `gathered = 96`, `656 B` KV rows).

Per token (`grid = (batch, 1, 1)`, NO cluster / NO split-KV / NO DSMEM):
  - **1 CTA (9 warps = 288 threads)** owns all 96 heads and all 512 latent cols:
    - Warps 0-7 (256 threads): async `Q` load (`96 x 576` BF16 = 108 KiB),
      2-stage double-buffered `BN=32` 656 B KV gather (4-row hoisted global
      loads for 4x HBM MLP + zero-register `cp.async` RoPE + register
      `E4M3->FP16->FP32*scale->BF16` NoPE dequant), single-pass register
      softmax (BF16 `P`, exact `row_max <= m_run` zero-rescale fast-skip),
      `x32`-vectorized TMEM rescaling + `O_2` register fold, and per-head
      bijective epilogue.
    - Warp 8 (32 threads): `tcgen05.mma.cta_group::1.kind::f16` (BF16xBF16->FP32)
      issuer for `QK` (`M=128, N=32, K=576`, 36 K16 MMAs) and `PV`
      (`N=256` -> TMEM `0..255`, `N=128` -> TMEM `256..383`,
      `N=128` -> TMEM `384..511`, `b_mn_major=True` reading `KV` in place with
      zero transpose).
  - **Double-buffered `PV(t)` <-> `load_kv(t+1)` overlap**: immediately after
    Warps 0-7 signal `BAR_P_FULL` so Warp 8 launches `PV(t)` on stage `s`,
    Warps 0-7 prefetch & dequantize `KV[t+1]` into stage `1 - s` concurrently
    with `PV(t)` (zero HBM bubble between `QK(t)` and `softmax(t)`).
  - **Zero 96->128 HBM/SMEM waste**: `Q` (108 KiB) + 4 KiB race-free M=128 tail
    pad + `2 x KV_bf16` (72 KiB) + `P` (8 KiB) + scratch = 194.0 KiB <= 227 KiB.
  - **Dual epilogue**:
    - `push=None` (`B >= 160`, `PROJECTED` partials): writes BF16 `latent[:B, :96, 512]`
      and natural-log FP32 `lse[:B, :96]` into `PreparedDsa`'s static buffers.
    - `push=(H, D, cap)` (`B <= 159`, `"bf16"` partials): enforces exact
      per-head bijection (`write partial[h] <=> lse[h] > EMPTY_LSE`), pushes
      BF16 latent + base-2 LSE straight into owners' `DcpMailbox`, and re-arms
      the 1152 B BF16 `query` mailbox (`DcpValue` `pushed=True`).
"""

from __future__ import annotations

import math
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream

from vllm.cute_utils import recast_val

from ..common.host import fake, stream, to_cute
from ..common.primitives import (
    alloc,
    asm,
    at,
    bf16x2,
    bits_float,
    copy_g2s,
    div_rn,
    fence_tmem,
    float_bits,
    launch,
    load_tmem,
    load_words,
    named_barrier,
    no_neg_zero,
    release_tmem,
    shared_address,
    store_relaxed,
    store_shared_words,
    store_words,
    wait,
    zeros,
)
from ..mla.dcp import EMPTY_LSE, Q_SENT
from .attn_sparse import (
    TCS_INTERLEAVE,
    TCS_SW128,
    tcs_commit,
    tcs_cp_commit_wait,
    tcs_desc,
    tcs_store_tmem,
)

# ---- 656 B fp8_ds_mla geometry -----------------------------------------------
DS_ROW_BYTES = 656  # 512 B FP8 NoPE + 16 B (4 x FP32 scales) + 128 B (64 x BF16 RoPE)
DS_NOPE_BYTES = 512
DS_SCALE_OFFSET = 512
DS_ROPE_OFFSET = 528
DS_HEADS = 96
DS_LATENT = 512
DS_QK_DIM = 576
DS_Q_BYTES = DS_QK_DIM * 2  # 1152 B per BF16 query head
DS_BN = 32  # keys per tile (2-stage double-buffered KV_bf16)
DS_THREADS = 288  # warps 0-7: load/dequant/softmax/epilogue; warp 8: tcgen05 MMA
DS_QK_BLOCKS = 9  # 576 / 64 BF16 elements (9 x 128 B swizzled blocks)
DS_NOPE_BLOCKS = 8  # 512 / 64 BF16 elements (8 x 128 B swizzled blocks)

# 128B-swizzled block sizes (8-row atoms of 1024 B):
DS_Q_BLOCK = DS_HEADS * 128  # 96 * 128 = 12,288 B (12 atoms)
DS_Q_BYTES_TOTAL = DS_QK_BLOCKS * DS_Q_BLOCK  # 9 * 12,288 = 110,592 B
DS_Q_TAIL_PAD = 4096  # dedicated zero pad for M=128 Q tail rows 96..127 (race-free!)
DS_KV_BLOCK = DS_BN * 128  # 32 * 128 = 4,096 B (4 atoms)
DS_KV_STAGE_BYTES = DS_QK_BLOCKS * DS_KV_BLOCK  # 9 * 4,096 = 36,864 B
DS_P_BYTES = 128 * (DS_BN * 2)  # 128 * 64 = 8,192 B (TCS_INTERLEAVE: LBO=128, SBO=512)

# SMEM offsets (1024-byte aligned base -> Q, KV0, KV1, P all 1024 B aligned):
OFF_Q = 0
OFF_Q_PAD = OFF_Q + DS_Q_BYTES_TOTAL  # 110,592
OFF_KV0 = OFF_Q_PAD + DS_Q_TAIL_PAD  # 114,688 (= 112 * 1024)
OFF_KV1 = OFF_KV0 + DS_KV_STAGE_BYTES  # 151,552 (= 148 * 1024)
OFF_P = OFF_KV1 + DS_KV_STAGE_BYTES  # 188,416 (= 184 * 1024)
OFF_ALPHA = OFF_P + DS_P_BYTES  # 196,608 (128 * 4 = 512 B)
OFF_ROWS = OFF_ALPHA + 512  # 197,120 (2 * 32 * 4 = 256 B)
OFF_VMASK = OFF_ROWS + 256  # 197,376 (2 * 4 B stage vmasks + 8 B pad = 16 B)
OFF_PP = OFF_VMASK + 16  # 197,392 (2 * 16 * 8 = 256 B; 8 B aligned)
OFF_HEAD_OK = OFF_PP + 256  # 197,648 (128 * 4 = 512 B per-head exact valid flag)
DS_SMEM_BYTES = OFF_HEAD_OK + 512  # 198,160 B (193.5 KiB << 227 KiB SM103 limit!)
assert OFF_KV0 % 1024 == 0 and OFF_KV1 % 1024 == 0 and OFF_P % 1024 == 0
assert OFF_PP % 8 == 0 and OFF_HEAD_OK % 4 == 0
assert DS_SMEM_BYTES + 2048 <= 232448, DS_SMEM_BYTES

# TMEM column layout (512 columns total, M = 128 rows):
TMEM_O0 = 0  # 256 cols: persistent latent dims 0..255
TMEM_O1 = 256  # 128 cols: persistent latent dims 256..383
TMEM_S = 384  # 32 cols: QK scores S[128, 32] (time-shared with TMEM_O2)
TMEM_O2 = 384  # 128 cols: tile PV dims 384..511 (folded into 64 FP32 regs/thread)

# mbarrier indices:
BAR_K_FULL0 = 0
BAR_K_FULL1 = 1
BAR_S_FULL = 2
BAR_P_FULL = 3
BAR_O_FULL = 4
BAR_O2_DONE = 5

LN2 = math.log(2.0)
LOG2E = math.log2(math.e)


def ds_bf16_instruction(n: int, b_mn_major: bool) -> int:
    """tcgen05 `kind::f16` instruction descriptor: BF16 A and B, FP32 D, M = 128."""
    assert n % 8 == 0 and 8 <= n <= 256, n
    return (
        (1 << 4)  # D = FP32
        | (1 << 7)  # A = BF16
        | (1 << 10)  # B = BF16
        | (int(b_mn_major) << 16)  # B major: 0 = K-major, 1 = MN-major
        | ((n >> 3) << 17)  # N / 8
        | ((128 >> 4) << 24)  # M / 16 = 8 (M = 128)
    )


@asm()
def ds_mma_bf16_ss(d, a, b, instruction, accumulate):
    """One tcgen05 BF16xBF16->FP32 MMA, A and B from shared memory descriptors."""
    code = "{ .reg .pred p; setp.ne.b32 p,$4,0; "
    code += "tcgen05.mma.cta_group::1.kind::f16 [$0],$1,$2,$3,p; }"
    ops = (Uint32(d), Uint64(a), Uint64(b), Uint32(instruction), Int32(accumulate))
    return code, "r,l,l,r,r", ops


@asm((Uint32, Uint32), pure=True)
def dequant_fp8x4_to_bf16x4(word, scale):
    """Dequantize 4 packed E4M3FN bytes (`word` = {b0, b1, b2, b3}) by `scale`
    into 2 packed BF16x2 words (`{bf16(b0*s), bf16(b1*s)}`,
    `{bf16(b2*s), bf16(b3*s)}`). E4M3 -> FP16 -> FP32 is lossless."""
    code = (
        "{ .reg .b16 lo16, hi16; .reg .b32 h0, h1; "
        ".reg .f16 f0, f1, f2, f3; .reg .f32 x0, x1, x2, x3; "
        ".reg .b64 p01, p23, sc; "
        "mov.b32 {lo16, hi16}, $2; "
        "cvt.rn.f16x2.e4m3x2 h0, lo16; "
        "cvt.rn.f16x2.e4m3x2 h1, hi16; "
        "mov.b32 {f0, f1}, h0; mov.b32 {f2, f3}, h1; "
        "cvt.f32.f16 x0, f0; cvt.f32.f16 x1, f1; "
        "cvt.f32.f16 x2, f2; cvt.f32.f16 x3, f3; "
        "mov.b64 sc, {$3, $3}; "
        "mov.b64 p01, {x0, x1}; mov.b64 p23, {x2, x3}; "
        "mul.rn.f32x2 p01, p01, sc; mul.rn.f32x2 p23, p23, sc; "
        "mov.b64 {x0, x1}, p01; mov.b64 {x2, x3}, p23; "
        "cvt.rn.bf16x2.f32 $0, x1, x0; "
        "cvt.rn.bf16x2.f32 $1, x3, x2; }"
    )
    return code, "=r,=r,r,f", (Uint32(word), Float32(scale))


@asm(Float32, pure=True)
def ds_masked_score(s, scale_log2, vmask, bit_idx: int):
    """Scaled score `s * scale_log2` if bit `bit_idx` of `vmask` is set, else -inf."""
    mask_lit = 1 << bit_idx
    code = (
        "{ .reg .u32 m; .reg .pred p; .reg .f32 x; "
        f"and.b32 m, $3, {mask_lit}; setp.ne.u32 p, m, 0; "
        "mul.f32 x, $1, $2; selp.f32 $0, x, 0fFF800000, p; }"
    )
    return code, "=f,f,f,r", (Float32(s), Float32(scale_log2), Uint32(vmask))


@asm(Float32, pure=True)
def ds_mask_zero(val, vmask, bit_idx: int):
    """`val` if bit `bit_idx` of `vmask` is set, else +0.0."""
    mask_lit = 1 << bit_idx
    code = (
        "{ .reg .u32 m; .reg .pred p; "
        f"and.b32 m, $2, {mask_lit}; setp.ne.u32 p, m, 0; "
        "selp.f32 $0, $1, 0f00000000, p; }"
    )
    return code, "=f,f,r", (Float32(val), Uint32(vmask))


@cute.jit
def ds_sw128_addr(base, row, kb, chunk, block_bytes: cutlass.Constexpr[int]):
    """128B-swizzled address of 16B `chunk` (0..7) in 64-BF16 block `kb` (0..8)
    for staged `row`."""
    return (
        base
        + kb * block_bytes
        + (row // 8) * 1024
        + (row % 8) * 128
        + ((chunk ^ (row % 8)) * 16)
    )


def ds_mla_656_reference(
    query_bf16: torch.Tensor,
    kv_flat_u8: torch.Tensor,
    slots: torch.Tensor,
    valid: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch CPU/GPU reference for 656 B `fp8_ds_mla` sparse attention.

    Args:
        query_bf16: `[B, H, 576]` BF16 (`H = 96`, or padded `[B, >=H, 576]` sliced
            to `:H`).
        kv_flat_u8: `[total_rows, 656]` uint8 (`[0..512)` FP8 E4M3FN NoPE,
            `[512..528)` 4 x FP32 block-128 scales, `[528..656)` 64 x BF16 RoPE).
        slots: `[B, width]` int32 physical flat row indices (`< 0` ignored).
        valid: `[B]` int32 per-row active slot counts (`0..width`).
        softmax_scale: natural-log softmax scale.

    Returns:
        `(latent [B, H, 512] BF16, lse [B, H] FP32 natural-log)`.

    """
    assert query_bf16.ndim == 3 and query_bf16.shape[2] == DS_QK_DIM
    assert kv_flat_u8.ndim == 2 and kv_flat_u8.shape[1] == DS_ROW_BYTES
    assert kv_flat_u8.dtype == torch.uint8
    batch, heads, _ = query_bf16.shape
    width = slots.shape[1]
    device = query_bf16.device
    out = torch.zeros((batch, heads, DS_LATENT), dtype=torch.bfloat16, device=device)
    lse = torch.full((batch, heads), float("-inf"), dtype=torch.float32, device=device)

    for b in range(batch):
        n = min(max(int(valid[b].item()), 0), width)
        if n == 0:
            continue
        row_ids = slots[b, :n]
        keep = row_ids >= 0
        if not bool(keep.any().item()):
            continue
        row_ids = row_ids[keep].to(torch.long)
        raw = kv_flat_u8[row_ids]  # [M_k, 656] uint8
        k_fp8 = raw[:, :DS_NOPE_BYTES].contiguous().view(torch.float8_e4m3fn)
        scales = raw[:, DS_SCALE_OFFSET:DS_ROPE_OFFSET].contiguous().view(torch.float32)
        k_nope = (
            (k_fp8.float().view(-1, 4, 128) * scales.unsqueeze(-1))
            .to(torch.bfloat16)
            .view(-1, DS_LATENT)
        )
        k_rope = raw[:, DS_ROPE_OFFSET:].contiguous().view(torch.bfloat16)
        k_full = torch.cat([k_nope, k_rope], dim=-1)  # [M_k, 576] BF16

        q_b = query_bf16[b].float()  # [H, 576]
        scores = (q_b @ k_full.float().t()) * float(softmax_scale)  # [H, M_k]
        m_val = scores.amax(dim=-1, keepdim=True)
        probs = torch.exp(scores - m_val)
        l_val = probs.sum(dim=-1, keepdim=True)
        probs_bf16 = probs.to(torch.bfloat16).float()
        o_b = (probs_bf16 @ k_nope.float()) / l_val
        out[b] = o_b.to(torch.bfloat16)
        lse[b] = (m_val + torch.log(l_val)).squeeze(-1)
    return out, lse


class DsMla96Decode:
    """Native 96-head `fp8_ds_mla` (656 B KV) `tcgen05` BF16 sparse decode.

    Grid `(batch, 1, 1)`, 288 threads (warps 0-7 work, warp 8 MMA issue),
    non-cluster, 2-stage double-buffered `BN=32` KV pipeline.

    Args:
        batch: token rows (`grid.x`).
        padded: padded head stride in `query` / `latent` / `lse` (`>= 96`).
        width: `rows_in` second dimension (`TOPK = 2048` or merge width).
        push: `None` (write `latent`/`lse` buffers), or `(owner_heads, dcp, cap)`
            to push BF16 latent + base-2 LSE straight into `DcpMailbox` and
            re-arm the BF16 `query` mailbox.

    """

    def __init__(self, batch: int, padded: int, width: int, push=None):
        assert padded >= DS_HEADS, padded
        assert push is None or (push[0] * push[1] == DS_HEADS and push[1] <= 16)
        self.batch = batch
        self.heads = DS_HEADS
        self.padded = padded
        self.width = width
        self.push = push
        self.grid = (batch, 1, 1)

    @cute.jit
    def __call__(self, *args):
        launch(
            self.kernel,
            args,
            self.grid,
            DS_THREADS,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(self, args):
        query, valid_in = args[0], args[3]
        smem = cutlass.utils.SmemAllocator()
        buf = alloc(smem, Uint8, DS_SMEM_BYTES, 1024)
        bars = alloc(smem, cutlass.Uint64, 8, 8)
        tslot = alloc(smem, Uint32, 1)
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        warp, lane = tid // 32, tid % 32
        bar = bars.iterator
        ba = Int32(shared_address(buf.iterator))

        if tid == 0:
            cute.arch.mbarrier_init(bar + BAR_K_FULL0, 256)
            cute.arch.mbarrier_init(bar + BAR_K_FULL1, 256)
            cute.arch.mbarrier_init(bar + BAR_S_FULL, 1)
            cute.arch.mbarrier_init(bar + BAR_P_FULL, 256)
            cute.arch.mbarrier_init(bar + BAR_O_FULL, 1)
            cute.arch.mbarrier_init(bar + BAR_O2_DONE, 256)
            cute.arch.mbarrier_init_fence()
        if warp == 8:
            cute.arch.alloc_tmem(512, tslot.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        if cutlass.const_expr(self.push is not None):
            peers, lpeers = args[7], args[8]
            if tid < self.push[1]:
                pp = ba + OFF_PP + 8 * tid
                for k, table in ((0, peers), (128, lpeers)):
                    word = table[tid]
                    halves = (Uint32(word & 0xFFFFFFFF), Uint32(word >> 32))
                    store_shared_words(pp + k, halves)
        # Zero the dedicated 4 KiB M=128 Q tail pad once before QK reads it.
        if warp < 8:
            store_shared_words(ba + OFF_Q_PAD + tid * 16, (Uint32(0),) * 4)

        fence_tmem(before=True)
        cute.arch.sync_threads()
        fence_tmem()
        tmem = Int32(tslot[0])

        # Wait for upstream producers before reading dynamic slots/valid; launch
        # dependents later in epilogue so DcpValue/W_UV do not contend for SMs/L2.
        cute.arch.griddepcontrol_wait()

        n = valid_in[b]
        n = max(min(n, Int32(self.width)), Int32(0))
        num_tiles = (n + Int32(DS_BN - 1)) // Int32(DS_BN)

        if warp == 8:
            self.issue(tmem, ba, bar, num_tiles, lane == 0)
            cute.arch.sync_warp()
        else:
            self.work(args, tmem, ba, bar, n, num_tiles, b, tid)

        release_tmem(tmem, 512, warp, 8)
        if cutlass.const_expr(self.push is not None):  # noqa: SIM102
            if (num_tiles == 0) & (warp < 8):
                self.rearm(query, b, tid)

    @cute.jit
    def rearm(self, query, b, tid):
        """Write Q_SENT across all 96 BF16 query rows (1152 B = 72 x 16B each)."""
        chunks16: cutlass.Constexpr = DS_Q_BYTES // 16  # 72
        total: cutlass.Constexpr = DS_HEADS * chunks16  # 6912
        sentinel = (Uint32(Q_SENT),) * 4
        for i in cutlass.range_constexpr(total // 256):
            flat = tid + 256 * i
            q_row = flat // chunks16
            q_chunk = flat % chunks16
            store_words(at(query, b, q_row, 16 * q_chunk), sentinel)

    @cute.jit
    def issue(self, tmem, ba, bar, num_tiles, leader):
        """Warp 8: double-buffered QK (N=32, K=576) and 3-part PV (N=256, 128, 128)."""
        qk_ins: cutlass.Constexpr = ds_bf16_instruction(DS_BN, False)
        pv256_ins: cutlass.Constexpr = ds_bf16_instruction(256, True)
        pv128_ins: cutlass.Constexpr = ds_bf16_instruction(128, True)

        for t in cutlass.range(num_tiles, unroll=1):
            s = t % 2
            stage_phase = (t // 2) % 2
            tphase = t % 2
            if t > 0:
                wait(bar + BAR_O2_DONE, (t - 1) % 2, scope="cta")
            if s == 0:
                wait(bar + BAR_K_FULL0, stage_phase, scope="cta")
            else:
                wait(bar + BAR_K_FULL1, stage_phase, scope="cta")
            cute.arch.fence_proxy("async.shared", space="cta")
            fence_tmem()

            kv_base = ba + OFF_KV0 + s * DS_KV_STAGE_BYTES
            # QK: 9 blocks x 4 K16 steps = 36 BF16 MMAs into TMEM_S (cols 384..415)
            for ks in cutlass.range_constexpr(DS_QK_BLOCKS * 4):
                kb: cutlass.Constexpr = ks // 4
                sub: cutlass.Constexpr = ks % 4
                a = tcs_desc(
                    ba + OFF_Q + kb * DS_Q_BLOCK + sub * 32,
                    16,
                    1024,
                    TCS_SW128,
                )
                bd = tcs_desc(
                    kv_base + kb * DS_KV_BLOCK + sub * 32,
                    16,
                    1024,
                    TCS_SW128,
                )
                if leader:
                    ds_mma_bf16_ss(tmem + TMEM_S, a, bd, Uint32(qk_ins), Int32(ks > 0))
            if leader:
                tcs_commit(bar + BAR_S_FULL)

            # Wait for Warps 0-7 to write BF16 P and finish TMEM O0/O1 rescale.
            wait(bar + BAR_P_FULL, tphase, scope="cta")
            cute.arch.fence_proxy("async.shared", space="cta")
            fence_tmem()

            # PV: 2 K16 steps across 32 keys, reading V in place (b_mn_major=True).
            for kk in cutlass.range_constexpr(2):
                pa = tcs_desc(
                    ba + OFF_P + kk * 256,
                    128,
                    512,
                    TCS_INTERLEAVE,
                )
                acc_persist = Int32(t > 0) | Int32(kk > 0)
                acc_o2 = Int32(kk > 0)
                b0 = tcs_desc(
                    kv_base + kk * 2048,
                    DS_KV_BLOCK,
                    1024,
                    TCS_SW128,
                )
                b1 = tcs_desc(
                    kv_base + 4 * DS_KV_BLOCK + kk * 2048,
                    DS_KV_BLOCK,
                    1024,
                    TCS_SW128,
                )
                b2 = tcs_desc(
                    kv_base + 6 * DS_KV_BLOCK + kk * 2048,
                    DS_KV_BLOCK,
                    1024,
                    TCS_SW128,
                )
                if leader:
                    ds_mma_bf16_ss(
                        tmem + TMEM_O0, pa, b0, Uint32(pv256_ins), acc_persist
                    )
                    ds_mma_bf16_ss(
                        tmem + TMEM_O1, pa, b1, Uint32(pv128_ins), acc_persist
                    )
                    ds_mma_bf16_ss(tmem + TMEM_O2, pa, b2, Uint32(pv128_ins), acc_o2)
            if leader:
                tcs_commit(bar + BAR_O_FULL)

    @cute.jit
    def load_q(self, query, ba, b, warp, lane):
        """Async cp.async load of 96 BF16 query rows (1152 B each) into OFF_Q."""
        for j in cutlass.range_constexpr(DS_HEADS // 8):
            h = warp + 8 * j
            q_src = at(query, b, h, 0).toint()
            kb0 = lane // 8
            c0 = lane % 8
            copy_g2s(
                ds_sw128_addr(ba + OFF_Q, h, kb0, c0, DS_Q_BLOCK),
                q_src + lane * 16,
            )
            copy_g2s(
                ds_sw128_addr(ba + OFF_Q, h, 4 + kb0, c0, DS_Q_BLOCK),
                q_src + 512 + lane * 16,
            )
            if lane < 8:
                copy_g2s(
                    ds_sw128_addr(ba + OFF_Q, h, 8, lane, DS_Q_BLOCK),
                    q_src + 1024 + lane * 16,
                )

    @cute.jit
    def load_kv_tile(self, ba, kv_base, rows_in, b, tile_idx, stage, n, warp, lane):
        """Gather 32 physical 656 B KV rows for `tile_idx` with 4-row hoisted
        global loads (4x HBM MLP) + async `cp.async` RoPE, dequantize FP8 NoPE
        with per-128 FP32 scales -> BF16, and store 128B-swizzled into KV stage
        `stage` (zeroing invalid / out-of-bounds keys)."""
        row_smem = ba + OFF_ROWS + stage * 128
        if warp == 0:
            idx = tile_idx * Int32(DS_BN) + lane
            row = Int32(-1)
            if idx < n:
                row = rows_in[b, idx]
            store_shared_words(row_smem + lane * 4, (recast_val(row, Uint32),))
            vmask = recast_val(
                cute.arch.vote_ballot_sync((idx < n) & (row >= Int32(0))), Uint32
            )
            if lane == 0:
                store_shared_words(ba + OFF_VMASK + stage * 4, (vmask,))
        named_barrier(1, 256)

        kv_dst = ba + OFF_KV0 + stage * DS_KV_STAGE_BYTES
        kb_nope = lane // 4
        c_lo = 2 * (lane % 4)
        c_hi = c_lo + 1
        sc_byte_off = DS_SCALE_OFFSET + (lane // 8) * 4

        # Phase A: hoist all 4 rows' global loads & RoPE cp.async back-to-back
        # so all 4 random KV rows are simultaneously in-flight in HBM!
        row_ids = []
        w0s = []
        w1s = []
        w2s = []
        w3s = []
        scales = []
        for j in cutlass.range_constexpr(DS_BN // 8):
            i = warp + 8 * j
            row = load_words(
                row_smem + i * 4,
                count=1,
                shared=True,
                word_type="s32",
                result_type=Int32,
            )[0]
            row_ids.append(row)
            w0 = Uint32(0)
            w1 = Uint32(0)
            w2 = Uint32(0)
            w3 = Uint32(0)
            sc = Float32(0.0)
            if row >= Int32(0):
                src = kv_base + Int64(row) * DS_ROW_BYTES
                w0, w1, w2, w3 = load_words(src + lane * 16, count=4, mutable=True)
                sc = load_words(
                    src + sc_byte_off,
                    count=1,
                    mutable=True,
                    word_type="f32",
                    result_type=Float32,
                )[0]
                if lane < 8:
                    copy_g2s(
                        ds_sw128_addr(kv_dst, i, 8, lane, DS_KV_BLOCK),
                        src + DS_ROPE_OFFSET + lane * 16,
                    )
            elif lane < 8:
                store_shared_words(
                    ds_sw128_addr(kv_dst, i, 8, lane, DS_KV_BLOCK),
                    (Uint32(0),) * 4,
                )
            w0s.append(w0)
            w1s.append(w1)
            w2s.append(w2)
            w3s.append(w3)
            scales.append(sc)

        # Phase B: dequantize FP8 NoPE -> BF16 and store 128B-swizzled to SMEM
        # (overlaps with the in-flight RoPE cp.async copies).
        for j in cutlass.range_constexpr(DS_BN // 8):
            i = warp + 8 * j
            dst_lo = ds_sw128_addr(kv_dst, i, kb_nope, c_lo, DS_KV_BLOCK)
            dst_hi = ds_sw128_addr(kv_dst, i, kb_nope, c_hi, DS_KV_BLOCK)
            if row_ids[j] >= Int32(0):
                sc = scales[j]
                b0, b1 = dequant_fp8x4_to_bf16x4(w0s[j], sc)
                b2, b3 = dequant_fp8x4_to_bf16x4(w1s[j], sc)
                b4, b5 = dequant_fp8x4_to_bf16x4(w2s[j], sc)
                b6, b7 = dequant_fp8x4_to_bf16x4(w3s[j], sc)
                store_shared_words(dst_lo, (b0, b1, b2, b3))
                store_shared_words(dst_hi, (b4, b5, b6, b7))
            else:
                z4 = (Uint32(0),) * 4
                store_shared_words(dst_lo, z4)
                store_shared_words(dst_hi, z4)

    @cute.jit
    def work(self, args, tmem, ba, bar, n, num_tiles, b, tid):
        """Warps 0-7: double-buffered KV load/dequant overlapped with PV(t),
        register softmax, x32 TMEM rescaling + O2 register fold, and epilogue."""
        query, kv, rows_in = args[0], args[1], args[2]
        scale_log2 = args[6]
        warp, lane = tid // 32, tid % 32
        quarter, half = warp % 4, warp // 4
        h = 32 * quarter + lane
        live = quarter < 3  # warp-uniform: heads 0..95
        lane_tmem = tmem + ((32 * quarter) << 16)
        kv_base = Int64(kv.iterator.toint())

        out2 = zeros(64, Float32)
        m_run = Float32(-math.inf)
        l_run = Float32(0)

        if num_tiles > 0:
            # Prologue: async Q load + stage 0 KV load/dequant.
            self.load_q(query, ba, b, warp, lane)
            self.load_kv_tile(
                ba, kv_base, rows_in, b, Int32(0), Int32(0), n, warp, lane
            )
            tcs_cp_commit_wait()
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(bar + BAR_K_FULL0)
            if cutlass.const_expr(self.push is not None):
                # All 256 threads' Q cp.async loads finished before arrive; sync
                # before re-arming query mailbox (overlaps with QK(0) on Warp 8!).
                named_barrier(1, 256)
                self.rearm(query, b, tid)

        for t in cutlass.range(num_tiles, unroll=1):
            s = t % 2
            tphase = t % 2

            # Wait for QK(t) scores in TMEM_S (cols 384..415) immediately so
            # Warp 8 can start PV(t) without stalling on KV[t+1] HBM gather.
            wait(bar + BAR_S_FULL, tphase, scope="cta")
            cute.arch.sync_warp()
            fence_tmem()

            # Single-pass register softmax (half=0 warps 0..2 own all 32 keys of h).
            alpha = Float32(1.0)
            if live & (half == 0):
                vmask = load_words(ba + OFF_VMASK + s * 4, count=1, shared=True)[0]
                scores = load_tmem(lane_tmem + TMEM_S, DS_BN)
                xs = []
                row_max = Float32(-math.inf)
                for k in cutlass.range_constexpr(DS_BN):
                    xk = ds_masked_score(scores[k], scale_log2, vmask, k)
                    xs.append(xk)
                    row_max = max(row_max, xk)
                anchor = max(m_run, row_max)
                p_row_base = ba + OFF_P + (h // 8) * 512 + (h % 8) * 16
                if anchor > Float32(-1.0e37):
                    if m_run > Float32(-1.0e37):
                        if row_max > m_run:
                            alpha = cute.math.exp2(m_run - anchor, fastmath=True)
                        else:
                            alpha = Float32(1.0)
                    else:
                        alpha = Float32(0.0)
                    l_new = l_run * alpha
                    for c in cutlass.range_constexpr(4):
                        words = []
                        for pair_i in cutlass.range_constexpr(4):
                            k0: cutlass.Constexpr = 8 * c + 2 * pair_i
                            k1: cutlass.Constexpr = k0 + 1
                            p0 = ds_mask_zero(
                                cute.math.exp2(xs[k0] - anchor, fastmath=True),
                                vmask,
                                k0,
                            )
                            p1 = ds_mask_zero(
                                cute.math.exp2(xs[k1] - anchor, fastmath=True),
                                vmask,
                                k1,
                            )
                            l_new = l_new + p0 + p1
                            words.append(bf16x2(p0, p1))
                        store_shared_words(p_row_base + c * 128, tuple(words))
                    m_run = anchor
                    l_run = l_new
                else:
                    alpha = Float32(0.0)
                    z4 = (Uint32(0),) * 4
                    for c in cutlass.range_constexpr(4):
                        store_shared_words(p_row_base + c * 128, z4)
                store_shared_words(ba + OFF_ALPHA + h * 4, (float_bits(alpha),))

            named_barrier(1, 256)
            if live & (half == 1):
                alpha = bits_float(
                    load_words(ba + OFF_ALPHA + h * 4, count=1, shared=True)[0]
                )

            # Rescale persistent TMEM O0+O1 (x32 wide: 6 trips/half) and out2[64].
            # Skips completely when all 32 heads in the warp keep m_new == m_old!
            if (t > 0) & live:  # noqa: SIM102
                if Int32(cute.arch.vote_any_sync(alpha != Float32(1.0))) != Int32(0):
                    col_base = 192 * half
                    for c0 in cutlass.range_constexpr(0, 192, 32):
                        o_at = lane_tmem + col_base + c0
                        o_vals = load_tmem(o_at, 32)
                        tcs_store_tmem(o_at, [o_vals[e] * alpha for e in range(32)])
                    for e in cutlass.range_constexpr(64):
                        out2[e] = out2[e] * alpha

            cute.arch.fence_proxy("async.shared", space="cta")
            fence_tmem(before=True)
            cute.arch.mbarrier_arrive(bar + BAR_P_FULL)

            # Overlap: prefetch & dequantize next tile KV[t+1] into stage (1-s)
            # CONCURRENTLY while Warp 8 executes PV(t) on stage s!
            # Stage (1-s) is guaranteed free because PV(t-1) completed before
            # wait(BAR_O_FULL, (t-1)%2) + fence_proxy at the end of tile t-1.
            if t + 1 < num_tiles:
                ns = 1 - s
                self.load_kv_tile(ba, kv_base, rows_in, b, t + 1, ns, n, warp, lane)
                tcs_cp_commit_wait()
                cute.arch.fence_proxy("async.shared", space="cta")
                if ns == 0:
                    cute.arch.mbarrier_arrive(bar + BAR_K_FULL0)
                else:
                    cute.arch.mbarrier_arrive(bar + BAR_K_FULL1)

            # Wait for PV(t) (O0, O1, O2) to finish; fold O2 from TMEM 384..511.
            wait(bar + BAR_O_FULL, tphase, scope="cta")
            cute.arch.sync_warp()
            fence_tmem()
            # Order completed PV async-proxy SMEM read of KV[s] before next tile's
            # generic write into KV[s].
            cute.arch.fence_proxy("async.shared", space="cta")
            if live:
                for blk in cutlass.range_constexpr(2):
                    o2 = load_tmem(lane_tmem + TMEM_O2 + 64 * half + 32 * blk, 32)
                    if t == 0:
                        for e in cutlass.range_constexpr(32):
                            out2[32 * blk + e] = o2[e]
                    else:
                        for e in cutlass.range_constexpr(32):
                            out2[32 * blk + e] = out2[32 * blk + e] + o2[e]
            fence_tmem(before=True)
            cute.arch.mbarrier_arrive(bar + BAR_O2_DONE)

        self.epilogue(args, ba, lane_tmem, out2, m_run, l_run, num_tiles, b, tid)

    @cute.jit
    def epilogue(self, args, ba, lane_tmem, out2, m_run, l_run, num_tiles, b, tid):
        """Convert FP32 O (TMEM 0..383 + regs 384..511) * (1/l) to BF16 in SMEM
        (reusing OFF_Q after Warp 8 finishes), then store to latent/lse or push
        directly into DcpValue's mailbox with exact per-head bijection."""
        # Signal dependents at epilogue entry so DcpValue/W_UV overlap their
        # prologue without contending with our QK/PV main loop.
        cute.arch.griddepcontrol_launch_dependents()

        latent, lse_out = args[4], args[5]
        warp, lane = tid // 32, tid % 32
        quarter, half = warp % 4, warp // 4
        h = 32 * quarter + lane
        live = quarter < 3

        # Compute exact per-head final LSE, inv_l, and head_ok (0/1) so push
        # mode strictly enforces `write partial[h] <=> lse[h] > EMPTY_LSE`.
        inv_l = Float32(0.0)
        head_ok = Uint32(0)
        lse_final = Float32(-math.inf)
        if cutlass.const_expr(self.push is not None):
            lse_final = Float32(EMPTY_LSE)

        if live & (half == 0):
            if (num_tiles > 0) & (l_run > Float32(0.0)):
                lse2 = m_run + cute.math.log2(l_run, fastmath=False)
                if cutlass.const_expr(self.push is None):
                    lse_final = lse2 * Float32(LN2)
                    inv_l = div_rn(Float32(1.0), l_run)
                    head_ok = Uint32(1)
                else:
                    good = (
                        (lse2 == lse2)
                        & (lse2 > Float32(EMPTY_LSE))
                        & (lse2 < Float32(-EMPTY_LSE))
                    )
                    if good:
                        lse_final = lse2
                        inv_l = div_rn(Float32(1.0), l_run)
                        head_ok = Uint32(1)
            store_shared_words(ba + OFF_ALPHA + h * 4, (float_bits(inv_l),))
            store_shared_words(ba + OFF_HEAD_OK + h * 4, (head_ok,))

        # Ensure all async-proxy Q reads have completed before reusing OFF_Q.
        cute.arch.fence_proxy("async.shared", space="cta")
        named_barrier(1, 256)

        if live & (half == 1):
            inv_l = bits_float(
                load_words(ba + OFF_ALPHA + h * 4, count=1, shared=True)[0]
            )
            head_ok = load_words(ba + OFF_HEAD_OK + h * 4, count=1, shared=True)[0]

        pitch: cutlass.Constexpr = DS_LATENT * 2 + 16  # 1040 B (bank-conflict-free)
        stage = ba + OFF_Q
        # Warp-uniform guard on (num_tiles > 0) & live for tcgen05.ld.sync.aligned.
        if (num_tiles > 0) & live:
            # Part A: TMEM cols [192*half .. 192*half + 191] (6 x 32 cols)
            col_base = 192 * half
            for c0 in cutlass.range_constexpr(0, 192, 32):
                o = load_tmem(lane_tmem + col_base + c0, 32)
                if head_ok != Uint32(0):
                    for q in cutlass.range_constexpr(4):
                        words = tuple(
                            bf16x2(
                                o[8 * q + 2 * e] * inv_l,
                                o[8 * q + 2 * e + 1] * inv_l,
                            )
                            for e in range(4)
                        )
                        if cutlass.const_expr(self.push is not None):
                            words = tuple(no_neg_zero(w) for w in words)
                        at_byte = h * pitch + 2 * (col_base + c0 + 8 * q)
                        store_shared_words(stage + at_byte, words)
            # Part B: register out2[0..63] -> dims [384 + 64*half .. +63]
            if head_ok != Uint32(0):
                reg_base = 384 + 64 * half
                for q in cutlass.range_constexpr(8):
                    words = tuple(
                        bf16x2(
                            out2[8 * q + 2 * e] * inv_l,
                            out2[8 * q + 2 * e + 1] * inv_l,
                        )
                        for e in range(4)
                    )
                    if cutlass.const_expr(self.push is not None):
                        words = tuple(no_neg_zero(w) for w in words)
                    at_byte = h * pitch + 2 * (reg_base + 8 * q)
                    store_shared_words(stage + at_byte, words)

        named_barrier(1, 256)

        chunks: cutlass.Constexpr = DS_LATENT // 8  # 64 x 16B chunks per head
        total_chunks: cutlass.Constexpr = DS_HEADS * chunks  # 6144 = 24 * 256
        if cutlass.const_expr(self.push is None):
            for i in cutlass.range_constexpr(total_chunks // 256):
                flat = tid + 256 * i
                hh = flat // chunks
                c = flat % chunks
                hh_ok = load_words(ba + OFF_HEAD_OK + hh * 4, count=1, shared=True)[0]
                words = (Uint32(0),) * 4
                if hh_ok != Uint32(0):
                    words = load_words(
                        stage + hh * pitch + 16 * c, count=4, shared=True
                    )
                store_words(at(latent, b, hh, 8 * c), words)
            if live & (half == 0):
                lse_out[b, h] = lse_final
        else:
            parity, rank = args[9], args[10]
            H, D, cap = self.push
            for i in cutlass.range_constexpr(total_chunks // 256):
                flat = tid + 256 * i
                hh = flat // chunks
                c = flat % chunks
                hh_ok = load_words(ba + OFF_HEAD_OK + hh * 4, count=1, shared=True)[0]
                if hh_ok != Uint32(0):
                    words = load_words(
                        stage + hh * pitch + 16 * c, count=4, shared=True
                    )
                    slot = ((parity * D + rank) * cap + b) * H + hh % H
                    pw = load_words(ba + OFF_PP + 8 * (hh // H), count=2, shared=True)
                    owner = Int64(pw[0]) | (Int64(pw[1]) << 32)
                    address = owner + (Int64(slot) * DS_LATENT + 8 * c) * 2
                    store_relaxed(address, words)
            if live & (half == 0):
                slot = ((parity * D + rank) * cap + b) * H + h % H
                lw = load_words(ba + OFF_PP + 128 + 8 * (h // H), count=2, shared=True)
                laddr = Int64(lw[0]) | (Int64(lw[1]) << 32)
                store_relaxed(laddr + Int64(slot) * 4, (float_bits(lse_final),))


@cache
def compile_ds_mla_96h(
    batch: int,
    padded: int,
    width: int,
    cap: int,
    device: int,
    push=None,
):
    """Compile `DsMla96Decode` for `(batch, padded, width, cap, device, push)`."""
    query = fake((cap, padded, DS_Q_BYTES), None, torch.uint8)
    kv = fake((cute.sym_int(), DS_ROW_BYTES), (DS_ROW_BYTES, 1), torch.uint8)
    rows = fake((cute.sym_int(), width), (width, 1), torch.int32, 4)
    valid = fake((cute.sym_int(),), (1,), torch.int32, 4)
    latent = fake((batch, padded, DS_LATENT))
    lse = fake((batch, padded), None, torch.float32, 4)
    owners = None if push is None else (*push, cap)
    kernel = DsMla96Decode(batch, padded, width, owners)
    args: tuple = (query, kv, rows, valid, latent, lse, Float32(1.0))
    if push is not None:
        peers = fake((push[1],), None, torch.int64, 8)
        args += (peers, peers, Int32(0), Int32(0))
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


def run_ds_mla_96h(
    kernel,
    query: torch.Tensor,
    kv_flat: torch.Tensor,
    rows: torch.Tensor,
    valid: torch.Tensor,
    latent: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    push=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch compiled `DsMla96Decode`.

    Args:
        kernel: compiled `DsMla96Decode` callable from `compile_ds_mla_96h`.
        query: `[cap, padded, 576]` BF16 (or `[cap, padded, 1152]` uint8).
        kv_flat: `[total_rows, 656]` contiguous uint8.
        rows: `[>= batch, width]` contiguous int32 physical flat row indices.
        valid: `[>= batch]` contiguous int32 per-row active counts.
        latent: `[batch, padded, 512]` contiguous BF16 output buffer.
        lse: `[batch, padded]` contiguous FP32 output buffer (natural log when
            `push is None`).
        softmax_scale: natural-log softmax scale (converted to log2 internally).
        push: `None` or `(DcpMailbox, parity, rank)`.

    """
    q_u8 = query.view(torch.uint8) if query.dtype != torch.uint8 else query
    scale_log2 = float(softmax_scale) * LOG2E
    args: tuple = (
        to_cute(q_u8),
        to_cute(kv_flat.view(torch.uint8)),
        to_cute(rows, 4),
        to_cute(valid, 4),
        to_cute(latent),
        to_cute(lse, 4),
        Float32(scale_log2),
    )
    if push is not None:
        mail, parity, rank = push
        peers = to_cute(mail.peers, 8), to_cute(mail.lse_peers, 8)
        args += (*peers, Int32(parity), Int32(rank))
    kernel(*args, stream(latent.device))
    return latent, lse
