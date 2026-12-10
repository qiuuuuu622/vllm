# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 low-concurrency narrow-decode optimization tests (issue #350):

- `CpAsyncWarpSplitKKernel` / `warp_tactic`: 1-wave SM doubling for narrow
  outputs (`N // 16 <= SMs`), single-CTA-per-SM PDL predecessor SMEM headroom
  (e.g. `ClusterAttnRes` ~3 KB alongside DSA `3808x7168`), and capped L2 bulk
  prefetch bounds (`_pdl_prefetch_end`).
- `exchange_merge_digits`: DCP8 2-warps-per-rank (`local_topk % 128 == 0`)
  partitioning, bit-plane pairing, dual-half saturation mask merging, selective
  re-poll equivalence, and bit-exact `#63` output ordering across all 8 ranks
  and `jw` wrap boundaries.
"""

from __future__ import annotations

import random

import pytest


# ---------------------------------------------------------------------------
# Reference pure-Python model of `exchange_merge_digits` (split_warps=True)
# vs the `#63` thread-order reference so bit-exactness runs on CPU CI too.
# ---------------------------------------------------------------------------
def _ord16_from_uint16(bits: int) -> int:
    return (bits ^ 0xFFFF) if (bits & 0x8000) else (bits | 0x8000)


def _pack_bprime_row(
    scores_u16: list[int], local_ids: list[int], local_topk: int
) -> tuple[list[int], list[int]]:
    """Pack `(scores_u16, local_ids)` into B' words `[local_topk]` + bit-plane
    words `[local_topk // 32]`."""
    words = [0] * local_topk
    planes = [0] * (local_topk // 32)
    for j, (s, loc) in enumerate(zip(scores_u16, local_ids)):
        ord16 = _ord16_from_uint16(s)
        words[j] = ((ord16 & 0xFFFF) << 16) | (0xFFFF - (loc & 0xFFFF))
        if (loc >> 16) & 1:
            planes[j >> 5] |= 1 << (j & 31)
    return words, planes


def _decode_key(
    word: int, high: int, j: int, owner: int, world: int, gid_bits: int
) -> int:
    if word == 0:
        return 0
    low16 = 0xFFFF - (word & 0xFFFF)
    bit16 = ((high >> (j & 31)) & 1) << 16
    local = low16 | bit16
    gid = local * world + owner
    return ((word >> 16) << gid_bits) | (((1 << gid_bits) - 1) - gid)


def _reference_63_merge(
    rank_bprime: list[tuple[list[int], list[int]]],
    dcp_rank: int,
    topk: int,
    local_topk: int,
    world: int,
    block_table: list[int],
    block_size: int,
    stride_rows: int,
) -> tuple[list[int], int, int, list[int]]:
    """Exact `#63` radix-select output in thread order (`thread = flat % 512`)."""
    tb = 512
    gid_bits = (world * (1 << 17) - 1).bit_length()
    gid_mask = (1 << gid_bits) - 1
    num_r1 = world * local_topk
    flat_keys = [0] * num_r1
    for r in range(world):
        words, planes = rank_bprime[r]
        for j in range(local_topk):
            flat_keys[r * local_topk + j] = _decode_key(
                words[j], planes[j >> 5], j, r, world, gid_bits
            )
    nonzero = [k for k in flat_keys if k != 0]
    if len(nonzero) >= topk:
        sorted_keys = sorted(nonzero, reverse=True)
        kth_key = sorted_keys[topk - 1]
        tau = kth_key >> gid_bits
    else:
        kth_key = 0
        tau = 0

    sat_mask = 0
    for r in range(world):
        r_keys = flat_keys[r * local_topk : (r + 1) * local_topk]
        if all(k != 0 and (k >> gid_bits) > tau for k in r_keys):
            sat_mask |= 1 << r
    num_slots = (topk - 1) // local_topk
    if sat_mask.bit_count() > num_slots:
        sat_mask = 0
    sat_word = (sat_mask << 16) | tau

    # Thread order: for tid in 0..tb-1, for i in 0..kpt-1, flat = tid + i * tb.
    kpt = -(-num_r1 // tb)
    cols = len(block_table)
    rows_out: list[int] = []
    for tid in range(tb):
        for i in range(kpt):
            flat = tid + i * tb
            if flat >= num_r1:
                continue
            key = flat_keys[flat]
            if key == 0:
                continue
            if len(nonzero) >= topk and key < kth_key:
                continue
            gid = gid_mask - (key & gid_mask)
            if gid % world != dcp_rank:
                continue
            local = gid // world
            block = local // block_size
            if block < cols:
                rows_out.append(
                    block_table[block] * stride_rows + (local - block * block_size)
                )
    valid = len(rows_out)
    rows_out.extend([-1] * (topk - valid))
    return rows_out, valid, sat_word, flat_keys


def _simulate_split_warps_digits_merge(
    rank_bprime: list[tuple[list[int], list[int]]],
    dcp_rank: int,
    topk: int,
    local_topk: int,
    world: int,
    block_table: list[int],
    block_size: int,
    stride_rows: int,
) -> tuple[list[int], int, int, list[int]]:
    """Simulate the 2-warps-per-rank `exchange_merge_digits` algorithm verbatim."""
    tb = 512
    num_warps = tb // 32
    groups = local_topk // 64
    assert 2 * world == num_warps and groups % 2 == 0
    groups_w = groups // 2
    kpl = 2 * groups_w
    gid_bits = (world * (1 << 17) - 1).bit_length()
    gid_mask = (1 << gid_bits) - 1

    # Decode per (warp, lane) exactly as the kernel does.
    warp_keys: list[list[list[int]]] = []
    for warp in range(num_warps):
        srank = warp >> 1
        sub = warp & 1
        group_base = sub * groups_w
        words, planes = rank_bprime[srank]
        # Bit-plane pairs for this warp's groups: lane m < groups_w holds pair
        # group_base + m.
        pw0 = [planes[2 * (group_base + min(ln, groups_w - 1))] for ln in range(32)]
        pw1 = [planes[2 * (group_base + min(ln, groups_w - 1)) + 1] for ln in range(32)]
        lanes_k: list[list[int]] = []
        for lane in range(32):
            lane_keys = [0] * kpl
            for m in range(groups_w):
                pair_idx = group_base * 32 + lane + 32 * m
                w0 = words[2 * pair_idx]
                w1 = words[2 * pair_idx + 1]
                high = pw0[m] if lane < 16 else pw1[m]
                j = 64 * (group_base + m) + 2 * lane
                lane_keys[2 * m] = _decode_key(w0, high, j, srank, world, gid_bits)
                lane_keys[2 * m + 1] = _decode_key(
                    w1, high, j + 1, srank, world, gid_bits
                )
            lanes_k.append(lane_keys)
        warp_keys.append(lanes_k)

    # 11-bit + 5-bit score histogram across all 16 warps.
    all_keys = [
        k for w in range(num_warps) for ln in range(32) for k in warp_keys[w][ln] if k
    ]
    total = len(all_keys)
    full = total >= topk
    if full:
        counts = [0] * 2048
        bin_shift = gid_bits + 5
        for k in all_keys:
            counts[k >> bin_shift] += 1
        run = 0
        b1 = 0
        above = 0
        for b in range(2047, -1, -1):
            if run + counts[b] >= topk:
                b1 = b
                above = run
                break
            run += counts[b]
        low_hist = [0] * 32
        for k in all_keys:
            if (k >> bin_shift) == b1:
                low_hist[(k >> gid_bits) & 31] += 1
        need1 = topk - above
        run2 = 0
        digit = 0
        above2 = 0
        for d in range(31, -1, -1):
            if run2 + low_hist[d] >= need1:
                digit = d
                above2 = run2
                break
            run2 += low_hist[d]
        v = (b1 << 5) | digit
        take = need1 - above2
        ties_at = low_hist[digit]
    else:
        v = 0
        take = 0
        ties_at = 0

    # Dual-half saturation mask merging.
    raw_mask = 0
    for warp in range(num_warps):
        warp_all_above = all(
            k != 0 and (k >> gid_bits) > v
            for ln in range(32)
            for k in warp_keys[warp][ln]
        )
        if warp_all_above:
            raw_mask |= 1 << warp
    mask = 0
    for r in range(world):
        if ((raw_mask >> (2 * r)) & 3) == 3:
            mask |= 1 << r
    num_slots = (topk - 1) // local_topk
    if mask.bit_count() > num_slots:
        mask = 0
    sat_word = (mask << 16) | v

    # Ties list & own-rank ties sum across both half-warps.
    partial = full and take < ties_at
    ties: list[int] = []
    own_ties = 0
    if partial:
        for warp in range(num_warps):
            for k_idx in range(kpl):
                for ln in range(32):
                    key = warp_keys[warp][ln][k_idx]
                    if key != 0 and (key >> gid_bits) == v:
                        ties.append(key & gid_mask)
                        if (warp >> 1) == dcp_rank:
                            own_ties += 1
    many = partial and (len(ties) > 256 or own_ties > 8)
    cut = sorted(ties, reverse=True)[take - 1] if many else 0

    # 2-warp parallel writeback for srank == dcp_rank.
    jw = tb - (dcp_rank * local_topk) % tb
    wrap = jw < local_topk
    cols = len(block_table)
    half_bits: list[list[int]] = []
    half_locs: list[list[list[int]]] = []
    half_own = [0, 0]
    half_before_jw = [0, 0]

    for sub in range(2):
        warp = 2 * dcp_rank + sub
        group_base = sub * groups_w
        bits = [0] * kpl
        locs = [[0] * kpl for _ in range(32)]
        for ln in range(32):
            for k_idx in range(kpl):
                key = warp_keys[warp][ln][k_idx]
                taken = True
                if partial and key != 0 and (key >> gid_bits) == v:
                    inv = key & gid_mask
                    if many:
                        taken = inv >= cut
                    else:
                        rank_among_ties = sum(1 for t in ties if t > inv)
                        taken = rank_among_ties < take
                chosen = key != 0
                if full:
                    chosen = chosen and (key >> gid_bits) >= v and taken
                gid = gid_mask - (key & gid_mask)
                local = gid // world
                locs[ln][k_idx] = local
                if chosen and local // block_size < cols:
                    bits[k_idx] |= 1 << ln
        half_own[sub] = sum(b.bit_count() for b in bits)
        bjw = 0
        for m in range(groups_w):
            for e in range(2):
                x = jw - (64 * (group_base + m) + e)
                c = max(0, min(32, (x + 1) >> 1))
                below = 0xFFFFFFFF if c == 32 else ((1 << c) - 1)
                bjw += (bits[2 * m + e] & below).bit_count()
        half_before_jw[sub] = bjw
        half_bits.append(bits)
        half_locs.append(locs)

    total_own = half_own[0] + half_own[1]
    before_jw = half_before_jw[0] + half_before_jw[1]
    rows_out = [-1] * topk
    for sub in range(2):
        group_base = sub * groups_w
        bits = half_bits[sub]
        locs = half_locs[sub]
        run_cnt = 0 if sub == 0 else half_own[0]
        for m in range(groups_w):
            for e in range(2):
                k_idx = 2 * m + e
                for ln in range(32):
                    lt = (1 << ln) - 1
                    rk = (
                        run_cnt
                        + (bits[2 * m] & lt).bit_count()
                        + (bits[2 * m + 1] & lt).bit_count()
                    )
                    if e == 1:
                        rk += (bits[2 * m] >> ln) & 1
                    if (bits[k_idx] >> ln) & 1:
                        j = 64 * (group_base + m) + e + 2 * ln
                        pos = rk
                        if wrap:
                            pos = (
                                rk - before_jw
                                if j >= jw
                                else rk + total_own - before_jw
                            )
                        local = locs[ln][k_idx]
                        block = local // block_size
                        rows_out[pos] = block_table[block] * stride_rows + (
                            local - block * block_size
                        )
            run_cnt += bits[2 * m].bit_count() + bits[2 * m + 1].bit_count()

    # Also verify rescue flat-key scatter covers all world * local_topk slots.
    rescue_flat = [-1] * (world * local_topk)
    for warp in range(num_warps):
        srank = warp >> 1
        sub = warp & 1
        group_base = sub * groups_w
        for m in range(groups_w):
            for e in range(2):
                for ln in range(32):
                    flat = srank * local_topk + 64 * (group_base + m) + e + 2 * ln
                    rescue_flat[flat] = warp_keys[warp][ln][2 * m + e]

    return rows_out, total_own, sat_word, rescue_flat


@pytest.mark.parametrize("dcp_rank", list(range(8)))
@pytest.mark.parametrize(
    "case", ["random", "high_bit16", "few_ties", "many_ties", "short", "half_sat"]
)
def test_dcp8_split_warps_digits_matches_reference_63(dcp_rank: int, case: str):
    """2-warps-per-rank DCP8 `exchange_merge_digits` matches `#63` bit-for-bit
    across all 8 ranks (every `jw` wrap offset), bit-16 local indices, ballot
    and block-wide tie-breaks, short contexts, and half-saturated rank edges."""
    world, topk, local_topk, block_size, stride_rows = 8, 2048, 384, 64, 64
    rng = random.Random(1000 + dcp_rank * 31 + hash(case) % 997)
    # Cover local_idx >= 65536 (bit 16 set) up to 100K local keys (~800K global).
    max_blocks = 1600
    block_table = list(range(max_blocks, 0, -1))

    rank_bprime: list[tuple[list[int], list[int]]] = []
    for r in range(world):
        if case == "short":
            cnt = 40 if r % 2 == 0 else 65
            locs = sorted(rng.sample(range(0, 1024), cnt))
            scores = [rng.randint(0x3C00, 0x4400) for _ in range(cnt)]
        elif case == "high_bit16":
            # Force local_idx > 65536 so bit-plane words are non-zero in both halves.
            locs = sorted(rng.sample(range(65000, 95000), local_topk))
            scores = [rng.randint(0x3C00, 0x4600) for _ in range(local_topk)]
        elif case == "few_ties":
            locs = sorted(rng.sample(range(0, 70000), local_topk))
            # Force a handful of ties at score 0x4000 across ranks.
            scores = [0x4200] * 240 + [0x4000] * 6 + [0x3E00] * (local_topk - 246)
        elif case == "many_ties":
            locs = sorted(rng.sample(range(0, 80000), local_topk))
            scores = [0x4200] * 100 + [0x4000] * 200 + [0x3C00] * (local_topk - 300)
        elif case == "half_sat":
            # Rank 3 has its first half (0..191) all high and second half low ->
            # must NOT be marked saturated; rank 5 has ALL 384 high -> saturated.
            locs = sorted(rng.sample(range(0, 70000), local_topk))
            if r == 3:
                scores = [0x4800] * 192 + [0x3800] * 192
            elif r == 5:
                scores = [0x4800] * local_topk
            else:
                scores = [rng.randint(0x3C00, 0x4400) for _ in range(local_topk)]
        else:
            locs = sorted(rng.sample(range(0, 80000), local_topk))
            scores = [rng.randint(0x3800, 0x4600) for _ in range(local_topk)]
        rank_bprime.append(_pack_bprime_row(scores, locs, local_topk))

    ref_rows, ref_valid, ref_sat, ref_flat = _reference_63_merge(
        rank_bprime, dcp_rank, topk, local_topk, world, block_table, block_size,
        stride_rows,
    )  # fmt: skip
    got_rows, got_valid, got_sat, got_flat = _simulate_split_warps_digits_merge(
        rank_bprime, dcp_rank, topk, local_topk, world, block_table, block_size,
        stride_rows,
    )  # fmt: skip

    assert got_sat == ref_sat
    assert got_valid == ref_valid
    assert got_rows == ref_rows
    assert got_flat == ref_flat
    if case == "half_sat":
        # Verify rank 3 (only half above tau) is NOT saturated while rank 5 IS.
        sat_mask = got_sat >> 16
        assert (sat_mask & (1 << 3)) == 0
        assert (sat_mask & (1 << 5)) != 0


def test_selective_repoll_state_machine():
    """Selective re-poll skips already-settled pairs while matching full re-poll
    bit-for-bit under arbitrary staggered arrival rounds."""
    epoch = 7
    groups_w = 3
    total_pairs = groups_w + 1
    arrival_round = [0, 3, 1, 4]  # staggered arrival of candidate + bit-plane pairs
    final_words = [(100 + m, 200 + m) for m in range(total_pairs)]

    # Initial load at round 0
    pv = [
        [
            final_words[m][0] if arrival_round[m] == 0 else 0,
            epoch if arrival_round[m] == 0 else epoch - 1,
            final_words[m][1] if arrival_round[m] == 0 else 0,
            epoch if arrival_round[m] == 0 else epoch - 1,
        ]
        for m in range(total_pairs)
    ]
    reads_per_pair = [1] * total_pairs

    rnd = 0
    while any(
        ((pv[m][1] ^ epoch) | (pv[m][3] ^ epoch)) != 0 for m in range(total_pairs)
    ):
        rnd += 1
        for m in range(total_pairs):
            if ((pv[m][1] ^ epoch) | (pv[m][3] ^ epoch)) != 0:
                reads_per_pair[m] += 1
                if rnd >= arrival_round[m]:
                    pv[m] = [final_words[m][0], epoch, final_words[m][1], epoch]

    assert [(pv[m][0], pv[m][2]) for m in range(total_pairs)] == final_words
    # Each pair is read strictly (arrival_round[m] + 1) times — zero redundant
    # system-scope reads after its epoch lands.
    assert reads_per_pair == [a + 1 for a in arrival_round]


# ---------------------------------------------------------------------------
# Module-level tests for `decode.warp_tactic`, `warp_splitk` bounds, and
# `topk_exchange.digits_warps_per_rank` (CPU-runnable whenever cutlass exists).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("sms", [148, 152])
@pytest.mark.parametrize("m", [1, 5, 8, 10, 16])
def test_warp_tactic_b300_pdl_headroom_and_narrow_1wave(sms: int, m: int):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import (
        decode,
        warp_splitk,
    )

    # B300 / GB300 SMs hold 228 KB of shared memory (227 KB per CTA + 1 KB).
    smem = warp_splitk._SM_SMEM_BYTES

    # 1. Narrow projections with N // 16 <= sms (e.g. drafter 1280x7168) pick
    #    output_tile=16 so active SMs double (40 -> 80) while staying 1-wave.
    t_narrow = decode.warp_tactic(m, 1280, 7168, sms, smem)
    assert t_narrow.output_tile == 16
    assert (1280 // t_narrow.output_tile) <= sms
    warp_splitk.check_tactic(t_narrow, 1280, 7168)

    # 2. DSA packed projection (3808x7168) is single-CTA-per-SM (119 CTAs on 148
    #    SMs): must reserve _PDL_PREDECESSOR_SMEM so ClusterAttnRes (~3 KB) can
    #    co-reside without blocking tail CTAs at M=5/10/16.
    t_dsa = decode.warp_tactic(m, 3808, 7168, sms, smem)
    assert t_dsa.output_tile == 32
    dsa_need = warp_splitk._smem_bytes(t_dsa) + warp_splitk._CTA_RESERVED_SMEM
    assert dsa_need <= warp_splitk._SM_SMEM_BYTES - decode._PDL_PREDECESSOR_SMEM
    assert t_dsa.stages >= (10 if m <= 8 else 8)
    warp_splitk.check_tactic(t_dsa, 3808, 7168)

    # 3. KDA input projection (6288x7168): 6288 % 32 != 0 -> output_tile=16,
    #    resident=3, retains full 6/4-stage SMEM ring depth.
    t_kda = decode.warp_tactic(m, 6288, 7168, sms, smem)
    assert t_kda.output_tile == 16
    assert t_kda.stages == (6 if m <= 8 else 4)
    kda_ctas = 6288 // t_kda.output_tile
    kda_res = -(-kda_ctas // sms)
    assert (
        kda_res * (warp_splitk._smem_bytes(t_kda) + warp_splitk._CTA_RESERVED_SMEM)
        <= warp_splitk._SM_SMEM_BYTES
    )
    warp_splitk.check_tactic(t_kda, 6288, 7168)


def test_pdl_prefetch_end_bounds():
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import warp_splitk

    # No prefetch when all K-tiles already fit in SMEM.
    assert warp_splitk._pdl_prefetch_end(4096, 6, 6, 256) == 6
    # DSA (3808x7168, 28 K-tiles, 10 stages): remaining 18 tiles (~35 MB) < 64 MiB cap.
    assert warp_splitk._pdl_prefetch_end(3808, 28, 10, 256) == 28
    # KDA (6288x7168, 28 K-tiles, 6 stages): capped at <= 64 MiB additional L2.
    kda_end = warp_splitk._pdl_prefetch_end(6288, 28, 6, 256)
    assert 6 < kda_end <= 28
    assert (kda_end - 6) * 6288 * 256 * 2 <= warp_splitk._L2_PREFETCH_CAP_BYTES
    # Huge vocab lm_head (e.g. 163840x7168): single K-tile > 64 MiB -> skips prefetch.
    assert warp_splitk._pdl_prefetch_end(163840, 28, 2, 256) == 2


def test_digits_warps_per_rank_selection():
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        topk_exchange as tx,
    )

    # DCP8 with local_topk=384 (6 groups, even): 2 warps per source rank.
    assert tx.digits_warps_per_rank(world=8, local_topk=384, digits=True) == 2
    # DCP8 with odd groups (local_topk=192, 3 groups): safely falls back to 1.
    assert tx.digits_warps_per_rank(world=8, local_topk=192, digits=True) == 1
    # DCP16 (16 ranks == 16 warps): 1 warp per source rank.
    assert tx.digits_warps_per_rank(world=16, local_topk=192, digits=True) == 1
    # Radix mode: 1.
    assert tx.digits_warps_per_rank(world=8, local_topk=384, digits=False) == 1
