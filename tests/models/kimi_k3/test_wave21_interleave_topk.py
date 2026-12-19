# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave 21 P0 CPU unit tests: 18-bit local index + generalized interleave
(`cp_kv_cache_interleave_size in (1, block_size)`) for #63 TopkExchange.

Runs 100% on CPU (no GPU / cutlass required):
1. `local <-> gid` bijection, monotonicity & tie-breaking equivalence vs stock
   `DcpTopkAggregator` for `interleave=1` and `interleave=1152`, including
   boundary indices across the 16-bit and 17-bit cliffs (`131071`, `131072`,
   `131327`, `261503`).
2. Interleaved 2-bit-plane (18-bit) B' pack/unpack, `gid > gid_mask` safe drop,
   `assert_packed_merge_contract`, and bit-exact CPU simulation of
   `exchange_merge_digits` + saturated-rank rescue vs `#63` radix select vs
   stock `DcpTopkAggregator` + `filter_and_convert_dcp_index`.
3. Compile-time / SMEM / bit-plane / `gid_bits <= 21` invariants across
   `W in {2, 4, 8, 16}` and `interleave in {1, 64, 1152}`.
4. `dcp_topk_merge_local_topk`, `PreparedDsa` (including PD+DCP8 boot-order
   `interleave: 1 -> 1152` transition between `__init__` and `prepare_cache`),
   and `IndexerStage.merge_rows` gating & fail-closed warnings.
"""

from __future__ import annotations

import importlib
import logging
import random
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.model_executor.kernels.attention.dsa.indexer_layout import (
    dcp_decode_logits_width,
)
from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import (
    LOCAL_INDEX_BIT_PLANES,
    LOCAL_INDEX_BITS,
    MAX_GLOBAL_ID_BITS,
    dcp_merge_local_topk,
    dcp_topk_merge_interleave_supported,
    dcp_topk_merge_local_topk,
    max_local_tokens,
    packed_row_words,
    rescue_slots,
)

# ---------------------------------------------------------------------------
# Pure-Python reference helpers mirroring CuTeDSL kernels verbatim
# ---------------------------------------------------------------------------


def _ord16(bits_u16: int) -> int:
    return ((~bits_u16) & 0xFFFF) if (bits_u16 & 0x8000) else (bits_u16 | 0x8000)


def _local_to_gid(local: int, owner: int, world: int, interleave: int) -> int:
    if interleave == 1:
        return local * world + owner
    blk = local // interleave
    off = local - blk * interleave
    return (blk * world + owner) * interleave + off


def _gid_to_owner_block_off(
    gid: int, world: int, block_size: int, interleave: int
) -> tuple[int, int, int]:
    if interleave == 1:
        owner = gid % world
        local = gid // world
        block = local // block_size
        return owner, block, local - block * block_size
    if interleave == block_size:
        gblk = gid // interleave
        owner = gblk % world
        block = gblk // world
        return owner, block, gid - gblk * interleave
    gblk = gid // interleave
    owner = gblk % world
    local = (gblk // world) * interleave + (gid - gblk * interleave)
    block = local // block_size
    return owner, block, local - block * block_size


def _gid_bits_ref(world: int, interleave: int = 1) -> int:
    cap = max_local_tokens(world, interleave)
    assert cap > 0
    max_gid = _local_to_gid(cap - 1, world - 1, world, interleave)
    return max_gid.bit_length()


def _pack_18bit_bprime(
    scores_u16: list[int], local_ids: list[int], n: int
) -> tuple[list[int], list[int]]:
    """Pack into Layout A: `[n]` candidate words + `[2 * (n // 32)]` interleaved
    `(bit16, bit17)` words per 32-candidate chunk."""
    assert n % 32 == 0
    words = [0] * n
    planes = [0] * (2 * (n // 32))
    for j, (s, loc) in enumerate(zip(scores_u16, local_ids)):
        assert 0 <= loc < (1 << LOCAL_INDEX_BITS)
        words[j] = ((_ord16(s) & 0xFFFF) << 16) | (0xFFFF - (loc & 0xFFFF))
        pbase = (j >> 5) << 1
        bit = 1 << (j & 31)
        if (loc >> 16) & 1:
            planes[pbase] |= bit
        if (loc >> 17) & 1:
            planes[pbase + 1] |= bit
    return words, planes


def _decode_key_18bit(
    word: int,
    high16: int,
    high17: int,
    j: int,
    owner: int,
    world: int,
    gid_bits: int,
    interleave: int,
) -> int:
    if word == 0:
        return 0
    bit = j & 31
    local = (
        (0xFFFF - (word & 0xFFFF))
        | (((high16 >> bit) & 1) << 16)
        | (((high17 >> bit) & 1) << 17)
    )
    gid = _local_to_gid(local, owner, world, interleave)
    gid_mask = (1 << gid_bits) - 1
    if gid > gid_mask:
        return 0
    return ((word >> 16) << gid_bits) | (gid_mask - gid)


def _stock_dcp_reference(
    per_rank_logits_u16: list[list[tuple[int, int]]],
    dcp_rank: int,
    topk: int,
    world: int,
    block_table: list[int],
    block_size: int,
    stride_rows: int,
    interleave: int,
) -> tuple[list[int], set[int]]:
    """Stock `DcpTopkAggregator` + `triton_filter_and_convert_dcp_index` oracle:
    global top-K sorted by `(ord16 desc, gid asc)`."""
    all_entries: list[tuple[int, int]] = []
    for owner, entries in enumerate(per_rank_logits_u16):
        for loc, bits_u16 in entries:
            if (bits_u16 & 0x7FFF) > 0x7F80:
                continue
            gid = _local_to_gid(loc, owner, world, interleave)
            all_entries.append((_ord16(bits_u16), gid))
    all_entries.sort(key=lambda x: (-x[0], x[1]))
    top_gids = [gid for _, gid in all_entries[:topk]]
    owned_slots: set[int] = set()
    cols = len(block_table)
    for gid in top_gids:
        owner, block, off = _gid_to_owner_block_off(gid, world, block_size, interleave)
        if owner == dcp_rank and block < cols:
            owned_slots.add(block_table[block] * stride_rows + off)
    return top_gids, owned_slots


def _select_local_top_m(
    entries: list[tuple[int, int]], m: int
) -> tuple[list[int], list[int]]:
    """Local top-M ordered by `(ord16 desc, local asc)` (matches IndexerLocalTopk
    and push_local_topk)."""
    valid = [(loc, b) for loc, b in entries if (b & 0x7FFF) <= 0x7F80]
    valid.sort(key=lambda x: (-_ord16(x[1]), x[0]))
    chosen = valid[:m]
    return [b for _, b in chosen], [loc for loc, _ in chosen]


def _simulate_63_radix_and_rescue(
    per_rank_entries: list[list[tuple[int, int]]],
    dcp_rank: int,
    topk: int,
    local_topk: int,
    world: int,
    block_table: list[int],
    block_size: int,
    stride_rows: int,
    interleave: int,
) -> tuple[list[int], int, int]:
    """Exact simulation of #63 round-1 radix select + round-2 saturated rescue."""
    tb = 512
    gid_bits = _gid_bits_ref(world, interleave)
    gid_mask = (1 << gid_bits) - 1
    num_r1 = world * local_topk
    num_slots = rescue_slots(topk, local_topk)

    rank_packed = [
        _pack_18bit_bprime(
            *_select_local_top_m(per_rank_entries[r], local_topk), local_topk
        )
        for r in range(world)
    ]

    flat_keys = [0] * num_r1
    for r in range(world):
        words, planes = rank_packed[r]
        for j in range(local_topk):
            pbase = (j >> 5) << 1
            flat_keys[r * local_topk + j] = _decode_key_18bit(
                words[j],
                planes[pbase],
                planes[pbase + 1],
                j,
                r,
                world,
                gid_bits,
                interleave,
            )

    def _radix_emit(keys_list: list[int]) -> tuple[list[int], int, int]:
        nonzero = [k for k in keys_list if k != 0]
        if len(nonzero) >= topk:
            kth_key = sorted(nonzero, reverse=True)[topk - 1]
            tau = kth_key >> gid_bits
        else:
            kth_key = 0
            tau = 0
        kpt = -(-len(keys_list) // tb)
        cols = len(block_table)
        rows_out: list[int] = []
        for tid in range(tb):
            for i in range(kpt):
                flat = tid + i * tb
                if flat >= len(keys_list):
                    continue
                key = keys_list[flat]
                if key == 0 or (len(nonzero) >= topk and key < kth_key):
                    continue
                gid = gid_mask - (key & gid_mask)
                owner, block, off = _gid_to_owner_block_off(
                    gid, world, block_size, interleave
                )
                if owner == dcp_rank and block < cols:
                    rows_out.append(block_table[block] * stride_rows + off)
        valid = len(rows_out)
        rows_out.extend([-1] * (topk - valid))
        return rows_out, valid, tau

    rows_out, valid, tau = _radix_emit(flat_keys)
    sat_mask = 0
    for r in range(world):
        r_keys = flat_keys[r * local_topk : (r + 1) * local_topk]
        if all(k != 0 and (k >> gid_bits) > tau for k in r_keys):
            sat_mask |= 1 << r
    if sat_mask.bit_count() > num_slots:
        sat_mask = 0
    if sat_mask == 0:
        return rows_out, valid, sat_mask

    # Round 2 rescue: unsaturated round-1 keys >= tau + saturated ranks' top-K
    keys2 = [0] * (num_r1 + num_slots * topk)
    for r in range(world):
        if not ((sat_mask >> r) & 1):
            for j in range(local_topk):
                k = flat_keys[r * local_topk + j]
                if (k >> gid_bits) >= tau:
                    keys2[r * local_topk + j] = k
    sat_ranks = [r for r in range(world) if (sat_mask >> r) & 1]
    for s, r in enumerate(sat_ranks):
        r_words, r_planes = _pack_18bit_bprime(
            *_select_local_top_m(per_rank_entries[r], topk), topk
        )
        for j in range(topk):
            pbase = (j >> 5) << 1
            keys2[num_r1 + s * topk + j] = _decode_key_18bit(
                r_words[j],
                r_planes[pbase],
                r_planes[pbase + 1],
                j,
                r,
                world,
                gid_bits,
                interleave,
            )
    rows2, valid2, _ = _radix_emit(keys2)
    return rows2, valid2, sat_mask


def _simulate_digits_round1(
    rank_packed: list[tuple[list[int], list[int]]],
    dcp_rank: int,
    topk: int,
    local_topk: int,
    world: int,
    block_table: list[int],
    block_size: int,
    stride_rows: int,
    interleave: int,
) -> tuple[list[int], int, int]:
    """Exact simulation of `exchange_merge_digits` (split_warps=True, 2-plane
    interleaved LL pairs + `src_lane = 2*m + (lane >> 4)` shuffle)."""
    tb = 512
    num_warps = tb // 32
    groups = local_topk // 64
    assert 2 * world == num_warps and groups % 2 == 0
    groups_w = groups // 2
    assert 2 * groups_w <= 32
    gid_bits = _gid_bits_ref(world, interleave)
    assert gid_bits - 10 <= 11
    gid_mask = (1 << gid_bits) - 1

    # Simulate LL pair loads & warp shuffle exactly as in `exchange_merge_digits`.
    decoded_per_rank: list[list[int]] = [[0] * local_topk for _ in range(world)]
    for warp in range(num_warps):
        srank = warp >> 1
        sub = warp & 1
        group_base = sub * groups_w
        words, planes = rank_packed[srank]
        # Each lane loads plane_pair = n//2 + 2*group_base + min(lane, 2*groups_w - 1).
        # Pair offset c after n//2 holds (planes[2*c], planes[2*c + 1]).
        pw0 = [0] * 32
        pw1 = [0] * 32
        for lane in range(32):
            c = 2 * group_base + min(lane, 2 * groups_w - 1)
            pw0[lane] = planes[2 * c]
            pw1[lane] = planes[2 * c + 1]
        for lane in range(32):
            for m in range(groups_w):
                src_lane = 2 * m + (lane >> 4)
                high16 = pw0[src_lane]
                high17 = pw1[src_lane]
                j = 64 * (group_base + m) + 2 * lane
                decoded_per_rank[srank][j] = _decode_key_18bit(
                    words[j], high16, high17, j, srank, world, gid_bits, interleave
                )
                decoded_per_rank[srank][j + 1] = _decode_key_18bit(
                    words[j + 1],
                    high16,
                    high17,
                    j + 1,
                    srank,
                    world,
                    gid_bits,
                    interleave,
                )

    flat_keys = [k for r in range(world) for k in decoded_per_rank[r]]
    nonzero = [k for k in flat_keys if k != 0]
    if len(nonzero) >= topk:
        kth_key = sorted(nonzero, reverse=True)[topk - 1]
        tau = kth_key >> gid_bits
    else:
        kth_key = 0
        tau = 0
    sat_mask = 0
    for r in range(world):
        if all(k != 0 and (k >> gid_bits) > tau for k in decoded_per_rank[r]):
            sat_mask |= 1 << r
    if sat_mask.bit_count() > rescue_slots(topk, local_topk):
        sat_mask = 0

    # Own rank emission with #63 jw wrap ordering
    cols = len(block_table)
    own_keys = decoded_per_rank[dcp_rank]
    jw = tb - (dcp_rank * local_topk) % tb
    order = (
        list(range(jw, local_topk)) + list(range(0, jw))
        if jw < local_topk
        else list(range(local_topk))
    )
    rows_out: list[int] = []
    for j in order:
        key = own_keys[j]
        if key == 0 or (len(nonzero) >= topk and key < kth_key):
            continue
        gid = gid_mask - (key & gid_mask)
        owner, block, off = _gid_to_owner_block_off(gid, world, block_size, interleave)
        assert owner == dcp_rank
        if block < cols:
            rows_out.append(block_table[block] * stride_rows + off)
    valid = len(rows_out)
    rows_out.extend([-1] * (topk - valid))
    return rows_out, valid, sat_mask


# ---------------------------------------------------------------------------
# 1. Bijection, boundary 18-bit indices, and monotonicity / tie-breaking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("interleave,block_size", [(1, 64), (1, 1152), (1152, 1152)])
def test_local_gid_bijection_and_boundaries(
    world: int, interleave: int, block_size: int
) -> None:
    cap = max_local_tokens(world, interleave)
    assert cap > 0
    # 1M context must always fit for W in {8, 16} with interleave in {1, 1152}
    if world in (8, 16):
        w1m = dcp_decode_logits_width(1_048_576, world, interleave)
        assert w1m <= cap, (world, interleave, w1m, cap)

    boundaries = [
        0,
        1,
        1151,
        1152,
        1153,
        65_535,
        65_536,
        131_071,
        131_072,
        131_327,
        cap - 2,
        cap - 1,
    ]
    valid_locals = sorted({loc for loc in boundaries if 0 <= loc < cap})
    gid_bits = _gid_bits_ref(world, interleave)
    assert gid_bits <= MAX_GLOBAL_ID_BITS
    gid_mask = (1 << gid_bits) - 1

    seen_gids: set[int] = set()
    for owner in range(world):
        prev_gid = -1
        for loc in valid_locals:
            gid = _local_to_gid(loc, owner, world, interleave)
            # Strict monotonicity per owner -> local tie-break == global tie-break
            assert gid > prev_gid
            prev_gid = gid
            assert 0 <= gid <= gid_mask
            assert gid not in seen_gids
            seen_gids.add(gid)
            dec_owner, block, off = _gid_to_owner_block_off(
                gid, world, block_size, interleave
            )
            assert dec_owner == owner
            assert 0 <= off < block_size
            assert block * block_size + off == loc


def test_18bit_bprime_pack_decode_zero_wraparound_and_overflow_drop() -> None:
    """Verify exact 18-bit round-trip across the 17-bit cliff (`131071 -> 131072
    -> 131327 -> 261503`) and that out-of-range local ids safely decode to 0."""
    world, interleave = 8, 1152
    gid_bits = _gid_bits_ref(world, interleave)
    assert gid_bits == 21
    n = 64
    test_locals = [0, 1, 1151, 1152, 65_535, 65_536, 131_071, 131_072, 131_327, 261_503]
    scores_u16 = [0x3F80 + i for i in range(len(test_locals))]  # distinct BF16 > 1.0
    words, planes = _pack_18bit_bprime(scores_u16, test_locals, n)
    assert len(words) + len(planes) == packed_row_words(n)

    for owner in range(world):
        for j, (s, loc) in enumerate(zip(scores_u16, test_locals)):
            pbase = (j >> 5) << 1
            key = _decode_key_18bit(
                words[j],
                planes[pbase],
                planes[pbase + 1],
                j,
                owner,
                world,
                gid_bits,
                interleave,
            )
            assert key != 0
            got_ord = key >> gid_bits
            got_gid = ((1 << gid_bits) - 1) - (key & ((1 << gid_bits) - 1))
            assert got_ord == _ord16(s)
            assert got_gid == _local_to_gid(loc, owner, world, interleave)

    # Overflow defense: local = 261_504 at (W=8, I=1152, owner=7) yields
    # gid = (227 * 8 + 7) * 1152 = 2_100_096 >= 2^21; `_decode_key` must
    # safely drop it to 0 instead of underflowing `gid_mask - gid`.
    overflow_loc = max_local_tokens(world, interleave)  # 261_504
    assert overflow_loc == 261_504
    assert _local_to_gid(overflow_loc, 7, world, interleave) == 2_100_096
    ow, op = _pack_18bit_bprime([0x4000], [overflow_loc], 32)
    assert (
        _decode_key_18bit(ow[0], op[0], op[1], 0, 7, world, gid_bits, interleave) == 0
    )


# ---------------------------------------------------------------------------
# 2. Full digits / radix / rescue parity vs stock DcpTopkAggregator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interleave", [1, 1152])
@pytest.mark.parametrize(
    "mode", ["random_1m_cliff", "heavy_ties", "sat_1rank", "sat_3ranks"]
)
def test_interleave_digits_radix_rescue_exact_parity_vs_stock(
    interleave: int, mode: str
) -> None:
    """Bit-exact parity across all 8 ranks between:
    - stock `DcpTopkAggregator` + `filter_and_convert_dcp_index`
    - `#63` radix select + saturated rescue
    - `exchange_merge_digits` (split_warps=True, 2-plane LL pairs) on unsaturated rows
    """
    world, topk, local_topk, block_size, stride_rows = 8, 2048, 384, 1152, 1152
    rng = random.Random(202604 + interleave * 17 + hash(mode) % 1000)

    # Build sparse per-rank candidate pools spanning 0..131_327 (above 2^17!).
    local_limit = dcp_decode_logits_width(1_048_576, world, interleave)
    num_blocks = -(-local_limit // block_size)
    block_table = list(reversed(range(10, 10 + num_blocks)))

    per_rank: list[list[tuple[int, int]]] = []
    # Fixed pool of scores to generate controlled ties & saturation.
    for r in range(world):
        locs = set(rng.sample(range(local_limit), 900))
        # Always inject critical 16-bit / 17-bit / 1152-block boundary indices.
        for b in (0, 1151, 1152, 65_535, 65_536, 131_071, 131_072, local_limit - 1):
            if b < local_limit:
                locs.add(b)
        entries: list[tuple[int, int]] = []
        for loc in sorted(locs):
            if mode == "random_1m_cliff":
                # Push the >= 131_072 boundary indices to top scores so bit-17
                # MUST be preserved end-to-end.
                if loc >= 131_072:
                    bits = rng.randint(0x4100, 0x4200)
                else:
                    bits = rng.randint(0x3C00, 0x40FF)
            elif mode == "heavy_ties":
                # Only 4 distinct BF16 scores -> hundreds of ties at threshold!
                bits = rng.choice([0x3F80, 0x4000, 0x4040, 0x4080])
            elif mode == "sat_1rank":
                # Rank 3 holds 600 strictly higher scores -> guaranteed saturation.
                if r == 3 and loc % 2 == 0:
                    bits = rng.randint(0x4200, 0x4300)
                else:
                    bits = rng.randint(0x3C00, 0x40FF)
            else:  # sat_3ranks
                if r in (1, 4, 6):
                    bits = rng.randint(0x4200, 0x4300)
                else:
                    bits = rng.randint(0x3C00, 0x40FF)
            entries.append((loc, bits))
        per_rank.append(entries)

    rank_packed = [
        _pack_18bit_bprime(*_select_local_top_m(per_rank[r], local_topk), local_topk)
        for r in range(world)
    ]

    for dcp_rank in range(world):
        _, stock_slots = _stock_dcp_reference(
            per_rank,
            dcp_rank,
            topk,
            world,
            block_table,
            block_size,
            stride_rows,
            interleave,
        )
        rad_rows, rad_valid, sat_mask = _simulate_63_radix_and_rescue(
            per_rank,
            dcp_rank,
            topk,
            local_topk,
            world,
            block_table,
            block_size,
            stride_rows,
            interleave,
        )
        assert rad_valid == len(stock_slots)
        assert set(rad_rows[:rad_valid]) == stock_slots
        assert all(v == -1 for v in rad_rows[rad_valid:])

        if mode in ("sat_1rank", "sat_3ranks"):
            assert sat_mask != 0, f"expected saturation for {mode}"
        else:
            assert sat_mask == 0
            dig_rows, dig_valid, dig_sat = _simulate_digits_round1(
                rank_packed,
                dcp_rank,
                topk,
                local_topk,
                world,
                block_table,
                block_size,
                stride_rows,
                interleave,
            )
            assert dig_sat == 0
            assert dig_valid == rad_valid
            # Exact element-for-element order match between digits and #63 radix!
            assert dig_rows == rad_rows


def test_assert_packed_merge_contract_18bit_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real `assert_packed_merge_contract` helper on CPU with
    indices spanning bits 16 and 17 (`0 .. 200_000`)."""
    _install_fake_cutlass(monkeypatch)
    # Minimal stubs for quack / warmup imports used at module level by kernels.py
    if "quack" not in sys.modules:
        fake_quack = types.ModuleType("quack")
        fake_cu = types.ModuleType("quack.compile_utils")
        fake_cu.make_fake_tensor = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "quack", fake_quack)
        monkeypatch.setitem(sys.modules, "quack.compile_utils", fake_cu)

    kernels = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels"
    )
    n = 64
    width = 200_000
    logits = torch.full((2, width), -4.0, dtype=torch.bfloat16)
    row_ends = torch.tensor([131_328, 198_000], dtype=torch.int32)

    # Plant top-64 scores including bit-16 (65536..131071) and bit-17 (>=131072)
    row0_locs = list(range(0, 32)) + [65_536, 131_071, 131_072, 131_327] + list(
        range(131_200, 131_228)
    )
    row1_locs = list(range(196_608, 196_672))  # both bit16=1 and bit17=1!
    assert len(row0_locs) == n and len(row1_locs) == n
    for i, loc in enumerate(row0_locs):
        logits[0, loc] = float(2.0 + 0.01 * i)
    for i, loc in enumerate(row1_locs):
        logits[1, loc] = float(3.0 + 0.01 * i)

    packed = torch.zeros((2, packed_row_words(n)), dtype=torch.int32)
    bits = logits.view(torch.int16).int() & 0xFFFF
    for row, locs in ((0, row0_locs), (1, row1_locs)):
        s_u16 = [int(bits[row, loc]) for loc in locs]
        w, p = _pack_18bit_bprime(s_u16, locs, n)
        full = w + p
        packed[row] = torch.tensor(
            [v - (1 << 32) if v >= (1 << 31) else v for v in full], dtype=torch.int32
        )

    # Must pass cleanly!
    kernels.assert_packed_merge_contract(packed, logits, row_ends, n)

    # Flipping a bit-17 plane bit must immediately be caught.
    corrupted = packed.clone()
    corrupted[1, n + 1] ^= 1
    with pytest.raises(AssertionError):
        kernels.assert_packed_merge_contract(corrupted, logits, row_ends, n)


# ---------------------------------------------------------------------------
# 3. Compile-time constants, SMEM, LL pairs & bit-plane invariants
# ---------------------------------------------------------------------------


def test_compile_time_constants_and_layout_invariants() -> None:
    assert LOCAL_INDEX_BITS == 18
    assert LOCAL_INDEX_BIT_PLANES == 2
    assert MAX_GLOBAL_ID_BITS == 21

    assert packed_row_words(384) == 408
    assert packed_row_words(192) == 204
    assert packed_row_words(2048) == 2176
    # 16-byte (`_st_v4`) alignment for every warp-aligned local_topk / topk
    for n in (64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048):
        w = packed_row_words(n)
        assert w % 4 == 0, (n, w)
        assert w % 2 == 0
    # `exchange_merge_digits` reuses push_buf for TABLE_CAP(1024) + tie_bins(1024)
    assert packed_row_words(2048) >= 1024 + (1 << 10)

    # `gid_bits` never exceeds 21 (so `gid_bits - TIE_LOW_BITS(10) <= 11`)
    for world in (2, 4, 8, 16):
        for interleave in (1, 64, 1152):
            gb = _gid_bits_ref(world, interleave)
            assert gb <= 21, (world, interleave, gb)
            assert gb - 10 <= 11

    # DCP8 + interleave=1152 at 1M context fits with ~2x headroom
    assert dcp_decode_logits_width(1_048_576, 8, 1152) == 131_328
    assert max_local_tokens(8, 1152) == 261_504
    assert 131_328 <= 261_504
    assert dcp_merge_local_topk(2048, 8) == 384

    # `exchange_merge_digits` plane_pair fits in one 32-lane warp (`2 * groups_w <= 32`)
    for world, n in ((8, 384), (16, 192), (16, 256), (16, 512)):
        groups = n // 64
        warps_per_rank = 2 if (world == 8 and groups % 2 == 0) else 1
        groups_w = groups // warps_per_rank
        assert 2 * groups_w <= 32


# ---------------------------------------------------------------------------
# 4. Gating tests: dcp_topk_merge_local_topk, PreparedDsa & IndexerStage
# ---------------------------------------------------------------------------


def _install_fake_cutlass(monkeypatch: pytest.MonkeyPatch) -> None:
    if "cutlass" in sys.modules:
        return
    fake_cutlass = types.ModuleType("cutlass")
    fake_cute = types.ModuleType("cutlass.cute")
    fake_runtime = types.ModuleType("cutlass.cute.runtime")
    fake_nvgpu = types.ModuleType("cutlass.cute.nvgpu")
    fake_pipeline = types.ModuleType("cutlass.pipeline")
    fake_utils = types.ModuleType("cutlass.utils")
    fake_bh = types.ModuleType("cutlass.utils.blackwell_helpers")
    fake_dsl = types.ModuleType("cutlass.cutlass_dsl")
    fake_ir = types.ModuleType("cutlass._mlir")
    fake_ir.ir = types.ModuleType("cutlass._mlir.ir")
    fake_dialects = types.ModuleType("cutlass._mlir.dialects")
    fake_llvm = types.ModuleType("cutlass._mlir.dialects.llvm")
    fake_vector = types.ModuleType("cutlass._mlir.dialects.vector")
    fake_dialects.llvm = fake_llvm
    fake_dialects.vector = fake_vector
    fake_exp = types.ModuleType("cutlass.experimental")
    fake_exp_prim = types.ModuleType("cutlass.experimental.primitives")
    fake_exp.primitives = fake_exp_prim

    fake_cute.jit = lambda fn=None, **_kw: fn if fn is not None else (lambda f: f)
    fake_cute.kernel = fake_cute.jit
    fake_cute.struct = lambda cls=None, **_kw: cls if cls is not None else (lambda c: c)
    fake_cute.Tensor = object
    fake_cute.Pointer = object
    fake_cute.runtime = fake_runtime
    fake_cute.math = SimpleNamespace(
        div=lambda *a, **k: None,
        RoundingMode=SimpleNamespace(NEAREST_EVEN=0),
    )
    fake_runtime.make_fake_stream = lambda: None
    fake_nvgpu.cpasync = SimpleNamespace()
    fake_nvgpu.tcgen05 = SimpleNamespace()
    fake_dsl.T = SimpleNamespace()
    fake_dsl.dsl_user_op = (
        lambda fn=None, **_kw: fn if fn is not None else (lambda f: f)
    )
    fake_cutlass.cute = fake_cute
    fake_cutlass.pipeline = fake_pipeline
    fake_cutlass.utils = fake_utils
    fake_cutlass.cutlass_dsl = fake_dsl
    fake_cutlass.experimental = fake_exp
    fake_utils.blackwell_helpers = fake_bh
    for name in (
        "BFloat16",
        "Boolean",
        "Constexpr",
        "Float16",
        "Float32",
        "Float8E4M3FN",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
    ):
        setattr(fake_cutlass, name, type(name, (int,), {}))

    for mod_name, mod in (
        ("cutlass", fake_cutlass),
        ("cutlass.cute", fake_cute),
        ("cutlass.cute.runtime", fake_runtime),
        ("cutlass.cute.nvgpu", fake_nvgpu),
        ("cutlass.pipeline", fake_pipeline),
        ("cutlass.utils", fake_utils),
        ("cutlass.utils.blackwell_helpers", fake_bh),
        ("cutlass.cutlass_dsl", fake_dsl),
        ("cutlass._mlir", fake_ir),
        ("cutlass._mlir.ir", fake_ir.ir),
        ("cutlass._mlir.dialects", fake_dialects),
        ("cutlass._mlir.dialects.llvm", fake_llvm),
        ("cutlass._mlir.dialects.vector", fake_vector),
        ("cutlass.experimental", fake_exp),
        ("cutlass.experimental.primitives", fake_exp_prim),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)


def _load_prepared_module(monkeypatch: pytest.MonkeyPatch):
    _install_fake_cutlass(monkeypatch)
    base = "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl"
    stubs: dict[str, dict[str, object]] = {
        f"{base}.common.host": {
            "fake": lambda *a, **k: None,
            "layout": lambda t: (tuple(t.shape), tuple(t.stride()), t.dtype),
            "stream": lambda d: None,
            "to_cute": lambda t, *_a: t,
        },
        f"{base}.mla.dcp": {"PROJECTED": "proj"},
        f"{base}.mla.prepared": {"pad_requests": lambda r, bt, sl: (bt, sl, None)},
        f"{base}.mla.query": {"resolve_mla_query_wide_tokens": lambda: 64},
        f"{base}.mla.query_wide": {"fi_heads": lambda h: h},
        f"{base}.mla.value": {
            "MlaGate": object,
            "MlaValue": object,
            "value_bmm": lambda h, b: False,
        },
        f"{base}.dsa.attn_ds_96h": {
            "DS_HEADS": 96,
            "compile_ds_mla_96h": lambda *a, **k: None,
            "run_ds_mla_96h": lambda *a, **k: None,
        },
        f"{base}.dsa.attn_fi": {
            "FlashInferCore": object,
            "dsa_on_flashinfer": lambda attn: False,
            "fi_kernels": lambda dt: (),
            "kernel_for": lambda *a: "trtllm",
        },
        f"{base}.dsa.attn_sparse": {
            "compile_sparse": lambda *a, **k: None,
            "run_sparse": lambda *a, **k: (None, None),
            "sparse_for": lambda *a: False,
        },
        f"{base}.dsa.dcp_stage": {
            "PreparedWuvFp8": object,
            "compact_fp8_scratch": lambda *a, **k: None,
            "compact_latent_rows": lambda *a, **k: None,
            "compile_dcp_value": lambda *a, **k: None,
            "local_slots": lambda *a, **k: (None, None),
            "projected_rows": lambda *a, **k: None,
            "publish_args": lambda *a, **k: (),
            "resolve_dsa_wuv_mode": lambda: ("bmm", "cublas"),
            "run_value": lambda *a, **k: None,
        },
        f"{base}.dsa.index": {
            "DIM": 128,
            "fp4_query_views": lambda q, r: (q[:r], q[:r]),
            "is_fp4_cache": lambda c: False,
        },
        f"{base}.dsa.indexer": {
            "PAGE": 64,
            "FusedIndexer": MagicMock(),
            "reserve": MagicMock(),
            "static_unsupported": lambda *a: None,
            "supports": lambda *a: None,
        },
        f"{base}.dsa.overlap": {
            "FRONT": ("front",),
            "LATE": ("late",),
            "MODES": ("serial", "fork", "front", "wait"),
            "NORM": ("fork",),
            "QUERY_OVERLAP_UNFUSED": "wait",
            "overlap_for": lambda *a, **k: "wait",
            "query_after_front": lambda *a: False,
            "side_stream": lambda *a: None,
        },
        f"{base}.dsa.query_stage": {
            "QUERY_HEADS": 64,
            "QueryStage": MagicMock(),
            "compile_front": lambda *a, **k: None,
            "compile_index": lambda *a, **k: None,
            "compile_norm": lambda *a, **k: None,
            "compile_query": lambda *a, **k: None,
            "compile_wait": lambda *a, **k: None,
            "gate_columns": lambda h: (0, h * 128),
            "runs_split": lambda *a: False,
        },
        f"{base}.dsa.topk_exchange": {
            "reserve": MagicMock(),
        },
    }
    for mod_name, attrs in stubs.items():
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            for k, v in attrs.items():
                setattr(m, k, v)
            monkeypatch.setitem(sys.modules, mod_name, m)
    return importlib.import_module(f"{base}.dsa.prepared")


def _make_fake_attention(
    *,
    interleave: int = 1,
    max_model_len: int = 1_048_576,
    dcp_world_size: int = 8,
    dcp_local_topk: int = 384,
):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl

    impl = FlashMLASparseImpl.__new__(FlashMLASparseImpl)
    impl.num_heads = 12
    impl.kv_cache_dtype = "fp8_ds_mla"
    impl.fp8_supports_topk_length = True
    impl.index_group = SimpleNamespace(num_layers=1)
    impl.softmax_scale = 1.0

    indexer = SimpleNamespace(
        k_cache=SimpleNamespace(
            prefix="layers.0.idx",
            kv_cache=torch.zeros((8, 64, 132), dtype=torch.uint8),
        ),
        wq_index=SimpleNamespace(quant_method=UnquantizedLinearMethod()),
        topk_indices_buffer=torch.zeros((16, 2048), dtype=torch.int32),
        max_model_len=max_model_len,
        max_total_seq_len=max_model_len,
        topk_tokens=2048,
        dcp_local_topk=dcp_local_topk,
        dcp_rank=0,
        dcp_world_size=dcp_world_size,
        cp_kv_cache_interleave_size=interleave,
        use_fp4_cache=False,
        quant_block_size=128,
        index_head_dim=128,
        scale_fmt="ue8m0",
        topk_backend="auto",
        logits_dtype=torch.bfloat16,
    )
    layer = SimpleNamespace(
        impl=impl,
        kv_cache_dtype="fp8_ds_mla",
        use_pcp=False,
        W_UK_T=torch.zeros((12, 128, 512), dtype=torch.bfloat16),
        W_UV=torch.zeros((12, 512, 128), dtype=torch.bfloat16),
    )
    return SimpleNamespace(
        mla_attn=SimpleNamespace(mla_attn=layer),
        dsa_indexer=indexer,
    )


def _make_fake_box(world: int = 8, cap: int = 480):
    return SimpleNamespace(
        size=world,
        rank=0,
        cap=cap,
        q_heads=128,
        group=object(),
        q=torch.zeros((2, cap, 128, 576), dtype=torch.bfloat16),
        mailbox=lambda _b: SimpleNamespace(format="bf16"),
        value_weights=lambda _w: None,
    )


def test_interleave_supported_helper() -> None:
    assert dcp_topk_merge_interleave_supported(1, None) is True
    assert dcp_topk_merge_interleave_supported(1, 64) is True
    assert dcp_topk_merge_interleave_supported(1, 1152) is True
    assert dcp_topk_merge_interleave_supported(1152, 1152) is True
    assert dcp_topk_merge_interleave_supported(64, 64) is True
    assert dcp_topk_merge_interleave_supported(64, 1152) is False
    assert dcp_topk_merge_interleave_supported(1152, None) is False
    assert dcp_topk_merge_interleave_supported(32, 1152) is False


def test_dcp_topk_merge_local_topk_18bit_interleave_gating(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge as pkg

    monkeypatch.setattr(pkg.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        pkg.current_platform, "is_device_capability_family", lambda fam: fam == 100
    )
    monkeypatch.setattr(pkg, "has_cutedsl", lambda: True)
    monkeypatch.setitem(
        sys.modules, "vllm._deepselect_C", types.ModuleType("vllm._deepselect_C")
    )

    def cfg(dcp: int, max_len: int, interleave: int):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=dcp,
                prefill_context_parallel_size=1,
                cp_kv_cache_interleave_size=interleave,
            ),
            kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto"),
            model_config=SimpleNamespace(max_model_len=max_len),
        )

    assert dcp_topk_merge_local_topk(cfg(8, 1_048_576, 1), 2048) == 384
    assert dcp_topk_merge_local_topk(cfg(8, 1_048_576, 1152), 2048) == 384
    assert dcp_topk_merge_local_topk(cfg(16, 1_048_576, 1152), 2048) == 192
    # Past 21-bit global id cap -> fail closed with warning
    with caplog.at_level(logging.WARNING):
        assert dcp_topk_merge_local_topk(cfg(8, 2_100_000, 1152), 2048) == 0


def test_prepared_dsa_pd_dcp8_boot_order_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `PreparedDsa` handles:
    (a) PD+DCP8 boot order where `interleave` starts at 1 in `__init__` and is
        auto-adjusted to 1152 before `prepare_cache(kv_1152)`;
    (b) explicit `block_size=1152, interleave=1152`;
    (c) fail-closed when `interleave=64` (sub-block) or `max_model_len` overflows.
    """
    prepared = _load_prepared_module(monkeypatch)
    monkeypatch.setenv("VLLM_KIMI_K3_B300_DCP8_TOPK_EXCHANGE", "1")
    monkeypatch.setattr(prepared, "dsa_on_flashinfer", lambda _a: False)
    monkeypatch.setattr(
        prepared,
        "QueryStage",
        lambda *a, **k: SimpleNamespace(
            weights=(torch.zeros(1),) * 5,
            index_projection=SimpleNamespace(weight=torch.zeros(1)),
            q_fp8=torch.zeros((16, 32, 128), dtype=torch.uint8),
            head_w=torch.zeros((16, 32), dtype=torch.bfloat16),
        ),
    )
    monkeypatch.setattr(prepared, "fused_indexer_static_unsupported", lambda *a: None)
    monkeypatch.setattr(prepared, "fused_indexer_unsupported", lambda *a: None)
    monkeypatch.setattr(prepared, "compile_core", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(multi_processor_count=148),
    )
    monkeypatch.setattr(
        prepared, "reserve_exchange", lambda *a: SimpleNamespace(world=8, rank=0)
    )
    monkeypatch.setattr(prepared, "reserve_fused_indexer", lambda *a, **k: None)

    fused_calls: list[dict] = []
    monkeypatch.setattr(
        prepared,
        "FusedIndexer",
        lambda *a, **k: (
            fused_calls.append(
                {
                    "args": a,
                    "kwargs": k,
                    "interleave": a[0].cp_kv_cache_interleave_size,
                }
            ),
            SimpleNamespace(
                exchange_kernels={(16, 1): object()},
                interleave=a[0].cp_kv_cache_interleave_size,
            ),
        )[1],
    )

    # (a) PD+DCP8 boot order: interleave=1 at __init__ -> 1152 -> prepare_cache
    attn = _make_fake_attention(interleave=1, max_model_len=1_048_576)
    dsa = prepared.PreparedDsa(attn, {16: 4096}, (None, None), dcp=_make_fake_box())
    assert dsa.fp8_ds_mla_dcp_merge is True
    # Simulate vllm.py:4206 auto-adjusting cp_kv_cache_interleave_size -> 1152
    attn.dsa_indexer.cp_kv_cache_interleave_size = 1152
    kv_1152 = torch.zeros((4, 1152, 656), dtype=torch.uint8)
    monkeypatch.setattr(dsa, "compile_overlap", lambda *_a, **_k: (None, None, None))
    dsa.prepare_cache(kv_1152)
    assert dsa.fp8_ds_mla_dcp_merge is True
    assert dsa.indexer_stage.fused is not None
    assert fused_calls[-1]["interleave"] == 1152
    assert fused_calls[-1]["kwargs"]["page"] == 1152

    # (b) Explicit block_size=1152 & interleave=1152 at __init__
    import vllm.config as vllm_cfg

    monkeypatch.setattr(
        vllm_cfg,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=8),
            cache_config=SimpleNamespace(
                block_size=1152,
                user_specified_block_size=True,
                effective_attention_block_size=1152,
                num_gpu_blocks=None,
                num_gpu_blocks_override=None,
            ),
        ),
    )
    attn_exp = _make_fake_attention(interleave=1152, max_model_len=1_048_576)
    dsa_exp = prepared.PreparedDsa(
        attn_exp, {16: 4096}, (None, None), dcp=_make_fake_box()
    )
    assert dsa_exp.fp8_ds_mla_dcp_merge is True

    # (c1) Sub-block interleave=64 with block_size=1152 -> fail closed at __init__
    attn_bad_il = _make_fake_attention(interleave=64, max_model_len=1_048_576)
    dsa_bad_il = prepared.PreparedDsa(
        attn_bad_il, {16: 4096}, (None, None), dcp=_make_fake_box()
    )
    assert dsa_bad_il.fp8_ds_mla_dcp_merge is False

    # (c2) Sub-block interleave=64 injected before prepare_cache -> fail closed
    attn_late_bad = _make_fake_attention(interleave=1, max_model_len=1_048_576)
    dsa_late_bad = prepared.PreparedDsa(
        attn_late_bad, {16: 4096}, (None, None), dcp=_make_fake_box()
    )
    assert dsa_late_bad.fp8_ds_mla_dcp_merge is True
    attn_late_bad.dsa_indexer.cp_kv_cache_interleave_size = 64
    monkeypatch.setattr(
        dsa_late_bad, "compile_overlap", lambda *_a, **_k: (None, None, None)
    )
    dsa_late_bad.prepare_cache(kv_1152)
    assert dsa_late_bad.fp8_ds_mla_dcp_merge is False
    assert dsa_late_bad.indexer_stage.fused is None

    # (c3) Overflow max_model_len=2_200_000 -> fail closed at __init__ & prepare_cache
    attn_ovf = _make_fake_attention(interleave=1152, max_model_len=2_200_000)
    dsa_ovf = prepared.PreparedDsa(
        attn_ovf, {16: 4096}, (None, None), dcp=_make_fake_box()
    )
    assert dsa_ovf.fp8_ds_mla_dcp_merge is False

    # (d) Unknown block_size at __init__ (e.g. explicit --cp-kv-cache-interleave-size
    # 1152 without --block-size): __init__ defers exact equality to prepare_cache(kv),
    # while still enforcing interleave >= 1 and local-index capacity.
    monkeypatch.setattr(vllm_cfg, "get_current_vllm_config_or_none", lambda: None)
    attn_unk_ok = _make_fake_attention(interleave=1152, max_model_len=1_048_576)
    dsa_unk_ok = prepared.PreparedDsa(
        attn_unk_ok, {16: 4096}, (None, None), dcp=_make_fake_box()
    )
    assert dsa_unk_ok.fp8_ds_mla_dcp_merge is True
    monkeypatch.setattr(
        dsa_unk_ok, "compile_overlap", lambda *_a, **_k: (None, None, None)
    )
    dsa_unk_ok.prepare_cache(kv_1152)
    assert dsa_unk_ok.fp8_ds_mla_dcp_merge is True
    assert dsa_unk_ok.indexer_stage.fused is not None

    attn_unk_mismatch = _make_fake_attention(interleave=64, max_model_len=1_048_576)
    dsa_unk_mismatch = prepared.PreparedDsa(
        attn_unk_mismatch, {16: 4096}, (None, None), dcp=_make_fake_box()
    )
    assert dsa_unk_mismatch.fp8_ds_mla_dcp_merge is True
    monkeypatch.setattr(
        dsa_unk_mismatch, "compile_overlap", lambda *_a, **_k: (None, None, None)
    )
    dsa_unk_mismatch.prepare_cache(kv_1152)
    assert dsa_unk_mismatch.fp8_ds_mla_dcp_merge is False
    assert dsa_unk_mismatch.indexer_stage.fused is None

    attn_unk_zero = _make_fake_attention(interleave=0, max_model_len=1_048_576)
    dsa_unk_zero = prepared.PreparedDsa(
        attn_unk_zero, {16: 4096}, (None, None), dcp=_make_fake_box()
    )
    assert dsa_unk_zero.fp8_ds_mla_dcp_merge is False


def test_indexer_stage_merge_rows_interleave_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `IndexerStage.merge_rows` routes `interleave in (1, block_size)`
    with the exact `max_local_len` & `interleave`, and fails closed for
    sub-block interleave (`64`) or local-index overflow."""
    _install_fake_cutlass(monkeypatch)
    from vllm.models.kimi_k3.nvidia.ops import dcp_topk_merge as merge_pkg
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa import (
        indexer_stage as indexer_stage_mod,
    )

    IndexerStage = indexer_stage_mod.IndexerStage

    # Stub kernels & deep_gemm so merge_rows runs purely on CPU
    fake_kernels = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels"
    )
    merge_rows_calls: list[dict] = []
    fake_kernels.dcp_topk_merge_rows = lambda **kw: merge_rows_calls.append(kw)
    monkeypatch.setitem(
        sys.modules,
        "vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels",
        fake_kernels,
    )
    monkeypatch.setattr(merge_pkg, "dcp_topk_merge_fits", lambda rows, topk, n: True)

    import vllm.forward_context as fc

    batch, q = 16, 1
    decode_md = SimpleNamespace(
        global_seq_lens=torch.full((batch,), 91_000, dtype=torch.int32),
        requires_padding=False,
        decode_lens=torch.ones((batch,), dtype=torch.int32),
        seq_lens=torch.full((batch,), 11_520, dtype=torch.int32),
    )
    index_md = SimpleNamespace(
        decode=decode_md,
        num_decode_tokens=batch,
        num_prefills=0,
    )
    monkeypatch.setattr(
        fc,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"layers.0.idx": index_md}),
    )

    def _run_case(
        interleave: int,
        block_size: int,
        max_model_len: int = 1_048_576,
        fused_interleave: int | None = None,
        with_exchange: bool = True,
    ):
        merge_rows_calls.clear()
        exchange_calls: list[dict] = []
        attn = _make_fake_attention(
            interleave=interleave, max_model_len=max_model_len
        )
        stage = IndexerStage(attn.dsa_indexer, rows=batch)
        if with_exchange:
            stage.fused = SimpleNamespace(
                page=block_size,
                interleave=interleave if fused_interleave is None else fused_interleave,
                exchange_kernels={(batch, q): object()},
                run_exchange=lambda qf, hw, dec, b, q_, ex, ids: exchange_calls.append(
                    {"max_local_len": ex[5], "b": b, "q": q_}
                ),
                run_dcp=lambda qf, hw, dec, b, q_: (
                    torch.zeros((b, packed_row_words(384)), dtype=torch.int32),
                    torch.zeros((b, 131_584), dtype=torch.bfloat16),
                    torch.full((b,), 11_520, dtype=torch.int32),
                ),
            )
        else:
            stage.fused = SimpleNamespace(
                page=block_size,
                interleave=interleave,
                exchange_kernels={},
                run_dcp=lambda qf, hw, dec, b, q_: (
                    torch.zeros((b, packed_row_words(384)), dtype=torch.int32),
                    torch.zeros((b, 131_584), dtype=torch.bfloat16),
                    torch.full((b,), 11_520, dtype=torch.int32),
                ),
            )
        mla_md = SimpleNamespace(
            block_size=block_size,
            req_id_per_token=torch.arange(batch, dtype=torch.int32),
            block_table=torch.zeros((batch, 128), dtype=torch.int32),
        )
        res = stage.merge_rows(
            torch.zeros((batch, 32, 128), dtype=torch.uint8),
            torch.zeros((batch, 32), dtype=torch.bfloat16),
            mla_md,
            block_size,
            batch,
            q,
        )
        return res, exchange_calls, list(merge_rows_calls)

    # 1. interleave=1 -> exchange runs with max_local_len=131_072
    res, ex_calls, mr_calls = _run_case(interleave=1, block_size=1152)
    assert res is not None and len(ex_calls) == 1 and not mr_calls
    assert ex_calls[0]["max_local_len"] == 131_072

    # 2. interleave=1152 == block_size -> exchange runs with max_local_len=131_328
    res, ex_calls, mr_calls = _run_case(interleave=1152, block_size=1152)
    assert res is not None and len(ex_calls) == 1 and not mr_calls
    assert ex_calls[0]["max_local_len"] == 131_328

    # 3. interleave=1152 without exchange_kernels -> dcp_topk_merge_rows gets 1152
    res, ex_calls, mr_calls = _run_case(
        interleave=1152, block_size=1152, with_exchange=False
    )
    assert res is not None and not ex_calls and len(mr_calls) == 1
    assert mr_calls[0]["interleave"] == 1152
    assert mr_calls[0]["max_local_len"] == 131_328

    # 4. interleave=64 != block_size=1152 -> fail closed (returns None)
    res, ex_calls, mr_calls = _run_case(interleave=64, block_size=1152)
    assert res is None and not ex_calls and not mr_calls

    # 5. Overflow max_model_len -> fail closed (returns None)
    res, ex_calls, mr_calls = _run_case(
        interleave=1152, block_size=1152, max_model_len=2_200_000
    )
    assert res is None and not ex_calls and not mr_calls

    # 6. Mismatched fused.interleave -> skips exchange -> dcp_topk_merge_rows
    res, ex_calls, mr_calls = _run_case(
        interleave=1152, block_size=1152, fused_interleave=1
    )
    assert res is not None and not ex_calls and len(mr_calls) == 1
    assert mr_calls[0]["interleave"] == 1152


def test_wave21_no_stale_17bit_or_interleave1_assumptions_in_sources() -> None:
    """AST + source guard: ensure every modified kernel/host file parses cleanly
    and carries no stale 1-plane (`+ n // 32`) or `interleave == 1` gates."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    files = [
        "vllm/models/kimi_k3/nvidia/ops/dcp_topk_merge/__init__.py",
        "vllm/models/kimi_k3/nvidia/ops/dcp_topk_merge/kernels.py",
        "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/topk_exchange.py",
        "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py",
        "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/prepared.py",
        "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer_stage.py",
        "scripts/verify_b300_wave21_interleave_topk_l0.py",
    ]
    for rel in files:
        src = (root / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel)

    indexer_src = (
        root / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py"
    ).read_text(encoding="utf-8")
    assert "self.n + self.n // 32" not in indexer_src
    assert "local_topk + local_topk // 32" not in indexer_src
    assert "topk + topk // 32" not in indexer_src
    stale_width = (
        "dcp_decode_logits_width(\n"
        "            indexer.max_model_len, indexer.dcp_world_size, 1"
    )
    assert stale_width not in indexer_src

    stage_src = (
        root
        / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer_stage.py"
    ).read_text(encoding="utf-8")
    assert "cp_kv_cache_interleave_size != 1" not in stage_src

    prep_src = (
        root / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/prepared.py"
    ).read_text(encoding="utf-8")
    stale_gate = 'getattr(self.indexer, "cp_kv_cache_interleave_size", 1) == 1'
    assert stale_gate not in prep_src

    settle_src = (
        root
        / "tests/models/kimi_k3/nvidia/specialized_decode/"
        / "test_k31_dsa_topk_merge_settle.py"
    ).read_text(encoding="utf-8")
    assert "N + N // 32" not in settle_src

    l0_src = (root / "scripts/verify_b300_wave21_interleave_topk_l0.py").read_text(
        encoding="utf-8"
    )
    assert "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS" in l0_src
    assert 'merge_dig.select == "digits"' in l0_src
    assert "hash(mode)" not in l0_src
    assert "logits.shape[1] * dcp_world_size" in l0_src

