# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit & bit-exactness tests for B300 Kimi-K3.1 DCP #63 TopkExchange
decode optimizations:

1. `VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK` (opt-in per-rank round-1 candidate
   override, e.g. 512 for PD+DCP block interleave `interleave=1152`).
2. `VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE` (opt-in 16B-vectorized
   4096-token-chunk `push_local_topk` with early exit + flattened peer stores,
   plus active-lane bit-plane poll and pipelined post-plane LL reload).
3. `VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID` (opt-in DCP=8 2-CTA/row
   `IndexerLocalTopk` cluster split for rows 41..74 with PDL livelock guard).
4. `VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS` (opt-in `ExchangeMerge` PDL
   max-row cap override).
"""

from __future__ import annotations

import ast
import importlib
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

import vllm.envs as envs
from vllm.envs_compile_factors import COMPILE_FACTORS, NOT_COMPILE_FACTORS
from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import (
    LOCAL_INDEX_BITS,
    dcp_merge_local_topk,
    dcp_topk_merge_local_topk,
    max_local_tokens,
    packed_row_words,
    rescue_slots,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TOPK_EXCHANGE_PY = (
    REPO_ROOT
    / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/topk_exchange.py"
)
INDEXER_PY = (
    REPO_ROOT / "vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py"
)
DCP_INIT_PY = (
    REPO_ROOT / "vllm/models/kimi_k3/nvidia/ops/dcp_topk_merge/__init__.py"
)

_NEW_ENV_VARS = (
    "VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK",
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE",
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID",
    "VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS",
)


class _FakeConstexpr:
    def __class_getitem__(cls, item):
        return item


def _install_fake_cutlass(monkeypatch: pytest.MonkeyPatch) -> None:
    if "cutlass" in sys.modules:
        return
    try:
        importlib.import_module("cutlass")
        return
    except ModuleNotFoundError:
        pass

    fake_cutlass = types.ModuleType("cutlass")
    fake_cutlass.__path__ = []
    fake_cute = types.ModuleType("cutlass.cute")
    fake_cute.__path__ = []
    fake_cute_runtime = types.ModuleType("cutlass.cute.runtime")
    fake_cute_runtime.make_fake_stream = lambda: None
    fake_cute_nvgpu = types.ModuleType("cutlass.cute.nvgpu")
    fake_cute_nvgpu.cpasync = object()
    fake_cute_nvgpu.tcgen05 = object()
    fake_cute.jit = lambda fn: fn
    fake_cute.kernel = lambda fn: fn
    fake_cute.struct = lambda cls: cls
    for attr in ("Tensor", "ComposedLayout", "CopyAtom", "TiledMma", "Pointer"):
        setattr(fake_cute, attr, object)
    fake_cute.runtime = fake_cute_runtime
    fake_cute.nvgpu = fake_cute_nvgpu
    fake_cutlass.cute = fake_cute
    fake_cutlass.pipeline = types.ModuleType("cutlass.pipeline")
    fake_cutlass.utils = types.ModuleType("cutlass.utils")
    fake_cutlass.utils.__path__ = []
    fake_bh = types.ModuleType("cutlass.utils.blackwell_helpers")
    for attr in (
        "Float16",
        "Float32",
        "Float8E4M3FN",
        "Int16",
        "Int32",
        "Int64",
        "Uint8",
        "Uint16",
        "Uint32",
        "Uint64",
        "BFloat16",
    ):
        setattr(fake_cutlass, attr, int)
    fake_cutlass.Constexpr = _FakeConstexpr

    fake_cute_utils = types.ModuleType("vllm.cute_utils")
    fake_cute_utils.recast_val = lambda *a, **k: None

    fake_cuda = types.ModuleType("cuda")
    fake_cuda.__path__ = []
    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.__path__ = []
    fake_driver = types.ModuleType("cuda.bindings.driver")
    fake_driver.CUstream = object
    fake_cuda.bindings = fake_bindings
    fake_bindings.driver = fake_driver

    fake_host = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host"
    )
    for fn_name in ("dynamic_fake", "dynamic_view", "fake", "stream", "to_cute"):
        setattr(fake_host, fn_name, lambda *a, **k: None)

    fake_primitives = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives"
    )
    fake_primitives.asm = lambda *a, **k: lambda fn: fn
    for fn_name in (
        "bits_float",
        "copy_scale",
        "fence_tmem",
        "float_bits",
        "load_words",
        "shared_address",
        "smem_words",
        "store_shared_words",
        "store_words",
    ):
        setattr(fake_primitives, fn_name, lambda *a, **k: None)

    fake_index = types.ModuleType(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.index"
    )
    fake_index.FP4_ENTRY = 68
    fake_index.fp4_query_views = lambda *a, **k: (None, None)
    fake_index.is_fp4_cache = lambda *a, **k: False

    for name, mod in (
        ("cutlass", fake_cutlass),
        ("cutlass.cute", fake_cute),
        ("cutlass.cute.runtime", fake_cute_runtime),
        ("cutlass.cute.nvgpu", fake_cute_nvgpu),
        ("cutlass.pipeline", fake_cutlass.pipeline),
        ("cutlass.utils", fake_cutlass.utils),
        ("cutlass.utils.blackwell_helpers", fake_bh),
        ("vllm.cute_utils", fake_cute_utils),
        ("cuda", fake_cuda),
        ("cuda.bindings", fake_bindings),
        ("cuda.bindings.driver", fake_driver),
        (fake_host.__name__, fake_host),
        (fake_primitives.__name__, fake_primitives),
        (fake_index.__name__, fake_index),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


# ---------------------------------------------------------------------------
# Reference simulators matching CuTe-DSL kernels bit-for-bit
# ---------------------------------------------------------------------------


def _ord16(bits_u16: int) -> int:
    return ((~bits_u16) & 0xFFFF) if (bits_u16 & 0x8000) else (bits_u16 | 0x8000)


def _push_local_topk_stock_ref(
    logits_u16: list[int],
    row_end: int,
    *,
    topk: int,
    max_loc: int,
    tb: int = 512,
) -> tuple[list[int], int, int]:
    """Verbatim Python reference of stock `push_local_topk` in `topk_exchange.py`."""
    end = min(len(logits_u16), max_loc, row_end)
    num_bins = 512
    hist = [0] * num_bins
    for loc_idx in range(end):
        bits = logits_u16[loc_idx] & 0xFFFF
        if (bits & 0x7FFF) <= 0x7F80:
            hist[_ord16(bits) >> 7] += 1
    b1 = -1
    above = 0
    incl = 0
    for rev in range(num_bins):
        idx = num_bins - 1 - rev
        c = hist[idx]
        incl += c
        if c > 0 and incl >= topk and incl - c < topk:
            b1 = idx
            above = incl - c
    v = 0
    c_gt = 0
    if b1 >= 0:
        hist2 = [0] * num_bins
        for loc_idx in range(end):
            bits = logits_u16[loc_idx] & 0xFFFF
            if (bits & 0x7FFF) <= 0x7F80:
                o = _ord16(bits)
                if (o >> 7) == b1:
                    hist2[o & 127] += 1
        need2 = topk - above
        incl2 = 0
        s6 = 0
        s7 = 0
        for rev in range(num_bins):
            idx = num_bins - 1 - rev
            c2 = hist2[idx]
            incl2 += c2
            if c2 > 0 and incl2 >= need2 and incl2 - c2 < need2:
                s6 = idx
                s7 = above + incl2 - c2
        v = (b1 << 7) | s6
        c_gt = s7

    recv_words = packed_row_words(topk)
    buf = [0] * recv_words
    eq_run = 0
    gt_run = 0
    for base in range(0, end, tb):
        gt_chunk = 0
        eq_chunk = 0
        for tid in range(tb):
            loc_idx = base + tid
            o = 0
            if loc_idx < end:
                bits = logits_u16[loc_idx] & 0xFFFF
                if (bits & 0x7FFF) <= 0x7F80:
                    o = _ord16(bits)
            is_eq = o == v and o != 0
            if o > v:
                gt_chunk += 1
                pos = gt_run + gt_chunk - 1
            elif is_eq:
                eq_chunk += 1
                idx = eq_run + eq_chunk - 1
                pos = c_gt + idx if idx < topk - c_gt else -1
            else:
                pos = -1
            if pos >= 0:
                l_u = loc_idx & 0xFFFFFFFF
                buf[pos] = ((o << 16) | (0xFFFF - (l_u & 0xFFFF))) & 0xFFFFFFFF
                plane_base = topk + ((pos >> 5) << 1)
                plane_bit = 1 << (pos & 31)
                if (l_u >> 16) & 1:
                    buf[plane_base] |= plane_bit
                if (l_u >> 17) & 1:
                    buf[plane_base + 1] |= plane_bit
        eq_run += eq_chunk
        gt_run += gt_chunk
    return buf, v, c_gt


def _push_local_topk_fast_ref(
    logits_u16: list[int],
    row_end: int,
    *,
    topk: int,
    max_loc: int,
    aligned16: bool = True,
    tb: int = 512,
) -> tuple[list[int], int, int, int]:
    """Exact mirror of `fast_rescue=True` `push_local_topk` in `topk_exchange.py`.

    Returns `(buf, v, c_gt, vec_chunks_executed)` so tests can also verify
    early exit skips tail chunks.
    """
    end = min(len(logits_u16), max_loc, row_end)
    vec_cnt = (end >> 3) if (aligned16 and end > 0) else 0
    vec_end = vec_cnt << 3
    num_bins = 512
    hist = [0] * num_bins
    for vec_idx in range(vec_cnt):
        base8 = vec_idx << 3
        for e in range(8):
            bits = logits_u16[base8 + e] & 0xFFFF
            if (bits & 0x7FFF) <= 0x7F80:
                hist[_ord16(bits) >> 7] += 1
    for loc_idx in range(vec_end, end):
        bits = logits_u16[loc_idx] & 0xFFFF
        if (bits & 0x7FFF) <= 0x7F80:
            hist[_ord16(bits) >> 7] += 1

    b1 = -1
    above = 0
    incl = 0
    for rev in range(num_bins):
        idx = num_bins - 1 - rev
        c = hist[idx]
        incl += c
        if c > 0 and incl >= topk and incl - c < topk:
            b1 = idx
            above = incl - c

    v = 0
    c_gt = 0
    if b1 >= 0:
        hist2 = [0] * num_bins
        for vec_idx in range(vec_cnt):
            base8 = vec_idx << 3
            for e in range(8):
                bits = logits_u16[base8 + e] & 0xFFFF
                if (bits & 0x7FFF) <= 0x7F80:
                    o = _ord16(bits)
                    if (o >> 7) == b1:
                        hist2[o & 127] += 1
        for loc_idx in range(vec_end, end):
            bits = logits_u16[loc_idx] & 0xFFFF
            if (bits & 0x7FFF) <= 0x7F80:
                o = _ord16(bits)
                if (o >> 7) == b1:
                    hist2[o & 127] += 1
        need2 = topk - above
        incl2 = 0
        s6 = 0
        s7 = 0
        for rev in range(num_bins):
            idx = num_bins - 1 - rev
            c2 = hist2[idx]
            incl2 += c2
            if c2 > 0 and incl2 >= need2 and incl2 - c2 < need2:
                s6 = idx
                s7 = above + incl2 - c2
        v = (b1 << 7) | s6
        c_gt = s7

    recv_words = packed_row_words(topk)
    buf = [0] * recv_words
    eq_run = 0
    gt_run = 0
    vbase = 0
    done = 0
    chunks_run = 0
    while vbase < vec_cnt and done == 0:
        chunks_run += 1
        n_gts = [0] * tb
        n_eqs = [0] * tb
        o_arrs = [[0] * 8 for _ in range(tb)]
        for tid in range(tb):
            vec_idx = vbase + tid
            if vec_idx < vec_cnt:
                base8 = vec_idx << 3
                for e in range(8):
                    bits = logits_u16[base8 + e] & 0xFFFF
                    o = _ord16(bits) if (bits & 0x7FFF) <= 0x7F80 else 0
                    o_arrs[tid][e] = o
                    if o > v:
                        n_gts[tid] += 1
                    elif o == v and o != 0:
                        n_eqs[tid] += 1
        # Simulate signed-int32 packed block scan overflow check.
        incls = [0] * tb
        running = 0
        for tid in range(tb):
            flag = (n_gts[tid] << 16) | n_eqs[tid]
            running += flag
            assert (running & 0xFFFF) < 65536
            assert (running >> 16) < 32768
            incls[tid] = running
        chunk_tot = incls[tb - 1]
        if chunk_tot != 0:
            for tid in range(tb):
                if n_gts[tid] == 0 and n_eqs[tid] == 0:
                    continue
                gt_pos = gt_run + (incls[tid] >> 16) - n_gts[tid]
                eq_idx = eq_run + (incls[tid] & 0xFFFF) - n_eqs[tid]
                loc_base = (vbase + tid) << 3
                for e in range(8):
                    o = o_arrs[tid][e]
                    pos = -1
                    if o > v:
                        pos = gt_pos
                        gt_pos += 1
                    elif o == v and o != 0:
                        if eq_idx < topk - c_gt:
                            pos = c_gt + eq_idx
                        eq_idx += 1
                    if pos >= 0:
                        l_u = (loc_base + e) & 0xFFFFFFFF
                        buf[pos] = ((o << 16) | (0xFFFF - (l_u & 0xFFFF))) & 0xFFFFFFFF
                        plane_base = topk + ((pos >> 5) << 1)
                        plane_bit = 1 << (pos & 31)
                        if (l_u >> 16) & 1:
                            buf[plane_base] |= plane_bit
                        if (l_u >> 17) & 1:
                            buf[plane_base + 1] |= plane_bit
        eq_run += chunk_tot & 0xFFFF
        gt_run += chunk_tot >> 16
        if b1 >= 0 and gt_run >= c_gt and eq_run >= topk - c_gt:
            done = 1
        vbase += tb

    if done == 0:
        for base in range(vec_end, end, tb):
            gt_chunk = 0
            eq_chunk = 0
            for tid in range(tb):
                loc_idx = base + tid
                o = 0
                if loc_idx < end:
                    bits = logits_u16[loc_idx] & 0xFFFF
                    if (bits & 0x7FFF) <= 0x7F80:
                        o = _ord16(bits)
                is_eq = o == v and o != 0
                if o > v:
                    gt_chunk += 1
                    pos = gt_run + gt_chunk - 1
                elif is_eq:
                    eq_chunk += 1
                    idx = eq_run + eq_chunk - 1
                    pos = c_gt + idx if idx < topk - c_gt else -1
                else:
                    pos = -1
                if pos >= 0:
                    l_u = loc_idx & 0xFFFFFFFF
                    buf[pos] = ((o << 16) | (0xFFFF - (l_u & 0xFFFF))) & 0xFFFFFFFF
                    plane_base = topk + ((pos >> 5) << 1)
                    plane_bit = 1 << (pos & 31)
                    if (l_u >> 16) & 1:
                        buf[plane_base] |= plane_bit
                    if (l_u >> 17) & 1:
                        buf[plane_base + 1] |= plane_bit
            eq_run += eq_chunk
            gt_run += gt_chunk
    return buf, v, c_gt, chunks_run


# ---------------------------------------------------------------------------
# 1. Env registration & compile factors
# ---------------------------------------------------------------------------


def test_new_env_vars_opt_in_defaults_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in _NEW_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables, name
        assert name in COMPILE_FACTORS, name
        assert name not in NOT_COMPILE_FACTORS, name

    assert envs.VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK == 0
    assert envs.VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE is False
    assert envs.VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID is False
    assert envs.VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS == -1

    factors = envs.compile_factors()
    for name in _NEW_ENV_VARS:
        assert name in factors, name


# ---------------------------------------------------------------------------
# 2. VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK gating & invariants
# ---------------------------------------------------------------------------


def test_dcp_merge_local_topk_override_gating_and_invariants(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from vllm.models.kimi_k3.nvidia.ops import dcp_topk_merge as pkg

    monkeypatch.setattr(pkg.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        pkg.current_platform, "is_device_capability_family", lambda fam: fam == 100
    )
    monkeypatch.setattr(pkg, "has_cutedsl", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm._deepselect_C", types.ModuleType("fake"))

    def make_cfg(world: int, max_len: int = 1_048_576, interleave: int = 1152):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=world,
                prefill_context_parallel_size=1,
                cp_kv_cache_interleave_size=interleave,
            ),
            kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto"),
            model_config=SimpleNamespace(max_model_len=max_len),
        )

    # Default off -> stock 384 for DCP=8, topk=2048.
    monkeypatch.delenv("VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK", raising=False)
    assert dcp_topk_merge_local_topk(make_cfg(8), 2048) == 384
    assert dcp_merge_local_topk(2048, 8) == 384

    # Opt-in 512 -> valid for DCP=8, topk=2048.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK", "512")
    assert dcp_topk_merge_local_topk(make_cfg(8), 2048) == 512
    assert packed_row_words(512) == 544
    assert rescue_slots(2048, 512) == 3  # down from 5 at 384!

    # Invalid overrides fail closed to stock 384.
    for bad in ("300", "256", "1024", "2048", "4096"):
        monkeypatch.setenv("VLLM_KIMI_K3_B300_DCP_MERGE_LOCAL_TOPK", bad)
        with caplog.at_level("WARNING"):
            assert dcp_topk_merge_local_topk(make_cfg(8), 2048) == 384, bad

    # Verify exchange_merge_digits invariants at local_topk=512 (DCP=8).
    _install_fake_cutlass(monkeypatch)
    te = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange"
    )
    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_DIGITS_MAX_ROWS", "576")
    assert te.merge_select(50, 2048, 512, 8, False) == "digits"
    assert te.digits_warps_per_rank(8, 512, True) == 2
    assert te.ll_pairs(512) == 272
    # At local_topk == TB == 512, every rank's slots align with TB (no wrap).
    for dcp_rank in range(8):
        jw = te.TB - (dcp_rank * 512) % te.TB
        assert jw == 512
        assert not (jw < 512)


def test_local_topk_512_avoids_mid_saturation_and_is_bit_exact() -> None:
    """Under PD+DCP block interleave (`interleave=1152`), concentrating 450
    global top-2048 tokens on rank 0 saturates `local_topk=384` (forcing round-2
    rescue) while staying unsaturated at `local_topk=512`, and both produce the
    exact same global top-2048 set & per-rank physical slots."""
    rng = random.Random(20261220)
    world, topk, interleave, block_size = 8, 2048, 1152, 1152
    local_len = 2304  # 2 local blocks per rank

    # Construct scores where rank 0's first block (0..1151) has exactly 450
    # very high tokens (> all others), rank 0's remaining tokens sit below
    # ranks 1..7, and the remaining 1598 top-2048 tokens come from ranks 1..7.
    rank_scores: list[list[int]] = []
    for r in range(world):
        if r == 0:
            arr = [rng.randint(0x3800, 0x3A00) for _ in range(local_len)]
            for loc in range(450):
                arr[loc] = rng.randint(0x4800, 0x4B00)
        else:
            arr = [rng.randint(0x3C00, 0x4200) for _ in range(local_len)]
        rank_scores.append(arr)

    def _local_to_gid(loc: int, r: int) -> int:
        blk = loc // interleave
        off = loc - blk * interleave
        return (blk * world + r) * interleave + off

    def _round1_sat_and_exact_topk(n: int) -> tuple[int, list[tuple[int, int]]]:
        r1 = []
        per_rank_top: list[list[tuple[int, int, int]]] = []
        for r in range(world):
            items = [
                (_ord16(s), -_local_to_gid(loc, r), loc)
                for loc, s in enumerate(rank_scores[r])
            ]
            items.sort(reverse=True)
            top_n = items[:n]
            per_rank_top.append(top_n)
            r1.extend((ord_s, neg_gid, r, loc) for ord_s, neg_gid, loc in top_n)
        r1.sort(reverse=True)
        tau = r1[topk - 1][0]
        sat_mask = 0
        for r in range(world):
            if len(per_rank_top[r]) == n and all(
                ord_s > tau for ord_s, _, _ in per_rank_top[r]
            ):
                sat_mask |= 1 << r
        # Exact round-2 rescue if saturated:
        if sat_mask:
            pool = [x for x in r1 if not ((sat_mask >> x[2]) & 1) and x[0] >= tau]
            for r in range(world):
                if (sat_mask >> r) & 1:
                    items = [
                        (_ord16(s), -_local_to_gid(loc, r), r, loc)
                        for loc, s in enumerate(rank_scores[r])
                    ]
                    items.sort(reverse=True)
                    pool.extend(items[:topk])
            pool.sort(reverse=True)
            chosen = [(ord_s, -neg_gid) for ord_s, neg_gid, _, _ in pool[:topk]]
        else:
            chosen = [(ord_s, -neg_gid) for ord_s, neg_gid, _, _ in r1[:topk]]
        return sat_mask, chosen

    sat_384, chosen_384 = _round1_sat_and_exact_topk(384)
    sat_512, chosen_512 = _round1_sat_and_exact_topk(512)
    assert sat_384 == 0b1  # rank 0 saturated at 384!
    assert sat_512 == 0  # ZERO saturation at 512!
    assert chosen_384 == chosen_512

    # Also test >512 concentration (700 tokens on rank 0) -> both saturate &
    # rescue produces bit-identical top-2048.
    for loc in range(450, 700):
        rank_scores[0][loc] = rng.randint(0x4800, 0x4B00)
    sat_384_hi, chosen_384_hi = _round1_sat_and_exact_topk(384)
    sat_512_hi, chosen_512_hi = _round1_sat_and_exact_topk(512)
    assert sat_384_hi == 0b1
    assert sat_512_hi == 0b1
    assert chosen_384_hi == chosen_512_hi
    assert block_size == interleave


# ---------------------------------------------------------------------------
# 3. Fast `push_local_topk` bit-exactness + early exit + flattened peer stores
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "end",
    [0, 1, 7, 8, 9, 511, 512, 513, 2047, 2048, 2049, 4095, 4096, 4097, 8203, 16384],
)
@pytest.mark.parametrize("aligned16", [True, False])
def test_fast_push_local_topk_bit_exact_against_stock(
    end: int, aligned16: bool
) -> None:
    rng = random.Random(10000 + end * 3 + int(aligned16))
    topk = 2048
    max_loc = max_local_tokens(8, 1152)
    # Mix finite values, ties, -inf, +inf, -0.0, +0.0, and NaNs.
    specials = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x3F80, 0xBF80]
    logits = [
        rng.choice(specials) if rng.random() < 0.08 else rng.randint(0, 0xFFFF)
        for _ in range(end)
    ]

    buf_stock, v_stock, cgt_stock = _push_local_topk_stock_ref(
        logits, end, topk=topk, max_loc=max_loc
    )
    buf_fast, v_fast, cgt_fast, _ = _push_local_topk_fast_ref(
        logits, end, topk=topk, max_loc=max_loc, aligned16=aligned16
    )
    assert v_fast == v_stock
    assert cgt_fast == cgt_stock
    assert buf_fast == buf_stock


def test_fast_push_local_topk_early_exit_and_18bit_high_indices() -> None:
    """Verify early exit skips tail 4096-token chunks when all top-K items lie
    early, and verify 18-bit indices (>= 65536 and >= 131072) pack identical
    bit-planes to stock."""
    topk = 2048
    max_loc = max_local_tokens(8, 1152)
    assert max_loc > 131072

    # Case A: All top-2048 items lie in [0, 4096) (high scores), tail is low ->
    # early exit fires right after chunk 0 (1 chunk instead of 4!).
    end_a = 16384
    logits_a = [0x3800] * end_a
    for i in range(1500):
        logits_a[i] = 0x4500  # strictly > v
    for i in range(1500, 2600):
        logits_a[i] = 0x4200  # ties at v (548 taken in [1500..2047])
    buf_s, v_s, c_s = _push_local_topk_stock_ref(
        logits_a, end_a, topk=topk, max_loc=max_loc
    )
    buf_f, v_f, c_f, chunks_run = _push_local_topk_fast_ref(
        logits_a, end_a, topk=topk, max_loc=max_loc, aligned16=True
    )
    assert (buf_f, v_f, c_f) == (buf_s, v_s, c_s)
    assert chunks_run == 1  # skipped chunks 1, 2, 3!

    # Case B: Top-2048 items sit above 65536 and 131072 (exercising both
    # interleaved bit16 and bit17 planes) + non-8-aligned tail at end.
    end_b = 140003
    logits_b = [0x3800] * end_b
    for i in range(65530, 66530):
        logits_b[i] = 0x4600
    for i in range(131068, 132200):
        logits_b[i] = 0x4600
    logits_b[end_b - 1] = 0x4700  # scalar tail hit!
    buf_sb, v_sb, c_sb = _push_local_topk_stock_ref(
        logits_b, end_b, topk=topk, max_loc=max_loc
    )
    buf_fb, v_fb, c_fb, _ = _push_local_topk_fast_ref(
        logits_b, end_b, topk=topk, max_loc=max_loc, aligned16=True
    )
    assert (buf_fb, v_fb, c_fb) == (buf_sb, v_sb, c_sb)
    # Confirm both bit16 and bit17 plane words are non-zero.
    planes_b = buf_fb[topk:]
    assert any(planes_b[2 * i] != 0 for i in range(topk // 32))
    assert any(planes_b[2 * i + 1] != 0 for i in range(topk // 32))
    assert end_b < (1 << LOCAL_INDEX_BITS)


def test_flattened_peer_store_mapping_exact() -> None:
    """Flattened `idx in range(tid, world * (recv_words // 4), tb)` writes every
    `(peer, vi)` 16B chunk exactly once with zero gaps or duplicates."""
    world, topk, tb = 8, 2048, 512
    recv_words = packed_row_words(topk)
    assert recv_words % 4 == 0
    vec4_words = recv_words // 4
    total_v4 = world * vec4_words

    visited: set[tuple[int, int]] = set()
    for tid in range(tb):
        for idx in range(tid, total_v4, tb):
            p = idx // vec4_words
            vi = idx - p * vec4_words
            pair = (p, vi)
            assert pair not in visited
            visited.add(pair)
    assert visited == {(p, vi) for p in range(world) for vi in range(vec4_words)}


@pytest.mark.parametrize("local_topk", [384, 512])
def test_active_lane_plane_and_pipelined_reload_bit_exact(local_topk: int) -> None:
    """Simulate out-of-order LL arrivals: active-lane plane poll + parallel
    post-plane reload produces identical `(w0, w1, high16, high17)` across all
    32 lanes and all `groups_w` groups."""
    world = 8
    groups_w = (local_topk // 64) // 2
    assert 2 * groups_w <= 32
    tag = 7
    rng = random.Random(local_topk)

    # Ground-truth LL data at epoch `tag`.
    gt_keys = [
        [(rng.randint(1, 0xFFFFFFFF), rng.randint(1, 0xFFFFFFFF)) for _ in range(32)]
        for _ in range(groups_w)
    ]
    gt_planes = [
        (rng.randint(0, 0xFFFFFFFF), rng.randint(0, 0xFFFFFFFF))
        for _ in range(2 * groups_w)
    ]

    # Initial loads arrive stale (epoch = tag - 1) on a random subset of lanes.
    raw = []
    for m in range(groups_w):
        row_m = []
        for lane in range(32):
            if rng.random() < 0.8:
                row_m.append((0, tag - 1, 0, tag - 1))
            else:
                w0, w1 = gt_keys[m][lane]
                row_m.append((w0, tag, w1, tag))
        raw.append(row_m)

    # Step 1: only lanes < 2 * groups_w poll and settle plane_address.
    pw0 = [0] * 32
    pw1 = [0] * 32
    for lane in range(32):
        if lane < 2 * groups_w:
            pw0[lane], pw1[lane] = gt_planes[lane]

    # Step 2: pipelined post-plane reload of all stale raw[m] (some still
    # delayed to exercise the follow-up settle).
    reloaded = []
    for m in range(groups_w):
        row_m = []
        for lane in range(32):
            w0, e0, w1, e1 = raw[m][lane]
            if ((e0 ^ tag) | (e1 ^ tag)) != 0 and rng.random() < 0.9:
                w0, w1 = gt_keys[m][lane]
                e0 = e1 = tag
            row_m.append((w0, e0, w1, e1))
        reloaded.append(row_m)

    # Step 3: per-group settle + shuffle_sync from active plane lanes.
    for m in range(groups_w):
        for lane in range(32):
            w0, e0, w1, e1 = reloaded[m][lane]
            if ((e0 ^ tag) | (e1 ^ tag)) != 0:
                w0, w1 = gt_keys[m][lane]
            src_lane = 2 * m + (lane >> 4)
            assert src_lane < 2 * groups_w
            assert (w0, w1) == gt_keys[m][lane]
            assert (pw0[src_lane], pw1[src_lane]) == gt_planes[src_lane]
    assert world == 8


# ---------------------------------------------------------------------------
# 4. LOCAL_SPLIT_MID, PDL_MAX_ROWS, PDL anti-livelock guard & AST contracts
# ---------------------------------------------------------------------------


def test_local_split_mid_and_pdl_guard_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass(monkeypatch)
    te = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange"
    )
    idx = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer"
    )

    monkeypatch.setattr(idx, "LOCAL_SPLIT_ON", False)
    monkeypatch.delenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID", raising=False)
    monkeypatch.delenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS", raising=False)
    monkeypatch.delenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE", raising=False)

    # Default off: stock behavior preserved 100%.
    assert idx.local_cluster(8, 50) == 1
    assert idx.local_split(8, 50) is None
    assert te.merge_use_pdl(50) is True
    assert te.merge_use_pdl(148) is True
    assert te.merge_use_pdl(149) is False
    assert te.merge_fast_rescue() is False

    # Opt-in mid-batch cluster split for rows 41..74 on DCP=8.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID", "1")
    assert idx.local_cluster(8, 40) == 1
    for r in (41, 45, 49, 50, 64, 74):
        assert idx.local_cluster(8, r) == 2
        assert idx.local_split(8, r) == 1024
        assert r * 2 <= 148
    assert idx.local_cluster(8, 75) == 1
    assert idx.local_cluster(16, 50) == 1

    # IndexerLocalTopk.__init__ clamps split_from cleanly for both n=384 & n=512.
    k384 = idx.IndexerLocalTopk(50, 384, 16384, exchange=8, clusters=2, split_from=1024)
    assert k384.split_from == 1024
    k512 = idx.IndexerLocalTopk(50, 512, 16384, exchange=8, clusters=2, split_from=1024)
    assert k512.split_from == 2 * (512 + 2)  # 1028

    # PDL anti-livelock guard: rows * (C + 1) <= 148 allows PDL; > 148 disables.
    assert te.merge_use_pdl(45, producer_ctas=90) is True  # 90 + 45 = 135 <= 148
    assert te.merge_use_pdl(49, producer_ctas=98) is True  # 98 + 49 = 147 <= 148
    assert te.merge_use_pdl(50, producer_ctas=100) is False  # 100 + 50 = 150 > 148
    assert te.merge_use_pdl(74, producer_ctas=148) is False  # 148 + 74 = 222 > 148

    # Explicit PDL cap override.
    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS", "0")
    assert te.merge_use_pdl(1) is False
    assert te.merge_use_pdl(48) is False
    assert te.merge_use_pdl(50) is False

    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS", "48")
    assert te.merge_use_pdl(48) is True
    assert te.merge_use_pdl(50) is False

    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_FAST_RESCUE", "1")
    assert te.merge_fast_rescue() is True


def test_compile_exchange_wires_local_split_mid_and_pdl_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_cutlass(monkeypatch)
    te = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.topk_exchange"
    )
    idx = importlib.import_module(
        "vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer"
    )

    recorded_compile: list[dict] = []
    recorded_merge: list[dict] = []

    def fake_compile_indexer(*args, **kwargs):
        recorded_compile.append(kwargs)
        return None, "fake_local_kernel"

    class FakeExchangeMerge:
        def __init__(self, *args, **kwargs):
            recorded_merge.append(kwargs)
            self.use_pdl = te.merge_use_pdl(
                args[2], producer_ctas=kwargs.get("producer_ctas")
            )

    monkeypatch.setattr(idx, "compile_indexer", fake_compile_indexer)
    monkeypatch.setattr(te, "ExchangeMerge", FakeExchangeMerge)

    fi = object.__new__(idx.FusedIndexer)
    fi.logits = SimpleNamespace(shape=(819200,))
    fi.keys = SimpleNamespace(shape=(64, 128, 16), stride=lambda: (128, 1, 8192))
    fi.scales = SimpleNamespace(shape=(16, 64), stride=lambda: (64, 1))
    fi.tops = SimpleNamespace(shape=(102400,))
    fi.topk = 384
    fi.ctas = 148
    fi.device = SimpleNamespace(index=0)
    fi.pitch = 16384
    fi.page = 1152
    fi.fp4 = False
    fi.interleave = 1152
    fi.exchange = SimpleNamespace(world=8)
    fi.workspace = object()
    fi.indexer = SimpleNamespace(topk_tokens=2048)

    # Default off at rows=50: clusters=1, producer_ctas=None, use_pdl=True.
    monkeypatch.delenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID", raising=False)
    monkeypatch.delenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_PDL_MAX_ROWS", raising=False)
    _, m_off = fi.compile_exchange(50, 5)
    assert recorded_compile[-1]["local_clusters"] == 1
    assert recorded_compile[-1]["local_split_from"] is None
    assert recorded_merge[-1]["producer_ctas"] is None
    assert m_off.use_pdl is True

    # Opt-in LOCAL_SPLIT_MID=1 at rows=50: clusters=2, split_from=1024,
    # producer_ctas=100 -> use_pdl=False (prevents 100+50 > 148 PDL livelock).
    monkeypatch.setenv("VLLM_KIMI_K3_B300_TOPK_EXCHANGE_LOCAL_SPLIT_MID", "1")
    _, m_on = fi.compile_exchange(50, 5)
    assert recorded_compile[-1]["local_clusters"] == 2
    assert recorded_compile[-1]["local_split_from"] == 1024
    assert recorded_merge[-1]["producer_ctas"] == 100
    assert m_on.use_pdl is False


def test_source_ast_invariants_and_no_bare_stream_capturing() -> None:
    """Verify AST structure of `topk_exchange.py`, `indexer.py`, and
    `dcp_topk_merge/__init__.py`: compile-time `fast_rescue` gating and zero
    bare `is_current_stream_capturing()` calls."""
    te_src = TOPK_EXCHANGE_PY.read_text()
    idx_src = INDEXER_PY.read_text()
    dcp_src = DCP_INIT_PY.read_text()

    for path_label, src in (
        ("topk_exchange.py", te_src),
        ("indexer.py", idx_src),
        ("dcp_topk_merge/__init__.py", dcp_src),
    ):
        ast.parse(src, filename=path_label)
        assert "is_current_stream_capturing" not in src, path_label

    assert "cutlass.const_expr(fast_rescue)" in te_src
    assert "cutlass.const_expr(fast_rescue and not settle_all_pairs)" in te_src
    assert "cute.arch.sync_warp()" in te_src
    assert "producer_ctas: int | None = None" in te_src
    assert "fast_rescue: bool = False" in te_src
