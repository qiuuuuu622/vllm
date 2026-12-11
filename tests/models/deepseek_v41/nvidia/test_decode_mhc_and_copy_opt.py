# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable tests for DeepSeek-V4.1 decode mHC and copy/zero optimizations."""

from __future__ import annotations

import importlib
import inspect
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from tests.models.deepseek_v41.nvidia.specialized_decode.ampere import reference


class _ConstexprStub:
    def __class_getitem__(cls, item):
        return item


def _load_ampere_mhc(monkeypatch: pytest.MonkeyPatch):
    """Import `ampere.mhc`, stubbing `cuda`/`cutlass` on CPU-only hosts."""
    name = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        pass

    def noop(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)

    def mk(mod_name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(mod_name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    cuda_drv = mk("cuda.bindings.driver", CUstream=int)
    cuda_bnd = mk("cuda.bindings", driver=cuda_drv)
    cute_rt = mk("cutlass.cute.runtime", make_fake_stream=lambda: 0)
    cute_mod = mk("cutlass.cute", jit=noop, kernel=noop, Tensor=object, runtime=cute_rt)
    dialects = mk("cutlass._mlir.dialects", llvm=SimpleNamespace())
    mlir = mk("cutlass._mlir", dialects=dialects)
    dsl = mk("cutlass.cutlass_dsl", T=SimpleNamespace(), dsl_user_op=noop)
    cutlass_mod = mk(
        "cutlass",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint32=int,
        Constexpr=_ConstexprStub,
        cute=cute_mod,
    )
    codecs = mk(
        "vllm.cute_utils.codecs",
        f32_from_bits=lambda *a, **k: 0,
        store_u32=lambda *a, **k: None,
        ticket=lambda *a, **k: 0,
    )
    prims = mk(
        "vllm.models.common.ops.moe_tail_fusion.primitives", current_cu_stream=lambda: 0
    )
    for mod in (
        mk("cuda", bindings=cuda_bnd),
        cuda_bnd,
        cuda_drv,
        cutlass_mod,
        cute_mod,
        cute_rt,
        mlir,
        dialects,
        dsl,
        codecs,
        prims,
    ):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    sys.modules.pop(name, None)
    return importlib.import_module(name)


@pytest.mark.parametrize(
    ("cap", "cuda", "streams", "hidden", "expected"),
    [
        (80, True, 4, 5120, True),
        (80, True, 4, 4096, True),
        (120, True, 4, 5120, True),
        (120, True, 4, 4096, True),
        (121, True, 4, 5120, True),
        (90, True, 4, 5120, False),
        (100, True, 4, 5120, False),
        (120, False, 4, 5120, False),
        (120, True, 1, 5120, False),
    ],
)
def test_uses_mma_dispatch_and_geometry(
    monkeypatch, cap, cuda, streams, hidden, expected
):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    assert mhc_mod.MMA_SLICE == mhc_mod.SLICE == 128
    assert mhc_mod.MMA_K_TILES == 4 and mhc_mod.MMA_ROW_WORDS % 32 == 4
    assert (
        mhc_mod.ROW_GROUP * mhc_mod.MMA_ROW_WORDS
        >= mhc_mod.COEF_WARPS * mhc_mod.ROW_GROUP * mhc_mod.STATS
    )
    monkeypatch.setattr(mhc_mod, "is_ampere", lambda: cuda and cap == 80)
    monkeypatch.setattr(
        mhc_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: cuda,
            is_device_capability_family=lambda f: f == cap // 10 * 10,
        ),
    )
    assert mhc_mod._uses_mma(streams, hidden) is expected


@pytest.mark.parametrize(
    ("cap", "cuda", "num_sms", "hidden", "expected_slice"),
    [
        # High-SM SM12x GPUs use 128-col slices paired with 2D row-tile grids.
        (120, True, 188, 5120, 128),
        (120, True, 156, 5120, 128),
        (120, True, 170, 5120, 128),
        (121, True, 188, 5120, 128),
        (120, True, 188, 4096, 128),
        (120, True, 188, 7168, 128),
        (120, True, 156, 7168, 128),
        (120, True, 84, 5120, 128),
        # SM80 A100 (108 SMs) and non-CUDA keep 128-col slice.
        (80, True, 108, 5120, 128),
        (120, False, 188, 5120, 128),
    ],
)
def test_mma_slice_selection_and_geometry(
    monkeypatch, cap, cuda, num_sms, hidden, expected_slice
):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    mhc_mod._sm_count.cache_clear()
    monkeypatch.setattr(
        mhc_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: cuda,
            is_device_capability_family=lambda f: f == cap // 10 * 10,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=0: SimpleNamespace(multi_processor_count=num_sms),
    )
    try:
        slice_cols = mhc_mod._mma_slice(0, hidden)
        assert slice_cols == expected_slice
        kern = mhc_mod.CoefficientsMma(hidden, True, slice_cols=slice_cols)
        assert kern.ctas == hidden // expected_slice
        assert kern.row_words % 32 == 4
        assert (mhc_mod.ROW_GROUP * kern.row_words) % 32 == 0
        assert kern.weight_tile_words % 32 == 0
        assert (8 * kern.word_cols) % 32 == 0
        assert kern.scratch_words >= (
            mhc_mod.COEF_WARPS * mhc_mod.ROW_GROUP * mhc_mod.STATS
        )
        assert kern.scratch_words >= mhc_mod.COEF_WARPS * kern.weight_tile_words
    finally:
        mhc_mod._sm_count.cache_clear()


@pytest.mark.parametrize(
    ("cap", "num_sms", "expected_slice", "expected_ctas"),
    [(120, 188, 128, 40), (80, 108, 128, 40)],
)
def test_prepare_and_mhc_coefficients_slice_plumbing(
    monkeypatch, cap, num_sms, expected_slice, expected_ctas
):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    mhc_mod._sm_count.cache_clear()
    monkeypatch.setattr(mhc_mod, "is_ampere", lambda: cap == 80)
    monkeypatch.setattr(
        mhc_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: f == cap // 10 * 10,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=0: SimpleNamespace(multi_processor_count=num_sms),
    )
    compiled_mma: list[tuple[int, int, bool, int]] = []
    compiled_stats: list[int] = []
    launched_m_tiles: list[int] = []
    launched_partials: list[tuple[int, ...]] = []
    orig_empty = torch.empty

    def spy_empty(*shape, **kwargs):
        dims = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        if len(dims) == 4 and dims[2] == mhc_mod.ROW_GROUP and dims[3] == mhc_mod.STATS:
            launched_partials.append(tuple(int(d) for d in dims))
        return orig_empty(*shape, **kwargs)

    def fake_mma_kernel(dev, hidden, has_post, slice_cols=mhc_mod.MMA_SLICE):
        compiled_mma.append((dev, hidden, has_post, slice_cols))

        def _launch(*args):
            launched_m_tiles.append(int(args[13]))

        return _launch

    def fake_stats_kernel(dev):
        compiled_stats.append(dev)
        return lambda *args: None

    monkeypatch.setattr(mhc_mod, "_counters", lambda dev: torch.zeros(16))
    monkeypatch.setattr(mhc_mod, "_select_first_stream", lambda dev: torch.zeros(4))
    monkeypatch.setattr(mhc_mod, "_post_collapse_kernel", lambda *a, **k: None)
    monkeypatch.setattr(mhc_mod, "_coefficients_kernel", lambda *a: lambda *b: None)
    monkeypatch.setattr(mhc_mod, "_coefficients_mma_kernel", fake_mma_kernel)
    monkeypatch.setattr(mhc_mod, "_stats_finish_kernel", fake_stats_kernel)
    monkeypatch.setattr(mhc_mod, "current_cu_stream", lambda: 0)
    monkeypatch.setattr(torch, "empty", spy_empty)

    try:
        hidden = 5120
        mhc_mod.prepare(0, hidden)
        assert compiled_mma == [
            (0, hidden, True, expected_slice),
            (0, hidden, False, expected_slice),
        ]
        assert compiled_stats == ([0] if cap == 120 else [])

        compiled_mma.clear()
        fn = torch.zeros(24, 4 * hidden, dtype=torch.float32)
        for rows in (48, 192, 256):
            residual = torch.zeros(rows, 4, hidden, dtype=torch.bfloat16)
            mhc_mod.mhc_coefficients(
                None,
                residual,
                None,
                None,
                fn,
                torch.ones(3),
                torch.zeros(24),
                1e-20,
                1e-6,
                1e-6,
                2.0,
                20,
            )
        assert compiled_mma == [
            (None, hidden, False, expected_slice),
            (None, hidden, False, expected_slice),
            (None, hidden, False, expected_slice),
        ]
        assert launched_m_tiles == ([3, 4, 8] if cap == 120 else [1, 1, 1])
        assert launched_partials == [
            (3, expected_ctas, 16, 25),
            (12, expected_ctas, 16, 25),
            (16, expected_ctas, 16, 25),
        ]
    finally:
        mhc_mod._sm_count.cache_clear()


@pytest.mark.parametrize(
    ("cap", "cuda", "num_sms", "slice_cols", "groups", "expected_m_tiles"),
    [
        # RTX PRO 6000 (188 SMs, 40 k-CTAs at slice=128): 4 tiles <=12 groups, 8 above.
        (120, True, 188, 128, 1, 1),
        (120, True, 188, 128, 3, 3),
        (120, True, 188, 128, 8, 4),
        (120, True, 188, 128, 12, 4),
        (120, True, 188, 128, 16, 8),
        # RTX PRO 6000D (156 SMs, 40 k-CTAs -> 2*156//40=7 -> trimmed to 6 tiles).
        (120, True, 156, 128, 16, 6),
        # Explicit 64-col slice stays capped at 4 tiles (<= 2 CTAs/SM).
        (120, True, 188, 64, 1, 1),
        (120, True, 188, 64, 2, 2),
        (120, True, 188, 64, 3, 3),
        (120, True, 188, 64, 4, 4),
        (120, True, 188, 64, 6, 3),
        (120, True, 188, 64, 8, 4),
        (120, True, 188, 64, 12, 4),
        (120, True, 188, 64, 16, 4),
        (120, True, 156, 64, 16, 3),
        (120, True, 170, 64, 16, 4),
        # Smaller SM12x (84 SMs, 40 k-CTAs -> target 4 tiles = 160 CTAs).
        (120, True, 84, 128, 8, 4),
        # SM80 A100 and non-CUDA always keep m_tiles=1.
        (80, True, 108, 128, 16, 1),
        (120, False, 188, 64, 16, 1),
    ],
)
def test_mma_m_tiles_selection_and_partition(
    monkeypatch, cap, cuda, num_sms, slice_cols, groups, expected_m_tiles
):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    mhc_mod._sm_count.cache_clear()
    monkeypatch.setattr(
        mhc_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: cuda,
            is_device_capability_family=lambda f: f == cap // 10 * 10,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=0: SimpleNamespace(multi_processor_count=num_sms),
    )
    try:
        m_tiles = mhc_mod._mma_m_tiles(0, 5120, slice_cols, groups)
        assert m_tiles == expected_m_tiles
        covered: list[int] = []
        for tile in range(m_tiles):
            g_start = (tile * groups) // m_tiles
            g_end = ((tile + 1) * groups) // m_tiles
            assert g_end > g_start
            covered.extend(range(g_start, g_end))
        assert covered == list(range(groups))
    finally:
        mhc_mod._sm_count.cache_clear()


@pytest.mark.parametrize("slice_cols", [64, 128])
def test_stage_group_128bit_smem_mapping(monkeypatch, slice_cols):
    """128-bit staging writes the exact same `sValues` word indices as the
    original 64-bit staging for every thread, row, stream, and column."""
    mhc_mod = _load_ampere_mhc(monkeypatch)
    hidden = 5120
    kern = mhc_mod.CoefficientsMma(hidden, False, slice_cols=slice_cols)
    ref_map: dict[int, tuple[int, int, int]] = {}
    for tid in range(mhc_mod.COEF_THREADS):
        local = tid // mhc_mod.MMA_ROW_THREADS
        for q in range(kern.quads):
            quad = tid % mhc_mod.MMA_ROW_THREADS + q * mhc_mod.MMA_ROW_THREADS
            for j in range(mhc_mod.HC):
                for w in range(2):
                    idx = local * kern.row_words + j * (slice_cols // 2) + 2 * quad + w
                    ref_map[idx] = (local, j, 2 * quad + w)

    vec_map: dict[int, tuple[int, int, int]] = {}
    for tid in range(mhc_mod.COEF_THREADS):
        local = tid // mhc_mod.MMA_ROW_THREADS
        if slice_cols == 128:
            vec = tid % mhc_mod.MMA_ROW_THREADS
            streams = range(mhc_mod.HC)
        else:
            s_half = (tid // 8) % 2
            vec = tid % 8
            streams = range(s_half * 2, s_half * 2 + 2)
        for j in streams:
            for w in range(4):
                idx = local * kern.row_words + j * (slice_cols // 2) + 4 * vec + w
                assert idx not in vec_map
                vec_map[idx] = (local, j, 4 * vec + w)
    assert vec_map == ref_map


def test_post_collapse_multi_vec_geometry(monkeypatch):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    k1 = mhc_mod.PostCollapse(5120, True, False, vecs_per_thread=1)
    k2 = mhc_mod.PostCollapse(5120, True, False, vecs_per_thread=2)
    assert (k1.threads, k1.warps) == (640, 20)
    assert (k2.threads, k2.warps) == (320, 10)
    assert mhc_mod.supports_post_collapse(5120, 4) is True
    assert mhc_mod.supports_post_collapse(5120, 2) is False


@pytest.mark.parametrize("slice_cols", [64, 128])
def test_coalesced_weight_swizzle_matches_mma_fragments_bank_free(
    monkeypatch, slice_cols
):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    hidden = 5120
    kern = mhc_mod.CoefficientsMma(hidden, True, slice_cols=slice_cols)
    g_rng = torch.Generator().manual_seed(slice_cols)
    fn = torch.randn(24, 4 * hidden, generator=g_rng, dtype=torch.float32) * 0.02
    hi_ref = fn.bfloat16().view(torch.uint16)
    lo_ref = (fn - fn.bfloat16().float()).bfloat16().view(torch.uint16)

    def pack_pair(arr_u16: torch.Tensor, row: int, col0: int) -> int:
        lo_h = int(arr_u16[row, col0].item())
        hi_h = int(arr_u16[row, col0 + 1].item())
        return lo_h | (hi_h << 16)

    # Check every warp of CTA 1 across all three N-tiles.
    cta = 1
    lo_offset = 8 * kern.word_cols
    smem = [0] * (mhc_mod.COEF_WARPS * kern.weight_tile_words)
    for warp in range(mhc_mod.COEF_WARPS):
        stream = warp // 2
        half = warp % 2
        warp_base = warp * kern.weight_tile_words
        k_origin = stream * hidden + cta * slice_cols + half * kern.warp_k
        for nt in range(mhc_mod.MMA_N_TILES):
            # Coalesced v4.f32 writes into swizzled SMEM.
            for p in range(kern.loads_per_nt):
                for e in range(2):
                    banks: set[int] = set()
                    for lane in range(32):
                        r_sub = lane // kern.quads_per_row
                        c_quad = lane % kern.quads_per_row
                        row = p * kern.rows_per_load + r_sub
                        mix = nt * 8 + row
                        col0 = k_origin + 4 * c_quad + 2 * e
                        slot = row * kern.word_cols + mhc_mod._weight_swizzle_col(
                            row, 2 * c_quad + e, kern.word_cols
                        )
                        banks.add((warp_base + slot) % 32)
                        smem[warp_base + slot] = pack_pair(hi_ref, mix, col0)
                        smem[warp_base + lo_offset + slot] = pack_pair(
                            lo_ref, mix, col0
                        )
                    assert len(banks) == 32
            # MMA B-fragment reads from swizzled SMEM.
            for kt in range(kern.k_tiles):
                for w in range(2):
                    banks = set()
                    for lane in range(32):
                        g = lane // 4
                        t = lane % 4
                        slot = g * kern.word_cols + mhc_mod._weight_swizzle_col(
                            g, kt * 8 + w * 4 + t, kern.word_cols
                        )
                        banks.add((warp_base + slot) % 32)
                        mix = nt * 8 + g
                        col0 = k_origin + kt * 16 + w * 8 + 2 * t
                        assert smem[warp_base + slot] == pack_pair(hi_ref, mix, col0)
                        assert smem[warp_base + lo_offset + slot] == pack_pair(
                            lo_ref, mix, col0
                        )
                    assert len(banks) == 32


@pytest.mark.parametrize("ctas", [1, 3, 7, 8, 9, 15, 16, 32, 40, 64, 80, 112])
def test_sum_strided_partials_exact_cta_order_and_batching(monkeypatch, ctas):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    g = torch.Generator().manual_seed(ctas)
    vals = torch.randn(ctas, dtype=torch.float32, generator=g)
    stride = mhc_mod.ROW_GROUP * mhc_mod.STATS * 4
    base_addr = 4096
    seen_batches: list[tuple[int, int]] = []

    def fake_strided(address: int, step: int, count: int) -> list[torch.Tensor]:
        assert step == stride
        start = (address - base_addr) // stride
        seen_batches.append((start, count))
        return [vals[start + i] for i in range(count)]

    monkeypatch.setattr(mhc_mod, "load_f32_shared_by_ctas_strided", fake_strided)
    got = mhc_mod._sum_strided_partials(base_addr, ctas, stride)

    # Exact sequential CTA-order FP32 summation.
    want = vals[0]
    for i in range(1, ctas):
        want = want + vals[i]
    assert torch.equal(got, want)
    assert sum(count for _, count in seen_batches) == ctas
    assert all(1 <= count <= mhc_mod.PARTIAL_LOAD_BATCH for _, count in seen_batches)
    assert [start for start, _ in seen_batches] == list(
        range(0, ctas, mhc_mod.PARTIAL_LOAD_BATCH)
    )


@pytest.mark.parametrize("rows", [1, 6, 16, 17, 24, 40, 48])
@pytest.mark.parametrize("slice_cols", [64, 128])
def test_mhc_coefficients_slice_and_sinkhorn_rcp_parity(rows, slice_cols):
    hidden = 5120
    g = torch.Generator().manual_seed(rows * 17 + slice_cols)
    streams = (torch.randn(rows, 4, hidden, generator=g) * 2).bfloat16()
    fn = torch.randn(24, 4 * hidden, generator=g, dtype=torch.float32) * 0.02
    scale = torch.rand(3, generator=g, dtype=torch.float32) + 0.5
    base = torch.randn(24, generator=g, dtype=torch.float32) * 0.5
    hi = fn.bfloat16().float()
    lo = (fn - hi).bfloat16().float()
    terms = hi + lo

    want_post, want_comb, want_pre = reference.mhc_coefficients(
        None, streams, None, None, terms, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20
    )

    # Simulate CTA-sliced two-BF16 accumulation, CTA-order partial sum, and NR rcp.
    ctas = hidden // slice_cols
    x_s = streams.float().view(rows, 4, ctas, slice_cols)
    hi_s = hi.view(24, 4, ctas, slice_cols)
    lo_s = lo.view(24, 4, ctas, slice_cols)
    partials = torch.einsum("msck,nsck->cmn", x_s, hi_s) + torch.einsum(
        "msck,nsck->cmn", x_s, lo_s
    )
    sq_partials = x_s.square().sum(dim=(1, 3)).transpose(0, 1)  # [ctas, rows]
    mixes = partials[0].clone()
    sq = sq_partials[0].clone()
    for c in range(1, ctas):
        mixes = mixes + partials[c]
        sq = sq + sq_partials[c]

    inv_rms = torch.rsqrt(sq / (4 * hidden) + 1e-20).unsqueeze(-1)
    pre_got = torch.sigmoid(mixes[:, :4] * inv_rms * scale[0] + base[:4]) + 1e-6
    post_got = torch.sigmoid(mixes[:, 4:8] * inv_rms * scale[1] + base[4:8]) * 2.0

    def rcp_1ulp(v: torch.Tensor) -> torch.Tensor:
        return torch.nextafter(1.0 / v, torch.full_like(v, float("inf")))

    cm = (mixes[:, 8:] * inv_rms * scale[2] + base[8:]).view(rows, 4, 4)
    cm = torch.exp(cm - cm.max(dim=-1, keepdim=True).values)
    cm = cm * rcp_1ulp(cm.sum(dim=-1, keepdim=True)) + 1e-6
    cm = cm * rcp_1ulp(cm.sum(dim=-2, keepdim=True) + 1e-6)
    for _ in range(19):
        cm = cm * rcp_1ulp(cm.sum(dim=-1, keepdim=True) + 1e-6)
        cm = cm * rcp_1ulp(cm.sum(dim=-2, keepdim=True) + 1e-6)

    for got, want in ((post_got, want_post), (cm, want_comb), (pre_got, want_pre)):
        torch.testing.assert_close(got, want, rtol=0, atol=4e-6)


@pytest.mark.parametrize("with_stream", [False, True])
@pytest.mark.parametrize("async_post_first", [True, False])
def test_mhc_post_pre_single_stream_skips_recompute(
    monkeypatch, with_stream, async_post_first
):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    monkeypatch.setenv(
        "VLLM_DSV41_MHC_ASYNC_POST_FIRST", "1" if async_post_first else "0"
    )
    rows, hidden = 7, 128
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    residual = torch.randn(rows, 4, hidden, dtype=torch.bfloat16)
    out_streams = torch.randn(rows, 4, hidden, dtype=torch.bfloat16)
    order: list[tuple[str, bool, bool]] = []

    def fake_collapse(*args):
        order.append(("collapse", args[0] is not None, args[1] is residual))
        return out_streams, torch.empty_like(x), torch.empty(0, hidden)

    def fake_coefs(*args, stream=None, **_kwargs):
        order.append(("coefficients", args[0] is not None, args[1] is out_streams))
        return (torch.zeros(rows, 4), torch.zeros(rows, 4, 4), torch.zeros(rows, 4))

    monkeypatch.setattr(mhc_mod, "mhc_post_collapse", fake_collapse)
    monkeypatch.setattr(mhc_mod, "mhc_coefficients", fake_coefs)
    mhc_mod.mhc_post_pre(
        x,
        residual,
        torch.rand(rows, 4, 1),
        torch.softmax(torch.randn(rows, 4, 4), dim=-1),
        torch.randn(24, 4 * hidden),
        torch.ones(3),
        torch.zeros(24),
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        torch.rand(rows, 4),
        torch.ones(hidden, dtype=torch.bfloat16),
        1e-20,
        stream=SimpleNamespace() if with_stream else None,
    )
    expected = (
        [("coefficients", True, False), ("collapse", True, True)]
        if (with_stream and not async_post_first)
        else [("collapse", True, True), ("coefficients", False, True)]
    )
    assert order == expected


@pytest.mark.parametrize("rows", [1, 3, 7, 15, 16, 17, 31, 48])
@pytest.mark.parametrize("hidden", [4096, 5120])
def test_mhc_fused_stream_tree_sum_and_two_bf16_math(monkeypatch, rows, hidden):
    mhc_mod = _load_ampere_mhc(monkeypatch)
    g = torch.Generator().manual_seed(rows * 31 + hidden)
    x = torch.randn(rows, hidden, generator=g).bfloat16()
    residual = (torch.randn(rows, 4, hidden, generator=g) * 2).bfloat16()
    post = torch.rand(rows, 4, generator=g) * 2
    comb = torch.softmax(torch.randn(rows, 4, 4, generator=g), dim=-1)
    pre = torch.rand(rows, 4, generator=g) + 1e-6
    weight = (torch.rand(hidden, generator=g) + 0.5).bfloat16()

    ref_streams, ref_in, ref_aux = reference.mhc_post_collapse(
        x, residual, post, comb, pre, weight, 1e-20, write_aux=True
    )
    collapsed = torch.zeros(rows, hidden, dtype=torch.float32)
    means = torch.zeros(rows, hidden, dtype=torch.float32)
    streams = torch.empty_like(residual)
    for j in range(4):
        acc = post[:, j : j + 1] * x.float()
        for k in range(4):
            acc = acc + comb[:, k, j : j + 1] * residual[:, k].float()
        rj = acc.bfloat16()
        streams[:, j] = rj
        means = means + rj.float()
        collapsed = collapsed + pre[:, j : j + 1] * rj.float()
    # Fused per-stream loop matches unfused FP32 bit-for-bit and FP64 within 1 BF16 ulp.
    torch.testing.assert_close(
        streams.float(), ref_streams.float(), rtol=2**-7, atol=1e-4
    )
    assert torch.equal((means * 0.25).bfloat16(), streams.double().mean(1).bfloat16())
    torch.testing.assert_close(
        (means * 0.25).bfloat16().float(), ref_aux.float(), rtol=2**-7, atol=1e-3
    )
    collapsed_bf16 = collapsed.bfloat16().float()
    warps = hidden // (8 * 32)
    warp_sums = collapsed_bf16.square().view(rows, warps, -1).sum(dim=-1)
    tree_total = mhc_mod._tree_sum([warp_sums[:, i] for i in range(warps)])
    got_in = (
        collapsed_bf16
        * torch.rsqrt(tree_total / hidden + 1e-20).unsqueeze(-1)
        * weight.float()
    ).bfloat16()
    torch.testing.assert_close(got_in.float(), ref_in.float(), rtol=2**-7, atol=2e-3)

    fn = torch.randn(24, 4 * hidden, generator=g) * 0.02
    hi = fn.bfloat16().float()
    lo = (fn - hi).bfloat16().float()
    flat = streams.reshape(rows, 4 * hidden).float()
    torch.testing.assert_close(
        flat @ hi.T + flat @ lo.T,
        (flat.double() @ (hi + lo).double().T).float(),
        rtol=1e-4,
        atol=1e-4,
    )


@dataclass
class _FakeInnerWeight:
    values: torch.Tensor
    scales: torch.Tensor


@dataclass
class _FakePackedWeight:
    weight: _FakeInnerWeight
    in_features: int
    padded_in_features: int
    out_features: int


def test_b12x_padded_k_weight_eliminates_pad_copy_and_warmup(monkeypatch):
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    k_real, k_pad, n_out = 288, 384, 64
    mm_calls: list[tuple[torch.Tensor, _FakePackedWeight]] = []
    pad_count = 0

    def fake_mm(x, packed, bias=None, expected_m=1, stream=None, out_dtype=None):
        nonlocal pad_count
        if x.shape[-1] < packed.padded_in_features:
            pad_count += 1
            padded = x.new_zeros((x.shape[0], packed.padded_in_features))
            padded[:, : x.shape[-1]] = x
            x = padded
        mm_calls.append((x, packed))
        return x @ packed.weight.values.to(x.dtype).T

    def fake_pack(weight, scale):
        padded_w = torch.zeros((n_out, k_pad), dtype=torch.bfloat16)
        padded_w[:, :k_real] = weight.to(torch.bfloat16)
        return _FakePackedWeight(
            _FakeInnerWeight(padded_w, scale.clone()), k_real, k_pad, n_out
        )

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: SimpleNamespace(mm=fake_mm, pack_weight=fake_pack),
    )
    monkeypatch.setattr(
        b12x_mod, "current_stream", lambda: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(b12x_mod, "is_weights_pre_processed", lambda: False)

    layer = nn.Module()
    layer.register_parameter(
        "weight",
        nn.Parameter(
            torch.randint(1, 5, (n_out, k_real), dtype=torch.uint8).view(
                torch.float8_e4m3fn
            ),
            requires_grad=False,
        ),
    )
    layer.register_parameter(
        "weight_scale",
        nn.Parameter(
            torch.ones((n_out, k_real // 32), dtype=torch.uint8), requires_grad=False
        ),
    )
    kernel = object.__new__(b12x_mod.B12xMxfp8LinearKernel)
    kernel.process_weights_after_loading(layer)

    packed, padded_view = (
        layer.b12x_mxfp8_packed_weight,
        layer.b12x_mxfp8_padded_k_weight,
    )
    assert padded_view is not None and padded_view.in_features == k_pad
    assert padded_view.weight.values.data_ptr() == packed.weight.values.data_ptr()

    x_real = torch.randn(48, k_real, dtype=torch.bfloat16)
    x_padded = torch.zeros(48, k_pad, dtype=torch.bfloat16)
    x_padded[:, :k_real] = x_real
    out_padded = b12x_mod._apply_b12x_mxfp8_packed_linear(layer, x_padded, None)
    assert pad_count == 0 and mm_calls[-1][1] is padded_view
    assert torch.equal(
        out_padded, b12x_mod._apply_b12x_mxfp8_packed_linear(layer, x_real, None)
    )
    assert pad_count == 1

    mm_calls.clear()
    kernel.get_b12x_warmup_unit(layer, (48,), torch.bfloat16).compile()
    assert [w.in_features for _, w in mm_calls] == [k_real, k_pad]


def test_decode_gemv_gated_mlp_and_activation_padding(monkeypatch):
    import vllm.model_executor.kernels.linear.decode_gemv as dg
    import vllm.model_executor.layers.activation as act_mod

    k_in, d, k_pad, n_out = 64, 288, 384, 128
    gate_up_layer, down_layer = nn.Module(), nn.Module()
    w_gu = torch.randn(2 * d, k_in, dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(n_out, d, dtype=torch.bfloat16) * 0.05
    seen_down_widths: list[int] = []
    seen_gemv: list[str] = []

    def fake_silu(x, limit, alpha=1.0, beta=0.0, *, padded_width=0):
        half = x.shape[-1] // 2
        g = torch.clamp(x[..., :half].float(), max=limit)
        u = torch.clamp(x[..., half:].float(), min=-limit, max=limit)
        val = ((g * torch.sigmoid(alpha * g)).bfloat16().float() * (u + beta)).to(
            x.dtype
        )
        out = x.new_empty((*x.shape[:-1], max(half, padded_width)))
        out[..., :half] = val
        if out.shape[-1] > half:
            out[..., half:].zero_()
        return out

    def dn_fallback(layer, x, bias):
        seen_down_widths.append(x.shape[-1])
        assert x.shape[-1] == k_pad and torch.count_nonzero(x[:, d:]) == 0
        return x[:, :d] @ w_dn.T

    def fake_fp8_gemv(x, blocks, scales, **kwargs):
        gated = kwargs.get("gated")
        seen_gemv.append("gate_up" if gated is not None else "down")
        if gated is not None:
            return fake_silu(x @ w_gu.T, gated.limit, gated.alpha, gated.beta)
        return x @ w_dn.T

    policy = dg.DecodeGemvPolicy(max_rows=24)
    dg._register_decode_gemv(
        gate_up_layer,
        torch.zeros(2 * d // 32, k_in // 32, 32, 32, dtype=torch.uint8),
        torch.zeros(2 * d // 32, k_in // 32, dtype=torch.int32),
        policy,
        lambda layer, x, bias: x @ w_gu.T,
    ).pairs = True
    dg._register_decode_gemv(
        down_layer,
        torch.zeros(n_out // 32, d // 32, 32, 32, dtype=torch.uint8),
        torch.zeros(n_out // 32, d // 32, dtype=torch.int32),
        policy,
        dn_fallback,
    )
    monkeypatch.setattr(act_mod, "silu_and_mul_with_clamp", fake_silu)
    fake_gemv_mod = types.ModuleType(
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv"
    )
    for k, v in (
        ("GROUP", 32),
        ("TILE_ROWS", 32),
        ("GemvConfig", tuple),
        ("fp8_gemv", fake_fp8_gemv),
        (
            "GatedSilu",
            lambda lim, a=1.0, b=0.0: SimpleNamespace(limit=lim, alpha=a, beta=b),
        ),
    ):
        setattr(fake_gemv_mod, k, v)
    monkeypatch.setitem(sys.modules, fake_gemv_mod.__name__, fake_gemv_mod)

    x_s = torch.randn(16, k_in, dtype=torch.bfloat16)
    assert torch.equal(
        dg.apply_gated_silu_mlp(gate_up_layer, down_layer, x_s, 7.0, 1.0, 0.0, k_pad),
        fake_silu(x_s @ w_gu.T, 7.0) @ w_dn.T,
    )
    assert seen_gemv == ["gate_up", "down"]

    x_m = torch.randn(48, k_in, dtype=torch.bfloat16)
    assert torch.equal(
        dg.apply_gated_silu_mlp(gate_up_layer, down_layer, x_m, 7.0, 1.0, 0.0, k_pad),
        fake_silu(x_m @ w_gu.T, 7.0) @ w_dn.T,
    )
    assert seen_down_widths == [k_pad]
    assert dg._decode_gemv_gated_mlp_fake(
        x_m,
        gate_up_layer.decode_gemv.index,
        down_layer.decode_gemv.index,
        7.0,
        1.0,
        0.0,
        k_pad,
    ).shape == (48, n_out)
    assert act_mod._silu_and_mul_clamp_padded_fake(
        torch.empty(48, 2 * d, dtype=torch.bfloat16), 7.0, 1.0, 0.0, k_pad
    ).shape == (48, k_pad)


def test_deepseek_v4_mlp_wires_fused_and_quantized_padded_k(monkeypatch):
    import vllm.models.deepseek_v4.nvidia.model as dsv4_mod
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    mlp = object.__new__(dsv4_mod.DeepseekV4MLP)
    nn.Module.__init__(mlp)
    act = object.__new__(SiluAndMulWithClamp)
    nn.Module.__init__(act)
    act.swiglu_limit, act.alpha, act.beta = 7.0, 1.0, 0.0
    mlp.act_fn = act
    mlp.gate_up_proj = nn.Module()
    down = object.__new__(RowParallelLinear)
    nn.Module.__init__(down)
    down.input_is_parallel = True
    down.bias = None
    down.reduce_results = False
    down.tp_size = 8
    down.b12x_mxfp8_padded_k_weight = SimpleNamespace(in_features=384)
    down.decode_gemv = SimpleNamespace(index=0)
    mlp.down_proj = down
    monkeypatch.setattr(dsv4_mod, "pair_gate_up", lambda layer: True)
    mlp.process_weights_after_loading()
    assert mlp._down_proj_padded_k == 384 and mlp._fused_gated_mlp is True

    calls: list[tuple[str, int]] = []

    def fake_fused(gu, dn, x, lim, a, b, padded_width):
        calls.append(("fused", padded_width))
        return torch.zeros(x.shape[0], 64)

    monkeypatch.setattr(dsv4_mod, "apply_gated_silu_mlp", fake_fused)
    out = mlp(torch.zeros(48, 64, dtype=torch.bfloat16))
    assert calls == [("fused", 384)] and out.shape == (48, 64)

    def fake_down(x):
        calls.append(("down", x.shape[-1]))
        return x, None

    monkeypatch.setattr(
        mlp.gate_up_proj,
        "forward",
        lambda x: (torch.zeros(48, 576, dtype=torch.bfloat16), None),
    )
    monkeypatch.setattr(mlp.down_proj, "forward", fake_down)
    monkeypatch.setattr(
        dsv4_mod,
        "silu_and_mul_with_clamp",
        lambda x, lim, a, b, *, padded_width=0: torch.zeros(
            x.shape[0], padded_width, dtype=x.dtype
        ),
    )
    qa = QuantizedActivation(
        data=torch.zeros(48, 64, dtype=torch.float8_e4m3fn),
        scale=torch.ones(48, 2, dtype=torch.uint8),
        quant_key=kMxfp8Dynamic,
        orig_dtype=torch.bfloat16,
        orig_shape=(48, 64),
    )
    mlp(qa)
    assert calls[-1] == ("down", 384)


def test_inv_rope_token_major_sparse_tail_zero_and_dspark_expand(monkeypatch):
    inv_mod = importlib.import_module(
        "vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant"
    )
    from vllm.models.deepseek_v41.nvidia import dspark
    from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferSM120Attention,
    )

    t, g, hpg, hd = 16, 2, 4, 512
    o = torch.randn(t, g * hpg, hd, dtype=torch.bfloat16)
    pos, cache = torch.arange(t, dtype=torch.int64), torch.zeros(32, 64)
    out_gm, _ = inv_mod._fused_inv_rope_fp8_quant_kernel_fake(
        o,
        pos,
        cache,
        hpg,
        128,
        4,
        448,
        32,
        False,
        448.0,
        t,
        t,
        g,
        hpg * hd,
        0,
        False,
        True,
    )
    out_tm, _ = inv_mod._fused_inv_rope_fp8_quant_kernel_fake(
        o,
        pos,
        cache,
        hpg,
        128,
        4,
        448,
        32,
        False,
        448.0,
        t,
        t,
        g,
        hpg * hd,
        0,
        False,
        False,
    )
    assert not out_gm.transpose(0, 1).is_contiguous()
    assert out_tm.transpose(0, 1).is_contiguous()
    assert out_tm.stride(0) == hpg * hd and out_tm.stride(1) == g * hpg * hd

    attn = object.__new__(DeepseekV4FlashInferSM120Attention)
    attn.kv_cache_torch_dtype = torch.bfloat16
    q = torch.randn(17, 16, 576, dtype=torch.bfloat16)
    orig_new_zeros, zeros_called = torch.Tensor.new_zeros, False

    def spy_new_zeros(self, *args, **kwargs):
        nonlocal zeros_called
        zeros_called = True
        return orig_new_zeros(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_zeros", spy_new_zeros)
    got = attn._prepare_query(q, torch.empty(17, 64, 512, dtype=torch.bfloat16))
    assert not zeros_called and got.is_contiguous() and got.shape == (17, 64, 576)
    assert torch.equal(got[:, :16, :], q) and torch.count_nonzero(got[:, 16:, :]) == 0

    src = inspect.getsource(dspark.DSparkDeepseekV4Model.forward)
    assert "hc_expand(" in src and ".repeat(1, self.hc_mult, 1)" not in src


def test_mhc_d10a_side_cap_defer_and_max_rows_512(monkeypatch):
    """D10A + mHC-1024: verify MAX_ROWS=1024, side-stream m_tiles capping,
    deferred Attn->FFN coefficients callback with wait_event, and mhc_pre
    post-first launch ordering."""
    mhc_mod = _load_ampere_mhc(monkeypatch)
    assert mhc_mod.MAX_ROWS == 1024
    assert mhc_mod.MAX_ROW_GROUPS == 64

    mhc_mod._sm_count.cache_clear()
    monkeypatch.setattr(mhc_mod, "is_ampere", lambda: False)
    monkeypatch.setattr(
        mhc_mod,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: f == 120,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=0: SimpleNamespace(multi_processor_count=188),
    )
    launched_m_tiles: list[int] = []
    waited_events: list[object] = []

    class _FakeSideStream:
        cuda_stream = 1234

        def wait_stream(self, _other: object) -> None:
            waited_events.append("wait_stream")

        def wait_event(self, ev: object) -> None:
            waited_events.append(ev)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)
    monkeypatch.setattr(mhc_mod, "_counters", lambda dev: torch.zeros(64))
    monkeypatch.setattr(mhc_mod, "current_cu_stream", lambda: 0)
    monkeypatch.setattr(
        mhc_mod,
        "_coefficients_mma_kernel",
        lambda *a: (lambda *args: launched_m_tiles.append(int(args[13]))),
    )

    hidden = 5120
    fn = torch.zeros(24, 4 * hidden, dtype=torch.float32)
    scale = torch.ones(3)
    base = torch.zeros(24)
    side = _FakeSideStream()

    try:
        # Side-stream cap default=2 bounds m_tiles at M=384, 512, 768, 1024 (<= MAX_ROWS).
        monkeypatch.setenv("VLLM_DSV41_MHC_SIDE_MAX_M_TILES", "2")
        for rows in (384, 512, 768, 1024):
            res = torch.zeros(rows, 4, hidden, dtype=torch.bfloat16)
            mhc_mod.mhc_coefficients(
                None, res, None, None, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20,
                stream=side,  # type: ignore[arg-type]
            )
        assert launched_m_tiles == [2, 2, 2, 2]

        # Setting VLLM_DSV41_MHC_SIDE_MAX_M_TILES=0 disables the side-stream cap.
        launched_m_tiles.clear()
        monkeypatch.setenv("VLLM_DSV41_MHC_SIDE_MAX_M_TILES", "0")
        res512 = torch.zeros(512, 4, hidden, dtype=torch.bfloat16)
        mhc_mod.mhc_coefficients(
            None, res512, None, None, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20,
            stream=side,  # type: ignore[arg-type]
        )
        assert launched_m_tiles == [8]

        # Deferred mhc_post_pre records a one-shot callback and binds wait_event.
        launched_m_tiles.clear()
        waited_events.clear()
        monkeypatch.setenv("VLLM_DSV41_MHC_ASYNC_POST_FIRST", "1")
        monkeypatch.setenv("VLLM_DSV41_MHC_SIDE_MAX_M_TILES", "2")
        rows = 288
        out_streams = torch.zeros(rows, 4, hidden, dtype=torch.bfloat16)
        monkeypatch.setattr(
            mhc_mod,
            "mhc_post_collapse",
            lambda *a, **k: (
                out_streams,
                torch.zeros(rows, hidden, dtype=torch.bfloat16),
                torch.empty(0, hidden),
            ),
        )
        deferred: list[Any] = []
        streams, post, comb, layer_in, pre, _ = mhc_mod.mhc_post_pre(
            torch.zeros(rows, hidden, dtype=torch.bfloat16),
            torch.zeros(rows, 4, hidden, dtype=torch.bfloat16),
            torch.zeros(rows, 4, 1),
            torch.zeros(rows, 4, 4),
            fn,
            scale,
            base,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            torch.zeros(rows, 4),
            torch.ones(hidden, dtype=torch.bfloat16),
            1e-20,
            stream=side,  # type: ignore[arg-type]
            defer_coefficients_out=deferred,
        )
        assert streams is out_streams and post.shape == (rows, 4, 1)
        assert comb.shape == (rows, 4, 4) and pre.shape == (rows, 4)
        assert layer_in.shape == (rows, hidden)
        assert len(deferred) == 1 and launched_m_tiles == []

        marker_event = SimpleNamespace(name="ev_moe_entry")
        deferred[0](marker_event)
        deferred[0](marker_event)  # Idempotent on second call.
        assert launched_m_tiles == [2]
        assert waited_events == [marker_event]
    finally:
        mhc_mod._sm_count.cache_clear()
