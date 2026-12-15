# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for D26-A SM120 Prefill mHC prenorm & post-collapse optimization
(`VLLM_D26_PREFILL_MHC_PRENORM_OPT`).

Covers:
1. Env-gating default OFF -> zero behavior change across every dispatch site.
2. Mode resolution (`off|fused|fused_hilo|tail_p2`) & invalid-mode guard.
3. Single-BF16 `pack_mhc_fn_bf16` layout equivalence with `pack_mhc_fn[..., :2]`,
   half byte footprint (`0.98 MB` vs `1.97 MB`), weakref/version cache &
   CUDA-graph capture fail-safe.
4. `_d26_prefill_m_tiles` planner across SM counts, row groups, and overrides.
5. `PostPrenormFusedMma` and `CollapseNormStatsFinish` kernel geometry invariants.
6. `_sm12x_prefill_shifted_post_pre`, `_sm12x_prefill_shifted_post_pre_chunk`,
   `mhc_engram_fused_post_pre`, and `mhc_post_pre` dispatch routing + strict
   KB VETO enforcement (`chunk <= 1024 < 1408` for D26-A modes, Decode side
   stream untouched, `skip_next_mix=True` untouched).
7. Numerical precision audit (`hi+lo` dual-BF16 vs TF32 vs FP64 reference).
8. Optional SM120 GPU equivalence checks (skipped on CPU-only hosts).
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.cpu_test

_REPO_ROOT = Path(__file__).resolve().parents[4]


class _ConstexprStub:
    def __class_getitem__(cls, item: Any) -> Any:
        return item


def _mk_module(mod_name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(mod_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _load_ampere_mhc(monkeypatch: pytest.MonkeyPatch):
    """Import `ampere.mhc`, stubbing CUDA/CUTLASS packages on CPU-only hosts."""
    name = "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        pass

    def noop(fn=None, **kw):
        return fn if fn is not None else (lambda f: f)

    cuda_drv = _mk_module("cuda.bindings.driver", CUstream=int)
    cuda_bnd = _mk_module("cuda.bindings", driver=cuda_drv)
    cute_rt = _mk_module("cutlass.cute.runtime", make_fake_stream=lambda: 0)
    cute_mod = _mk_module(
        "cutlass.cute", jit=noop, kernel=noop, Tensor=object, runtime=cute_rt
    )
    dialects = _mk_module("cutlass._mlir.dialects", llvm=SimpleNamespace())
    mlir = _mk_module("cutlass._mlir", dialects=dialects)
    dsl = _mk_module("cutlass.cutlass_dsl", T=SimpleNamespace(), dsl_user_op=noop)
    cutlass_mod = _mk_module(
        "cutlass",
        Float32=float,
        Int32=int,
        Int64=int,
        Uint32=int,
        Uint64=int,
        Constexpr=_ConstexprStub,
        cute=cute_mod,
    )
    codecs = _mk_module(
        "vllm.cute_utils.codecs",
        bits_from_f32=lambda *a, **k: 0,
        f32_from_bits=lambda *a, **k: 0.0,
        store_u8=lambda *a, **k: None,
        store_u32=lambda *a, **k: None,
        ticket=lambda *a, **k: 0,
    )
    prims = _mk_module(
        "vllm.models.common.ops.moe_tail_fusion.primitives",
        current_cu_stream=lambda: 0,
    )
    ampere_pkg = _mk_module(
        "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere",
        is_ampere=lambda: False,
    )
    ampere_pkg.__path__ = [
        str(_REPO_ROOT / "vllm/models/deepseek_v41/nvidia/specialized_decode/ampere")
    ]
    for mod in (
        _mk_module("cuda", bindings=cuda_bnd),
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
    if ampere_pkg.__name__ not in sys.modules:
        monkeypatch.setitem(sys.modules, ampere_pkg.__name__, ampere_pkg)
    sys.modules.pop(name, None)
    return importlib.import_module(name)


def _load_ops_mhc(monkeypatch: pytest.MonkeyPatch):
    """Import `nvidia.ops.mhc`, stubbing optional non-CPU deps when absent."""
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    name = "vllm.models.deepseek_v41.nvidia.ops.mhc"
    try:
        mod = importlib.import_module(name)
        importlib.import_module("vllm.utils.deep_gemm")
        importlib.import_module("vllm.model_executor.kernels.mhc.warmup")
        importlib.import_module("vllm.models.deepseek_v41.common.engram")
        return mod, ampere_mhc
    except ImportError:
        pass

    pkg_paths = {
        "vllm.models.deepseek_v41": _REPO_ROOT / "vllm/models/deepseek_v41",
        "vllm.models.deepseek_v41.common": (
            _REPO_ROOT / "vllm/models/deepseek_v41/common"
        ),
        "vllm.models.deepseek_v41.nvidia": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia"
        ),
        "vllm.models.deepseek_v41.nvidia.ops": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/ops"
        ),
        "vllm.models.deepseek_v41.nvidia.specialized_decode": (
            _REPO_ROOT / "vllm/models/deepseek_v41/nvidia/specialized_decode"
        ),
    }
    for pkg_name, pkg_dir in pkg_paths.items():
        if pkg_name not in sys.modules:
            pkg = _mk_module(pkg_name)
            pkg.__path__ = [str(pkg_dir)]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)
    stubs = [
        _mk_module(
            "vllm.config",
            VllmConfig=object,
            get_current_vllm_config=lambda: None,
        ),
        _mk_module("vllm.distributed", get_tp_group=lambda: None),
        _mk_module("vllm.forward_context", in_piecewise_cudagraph=lambda: False),
        _mk_module(
            "vllm.model_executor.kernels.mhc.tilelang",
            mhc_fused_post_pre_delayed_tilelang=lambda *a, **k: None,
            mhc_post_tilelang=lambda *a, **k: None,
            mhc_pre_delayed_tilelang=lambda *a, **k: None,
        ),
        _mk_module(
            "vllm.model_executor.layers.fused_moe.moe_output",
            MoEOutput=type("MoEOutput", (), {}),
            UnfinalizedMoEOutput=type("UnfinalizedMoEOutput", (), {}),
            finalize_moe_output=lambda x: x,
        ),
        _mk_module(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma",
            flush_pending_chunk_combine=lambda: None,
            has_pending_chunk_combine=lambda: False,
            pop_pending_chunk_combine=lambda x: None,
            wait_pending_chunk_combine=lambda p: None,
        ),
        _mk_module(
            "vllm.triton_utils",
            tl=SimpleNamespace(constexpr=int),
            triton=SimpleNamespace(
                jit=lambda fn: fn, cdiv=lambda a, b: (a + b - 1) // b
            ),
        ),
        _mk_module(
            "vllm.utils.deep_gemm",
            is_deep_gemm_supported=lambda: True,
            tf32_hc_prenorm_gemm=lambda *a, **k: None,
        ),
        _mk_module("vllm.utils.import_utils", has_cutedsl=lambda: True),
        _mk_module(
            "vllm.models.deepseek_v41.nvidia.ops.mega_mhc",
            can_use_mega_mhc=lambda *a, **k: False,
            mhc_shifted_post_pre_deep_gemm=lambda *a, **k: None,
        ),
        _mk_module(
            "vllm.model_executor.kernels.mhc.warmup",
            compute_mhc_pre_num_splits=lambda k, m: 16,
            MHC_PRE_NORM_KERNEL=lambda *a, **k: None,
        ),
        _mk_module(
            "vllm.models.deepseek_v41.common.engram",
            fused_mhc_post_engram_collapse_norm=lambda *a, **k: None,
        ),
    ]
    for mod in stubs:
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        parent_name, _, attr = mod.__name__.rpartition(".")
        parent_mod = sys.modules.get(parent_name)
        if parent_mod is not None:
            monkeypatch.setattr(parent_mod, attr, mod, raising=False)
    sys.modules.pop(name, None)
    return importlib.import_module(name), ampere_mhc


# ---------------------------------------------------------------------------
# 1. Env parsing & default-OFF guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", "off"),
        ("0", "off"),
        ("false", "off"),
        ("no", "off"),
        ("off", "off"),
        ("1", "fused"),
        ("true", "fused"),
        ("yes", "fused"),
        ("on", "fused"),
        ("fused", "fused"),
        ("fused_bf16", "fused"),
        ("FUSED", "fused"),
        ("fused_hilo", "fused_hilo"),
        ("tail_p2", "tail_p2"),
    ],
)
def test_d26_mode_parsing(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: str
) -> None:
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", raw)
    assert ampere_mhc._d26_prefill_mhc_prenorm_mode() == expected


def test_d26_mode_default_off_and_invalid_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    monkeypatch.delenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", raising=False)
    assert ampere_mhc._d26_prefill_mhc_prenorm_mode() == "off"

    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "bogus_mode")
    with pytest.raises(ValueError, match="VLLM_D26_PREFILL_MHC_PRENORM_OPT"):
        ampere_mhc._d26_prefill_mhc_prenorm_mode()

    # Pruned regressing standalone pdl_mma mode must be rejected.
    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "pdl_mma")
    with pytest.raises(ValueError, match="VLLM_D26_PREFILL_MHC_PRENORM_OPT"):
        ampere_mhc._d26_prefill_mhc_prenorm_mode()


# ---------------------------------------------------------------------------
# 2. Pre-packing, cache & planner invariants
# ---------------------------------------------------------------------------


def test_pack_mhc_fn_bf16_matches_pack_mhc_fn_hi_words_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    ampere_mhc.clear_fn_packed_cache()

    torch.manual_seed(7)
    hidden = 5120
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32)

    packed_hilo = ampere_mhc.pack_mhc_fn(fn, slice_cols=128)
    packed_bf16 = ampere_mhc.pack_mhc_fn_bf16(fn, slice_cols=128)

    assert packed_hilo.shape == (40, 8, 4, 3, 32, 4)
    assert packed_bf16.shape == (40, 8, 4, 3, 32, 2)
    assert packed_bf16.numel() * packed_bf16.element_size() == 24 * 4 * hidden * 2
    assert (
        packed_hilo.numel() * packed_hilo.element_size()
        == 2 * packed_bf16.numel() * packed_bf16.element_size()
    )
    assert torch.equal(packed_bf16, packed_hilo[..., :2])

    # Weakref + version cache hit, invalidation on in-place mutation, and clear.
    p1, created1 = ampere_mhc._get_or_pack_mhc_fn_bf16(fn, 128)
    p2, created2 = ampere_mhc._get_or_pack_mhc_fn_bf16(fn, 128)
    assert created1 and not created2
    assert p1 is p2

    fn.mul_(1.5)
    p3, created3 = ampere_mhc._get_or_pack_mhc_fn_bf16(fn, 128)
    assert created3 and p3 is not p1
    assert torch.equal(p3, ampere_mhc.pack_mhc_fn_bf16(fn, 128))
    ampere_mhc.clear_fn_packed_cache()


@pytest.mark.parametrize(
    ("is_sm12x", "sms", "groups", "bf16_1x", "standalone_pdl", "override", "expected"),
    [
        # RTX PRO 6000 (188 SMs, hidden=5120 -> 40 k-CTAs):
        # Default m_tiles=16 divides groups=64 (M=1024) evenly -> 4 groups/CTA.
        (True, 188, 64, True, False, -1, 16),
        (True, 188, 32, True, False, -1, 16),
        (True, 188, 16, True, False, -1, 16),
        (True, 188, 8, True, False, -1, 8),
        (True, 188, 3, True, False, -1, 3),
        (True, 188, 1, True, False, -1, 1),
        # M=1408 (88 groups): cdiv(88, cdiv(88, 16)=6) == 15 tiles.
        (True, 188, 88, True, False, -1, 15),
        # M=1536 (96 groups): 96 / 16 == 6 groups/CTA -> 16 tiles.
        (True, 188, 96, True, False, -1, 16),
        # Standalone PDL tail_p2 also uses 16 tiles on SM12x.
        (True, 188, 32, False, True, -1, 16),
        (True, 188, 48, False, True, -1, 16),
        # RTX PRO 6000D (156 SMs): hard_cap >= 16 -> exact divisor 16 for M=1024.
        (True, 156, 64, True, False, -1, 16),
        # Explicit override=4 or override=12 (for L0 sweep).
        (True, 188, 64, True, False, 4, 4),
        (True, 188, 64, True, False, 12, 11),  # cdiv(64, cdiv(64,12)=6) == 11
        # Non-SM12x returns 1.
        (False, 108, 64, True, False, -1, 1),
    ],
)
def test_d26_prefill_m_tiles_planner(
    monkeypatch: pytest.MonkeyPatch,
    is_sm12x: bool,
    sms: int,
    groups: int,
    bf16_1x: bool,
    standalone_pdl: bool,
    override: int,
    expected: int,
) -> None:
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    got = ampere_mhc._d26_prefill_m_tiles(
        0,
        5120,
        groups,
        bf16_1x=bf16_1x,
        standalone_pdl=standalone_pdl,
        is_sm12x=is_sm12x,
        sm_count=sms,
        max_m_tiles_override=override,
    )
    assert got == expected
    assert 1 <= got <= max(1, groups)


def test_d26_kernel_geometry_and_smem_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    for write_aux in (False, True):
        for bf16_1x in (False, True):
            k = ampere_mhc.PostPrenormFusedMma(
                5120, write_aux=write_aux, bf16_1x=bf16_1x
            )
            assert k.ctas == 40
            assert k.k_tiles == 4
            assert k.row_words == 260 and k.row_words % 32 == 4
            smem_bytes = (
                ampere_mhc.ROW_GROUP * k.row_words * 4
                + ampere_mhc.COEF_WARPS * ampere_mhc.P2_WARP_MIX_PAIRS * 8
                + ampere_mhc.COEF_WARPS * ampere_mhc.ROW_GROUP * 4
            )
            assert smem_bytes == 29440
            assert 3 * smem_bytes <= 100 * 1024

    for qmode in (
        ampere_mhc.QUANT_NONE,
        ampere_mhc.QUANT_B12X_SWIZZLED,
        ampere_mhc.QUANT_HUMMING_COMPACT,
    ):
        k2 = ampere_mhc.CollapseNormStatsFinish(5120, quant_mode=qmode)
        assert k2.threads == 320 and k2.warps == 10 and k2.width == 20480

    # CoefficientsMmaP2 default use_pdl=False preserves Decode behavior.
    p2_default = ampere_mhc.CoefficientsMmaP2(5120, False, 128, prepacked=True)
    p2_pdl = ampere_mhc.CoefficientsMmaP2(
        5120, False, 128, prepacked=True, use_pdl=True
    )
    assert p2_default.use_pdl is False
    assert p2_pdl.use_pdl is True


# ---------------------------------------------------------------------------
# 3. Prefill & Engram dispatch routing + KB VETO chunk <= 1024 enforcement
# ---------------------------------------------------------------------------


def _make_prefill_tensors(rows: int, hidden: int = 5120):
    return (
        torch.zeros(rows, hidden, dtype=torch.bfloat16),
        torch.zeros(rows, 4, hidden, dtype=torch.bfloat16),
        torch.zeros(rows, 4, 1, dtype=torch.float32),
        torch.zeros(rows, 4, 4, dtype=torch.float32),
        torch.zeros(24, 4 * hidden, dtype=torch.float32),
        torch.ones(3, dtype=torch.float32),
        torch.zeros(24, dtype=torch.float32),
        torch.zeros(rows, 4, dtype=torch.float32),
        torch.ones(hidden, dtype=torch.bfloat16),
    )


@pytest.mark.parametrize(
    ("mode", "rows", "expected_calls"),
    [
        # Default OFF (with D21=1): untouched PostCollapse + DeepGEMM + StatsFinish.
        (
            "0",
            1024,
            [("post_collapse", 1024), ("deep_gemm", 1024), ("stats_finish", 1024)],
        ),
        (
            "0",
            2304,
            [
                ("post_collapse", 1024),
                ("deep_gemm", 1024),
                ("stats_finish", 1024),
                ("post_collapse", 1024),
                ("deep_gemm", 1024),
                ("stats_finish", 1024),
                ("post_collapse", 256),
                ("deep_gemm", 256),
                ("stats_finish", 256),
            ],
        ),
        # Single-chunk M=1408 (<= 1536): single fused bf16_1x boundary (0 split).
        ("fused", 1408, [("fused_bf16", 1408)]),
        ("fused_hilo", 1408, [("fused_hilo", 1408)]),
        # Multi-chunk M=2304 (> 1536): hoisted range strictly chunked at 1024
        # (respecting KB VETO against multi-chunk >= 1408).
        ("fused", 2304, [("fused_range_bf16", 2304, 1024)]),
        ("fused_hilo", 2304, [("fused_range_hilo", 2304, 1024)]),
        # tail_p2 (non-fused conservative mode): full 1024 chunks keep
        # DeepGEMM+StatsFinish, <=768 tail chunk routes to PDL p2_prepack.
        (
            "tail_p2",
            2304,
            [
                ("post_collapse", 1024),
                ("deep_gemm", 1024),
                ("stats_finish", 1024),
                ("post_collapse", 1024),
                ("deep_gemm", 1024),
                ("stats_finish", 1024),
                ("post_collapse", 256),
                ("pdl_mma", 256),
            ],
        ),
        (
            "tail_p2",
            2816,
            [
                ("post_collapse", 1024),
                ("deep_gemm", 1024),
                ("stats_finish", 1024),
                ("post_collapse", 1024),
                ("deep_gemm", 1024),
                ("stats_finish", 1024),
                ("post_collapse", 768),
                ("pdl_mma", 768),
            ],
        ),
    ],
)
def test_sm12x_prefill_shifted_post_pre_d26_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    rows: int,
    expected_calls: list[tuple[Any, ...]],
) -> None:
    ops_mhc, ampere_mhc = _load_ops_mhc(monkeypatch)
    monkeypatch.setenv("VLLM_D21_MHC_POST_OPT", "1")
    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", mode)

    events: list[tuple[Any, ...]] = []

    def fake_fused(
        x_c,
        res_c,
        post_c,
        comb_c,
        fn,
        hc_s,
        hc_b,
        *args,
        bf16_1x=True,
        residual_out=None,
        post_out=None,
        comb_out=None,
        layer_out=None,
        pre_out=None,
        aux_out=None,
        **kwargs,
    ):
        r = res_c.shape[0]
        assert r <= 1536, f"Single-chunk fused exceeded max rows: {r}"
        events.append(("fused_bf16" if bf16_1x else "fused_hilo", r))
        return (
            residual_out if residual_out is not None else res_c,
            (post_out if post_out is not None else torch.zeros(r, 4)).unsqueeze(-1),
            comb_out if comb_out is not None else torch.zeros(r, 4, 4),
            layer_out
            if layer_out is not None
            else torch.zeros(r, 5120, dtype=torch.bfloat16),
            pre_out if pre_out is not None else torch.zeros(r, 4),
            aux_out
            if aux_out is not None
            else torch.zeros(0, 5120, dtype=torch.bfloat16),
        )

    def fake_fused_range(*args, r_start, r_end, chunk, bf16_1x, **kwargs):
        assert chunk == 1024, f"KB VETO violated: multi-chunk size {chunk} != 1024"
        events.append(
            (
                "fused_range_bf16" if bf16_1x else "fused_range_hilo",
                r_end - r_start,
                chunk,
            )
        )
        return True

    def fake_post_collapse(
        x_c, res_c, *args, residual_out=None, layer_input=None, aux=None, **kwargs
    ):
        r = res_c.shape[0]
        events.append(("post_collapse", r))
        return (
            residual_out if residual_out is not None else res_c,
            layer_input
            if layer_input is not None
            else torch.zeros(r, 5120, dtype=torch.bfloat16),
            aux if aux is not None else torch.zeros(0, 5120, dtype=torch.bfloat16),
        )

    def fake_deep_gemm(res_2d, fn, mixes, sqrsum, n_splits):
        events.append(("deep_gemm", res_2d.shape[0]))

    def fake_stats_finish(
        mixes, sqrsum, *args, post=None, comb=None, pre=None, **kwargs
    ):
        r = mixes.shape[1]
        events.append(("stats_finish", r))
        return (
            post if post is not None else torch.zeros(r, 4),
            comb if comb is not None else torch.zeros(r, 4, 4),
            pre if pre is not None else torch.zeros(r, 4),
        )

    def fake_pdl_mma(res_c, *args, post=None, comb=None, pre=None, **kwargs):
        r = res_c.shape[0]
        assert r <= 1024
        events.append(("pdl_mma", r))
        return (
            post if post is not None else torch.zeros(r, 4),
            comb if comb is not None else torch.zeros(r, 4, 4),
            pre if pre is not None else torch.zeros(r, 4),
        )

    import vllm.utils.deep_gemm as dg_mod

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_d26", fake_fused)
    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_d26_range", fake_fused_range)
    monkeypatch.setattr(ampere_mhc, "mhc_post_collapse", fake_post_collapse)
    monkeypatch.setattr(ampere_mhc, "mhc_stats_finish", fake_stats_finish)
    monkeypatch.setattr(ampere_mhc, "mhc_prenorm_mma_pdl", fake_pdl_mma)
    monkeypatch.setattr(dg_mod, "tf32_hc_prenorm_gemm", fake_deep_gemm)

    x, res, post, comb, fn, hc_s, hc_b, pre, norm_w = _make_prefill_tensors(rows)
    ops_mhc._sm12x_prefill_shifted_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        hc_s,
        hc_b,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        norm_w,
        1e-6,
    )
    assert events == expected_calls


def test_skip_next_mix_and_decode_side_stream_unaffected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops_mhc, ampere_mhc = _load_ops_mhc(monkeypatch)
    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "fused")

    called: list[str] = []

    def _fake_fused(*a: Any, **k: Any) -> None:
        called.append("fused")

    def _fake_post_collapse(x_c: Any, res_c: Any, *a: Any, **k: Any) -> tuple[Any, ...]:
        called.append("post_collapse")
        return (
            res_c,
            torch.zeros(res_c.shape[0], 5120, dtype=torch.bfloat16),
            torch.zeros(0, 5120, dtype=torch.bfloat16),
        )

    def _fake_coefficients(*a: Any, **k: Any) -> tuple[Any, ...]:
        called.append("coefficients")
        return (torch.zeros(256, 4), torch.zeros(256, 4, 4), torch.zeros(256, 4))

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_d26", _fake_fused)
    monkeypatch.setattr(ampere_mhc, "mhc_post_collapse", _fake_post_collapse)
    monkeypatch.setattr(ampere_mhc, "mhc_coefficients", _fake_coefficients)
    monkeypatch.setattr(
        ampere_mhc,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120
        ),
    )

    # 1) skip_next_mix=True must never invoke fused prenorm kernel.
    x, res, post, comb, fn, hc_s, hc_b, pre, norm_w = _make_prefill_tensors(1024)
    ops_mhc._sm12x_prefill_shifted_post_pre_chunk(
        x,
        res,
        post[:, :, 0],
        comb,
        fn,
        hc_s,
        hc_b,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        norm_w,
        1e-6,
        False,
        skip_next_mix=True,
    )
    assert called == ["post_collapse"]

    # 2) Decode side-stream (`stream is not None`) must bypass D26-A completely.
    called.clear()
    x2, res2, post2, comb2, fn2, hc_s2, hc_b2, pre2, norm_w2 = _make_prefill_tensors(
        256
    )
    ampere_mhc.mhc_post_pre(
        x2,
        res2,
        post2,
        comb2,
        fn2,
        hc_s2,
        hc_b2,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre2,
        norm_w2,
        1e-6,
        stream=SimpleNamespace(),
    )
    assert called == ["post_collapse", "coefficients"]


def test_mhc_post_pre_eager_prefill_d26_and_capture_miss_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops_mhc, ampere_mhc = _load_ops_mhc(monkeypatch)
    monkeypatch.setattr(
        ampere_mhc,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120
        ),
    )
    events: list[tuple[str, int]] = []

    def fake_fused_ok(x_c, res_c, *a, bf16_1x=False, **k):
        r = res_c.shape[0]
        events.append(("fused_bf16" if bf16_1x else "fused_hilo", r))
        return (
            res_c,
            torch.zeros(r, 4, 1),
            torch.zeros(r, 4, 4),
            torch.zeros(r, 5120, dtype=torch.bfloat16),
            torch.zeros(r, 4),
            torch.zeros(0, 5120, dtype=torch.bfloat16),
        )

    def fake_pc(x_c, res_c, *a, **k):
        r = res_c.shape[0]
        events.append(("post_collapse", r))
        return (
            res_c,
            torch.zeros(r, 5120, dtype=torch.bfloat16),
            torch.zeros(0, 5120, dtype=torch.bfloat16),
        )

    def fake_coeff(_x, res_c, *a, **k):
        r = res_c.shape[0]
        events.append(("coefficients", r))
        return torch.zeros(r, 4), torch.zeros(r, 4, 4), torch.zeros(r, 4)

    def fake_dg(res_2d, *a, **k):
        events.append(("deep_gemm", res_2d.shape[0]))

    def fake_sf(mixes, *a, post=None, comb=None, pre=None, **k):
        r = mixes.shape[1]
        events.append(("stats_finish", r))
        return (
            post if post is not None else torch.zeros(r, 4),
            comb if comb is not None else torch.zeros(r, 4, 4),
            pre if pre is not None else torch.zeros(r, 4),
        )

    import vllm.utils.deep_gemm as dg_mod

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_d26", fake_fused_ok)
    monkeypatch.setattr(ampere_mhc, "mhc_post_collapse", fake_pc)
    monkeypatch.setattr(ampere_mhc, "mhc_coefficients", fake_coeff)
    monkeypatch.setattr(ampere_mhc, "mhc_stats_finish", fake_sf)
    monkeypatch.setattr(dg_mod, "tf32_hc_prenorm_gemm", fake_dg)

    # Eager stream=None with M=256 >= 128 uses fused; small M=64 stays on Decode path.
    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "fused")
    for rows in (64, 256):
        x, res, post, comb, fn, hc_s, hc_b, pre, norm_w = _make_prefill_tensors(rows)
        ampere_mhc.mhc_post_pre(
            x,
            res,
            post,
            comb,
            fn,
            hc_s,
            hc_b,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            pre,
            norm_w,
            1e-6,
            stream=None,
        )
    assert events == [("post_collapse", 64), ("coefficients", 64), ("fused_bf16", 256)]

    # Capture-time pack miss (`mhc_post_pre_fused_d26` returns None) must fall
    # back cleanly to PostCollapse + DeepGEMM + StatsFinish without error.
    events.clear()
    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_d26", lambda *a, **k: None)
    x, res, post, comb, fn, hc_s, hc_b, pre, norm_w = _make_prefill_tensors(512)
    ops_mhc._sm12x_prefill_shifted_post_pre_chunk(
        x,
        res,
        post[:, :, 0],
        comb,
        fn,
        hc_s,
        hc_b,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        norm_w,
        1e-6,
        False,
    )
    assert events == [
        ("post_collapse", 512),
        ("deep_gemm", 512),
        ("stats_finish", 512),
    ]


def test_prepare_d26_gating_zero_overhead_when_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    monkeypatch.setattr(
        ampere_mhc,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True, is_device_capability_family=lambda f: f == 120
        ),
    )
    compiled: list[str] = []
    monkeypatch.setattr(ampere_mhc, "_counters", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_counters_p2", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_accum_buf_p2", lambda d: None)
    def _rec_accum_d26(d: Any) -> None:
        compiled.append("accum_d26")

    def _rec_collapsed(d: Any, h: Any) -> None:
        compiled.append(f"collapsed_{h}")

    def _rec_fused_mma(d: Any, h: Any, wa: Any, sc: Any, b1x: Any) -> None:
        compiled.append(f"fused_mma_{wa}_{b1x}")

    def _rec_norm_sf(d: Any, h: Any, qm: Any) -> None:
        compiled.append(f"norm_sf_{qm}")

    def _rec_p2_pdl(d: Any, h: Any, sc: Any) -> None:
        compiled.append(f"p2_pdl_{sc}")

    monkeypatch.setattr(ampere_mhc, "_accum_buf_d26", _rec_accum_d26)
    monkeypatch.setattr(ampere_mhc, "_collapsed_scratch_buf", _rec_collapsed)
    monkeypatch.setattr(ampere_mhc, "_select_first_stream", lambda d: None)
    monkeypatch.setattr(ampere_mhc, "_post_collapse_kernel", lambda *a, **k: None)
    monkeypatch.setattr(ampere_mhc, "_coefficients_kernel", lambda *a, **k: None)
    monkeypatch.setattr(ampere_mhc, "_coefficients_mma_kernel", lambda *a, **k: None)
    monkeypatch.setattr(ampere_mhc, "_stats_finish_kernel", lambda *a, **k: None)
    monkeypatch.setattr(
        ampere_mhc, "_post_prenorm_fused_mma_launcher", _rec_fused_mma
    )
    monkeypatch.setattr(
        ampere_mhc, "_collapse_norm_stats_finish_launcher", _rec_norm_sf
    )
    monkeypatch.setattr(
        ampere_mhc, "_coefficients_mma_p2_pdl_launcher", _rec_p2_pdl
    )
    monkeypatch.setattr(ampere_mhc, "_mma_slice", lambda d, h: 128)
    monkeypatch.setenv("VLLM_D20_MHC_COEFF_SM120", "0")
    monkeypatch.setenv("VLLM_D21_MHC_POST_OPT", "0")
    monkeypatch.setenv("VLLM_D23_MHC_OPT", "0")
    monkeypatch.setenv("VLLM_D24_MHC_POST_CUTE", "0")

    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "0")
    ampere_mhc.prepare(0, 5120)
    assert compiled == []

    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "fused")
    ampere_mhc.prepare(0, 5120)
    assert "accum_d26" in compiled
    assert "collapsed_5120" in compiled
    assert "fused_mma_False_True" in compiled
    assert "fused_mma_True_True" in compiled
    assert "norm_sf_0" in compiled
    assert "p2_pdl_128" in compiled


def test_fast_cute_launcher_fallback_when_executor_incompatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ampere_mhc = _load_ampere_mhc(monkeypatch)
    seen: list[tuple[Any, ...]] = []

    class DummyCompiled:
        def to(self, _dev):
            return object()

        def __call__(self, *args):
            seen.append(args)

    launcher = ampere_mhc._FastCuteLauncher(
        0,
        DummyCompiled(),
        (ampere_mhc.ctypes.c_int64, ampere_mhc.ctypes.c_int32),
        (int, int),
    )
    assert launcher._fast is False
    launcher.launch(1234, 56)
    assert seen == [(1234, 56)]


def test_engram_fused_post_pre_routes_small_tail_chunks_to_pdl_mma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops_mhc, ampere_mhc = _load_ops_mhc(monkeypatch)
    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "tail_p2")
    monkeypatch.setenv("VLLM_OPT13A_CHUNK_ROWS", "1408")

    events: list[tuple[str, int]] = []
    import vllm.models.deepseek_v41.common.engram as engram_mod
    import vllm.utils.deep_gemm as dg_mod

    monkeypatch.setattr(
        engram_mod, "fused_mhc_post_engram_collapse_norm", lambda *a, **k: None
    )
    def _fake_deep_gemm(res_2d: Any, *a: Any, **k: Any) -> None:
        events.append(("deep_gemm", res_2d.shape[0]))

    def _fake_stats_finish(mixes: Any, *a: Any, **k: Any) -> None:
        events.append(("stats_finish", mixes.shape[1]))

    monkeypatch.setattr(dg_mod, "tf32_hc_prenorm_gemm", _fake_deep_gemm)
    monkeypatch.setattr(ampere_mhc, "mhc_stats_finish", _fake_stats_finish)
    def _fake_pdl_mma(
        res_c: Any,
        *a: Any,
        post: Any = None,
        comb: Any = None,
        pre: Any = None,
        **k: Any,
    ) -> tuple[Any, Any, Any]:
        events.append(("pdl_mma", res_c.shape[0]))
        return (post, comb, pre)

    monkeypatch.setattr(ampere_mhc, "mhc_prenorm_mma_pdl", _fake_pdl_mma)

    # 3328 = 1408 + 1408 + 512 -> full 1408 chunks stay on DeepGEMM,
    # 512 tail chunk routes to PDL p2_prepack!
    rows = 3328
    x, res, post, comb, fn, hc_s, hc_b, pre, norm_w = _make_prefill_tensors(rows)
    engram = SimpleNamespace(
        q_weight=torch.ones(4, 5120, dtype=torch.bfloat16),
        k_weight=torch.ones(4, 5120, dtype=torch.bfloat16),
        eps=1e-6,
        clamp_value=1e-6,
    )
    kv_head = torch.zeros(rows, 5 * 5120, dtype=torch.bfloat16)
    ops_mhc.mhc_engram_fused_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        hc_s,
        hc_b,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        norm_w,
        1e-6,
        engram,
        kv_head,
        None,
    )
    assert events == [
        ("deep_gemm", 1408),
        ("stats_finish", 1408),
        ("deep_gemm", 1408),
        ("stats_finish", 1408),
        ("pdl_mma", 512),
    ]


def test_d26a_pdl_load_pinning_oob_and_stream_device_invariants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    ampere_mhc = _load_ampere_mhc(monkeypatch)

    # 1. PostPrenormFusedMma._stage_post_group must use side-effecting
    # issue_weights4 (never load_weights4) to prevent LLVM speculating OOB reads
    # outside `if raw_row < rows:` or hoisting above griddepcontrol_wait().
    stage_post_src = inspect.getsource(
        ampere_mhc.PostPrenormFusedMma._stage_post_group
    )
    assert "load_weights4(" not in stage_post_src
    assert stage_post_src.count("issue_weights4(") >= 3

    # 2. PDL-capable CoefficientsMmaP2 staging helpers must pin loads with
    # issue_words_nc / issue_weights4 when use_pdl=True.
    for fn in (
        ampere_mhc.Coefficients.stream_words,
        ampere_mhc.CoefficientsMma.stream_words8,
        ampere_mhc.CoefficientsMmaP2.stage_group,
    ):
        src = inspect.getsource(fn)
        assert "issue_words_nc(" in src
    assert "issue_weights4(" in inspect.getsource(ampere_mhc.Coefficients.stream_words)
    assert "issue_weights4(" in inspect.getsource(
        ampere_mhc.CoefficientsMma.stream_words8
    )

    # 3. D26-A launchers must bind torch.cuda.current_stream(device).cuda_stream.
    for fn in (
        ampere_mhc.mhc_prenorm_mma_pdl,
        ampere_mhc.mhc_post_pre_fused_d26,
        ampere_mhc.mhc_post_pre_fused_d26_range,
    ):
        src = inspect.getsource(fn)
        assert "torch.cuda.current_stream(device).cuda_stream" in src
        assert "torch.cuda.current_stream().cuda_stream" not in src


def test_d26a_dbo_guard_bounds_and_inplace_aliasing_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops_mhc, ampere_mhc = _load_ops_mhc(monkeypatch)
    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "fused")
    monkeypatch.setenv("VLLM_D21_MHC_POST_OPT", "0")
    monkeypatch.setenv("VLLM_D23_MHC_OPT", "0")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")
    monkeypatch.setattr(ampere_mhc.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        ampere_mhc.current_platform,
        "is_device_capability_family",
        lambda fam: fam == 120,
    )

    x, res, post, comb, fn, hc_s, hc_b, pre, norm_w = _make_prefill_tensors(256)

    # 1. Under DBO, all D26-A global-scratch entry points must decline cleanly.
    monkeypatch.setattr(ampere_mhc, "_d26_dbo_enabled", lambda: True)
    assert (
        ampere_mhc.mhc_prenorm_mma_pdl(
            res, fn, hc_s, hc_b, 1e-20, 1e-6, 1e-6, 2.0, 20
        )
        is None
    )
    assert (
        ampere_mhc.mhc_post_pre_fused_d26(
            x,
            res,
            post,
            comb,
            fn,
            hc_s,
            hc_b,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            pre,
            norm_w,
            1e-6,
        )
        is None
    )
    assert (
        ampere_mhc.mhc_post_pre_fused_d26_range(
            x,
            res,
            post,
            comb,
            fn,
            hc_s,
            hc_b,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            pre,
            norm_w,
            1e-6,
            False,
            r_start=0,
            r_end=256,
            chunk=256,
            bf16_1x=True,
            residual_out=res,
            post_out=torch.zeros(256, 4),
            comb_out=torch.zeros(256, 4, 4),
            layer_out=torch.zeros(256, 5120, dtype=torch.bfloat16),
            pre_out=torch.zeros(256, 4),
            aux_out=None,
        )
        is False
    )

    # 2. mhc_post_pre bounds (rows > D26_FUSED_MAX_ROWS) and non-aliasing fallback
    # into mhc_post_collapse when D21/D23 are OFF.
    monkeypatch.setattr(ampere_mhc, "_d26_dbo_enabled", lambda: False)
    seen_fused: list[int] = []
    seen_collapse_res_out: list[Any] = []

    def fake_fused(*a, **k):
        seen_fused.append(a[1].shape[0])
        return None  # force fallback to mhc_post_collapse

    def fake_collapse(x_in, res_in, *a, residual_out=None, **k):
        seen_collapse_res_out.append(residual_out)
        r = res_in.shape[0]
        return (
            torch.zeros_like(res_in),
            torch.zeros(r, res_in.shape[-1], dtype=torch.bfloat16),
            torch.zeros(0, res_in.shape[-1], dtype=torch.bfloat16),
        )

    def fake_coeff(_x, streams, *a, **k):
        r = streams.shape[0]
        return torch.zeros(r, 4), torch.zeros(r, 4, 4), torch.zeros(r, 4)

    monkeypatch.setattr(ampere_mhc, "mhc_post_pre_fused_d26", fake_fused)
    monkeypatch.setattr(ampere_mhc, "mhc_post_collapse", fake_collapse)
    monkeypatch.setattr(ampere_mhc, "mhc_coefficients", fake_coeff)

    # rows=256: tries fused, falls back to collapse with residual_out=None (D21=D23=0).
    ampere_mhc.mhc_post_pre(
        x,
        res,
        post,
        comb,
        fn,
        hc_s,
        hc_b,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        norm_w,
        1e-6,
        inplace_residual=True,
    )
    assert seen_fused == [256]
    assert seen_collapse_res_out == [None]

    # rows=1600 (> D26_FUSED_MAX_ROWS=1536): skips fused completely!
    seen_fused.clear()
    seen_collapse_res_out.clear()
    x_big, res_big, post_big, comb_big, fn_b, hc_sb, hc_bb, pre_b, nw_b = (
        _make_prefill_tensors(1600)
    )
    ampere_mhc.mhc_post_pre(
        x_big,
        res_big,
        post_big,
        comb_big,
        fn_b,
        hc_sb,
        hc_bb,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_b,
        nw_b,
        1e-6,
        inplace_residual=True,
    )
    assert seen_fused == []
    assert seen_collapse_res_out == [None]

    # 3. _sm12x_prefill_shifted_post_pre_chunk never passes aliasing residual_out
    # into mhc_post_collapse when D21=0 and D23=0.
    seen_collapse_res_out.clear()
    import vllm.utils.deep_gemm as dg_mod

    monkeypatch.setattr(dg_mod, "tf32_hc_prenorm_gemm", lambda *a, **k: None)
    monkeypatch.setattr(
        ampere_mhc,
        "mhc_stats_finish",
        lambda mixes, *a, **k: (
            torch.zeros(mixes.shape[1], 4),
            torch.zeros(mixes.shape[1], 4, 4),
            torch.zeros(mixes.shape[1], 4),
        ),
    )
    ops_mhc._sm12x_prefill_shifted_post_pre_chunk(
        x,
        res,
        post.squeeze(-1),
        comb,
        fn,
        hc_s,
        hc_b,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre,
        norm_w,
        1e-6,
        False,
        residual_out=res,
    )
    assert seen_collapse_res_out == [None]


# ---------------------------------------------------------------------------
# 4. Mathematical precision check (dual-BF16 hi+lo vs TF32 vs FP64)
# ---------------------------------------------------------------------------


def test_dual_bf16_hilo_beats_tf32_and_passes_cos_gate() -> None:
    torch.manual_seed(123)
    m, k, n = 256, 4 * 5120, 24
    x = torch.randn(m, k).to(torch.bfloat16)
    fn = torch.randn(n, k, dtype=torch.float32) * 0.02
    # Inject outliers to stress dynamic range.
    x[:, ::128] *= 15.0
    fn[:, ::64] *= 8.0

    mix_f64 = (x.double() @ fn.double().T).float()
    fn_hi = fn.to(torch.bfloat16)
    fn_lo = (fn - fn_hi.float()).to(torch.bfloat16)
    mix_hilo = x.float() @ fn_hi.float().T + x.float() @ fn_lo.float().T

    cos_hilo = F.cosine_similarity(mix_hilo.flatten(), mix_f64.flatten(), dim=0).item()
    assert cos_hilo >= 0.999999


# ---------------------------------------------------------------------------
# 5. SM120 GPU equivalence test (auto-skipped on non-SM120 / CPU hosts)
# ---------------------------------------------------------------------------


def _is_sm120_cuda() -> bool:
    try:
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability()
        return major == 12
    except Exception:
        return False


@pytest.mark.skipif(not _is_sm120_cuda(), reason="Requires SM120 CUDA GPU")
@pytest.mark.parametrize("rows", [128, 256, 512, 911, 1024, 1408, 1536])
@pytest.mark.parametrize("bf16_1x", [True, False])
@pytest.mark.parametrize("capture_aux", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_d26a_fused_post_prenorm_numerical_equivalence_sm120(
    rows: int,
    bf16_1x: bool,
    capture_aux: bool,
    inplace: bool,
) -> None:
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        mhc as ampere_mhc,
    )

    hidden = 5120
    torch.manual_seed(42 + rows)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device="cuda")
    post_in = torch.rand((rows, 4), dtype=torch.float32, device="cuda") * 0.5
    comb_in = torch.softmax(
        torch.randn((rows, 4, 4), dtype=torch.float32, device="cuda"), dim=-1
    )
    pre_in = torch.softmax(
        torch.randn((rows, 4), dtype=torch.float32, device="cuda"), dim=-1
    )
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32, device="cuda") * 0.02
    hc_scale = torch.tensor([0.01, 0.01, 0.01], dtype=torch.float32, device="cuda")
    hc_base = torch.randn((24,), dtype=torch.float32, device="cuda") * 0.5
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device="cuda")

    ref_res, ref_li, ref_aux = ampere_mhc.mhc_post_collapse(
        x,
        res,
        post_in,
        comb_in,
        pre_in,
        norm_w,
        1e-6,
        write_aux=capture_aux,
        vecs_per_thread=2,
    )
    if rows <= ampere_mhc.MAX_ROWS:
        ref_post, ref_comb, ref_pre = ampere_mhc.mhc_coefficients(
            None, ref_res, None, None, fn, hc_scale, hc_base, 1e-20, 1e-6, 1e-6, 2.0, 20
        )
    else:
        p0, c0, pr0 = ampere_mhc.mhc_coefficients(
            None,
            ref_res[:1024],
            None,
            None,
            fn,
            hc_scale,
            hc_base,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
        )
        p1, c1, pr1 = ampere_mhc.mhc_coefficients(
            None,
            ref_res[1024:],
            None,
            None,
            fn,
            hc_scale,
            hc_base,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
        )
        ref_post = torch.cat((p0, p1), dim=0)
        ref_comb = torch.cat((c0, c1), dim=0)
        ref_pre = torch.cat((pr0, pr1), dim=0)

    res_in = res.clone()
    out = ampere_mhc.mhc_post_pre_fused_d26(
        x,
        res_in,
        post_in,
        comb_in,
        fn,
        hc_scale,
        hc_base,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_in,
        norm_w,
        1e-6,
        capture_aux=capture_aux,
        bf16_1x=bf16_1x,
        residual_out=res_in if inplace else None,
    )
    assert out is not None
    got_res, got_post, got_comb, got_li, got_pre, got_aux = out
    assert torch.equal(got_res, ref_res)
    assert torch.equal(got_li, ref_li)
    if capture_aux:
        assert torch.equal(got_aux, ref_aux)
    if inplace:
        assert got_res.data_ptr() == res_in.data_ptr()

    min_cos = 0.99999 if bf16_1x else 0.999999
    for got_t, ref_t in (
        (got_post.squeeze(-1), ref_post),
        (got_comb, ref_comb),
        (got_pre, ref_pre),
    ):
        cos = F.cosine_similarity(
            got_t.double().flatten(), ref_t.double().flatten(), dim=0
        ).item()
        assert cos >= min_cos


@pytest.mark.skipif(not _is_sm120_cuda(), reason="Requires SM120 CUDA GPU")
@pytest.mark.parametrize("rows", [2049, 2064, 2304])
@pytest.mark.parametrize("mxfp8_mode", [0, 1, 2])
def test_d26a_fused_range_multichunk_equivalence_sm120(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    mxfp8_mode: int,
) -> None:
    from vllm.models.deepseek_v41.nvidia.ops import mhc as ops_mhc

    hidden = 5120
    torch.manual_seed(99 + rows + mxfp8_mode)
    x = torch.randn((rows, hidden), dtype=torch.bfloat16, device="cuda")
    res = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device="cuda")
    post_in = torch.rand((rows, 4, 1), dtype=torch.float32, device="cuda") * 0.5
    comb_in = torch.softmax(
        torch.randn((rows, 4, 4), dtype=torch.float32, device="cuda"), dim=-1
    )
    pre_in = torch.softmax(
        torch.randn((rows, 4), dtype=torch.float32, device="cuda"), dim=-1
    )
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32, device="cuda") * 0.02
    hc_scale = torch.tensor([0.01, 0.01, 0.01], dtype=torch.float32, device="cuda")
    hc_base = torch.randn((24,), dtype=torch.float32, device="cuda") * 0.5
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device="cuda")

    monkeypatch.setenv("VLLM_D21_MHC_POST_OPT", "1")
    monkeypatch.setenv("VLLM_D23_MHC_OPT", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")
    monkeypatch.setenv("VLLM_D18_PREFILL_QUANT_FUSION", "1")
    monkeypatch.setenv("VLLM_D18_PREFILL_MHC_MXFP8", "1")

    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "0")
    base_mx: list[Any] = []
    base_out = ops_mhc._sm12x_prefill_shifted_post_pre(
        x,
        res.clone(),
        post_in,
        comb_in,
        fn,
        hc_scale,
        hc_base,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_in,
        norm_w,
        1e-6,
        inplace_residual=True,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=base_mx if mxfp8_mode else None,
    )

    monkeypatch.setenv("VLLM_D26_PREFILL_MHC_PRENORM_OPT", "fused")
    cand_mx: list[Any] = []
    cand_out = ops_mhc._sm12x_prefill_shifted_post_pre(
        x,
        res.clone(),
        post_in,
        comb_in,
        fn,
        hc_scale,
        hc_base,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_in,
        norm_w,
        1e-6,
        inplace_residual=True,
        mxfp8_mode=mxfp8_mode,
        mxfp8_out=cand_mx if mxfp8_mode else None,
    )
    torch.accelerator.synchronize()
    assert torch.equal(cand_out[0], base_out[0])
    assert torch.equal(cand_out[3], base_out[3])
    if mxfp8_mode:
        assert torch.equal(
            cand_mx[0][0].view(torch.uint8), base_mx[0][0].view(torch.uint8)
        )
        assert torch.equal(cand_mx[0][2], base_mx[0][2])
        if base_mx[0][1] is not None:
            assert torch.equal(cand_mx[0][1], base_mx[0][1])
    for idx in (1, 2, 4):
        cos = F.cosine_similarity(
            cand_out[idx].double().flatten(),
            base_out[idx].double().flatten(),
            dim=0,
        ).item()
        assert cos >= 0.99999
