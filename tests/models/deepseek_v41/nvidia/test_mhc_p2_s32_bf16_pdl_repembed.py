# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Super-Patch #56:
1. `CoefficientsMmaP2` `slice_cols=32` (160 CTAs) + `bf16_1x=True` (0.98 MB) +
   dynamic `p2_prepack_auto` / `p2_prepack_bf16_auto` modes & prepack caching.
2. `VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS` concurrent low-M scheduling +
   `VLLM_DSV41_MHC_COEFF_PDL` main-stream PDL gating.
3. `VLLM_REPLICATE_EMBED=1` in DeepSeek-V4.1 target & DSpark draft models
   (full weight loading on every TP rank, zero AR, local `sp_shard` on TP-SP).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.models.deepseek_v41.nvidia.ampere_mhc_cpu import load_ampere_mhc

pytestmark = pytest.mark.cpu_test


def _unpack_bf16_pair(word: int) -> tuple[float, float]:
    t = torch.tensor([word], dtype=torch.int32).view(torch.bfloat16).float()
    return float(t[0].item()), float(t[1].item())


def _simulate_s32_p2_mma(
    x_streams: torch.Tensor,
    fn: torch.Tensor,
    packed_fn: torch.Tensor,
    *,
    bf16_1x: bool,
    has_post_staging: bool,
) -> torch.Tensor:
    """Bit-exact CPU simulation of `CoefficientsMmaP2(slice_cols=32)` staging,
    `a0` fragment fetch, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`,
    and cross-warp/CTA reduction. Proves layout/index alignment end-to-end."""
    rows, hc, hidden = x_streams.shape
    assert rows == 16 and hc == 4 and hidden % 32 == 0
    slice_cols = 32
    ctas = hidden // slice_cols
    word_cols = 8
    row_words = hc * slice_cols // 2 + 4  # 68
    out = torch.zeros((rows, 24), dtype=torch.float32)

    x_u32 = x_streams.contiguous().view(torch.int32)  # [16, 4, hidden // 2]

    for cta in range(ctas):
        s_values = torch.zeros((rows * row_words,), dtype=torch.int32)
        # Simulate exact `stage_group` for `slice_cols == 32`
        for tid in range(256):
            local = tid // 16
            row_tid = tid % 16
            if not has_post_staging:
                j = row_tid // 4
                vec = row_tid % 4
                w_col = (cta * slice_cols + 8 * vec) // 2
                for w in range(4):
                    s_values[local * row_words + j * 16 + 4 * vec + w] = x_u32[
                        local, j, w_col + w
                    ]
            else:
                if row_tid < 8:
                    w_col = (cta * slice_cols + 4 * row_tid) // 2
                    for j in range(hc):
                        for w in range(2):
                            s_values[local * row_words + j * 16 + 2 * row_tid + w] = (
                                x_u32[local, j, w_col + w]
                            )

        # Simulate exact 8-warp MMA contraction (kt = 0)
        for warp in range(8):
            stream = warp // 2
            half = warp % 2
            for nt in range(3):
                # Reconstruct exact 16x16 A tile and 8x16 B tile from thread fragments
                a_mat = torch.zeros((16, 16), dtype=torch.float32)
                b_hi = torch.zeros((8, 16), dtype=torch.float32)
                b_lo = torch.zeros((8, 16), dtype=torch.float32)
                for lane in range(32):
                    g = lane // 4
                    t = lane % 4
                    a0 = g * row_words + stream * 16 + half * word_cols + t
                    for r in range(2):
                        for w in range(2):
                            word = int(s_values[a0 + r * 8 * row_words + w * 4].item())
                            v0, v1 = _unpack_bf16_pair(word)
                            row_idx = g + 8 * r
                            k_base = w * 8 + 2 * t
                            a_mat[row_idx, k_base] = v0
                            a_mat[row_idx, k_base + 1] = v1
                    for w in range(2):
                        word_hi = int(packed_fn[cta, warp, 0, nt, lane, w].item())
                        vh0, vh1 = _unpack_bf16_pair(word_hi)
                        k_base = w * 8 + 2 * t
                        b_hi[g, k_base] = vh0
                        b_hi[g, k_base + 1] = vh1
                        if not bf16_1x:
                            word_lo = int(
                                packed_fn[cta, warp, 0, nt, lane, 2 + w].item()
                            )
                            vl0, vl1 = _unpack_bf16_pair(word_lo)
                            b_lo[g, k_base] = vl0
                            b_lo[g, k_base + 1] = vl1
                c_hi = a_mat @ b_hi.T
                if bf16_1x:
                    out[:, nt * 8 : (nt + 1) * 8] += c_hi
                else:
                    out[:, nt * 8 : (nt + 1) * 8] += c_hi + (a_mat @ b_lo.T)
    return out


@pytest.mark.parametrize("slice_cols", [32, 64, 128, 256])
def test_pack_mhc_fn_and_bf16_shapes_and_bit_equivalence(monkeypatch, slice_cols):
    ampere = load_ampere_mhc(monkeypatch)
    hidden = 5120
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32)
    packed_hilo = ampere.pack_mhc_fn(fn, slice_cols=slice_cols)
    packed_bf16 = ampere.pack_mhc_fn_bf16(fn, slice_cols=slice_cols)

    ctas = hidden // slice_cols
    k_tiles = (slice_cols // 2) // 16
    assert packed_hilo.shape == (ctas, 8, k_tiles, 3, 32, 4)
    assert packed_bf16.shape == (ctas, 8, k_tiles, 3, 32, 2)
    assert packed_hilo.nbytes == 1_966_080  # 1.97 MB
    assert packed_bf16.nbytes == 983_040  # 0.98 MB (2x less HBM read)
    assert torch.equal(packed_bf16, packed_hilo[..., :2])


@pytest.mark.parametrize("has_post_staging", [False, True])
def test_s32_packing_and_staging_exact_mma_equivalence(monkeypatch, has_post_staging):
    """End-to-end mathematical proof that `pack_mhc_fn(fn, 32)`,
    `pack_mhc_fn_bf16(fn, 32)`, and `CoefficientsMmaP2`'s `slice_cols=32`
    staging (`has_post=False` and `has_post=True`) reproduce `x @ fn.T`."""
    ampere = load_ampere_mhc(monkeypatch)
    torch.manual_seed(42)
    hidden = 512
    x_streams = torch.randn(16, 4, hidden, dtype=torch.bfloat16)
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32)

    packed_hilo = ampere.pack_mhc_fn(fn, slice_cols=32)
    packed_bf16 = ampere.pack_mhc_fn_bf16(fn, slice_cols=32)

    got_hilo = _simulate_s32_p2_mma(
        x_streams, fn, packed_hilo, bf16_1x=False, has_post_staging=has_post_staging
    )
    got_bf16 = _simulate_s32_p2_mma(
        x_streams, fn, packed_bf16, bf16_1x=True, has_post_staging=has_post_staging
    )

    x_flat_f64 = x_streams.reshape(16, 4 * hidden).double()
    ref_hilo = (x_flat_f64 @ fn.double().T).float()
    ref_bf16 = (
        x_streams.reshape(16, 4 * hidden).float() @ fn.to(torch.bfloat16).float().T
    )

    torch.testing.assert_close(got_hilo, ref_hilo, atol=5e-4, rtol=2e-3)
    torch.testing.assert_close(got_bf16, ref_bf16, atol=5e-4, rtol=2e-3)


def test_coefficients_mma_p2_s32_and_bf16_init_invariants(monkeypatch):
    ampere = load_ampere_mhc(monkeypatch)
    k = ampere.CoefficientsMmaP2(
        5120, has_post=False, slice_cols=32, prepacked=True, use_pdl=True, bf16_1x=True
    )
    assert k.ctas == 160
    assert k.warp_k == 16
    assert k.word_cols == 8
    assert k.k_tiles == 1
    assert k.row_words == 68
    assert k.bf16_1x and k.prepacked and k.use_pdl

    with pytest.raises(AssertionError):
        ampere.CoefficientsMmaP2(
            5120, has_post=False, slice_cols=32, prepacked=False, bf16_1x=True
        )
    with pytest.raises(AssertionError):
        ampere.CoefficientsMmaP2(
            5120, has_post=False, slice_cols=256, prepacked=False, bf16_1x=False
        )


@pytest.mark.parametrize(
    ("mode", "is_p2", "prepack", "bf16_1x", "expected_slices"),
    [
        ("p2_s32", True, False, False, (32,)),
        ("p2_prepack_s32", True, True, False, (32,)),
        ("p2_prepack_auto", True, True, False, (32, 64, 128)),
        ("p2_prepack_bf16", True, True, True, (128,)),
        ("p2_prepack_bf16_s32", True, True, True, (32,)),
        ("p2_prepack_bf16_s64", True, True, True, (64,)),
        ("p2_prepack_bf16_s256", True, True, True, (256,)),
        ("p2_prepack_bf16_auto", True, True, True, (32, 64, 128)),
    ],
)
def test_mhc_coeff_modes_and_auto_plan(
    monkeypatch, mode, is_p2, prepack, bf16_1x, expected_slices
):
    ampere = load_ampere_mhc(monkeypatch)
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_MMA", mode)
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_MAX_M_TILES", "-1")

    resolved = ampere._mhc_coeff_mode()
    assert resolved == mode
    assert ampere._mhc_coeff_p2_flags(resolved) == (is_p2, prepack)
    assert ampere._mhc_coeff_p2_bf16_1x(resolved) is bf16_1x
    assert ampere._mhc_coeff_p2_slices(resolved) == expected_slices

    if mode in ("p2_prepack_auto", "p2_prepack_bf16_auto"):
        # groups == 1 -> s32 (160 CTAs, m_tiles=1)
        assert ampere._mhc_coeff_plan(0, 5120, 1, is_sm12x=True, sm_count=188) == (
            True,
            32,
            1,
        )
        # 2 <= groups <= 4 -> s64 (80 CTAs)
        for g in (2, 3, 4):
            atomic, sc, mt = ampere._mhc_coeff_plan(
                0, 5120, g, is_sm12x=True, sm_count=188
            )
            assert (atomic, sc, mt) == (True, 64, g)
        # groups > 4 -> s128 (40 CTAs)
        atomic, sc, mt = ampere._mhc_coeff_plan(
            0, 5120, 96, is_sm12x=True, sm_count=188
        )
        assert (atomic, sc, mt) == (True, 128, 4)
    elif mode in ("p2_prepack_s32", "p2_prepack_bf16_s32"):
        assert ampere._mhc_coeff_plan(0, 5120, 1, is_sm12x=True, sm_count=188) == (
            True,
            32,
            1,
        )
        assert ampere._mhc_coeff_plan(0, 5120, 96, is_sm12x=True, sm_count=188) == (
            True,
            32,
            4,
        )


def test_prepack_mhc_fn_auto_populates_all_slices_for_capture_safety(monkeypatch):
    ampere = load_ampere_mhc(monkeypatch)
    ampere.clear_fn_packed_cache()
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_MMA", "p2_prepack_bf16_auto")
    fn = torch.randn(24, 4 * 512, dtype=torch.float32)

    ampere.prepack_mhc_fn(fn)
    # Every slice width must hit cache with newly_packed=False (zero capture allocs).
    for sc in (32, 64, 128):
        packed, newly = ampere._get_or_pack_mhc_fn_bf16(fn, sc)
        assert packed is not None and not newly
        assert packed.shape[0] == 512 // sc and packed.shape[-1] == 2
    ampere.clear_fn_packed_cache()


def test_async_post_first_min_rows_controls_low_m_concurrency_and_preserves_defer(
    monkeypatch,
):
    ampere = load_ampere_mhc(monkeypatch)
    events: list[tuple[str, Any]] = []

    def fake_post_collapse(
        x,
        residual,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        capture_aux=False,
        **kwargs,
    ):
        events.append(("post_collapse", kwargs.get("residual_out") is not None))
        rows, _, hidden = residual.shape
        return (
            torch.zeros_like(residual),
            torch.zeros(rows, hidden, dtype=torch.bfloat16),
            torch.empty(0, hidden, dtype=torch.bfloat16),
        )

    def fake_coeffs(x, residual, post_mix, comb_mix, *args, stream=None, **kwargs):
        events.append(("coefficients", x is not None, stream))
        rows = residual.shape[0]
        return (
            torch.zeros(rows, 4, dtype=torch.float32),
            torch.zeros(rows, 4, 4, dtype=torch.float32),
            torch.zeros(rows, 4, dtype=torch.float32),
        )

    monkeypatch.setattr(ampere, "mhc_post_collapse", fake_post_collapse)
    monkeypatch.setattr(ampere, "mhc_coefficients", fake_coeffs)
    monkeypatch.setattr(ampere, "_prefill_mhc_prenorm_mode", lambda: "off")
    monkeypatch.setenv("VLLM_DSV41_MHC_ASYNC_POST_FIRST", "1")
    monkeypatch.setenv("VLLM_DSV41_MHC_INPLACE_RESIDUAL", "1")

    fake_stream = object()
    hidden = 512

    def run_boundary(rows: int, *, stream=fake_stream, defer=None):
        events.clear()
        return ampere.mhc_post_pre(
            torch.zeros(rows, hidden, dtype=torch.bfloat16),
            torch.zeros(rows, 4, hidden, dtype=torch.bfloat16),
            torch.zeros(rows, 4, 1, dtype=torch.float32),
            torch.zeros(rows, 4, 4, dtype=torch.float32),
            torch.zeros(24, 4 * hidden, dtype=torch.float32),
            torch.ones(3, dtype=torch.float32),
            torch.zeros(24, dtype=torch.float32),
            1e-6,
            1e-6,
            1e-6,
            2.0,
            20,
            torch.zeros(rows, 4, dtype=torch.float32),
            torch.ones(hidden, dtype=torch.bfloat16),
            1e-6,
            stream=stream,
            defer_coefficients_out=defer,
            inplace_residual=True,
        )

    # 1) Default MIN_ROWS=0 preserves post-first order for all rows.
    monkeypatch.setenv("VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS", "0")
    run_boundary(5)
    assert events == [("post_collapse", True), ("coefficients", False, fake_stream)]

    # 2) MIN_ROWS=33: rows < 33 with defer=None launches coefficients(has_post=True)
    #    FIRST on side stream and runs PostCollapse concurrently without inplace!
    monkeypatch.setenv("VLLM_DSV41_MHC_ASYNC_POST_FIRST_MIN_ROWS", "33")
    for rows in (5, 32):
        run_boundary(rows)
        assert events == [
            ("coefficients", True, fake_stream),
            ("post_collapse", False),
        ]

    # 3) MIN_ROWS=33: rows >= 33 keeps post-first order.
    for rows in (33, 64):
        run_boundary(rows)
        assert events == [
            ("post_collapse", True),
            ("coefficients", False, fake_stream),
        ]

    # 4) MIN_ROWS=33: deferred FFN expert-pipeline stays post-first even at M=5!
    deferred: list[Any] = []
    run_boundary(5, defer=deferred)
    assert events == [("post_collapse", True)]
    assert len(deferred) == 1

    # 5) Single-stream (stream=None) stays post-first even at M=5.
    run_boundary(5, stream=None)
    assert events == [("post_collapse", False), ("coefficients", False, None)]

    # 6) `mhc_pre` also switches to concurrent launch below MIN_ROWS on side stream.
    events.clear()
    ampere.mhc_pre(
        torch.zeros(5, 4, hidden, dtype=torch.bfloat16),
        torch.zeros(24, 4 * hidden, dtype=torch.float32),
        torch.ones(3, dtype=torch.float32),
        torch.zeros(24, dtype=torch.float32),
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        torch.zeros(5, 4, dtype=torch.float32),
        None,
        torch.ones(hidden, dtype=torch.bfloat16),
        1e-6,
        stream=fake_stream,
    )
    assert events == [("coefficients", False, fake_stream), ("post_collapse", False)]

    events.clear()
    ampere.mhc_pre(
        torch.zeros(33, 4, hidden, dtype=torch.bfloat16),
        torch.zeros(24, 4 * hidden, dtype=torch.float32),
        torch.ones(3, dtype=torch.float32),
        torch.zeros(24, dtype=torch.float32),
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        torch.zeros(33, 4, dtype=torch.float32),
        None,
        torch.ones(hidden, dtype=torch.bfloat16),
        1e-6,
        stream=fake_stream,
    )
    assert events == [("post_collapse", False), ("coefficients", False, fake_stream)]


def test_mhc_coefficients_pdl_and_bf16_auto_dispatch(monkeypatch):
    ampere = load_ampere_mhc(monkeypatch)
    ampere.clear_fn_packed_cache()

    launched: list[tuple[Any, ...]] = []

    def fake_p2_kernel(
        device_index,
        hidden,
        has_post,
        slice_cols,
        prepacked,
        use_pdl=False,
        bf16_1x=False,
    ):
        def _run(*args):
            launched.append(
                (hidden, has_post, slice_cols, prepacked, use_pdl, bf16_1x, args[4])
            )

        return _run

    monkeypatch.setattr(ampere, "_coefficients_mma_p2_kernel", fake_p2_kernel)
    monkeypatch.setattr(
        ampere, "_accum_buf_p2", lambda dev: torch.zeros(1, dtype=torch.float32)
    )
    monkeypatch.setattr(
        ampere, "_counters_p2", lambda dev: torch.zeros(1, dtype=torch.int32)
    )
    monkeypatch.setattr(ampere, "current_cu_stream", lambda: 0)
    monkeypatch.setattr(
        ampere,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: f == 120,
        ),
    )
    monkeypatch.setattr(ampere, "_sm_count", lambda dev: 188)
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_MMA", "p2_prepack_bf16_auto")
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_MAX_M_TILES", "-1")

    hidden = 512
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32)
    res_low = torch.zeros(8, 4, hidden, dtype=torch.bfloat16)
    hc_scale = torch.ones(3, dtype=torch.float32)
    hc_base = torch.zeros(24, dtype=torch.float32)

    # PDL=0: use_pdl=False even on main stream; auto selects s32 + bf16_1x=True.
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_PDL", "0")
    ampere.mhc_coefficients(
        None, res_low, None, None, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20
    )
    assert len(launched) == 1
    assert launched[-1][:6] == (hidden, False, 32, True, False, True)
    # First eager call in auto mode eagerly cached 32, 64, and 128!
    for sc in (32, 64, 128):
        p, newly = ampere._get_or_pack_mhc_fn_bf16(fn, sc)
        assert p is not None and not newly
    assert launched[-1][6] == ampere._get_or_pack_mhc_fn_bf16(fn, 32)[0].data_ptr()

    # PDL=1 on main stream (stream=None): use_pdl=True!
    monkeypatch.setenv("VLLM_DSV41_MHC_COEFF_PDL", "1")
    ampere.mhc_coefficients(
        None, res_low, None, None, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20
    )
    assert launched[-1][:6] == (hidden, False, 32, True, True, True)

    # PDL=1 on side stream (stream is not None): use_pdl=False!
    fake_stream = SimpleNamespace(
        cuda_stream=1234,
        wait_stream=lambda s: None,
        wait_event=lambda e: None,
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)
    ampere.mhc_coefficients(
        None,
        res_low,
        None,
        None,
        fn,
        hc_scale,
        hc_base,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        stream=fake_stream,  # type: ignore[arg-type]
    )
    assert launched[-1][:6] == (hidden, False, 32, True, False, True)
    ampere.clear_fn_packed_cache()


def test_replicate_embed_loads_full_table_and_skips_tp_all_reduce(monkeypatch):
    """`VocabParallelEmbedding(disable_tp=True)` loads the full `[vocab, H]`
    table on every TP rank and runs locally with zero communication; both
    `DeepseekV4Model.embed_input_ids` and `DeepseekV4DSparkModel.embed_input_ids`
    skip `boundary_all_reduce` when `reduce_results=True`."""
    from vllm.model_executor.layers import vocab_parallel_embedding as vpe
    from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod
    from vllm.models.deepseek_v41.nvidia import model as model_mod

    monkeypatch.setattr(vpe, "get_tensor_model_parallel_rank", lambda: 3)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(
        vpe,
        "tensor_model_parallel_all_reduce",
        lambda x: (_ for _ in ()).throw(AssertionError("unexpected TP all_reduce")),
    )

    vocab, hidden = 128, 32
    full_weight = torch.randn(vocab, hidden, dtype=torch.bfloat16)

    rep_embed = vpe.VocabParallelEmbedding(
        vocab, hidden, params_dtype=torch.bfloat16, disable_tp=True, reduce_results=True
    )
    assert rep_embed.tp_size == 1 and rep_embed.tp_rank == 0
    assert rep_embed.weight.shape == (vocab, hidden)
    rep_embed.weight.weight_loader(rep_embed.weight, full_weight)
    assert torch.equal(rep_embed.weight.data, full_weight)

    sharded_embed = vpe.VocabParallelEmbedding(
        vocab,
        hidden,
        params_dtype=torch.bfloat16,
        disable_tp=False,
        reduce_results=False,
    )
    assert sharded_embed.tp_size == 8 and sharded_embed.tp_rank == 3
    assert sharded_embed.weight.shape == (vocab // 8, hidden)
    sharded_embed.weight.weight_loader(sharded_embed.weight, full_weight)
    assert torch.equal(sharded_embed.weight.data, full_weight[48:64])

    # Target & DSpark `embed_input_ids` skip `boundary_all_reduce` when replicated.
    ar_calls: list[str] = []
    monkeypatch.setattr(
        model_mod,
        "boundary_all_reduce",
        lambda x: (ar_calls.append("target_ar"), x)[1],
    )
    monkeypatch.setattr(
        dspark_mod,
        "boundary_all_reduce",
        lambda x: (ar_calls.append("dspark_ar"), x)[1],
    )

    ids = torch.tensor([0, 17, 63, 127], dtype=torch.long)
    target_stub = SimpleNamespace(embed_tokens=rep_embed)
    draft_stub = SimpleNamespace(embed_tokens=rep_embed)
    out_target = model_mod.DeepseekV4Model.embed_input_ids(target_stub, ids)
    out_draft = dspark_mod.DSparkDeepseekV4Model.embed_input_ids(draft_stub, ids)
    assert torch.equal(out_target, full_weight[ids])
    assert torch.equal(out_draft, full_weight[ids])
    assert ar_calls == []

    # Non-replicated (`reduce_results=False`) still invokes `boundary_all_reduce`.
    target_stub.embed_tokens = sharded_embed
    draft_stub.embed_tokens = sharded_embed
    model_mod.DeepseekV4Model.embed_input_ids(target_stub, ids)
    dspark_mod.DSparkDeepseekV4Model.embed_input_ids(draft_stub, ids)
    assert ar_calls == ["target_ar", "dspark_ar"]


def test_replicate_embed_token_parallel_uses_local_sp_shard(monkeypatch):
    """In `token_parallel_step`, replicated `embed_tokens` (`tp_size == 1`)
    takes local `sp_shard(embed_tokens(input_ids))` instead of
    `sp_reduce_scatter`, matching exact zero-padding semantics on uneven M."""
    from vllm.models.common.ops import sequence_parallel as sp_mod

    monkeypatch.setattr(sp_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(sp_mod, "get_tensor_model_parallel_rank", lambda: 7)

    vocab, hidden = 128, 16
    table = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=torch.long)  # 10 % 8 = 2
    full_embeds = table[ids]
    sharded = sp_mod.sp_shard(full_embeds)
    # 10 padded to 16 -> chunk=2, rank 7 gets rows [14, 15] -> exact zeros!
    assert sharded.shape == (2, hidden)
    assert torch.equal(sharded, torch.zeros(2, hidden, dtype=torch.bfloat16))

    monkeypatch.setattr(sp_mod, "get_tensor_model_parallel_rank", lambda: 4)
    sharded_r4 = sp_mod.sp_shard(full_embeds)
    assert torch.equal(sharded_r4, full_embeds[8:10])
