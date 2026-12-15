# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for SM120 DSv4.1 prefill opt13 (13A/13B/13C/13D)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm.forward_context import ForwardContext
from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod
from vllm.model_executor.kernels.mhc import warmup as mhc_warmup_mod
from vllm.models.deepseek_v41 import attention as attn_mod
from vllm.models.deepseek_v41 import compressor as comp_mod
from vllm.models.deepseek_v41.common import engram as engram_mod
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.models.deepseek_v41.nvidia.ops import mhc as mhc_mod
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
    ops as ampere_mhc_mod,
)
from vllm.utils import deep_gemm as deep_gemm_mod


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting `is_cuda=True` for host-only dispatch tests."""

    @staticmethod
    def __new__(cls, base: torch.Tensor) -> _FakeCudaTensor:
        return torch.Tensor._make_subclass(cls, base)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True


def _make_col_linear_stub(out_width: int) -> Any:
    linear: Any = object.__new__(engram_mod.ColumnParallelLinear)
    torch.nn.Module.__init__(linear)
    linear.requires_unquantized_input = False
    linear.bias = None
    linear.gather_output = False
    linear.return_bias = False
    linear.output_size_per_partition = out_width
    linear.quant_method = SimpleNamespace(
        kernel=object.__new__(b12x_mod.B12xMxfp8LinearKernel)
    )
    linear.b12x_mxfp8_packed_weight = object()
    return linear


def _make_engram_stub(
    *, dim: int = 16, hc_mult: int = 4, cls: type[engram_mod.Engram] = engram_mod.Engram
) -> engram_mod.Engram:
    eng = object.__new__(cls)
    torch.nn.Module.__init__(eng)
    eng.dim = dim
    eng.hc_mult = hc_mult
    eng.eps = 1e-6
    eng.clamp_value = 1e-4
    eng._batch = None
    eng.kv_shards = 1
    eng._gather_columns = None
    eng.use_sequence_parallel = False
    eng.wkv_row = None
    eng.embed_tokens = cast(Any, SimpleNamespace(tp_size=1, dp_size=1))
    eng.q_weight = torch.nn.Parameter(torch.ones(hc_mult, dim, dtype=torch.bfloat16))
    eng.k_weight = torch.nn.Parameter(torch.ones(hc_mult, dim, dtype=torch.bfloat16))
    eng.wkv = _make_col_linear_stub((hc_mult + 1) * dim)
    return eng


# ---------------------------------------------------------------------------
# 13A: Engram + mHC fused 1408-row chunking wiring & guardrails
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_opt13a_engram_fused_mhc_guardrails_and_chunked_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 13A eligibility guardrails, chunked `mhc_engram_fused_post_pre`
    ordering (releasing `kv_head` before computing tail), and DecoderLayer
    wiring/fallbacks."""
    eng = _make_engram_stub()
    assert eng.can_use_fused_mhc_post_pre() is True

    class _EngramSub(engram_mod.Engram):
        pass

    assert _make_engram_stub(cls=_EngramSub).can_use_fused_mhc_post_pre() is False

    for attr, bad_val in [
        ("hc_mult", 2),
        ("kv_shards", 2),
        ("use_sequence_parallel", True),
        ("_batch", object()),
        ("_gather_columns", object()),
        ("embed_tokens", SimpleNamespace(tp_size=2, dp_size=1)),
        ("embed_tokens", SimpleNamespace(tp_size=1, dp_size=2)),
    ]:
        orig = getattr(eng, attr)
        setattr(eng, attr, bad_val)
        assert eng.can_use_fused_mhc_post_pre() is False
        setattr(eng, attr, orig)

    # `can_use_engram_fused_mhc` requires pre_mix, bf16 residual, and SM12x prefill.
    bf16_res = torch.zeros((8, 4, 16), dtype=torch.bfloat16)
    fp16_res = torch.zeros((8, 4, 16), dtype=torch.float16)
    norm_w = torch.ones((16,), dtype=torch.bfloat16)
    pre_mix = torch.ones((8, 4), dtype=torch.float32)

    monkeypatch.setattr(mhc_mod, "_sm12x_prefill_mhc", lambda r, nw: True)
    assert mhc_mod.can_use_engram_fused_mhc(bf16_res, norm_w, pre_mix) is True
    assert mhc_mod.can_use_engram_fused_mhc(bf16_res, norm_w, None) is False
    assert mhc_mod.can_use_engram_fused_mhc(fp16_res, norm_w, pre_mix) is False
    monkeypatch.setattr(mhc_mod, "_sm12x_prefill_mhc", lambda r, nw: False)
    assert mhc_mod.can_use_engram_fused_mhc(bf16_res, norm_w, pre_mix) is False

    # Chunked `mhc_engram_fused_post_pre` pops kv_head_box and runs all head
    # chunks BEFORE invoking `compute_tail_kv()`, with VLLM_OPT13A_CHUNK_ROWS.
    monkeypatch.setenv("VLLM_OPT13A_CHUNK_ROWS", "128")
    assert mhc_mod._opt13a_engram_chunk_rows() == 128
    monkeypatch.setenv("VLLM_OPT13A_CHUNK_ROWS", "64")
    assert mhc_mod._opt13a_engram_chunk_rows() == 128  # clamped to >= 128
    monkeypatch.setenv("VLLM_OPT13A_CHUNK_ROWS", "bad")
    assert mhc_mod._opt13a_engram_chunk_rows() == mhc_mod.SM12X_PREFILL_MHC_CHUNK_ROWS
    monkeypatch.setenv("VLLM_OPT13A_CHUNK_ROWS", "128")

    events: list[tuple[str, int, bool]] = []
    num_tokens, dim = 300, 16
    head_rows = 200
    kv_head_box = [torch.ones((head_rows, 5 * dim), dtype=torch.bfloat16)]

    def _fake_fused(
        x_s,
        res_in,
        post_s,
        comb_s,
        pre_s,
        kv_s,
        q_w,
        k_w,
        nw,
        mask_s,
        res_out,
        layer_out,
        *,
        engram_eps,
        clamp_value,
        norm_eps,
        aux_out=None,
    ) -> None:
        del post_s, comb_s, pre_s, q_w, k_w, nw, mask_s, engram_eps, clamp_value
        del norm_eps
        assert kv_s.shape[0] == x_s.shape[0]
        res_out.copy_(res_in + 1.0)
        layer_out.copy_(x_s + 2.0)
        if aux_out is not None:
            aux_out.copy_(x_s + 3.0)
        events.append(("fused", int(x_s.shape[0]), aux_out is not None))

    def _fake_gemm(res_flat, fn, mixes, sqrsum, n_splits) -> None:
        del fn, mixes, sqrsum, n_splits
        events.append(("gemm", int(res_flat.shape[0]), False))

    def _fake_stats_finish(
        mixes,
        sqrsum,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        *,
        rms_numel,
        post,
        comb,
        pre,
    ) -> None:
        del mixes, sqrsum, hc_scale, hc_base, rms_eps, hc_pre_eps
        del hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat, rms_numel
        post.fill_(1.0)
        comb.fill_(2.0)
        pre.fill_(3.0)
        events.append(("stats", int(pre.shape[0]), False))

    def _compute_tail_kv() -> torch.Tensor:
        # `kv_head_box` must already be popped before tail is computed.
        assert kv_head_box == []
        events.append(("tail_wkv", num_tokens - head_rows, False))
        return torch.ones((num_tokens - head_rows, 5 * dim), dtype=torch.bfloat16)

    monkeypatch.setattr(engram_mod, "fused_mhc_post_engram_collapse_norm", _fake_fused)
    monkeypatch.setattr(
        mhc_warmup_mod, "compute_mhc_pre_num_splits", lambda input_size, m: 2
    )
    monkeypatch.setattr(deep_gemm_mod, "tf32_hc_prenorm_gemm", _fake_gemm)
    monkeypatch.setattr(ampere_mhc_mod, "mhc_stats_finish", _fake_stats_finish)

    x_in = torch.zeros((num_tokens, dim), dtype=torch.bfloat16)
    res_in = torch.zeros((num_tokens, 4, dim), dtype=torch.bfloat16)
    post_in = torch.zeros((num_tokens, 4, 1), dtype=torch.float32)
    comb_in = torch.zeros((num_tokens, 4, 4), dtype=torch.float32)
    pre_in = torch.zeros((num_tokens, 4), dtype=torch.float32)
    fn_w = torch.nn.Parameter(torch.zeros((24, 4 * dim), dtype=torch.float32))
    hc_scale = torch.nn.Parameter(torch.ones((3,), dtype=torch.float32))
    hc_base = torch.nn.Parameter(torch.zeros((24,), dtype=torch.float32))

    res_out, post_out, comb_out, layer_out, pre_out, aux_out = (
        mhc_mod.mhc_engram_fused_post_pre(
            x_in,
            res_in,
            post_in,
            comb_in,
            fn_w,
            hc_scale,
            hc_base,
            1e-6,
            1e-6,
            1e-6,
            2.0,
            1,
            pre_in,
            norm_w,
            1e-6,
            eng,
            kv_head_box,
            _compute_tail_kv,
            capture_aux=True,
        )
    )
    assert kv_head_box == []
    assert events == [
        ("fused", 128, True),
        ("gemm", 128, False),
        ("stats", 128, False),
        ("fused", 72, True),
        ("gemm", 72, False),
        ("stats", 72, False),
        ("tail_wkv", 100, False),
        ("fused", 100, True),
        ("gemm", 100, False),
        ("stats", 100, False),
    ]
    assert res_out.shape == (num_tokens, 4, dim)
    assert layer_out.shape == (num_tokens, dim)
    assert aux_out.shape == (num_tokens, dim)
    assert torch.all(post_out == 1.0)
    assert torch.all(comb_out == 2.0)
    assert torch.all(pre_out == 3.0)

    # Verify DecoderLayer.forward wires into 13A when enabled and falls back
    # when VLLM_OPT13A_ENGRAM_FUSED_MHC=0.
    class _StopAfterBoundary(Exception):
        pass

    path_taken: list[str] = []

    class _LayerEngram:
        layer_hash_index = 0

        def can_use_fused_mhc_post_pre(self) -> bool:
            return True

        def compute_wkv_unsharded(self, hash_ids: torch.Tensor) -> torch.Tensor:
            path_taken.append(f"wkv_unsharded:{hash_ids.shape[0]}")
            return torch.zeros((hash_ids.shape[0], 5 * dim), dtype=torch.bfloat16)

        def __call__(self, hidden_states, hash_ids, token_mask):
            del hash_ids, token_mask
            path_taken.append("legacy_engram")
            return hidden_states

    layer = object.__new__(dsv41_model.DeepseekV4DecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.engram = cast(Any, _LayerEngram())
    layer.weight_prefetch = None
    layer.ampere_mhc = False
    layer.mhc_overlap_max_tokens = 0
    layer.mhc_stream = None
    layer.fuse_mhc_all_reduce = False
    layer.use_sequence_parallel = False
    layer.token_parallel = False
    layer.token_parallel_step = False
    layer.hc_attn_fn = fn_w
    layer.hc_attn_scale = hc_scale
    layer.hc_attn_base = hc_base
    layer.rms_norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer.hc_post_alpha = 2.0
    layer.hc_sinkhorn_iters = 1
    layer.attn_norm = cast(Any, SimpleNamespace(weight=norm_w, variance_epsilon=1e-6))

    monkeypatch.setattr(dsv41_model, "has_pending_chunk_combine", lambda: False)
    monkeypatch.setattr(dsv41_model, "flush_pending_chunk_combine", lambda: None)
    monkeypatch.setattr(dsv41_model, "can_use_engram_fused_mhc", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def _fake_mhc_engram_fused(*args, **kwargs):
        del args, kwargs
        path_taken.append("opt13a_fused")
        raise _StopAfterBoundary()

    def _fake_mhc_post(x_arg, res_arg, post_arg, comb_arg):
        del x_arg, post_arg, comb_arg
        path_taken.append("legacy_mhc_post")
        return res_arg

    def _stop_legacy_pre(*args, **kwargs):
        del args, kwargs
        raise _StopAfterBoundary()

    monkeypatch.setattr(
        dsv41_model, "mhc_engram_fused_post_pre", _fake_mhc_engram_fused
    )
    monkeypatch.setattr(dsv41_model, "mhc_post_tilelang", _fake_mhc_post)
    monkeypatch.setattr(dsv41_model, "mhc_pre_delayed_tilelang", _stop_legacy_pre)

    hashes = torch.zeros((4, 1, 2), dtype=torch.int64)
    monkeypatch.setenv("VLLM_OPT13A_ENGRAM_FUSED_MHC", "1")
    with pytest.raises(_StopAfterBoundary):
        layer.forward(
            x_in[:4],
            torch.arange(4),
            None,
            pre_in[:4],
            post_in[:4],
            comb_in[:4],
            res_in[:4],
            engram_hashes=hashes,
        )
    assert path_taken == ["wkv_unsharded:4", "opt13a_fused"]

    path_taken.clear()
    monkeypatch.setenv("VLLM_OPT13A_ENGRAM_FUSED_MHC", "0")
    with pytest.raises(_StopAfterBoundary):
        layer.forward(
            x_in[:4],
            torch.arange(4),
            None,
            pre_in[:4],
            post_in[:4],
            comb_in[:4],
            res_in[:4],
            engram_hashes=hashes,
        )
    assert path_taken == ["legacy_mhc_post", "legacy_engram"]


# ---------------------------------------------------------------------------
# 13B: Hybrid Engram.wkv head=3328 split decision & env overrides
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_opt13b_hybrid_wkv_split_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default `head_rows=3328` split threshold (`>= head + 1024`),
    128-row alignment rounding, and `VLLM_OPT13B_*` env overrides."""
    monkeypatch.delenv("VLLM_OPT13B_HYBRID_WKV", raising=False)
    monkeypatch.delenv("VLLM_OPT13B_WKV_HEAD_ROWS", raising=False)
    assert engram_mod._opt13b_hybrid_wkv_enabled() is True
    assert engram_mod._opt13b_wkv_head_rows() == 3328

    monkeypatch.setenv("VLLM_OPT13B_WKV_HEAD_ROWS", "3400")
    assert engram_mod._opt13b_wkv_head_rows() == 3328
    monkeypatch.setenv("VLLM_OPT13B_WKV_HEAD_ROWS", "64")
    assert engram_mod._opt13b_wkv_head_rows() == 128
    monkeypatch.setenv("VLLM_OPT13B_WKV_HEAD_ROWS", "not-an-int")
    assert engram_mod._opt13b_wkv_head_rows() == 3328
    monkeypatch.delenv("VLLM_OPT13B_WKV_HEAD_ROWS", raising=False)

    eng = _make_engram_stub(dim=16, hc_mult=4)
    out_width = 5 * 16
    cublas_rows: list[int] = []

    def _fake_cublas_out(layer, x: torch.Tensor, out: torch.Tensor) -> bool:
        assert layer is eng.wkv
        cublas_rows.append(int(x.shape[0]))
        out.zero_()
        return True

    def _fake_embed(hash_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((int(hash_ids.shape[0]), 2, 8), dtype=torch.bfloat16)

    monkeypatch.setattr(
        b12x_mod, "apply_cublas_mxfp8_packed_linear_out", _fake_cublas_out
    )
    monkeypatch.setattr(engram_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(eng, "embed", _fake_embed)

    # Large prefill batch M=11040 >= 3328 + 1024 -> hybrid split (3328 + 7712).
    res_large = eng.try_precompute_wkv_cublas(
        _FakeCudaTensor(torch.zeros((11040, 2), dtype=torch.int64))
    )
    assert res_large is not None
    kv_head, emb_tail = res_large
    assert kv_head.shape == (3328, out_width)
    assert emb_tail is not None and emb_tail.shape == (11040 - 3328, 16)
    assert cublas_rows[-1] == 3328

    # Below threshold M=4351 (< 3328 + 1024) -> legacy 16-aligned full head.
    res_below = eng.try_precompute_wkv_cublas(
        _FakeCudaTensor(torch.zeros((4351, 2), dtype=torch.int64))
    )
    assert res_below is not None
    kv_below, tail_below = res_below
    assert kv_below.shape == (4336, out_width)
    assert tail_below is not None and tail_below.shape == (15, 16)
    assert cublas_rows[-1] == 4336

    # Env override `VLLM_OPT13B_WKV_HEAD_ROWS=2048` splits M=4096 at 2048.
    monkeypatch.setenv("VLLM_OPT13B_WKV_HEAD_ROWS", "2048")
    res_override = eng.try_precompute_wkv_cublas(
        _FakeCudaTensor(torch.zeros((4096, 2), dtype=torch.int64))
    )
    assert res_override is not None
    kv_ov, tail_ov = res_override
    assert kv_ov.shape == (2048, out_width)
    assert tail_ov is not None and tail_ov.shape == (2048, 16)

    # Disabling `VLLM_OPT13B_HYBRID_WKV=0` keeps all 11040 rows in cuBLASLt.
    monkeypatch.setenv("VLLM_OPT13B_HYBRID_WKV", "0")
    res_off = eng.try_precompute_wkv_cublas(
        _FakeCudaTensor(torch.zeros((11040, 2), dtype=torch.int64))
    )
    assert res_off is not None
    kv_off, tail_off = res_off
    assert kv_off.shape == (11040, out_width)
    assert tail_off is None


# ---------------------------------------------------------------------------
# 13C: `VLLM_OPT13C_WQB_CUBLAS=engram` & `in_flight_engram_lids` tracking
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_opt13c_wqb_cublas_routing_and_in_flight_engram_tracking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 13C cuBLASLt `wq_b` routing (`engram`/`l0`/`all`/`0`, aligned &
    unaligned tail fallback) and `DeepseekV4Model._run_layers` tracking of
    `in_flight_engram_lids` across upfront and deferred Engram prefetches."""
    n_out = 32
    attn: attn_mod.DeepseekV4Attention = object.__new__(
        cast(Any, attn_mod.DeepseekV4Attention)
    )
    torch.nn.Module.__init__(attn)
    attn.layer_id = 0
    attn._opt13c_engram_in_flight = False

    wq_b = _make_col_linear_stub(n_out)
    attn.wq_b = wq_b

    cublas_calls: list[int] = []
    wqb_fallback_calls: list[int] = []

    def _fake_cublas_out(layer, x: torch.Tensor, out: torch.Tensor) -> bool:
        assert layer is wq_b
        cublas_calls.append(int(x.shape[0]))
        out.fill_(2.0)
        return True

    def _fake_wqb_forward(x: torch.Tensor) -> torch.Tensor:
        wqb_fallback_calls.append(int(x.shape[0]))
        return torch.full((int(x.shape[0]), n_out), 3.0, dtype=x.dtype)

    monkeypatch.setattr(
        b12x_mod, "apply_cublas_mxfp8_packed_linear_out", _fake_cublas_out
    )
    monkeypatch.setattr(wq_b, "forward", _fake_wqb_forward)
    monkeypatch.setattr(attn_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    qr_small = _FakeCudaTensor(torch.zeros((4095, 16), dtype=torch.bfloat16))
    qr_aligned = _FakeCudaTensor(torch.zeros((4096, 16), dtype=torch.bfloat16))
    qr_unaligned = _FakeCudaTensor(torch.zeros((4101, 16), dtype=torch.bfloat16))

    # Default mode="engram": inactive unless `_opt13c_engram_in_flight=True`.
    monkeypatch.delenv("VLLM_OPT13C_WQB_CUBLAS", raising=False)
    out = attn._wq_b_proj(qr_aligned)
    assert cublas_calls == []
    assert wqb_fallback_calls == [4096]
    assert torch.all(out == 3.0)

    # With `_opt13c_engram_in_flight=True`: M < 4096 stays on wq_b; M=4096 uses
    # cuBLASLt; unaligned M=4101 splits head=4096 cuBLASLt + tail=5 wq_b.
    attn._opt13c_engram_in_flight = True
    cublas_calls.clear()
    wqb_fallback_calls.clear()
    attn._wq_b_proj(qr_small)
    assert cublas_calls == [] and wqb_fallback_calls == [4095]

    wqb_fallback_calls.clear()
    out_aligned = attn._wq_b_proj(qr_aligned)
    assert cublas_calls == [4096] and wqb_fallback_calls == []
    assert torch.all(out_aligned == 2.0)

    cublas_calls.clear()
    out_unaligned = attn._wq_b_proj(qr_unaligned)
    assert cublas_calls == [4101] and wqb_fallback_calls == []
    assert torch.all(out_unaligned == 2.0)

    # When apply_cublas_mxfp8_packed_linear_out declines unaligned M (e.g.,
    # VLLM_OPT14C_M_ALIGN=0), fall back to head=4096 cuBLASLt + tail=5 wq_b.
    def _fake_cublas_aligned_only(
        layer, x: torch.Tensor, out: torch.Tensor
    ) -> bool:
        if (int(x.shape[0]) % 16) != 0:
            return False
        return _fake_cublas_out(layer, x, out)

    monkeypatch.setattr(
        b12x_mod, "apply_cublas_mxfp8_packed_linear_out", _fake_cublas_aligned_only
    )
    cublas_calls.clear()
    wqb_fallback_calls.clear()
    out_unaligned_fb = attn._wq_b_proj(qr_unaligned)
    assert cublas_calls == [4096] and wqb_fallback_calls == [5]
    assert torch.all(out_unaligned_fb[:4096] == 2.0)
    assert torch.all(out_unaligned_fb[4096:] == 3.0)
    monkeypatch.setattr(
        b12x_mod, "apply_cublas_mxfp8_packed_linear_out", _fake_cublas_out
    )

    # Mode="l0" activates only on layer 0; mode="all" activates on any layer;
    # mode="0" disables even with in-flight Engram.
    attn._opt13c_engram_in_flight = False
    monkeypatch.setenv("VLLM_OPT13C_WQB_CUBLAS", "l0")
    cublas_calls.clear()
    attn.layer_id = 0
    assert attn._try_cublas_wq_b_opt13c(qr_aligned) is not None
    attn.layer_id = 1
    assert attn._try_cublas_wq_b_opt13c(qr_aligned) is None

    monkeypatch.setenv("VLLM_OPT13C_WQB_CUBLAS", "all")
    assert attn._try_cublas_wq_b_opt13c(qr_aligned) is not None

    attn._opt13c_engram_in_flight = True
    monkeypatch.setenv("VLLM_OPT13C_WQB_CUBLAS", "0")
    assert attn._try_cublas_wq_b_opt13c(qr_aligned) is None

    # Unbound `_wq_b_proj` on a minimal SimpleNamespace works without AttributeError.
    monkeypatch.delenv("VLLM_OPT13C_WQB_CUBLAS", raising=False)
    owner = cast(Any, SimpleNamespace(wq_b=wq_b))
    wqb_fallback_calls.clear()
    out_unbound = attn_mod.DeepseekV4Attention._wq_b_proj(owner, qr_aligned)
    assert wqb_fallback_calls == [4096]
    assert torch.all(out_unbound == 3.0)

    # Verify `_run_layers` updates `_opt13c_engram_in_flight` accurately across
    # L00 (upfront L01 prefetch) and L13 (deferred L14 prefetch).
    observed_flags: dict[int, bool] = {}

    class _FakeEngramPrefetch:
        def __init__(self, idx: int, has_stream: bool) -> None:
            self.layer_hash_index = idx
            self._prefetch_stream = object() if has_stream else None

        def prepare_embeddings(self, hashes: torch.Tensor) -> None:
            del hashes

    class _FakeLayer:
        def __init__(self, lid: int) -> None:
            self.lid = lid
            self.attn = SimpleNamespace(_opt13c_engram_in_flight=False)

        def __call__(
            self,
            hidden,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            *_args,
            **_kwargs,
        ):
            del positions, input_ids
            observed_flags[self.lid] = self.attn._opt13c_engram_in_flight
            return hidden, residual, post_mix, res_mix, pre_mix, None

    model = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    model.layers = [_FakeLayer(i) for i in range(16)]  # type: ignore[assignment]
    model.aux_hidden_state_layers = ()
    model.use_sequence_parallel = False
    model.token_parallel_step = False
    model.token_parallel_end = 0
    monkeypatch.setattr(model, "_mega_gate_metadata", lambda _ids: None)

    t = torch.zeros((2, 4))
    gathered = torch.zeros((2, 2, 3), dtype=torch.int64)
    model._run_layers(
        range(0, 16),
        t,
        torch.arange(2),
        None,
        t,
        t,
        t,
        t,
        {},
        deferred_engram_prep={13: [_FakeEngramPrefetch(1, has_stream=True)]},
        gathered_engram_hashes=gathered,
        in_flight_engram_lids={1},
    )
    assert observed_flags[0] is True
    assert observed_flags[1] is False
    for lid in range(2, 13):
        assert observed_flags[lid] is False
    assert observed_flags[13] is True
    assert observed_flags[14] is False
    assert observed_flags[15] is False


# ---------------------------------------------------------------------------
# 13D: `skip_next_mix=True` and `slot_slice` clamping + split WGC overlap
# ---------------------------------------------------------------------------


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("num_tokens", [64, 3000])
def test_opt13d_skip_next_mix_skips_gemm_and_stats(
    num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`skip_next_mix=True` runs `mhc_post_collapse` only, skips
    `tf32_hc_prenorm_gemm` and `mhc_stats_finish`, and returns 0-row mixes."""
    collapse_calls: list[int] = []

    def _fake_post_collapse(
        x_c,
        residual_c,
        post_c,
        comb_c,
        pre_c,
        norm_w,
        norm_eps,
        *,
        write_aux=False,
        vecs_per_thread=2,
        residual_out=None,
        layer_input=None,
        aux=None,
    ):
        del post_c, comb_c, pre_c, norm_w, norm_eps, vecs_per_thread
        collapse_calls.append(int(x_c.shape[0]))
        r_out = residual_out if residual_out is not None else residual_c.clone()
        l_out = layer_input if layer_input is not None else x_c.clone()
        r_out.copy_(residual_c + 1.0)
        l_out.copy_(x_c + 2.0)
        a_out = (
            aux
            if aux is not None
            else (x_c.clone() if write_aux else x_c.new_empty(0, x_c.shape[1]))
        )
        return r_out, l_out, a_out

    def _forbid(*args, **kwargs):
        raise AssertionError("skip_next_mix=True must not run next-mix GEMM/stats")

    monkeypatch.setattr(ampere_mhc_mod, "mhc_post_collapse", _fake_post_collapse)
    monkeypatch.setattr(ampere_mhc_mod, "mhc_stats_finish", _forbid)
    monkeypatch.setattr(deep_gemm_mod, "tf32_hc_prenorm_gemm", _forbid)
    monkeypatch.setattr(mhc_mod, "pop_pending_chunk_combine", lambda: None)

    dim = 16
    x = torch.zeros((num_tokens, dim), dtype=torch.bfloat16)
    res = torch.zeros((num_tokens, 4, dim), dtype=torch.bfloat16)
    post = torch.zeros((num_tokens, 4, 1), dtype=torch.float32)
    comb = torch.zeros((num_tokens, 4, 4), dtype=torch.float32)
    pre = torch.zeros((num_tokens, 4), dtype=torch.float32)
    norm_w = torch.ones((dim,), dtype=torch.bfloat16)

    res_out, post_out, comb_out, layer_out, pre_out, _ = (
        mhc_mod._sm12x_prefill_shifted_post_pre(
            x,
            res,
            post,
            comb,
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            1e-6,
            1e-6,
            1e-6,
            2.0,
            1,
            pre,
            norm_w,
            1e-6,
            skip_next_mix=True,
        )
    )
    assert collapse_calls == [num_tokens]
    assert res_out.shape == (num_tokens, 4, dim)
    assert layer_out.shape == (num_tokens, dim)
    assert post_out.shape == (0, 4, 1)
    assert comb_out.shape == (0, 4, 4)
    assert pre_out.shape == (0, 4)


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("num_slots", "ready_rows", "total_rows", "expected_head", "expected_tail"),
    [
        # slots < M (head full, tail truncated)
        (6, 4, 10, [0, 1, 2, 3], [4, 5]),
        # slots < ready_rows (head truncated, tail empty)
        (3, 6, 10, [0, 1, 2], []),
        # slots == 0 (both head and tail empty)
        (0, 6, 10, [], []),
    ],
)
def test_opt13d_slot_slice_clamping_edge_cases(
    num_slots: int,
    ready_rows: int,
    total_rows: int,
    expected_head: list[int],
    expected_tail: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `slot_slice` clamping across DeepseekCompressor (forward +
    insert_cache), DeepseekV4IndexerKWriter (_produce_k), and
    `_write_boundary_cache` when `slots < M`, `slots < ready_rows`, and
    `slots == 0`."""
    all_slots = torch.arange(num_slots, dtype=torch.int64)
    positions = torch.arange(total_rows, dtype=torch.int64)
    rotary = SimpleNamespace(cos_sin_cache=torch.zeros((16, 64), dtype=torch.float32))

    # 1. DeepseekCompressor.forward & insert_cache
    comp = object.__new__(comp_mod.DeepseekCompressor)
    torch.nn.Module.__init__(comp)
    comp.compress_ratio = 1
    comp.head_dim = 512
    comp.pcp_size = 1
    comp.pcp_rank = 0
    comp.state_cache = None
    comp.akr = None
    comp.footer_scales = True
    comp.k_cache_prefix = "k_cache"
    comp.norm = cast(
        Any,
        SimpleNamespace(
            weight=torch.ones((512,), dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
    )
    kv_cache_u8 = torch.zeros((2, 32, 528), dtype=torch.uint8)
    comp._static_forward_context = cast(
        Any, {"k_cache": SimpleNamespace(kv_cache=kv_cache_u8)}
    )

    fake_ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata=cast(
            Any,
            {
                "k_cache": SimpleNamespace(slot_mapping=all_slots),
                "idx_cache": SimpleNamespace(slot_mapping=all_slots),
                "b_cache": dsv41_model.DeepseekV4BoundaryCacheMetadata(
                    slot_mapping=all_slots
                ),
            },
        ),
        slot_mapping={},
    )
    monkeypatch.setattr(comp_mod, "get_forward_context", lambda: fake_ctx)
    monkeypatch.setattr(attn_mod, "get_forward_context", lambda: fake_ctx)
    monkeypatch.setattr(dsv41_model, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(dsv41_model, "get_forward_context", lambda: fake_ctx)

    comp_fwd_slots: list[tuple[list[int], list[int]]] = []

    def _fake_fused_save(
        kv_score,
        pos,
        state_cache,
        slot_mapping,
        query_start_loc,
        token_to_req_indices,
        norm_w,
        norm_eps,
        compress_ratio,
        latent,
        **kwargs,
    ) -> None:
        del kv_score, pos, state_cache, query_start_loc, token_to_req_indices
        del norm_w, norm_eps, compress_ratio, latent
        kv_sm = kwargs["kv_slot_mapping"]
        comp_fwd_slots.append((slot_mapping.tolist(), kv_sm.tolist()))

    comp_ins_slots: list[list[int]] = []

    def _fake_rope_insert(
        latent, pos, cos_sin, kv_cache, slot_mapping, compress_ratio, **kwargs
    ) -> None:
        del latent, pos, cos_sin, kv_cache, compress_ratio, kwargs
        comp_ins_slots.append(slot_mapping.tolist())

    monkeypatch.setattr(comp_mod, "fused_save_compress_norm", _fake_fused_save)
    monkeypatch.setattr(comp_mod, "rope_quant_insert", _fake_rope_insert)

    kv_score = torch.zeros((total_rows, 512), dtype=torch.float32)
    lat_h = comp.forward(
        kv_score[:ready_rows],
        positions[:ready_rows],
        rotary_emb=cast(Any, rotary),
        slot_slice=(0, ready_rows),
    )
    lat_t = comp.forward(
        kv_score[ready_rows:],
        positions[ready_rows:],
        rotary_emb=cast(Any, rotary),
        slot_slice=(ready_rows, total_rows),
    )
    assert comp_fwd_slots == [
        (expected_head, expected_head),
        (expected_tail, expected_tail),
    ]

    comp.insert_cache(lat_h, positions[:ready_rows], rotary, slot_slice=(0, ready_rows))
    comp.insert_cache(
        lat_t, positions[ready_rows:], rotary, slot_slice=(ready_rows, total_rows)
    )
    assert comp_ins_slots == [expected_head, expected_tail]

    # 2. DeepseekV4IndexerKWriter.insert_cache / _produce_k
    idx_slots_seen: list[list[int]] = []

    def _fake_idx_store(
        k_pre, pos, cos_sin, w, eps, kv_cache, slot_mapping, cr, use_fp4
    ) -> None:
        del k_pre, pos, cos_sin, w, eps, kv_cache, cr, use_fp4
        idx_slots_seen.append(slot_mapping.tolist())

    monkeypatch.setattr(attn_mod, "indexer_k_norm_rope_store", _fake_idx_store)

    kwriter = object.__new__(attn_mod.DeepseekV4IndexerKWriter)
    torch.nn.Module.__init__(kwriter)
    kwriter.k_cache = cast(
        Any, SimpleNamespace(prefix="idx_cache", kv_cache=torch.empty(0))
    )
    kwriter.wk = cast(Any, lambda lat: (lat, None))
    kwriter.k_norm = cast(
        Any, SimpleNamespace(weight=torch.ones(128), variance_epsilon=1e-6)
    )
    kwriter.compress_ratio = 1
    kwriter.use_fp4_kv = False

    kwriter.insert_cache(
        lat_h, positions[:ready_rows], cast(Any, rotary), slot_slice=(0, ready_rows)
    )
    kwriter.insert_cache(
        lat_t,
        positions[ready_rows:],
        cast(Any, rotary),
        slot_slice=(ready_rows, total_rows),
    )
    assert idx_slots_seen == [expected_head, expected_tail]

    # 3. `_write_boundary_cache`
    bcache_slots_seen: list[list[int]] = []
    bcache = SimpleNamespace(
        prefix="b_cache",
        store=lambda res, pm, sm: bcache_slots_seen.append(sm.tolist()),
    )
    res_all = torch.zeros((total_rows, 4, 16), dtype=torch.bfloat16)
    pm_all = torch.zeros((total_rows, 4), dtype=torch.float32)
    dsv41_model._write_boundary_cache(
        cast(Any, bcache),
        res_all[:ready_rows],
        pm_all[:ready_rows],
        positions[:ready_rows],
        None,
        None,
        False,
        row_slice=(0, ready_rows),
    )
    dsv41_model._write_boundary_cache(
        cast(Any, bcache),
        res_all[ready_rows:],
        pm_all[ready_rows:],
        positions[ready_rows:],
        None,
        None,
        False,
        row_slice=(ready_rows, total_rows),
    )
    assert bcache_slots_seen == [expected_head, expected_tail]
    # `attn_metadata` slot_mapping must remain unmutated.
    assert torch.equal(all_slots, torch.arange(num_slots, dtype=torch.int64))


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
def test_opt13d_encoder_boundary_split_publish_and_finally_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `DeepseekV4EncoderBoundaryLayer.write_global_cache` passes
    `skip_next_mix=True` and overlaps `(0, ready_rows)` before `finish_tail()`,
    always invoking `finish_tail()` even if the head publish raises."""
    layer = object.__new__(dsv41_model.DeepseekV4EncoderBoundaryLayer)
    torch.nn.Module.__init__(layer)
    layer.mhc_stream = None
    layer.mhc_overlap_max_tokens = 0
    layer.use_pcp = False
    layer.use_sequence_parallel = False
    layer.fuse_mhc_all_reduce = False
    layer.hc_attn_fn = torch.nn.Parameter(torch.empty(0))
    layer.hc_attn_scale = torch.nn.Parameter(torch.empty(0))
    layer.hc_attn_base = torch.nn.Parameter(torch.empty(0))
    layer.hc_attn_boundary_weight = None
    layer.rms_norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer.hc_post_alpha = 2.0
    layer.hc_sinkhorn_iters = 1
    layer.attn_norm = cast(
        Any, SimpleNamespace(weight=torch.ones(16), variance_epsilon=1e-6)
    )
    layer.boundary_cache = None

    writer = object.__new__(attn_mod.DeepseekV4GlobalCacheWriter)
    torch.nn.Module.__init__(writer)
    writer.compress_ratio = 1
    writer.compressor = cast(Any, SimpleNamespace(state_cache=None, akr=None))
    layer.attn = writer

    events: list[str] = []
    seen_skip_next_mix: list[bool] = []
    fail_head = [False]

    def _fake_shifted(
        x_in,
        res_in,
        post_in,
        comb_in,
        *args,
        defer_tail_out=None,
        skip_next_mix=False,
        **kwargs,
    ):
        del args, kwargs
        seen_skip_next_mix.append(bool(skip_next_mix))
        if defer_tail_out is not None:
            defer_tail_out.append((6, lambda: events.append("finish_tail")))
        return res_in, post_in, comb_in, x_in, torch.empty(0), torch.empty(0)

    def _fake_publish(
        attn,
        boundary_cache,
        positions,
        x_s,
        res_s,
        pre_s,
        group,
        full_positions,
        use_sp,
        mhc_stream,
        *,
        use_pcp=False,
        row_slice=None,
    ) -> None:
        del attn, boundary_cache, positions, x_s, res_s, pre_s, group
        del full_positions, use_sp, mhc_stream, use_pcp
        events.append(f"publish:{row_slice}")
        if fail_head[0] and row_slice == (0, 6):
            raise RuntimeError("head publish boom")

    monkeypatch.setenv("VLLM_OPT13D_SKIP_NEXT_MIX", "1")
    monkeypatch.setenv("VLLM_OPT13D_OVERLAP_WGC", "1")
    monkeypatch.setattr(dsv41_model.envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)
    monkeypatch.setattr(dsv41_model, "in_piecewise_cudagraph", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dsv41_model, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        dsv41_model,
        "get_forward_context",
        lambda: ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}),
    )
    monkeypatch.setattr(dsv41_model, "mhc_shifted_post_pre", _fake_shifted)
    monkeypatch.setattr(dsv41_model, "_publish_encoder_boundary_caches", _fake_publish)

    x = torch.zeros((10, 16), dtype=torch.bfloat16)
    pos = torch.arange(10, dtype=torch.int64)
    pre = torch.zeros((10, 4), dtype=torch.float32)
    post = torch.zeros((10, 4, 1), dtype=torch.float32)
    comb = torch.zeros((10, 4, 4), dtype=torch.float32)
    res = torch.zeros((10, 4, 16), dtype=torch.bfloat16)

    layer.write_global_cache(x, pos, pre, post, comb, res)
    assert seen_skip_next_mix == [True]
    assert events == ["publish:(0, 6)", "finish_tail", "publish:(6, 10)"]

    # Exception in head publish must still execute `finish_tail()`.
    events.clear()
    fail_head[0] = True
    with pytest.raises(RuntimeError, match="head publish boom"):
        layer.write_global_cache(x, pos, pre, post, comb, res)
    assert events == ["publish:(0, 6)", "finish_tail"]

    # Disabling `VLLM_OPT13D_SKIP_NEXT_MIX=0` and `VLLM_OPT13D_OVERLAP_WGC=0`.
    events.clear()
    seen_skip_next_mix.clear()
    fail_head[0] = False
    monkeypatch.setenv("VLLM_OPT13D_SKIP_NEXT_MIX", "0")
    monkeypatch.setenv("VLLM_OPT13D_OVERLAP_WGC", "0")
    layer.write_global_cache(x, pos, pre, post, comb, res)
    assert seen_skip_next_mix == [False]
    assert events == ["publish:None"]
