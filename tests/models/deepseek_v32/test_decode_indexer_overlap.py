# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for decode sparse-indexer side-stream overlap & fused_indexer_q."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import vllm.models.deepseek_v32.attention as attn_mod
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata


def _make_stub_attn(
    *,
    use_pcp: bool = False,
    dcp_world_size: int = 8,
    use_sparse_mha: bool = False,
    dense_mha_layer: str = "",
) -> attn_mod.DeepseekV32Attention:
    attn = object.__new__(attn_mod.DeepseekV32Attention)
    torch.nn.Module.__init__(attn)
    attn.use_pcp = use_pcp
    attn.indexer = SimpleNamespace(k_cache=SimpleNamespace(prefix="idx_k_0"))
    attn.impl = SimpleNamespace(dcp_world_size=dcp_world_size)
    attn._dense_mha_metadata_layer_name = dense_mha_layer
    attn._use_sparse_mha = lambda _m: use_sparse_mha  # type: ignore[method-assign]
    return attn


def _make_decode_idx_meta(
    *, num_decodes: int = 4, num_decode_tokens: int = 16, has_prefill: bool = False
) -> DeepseekV32IndexerMetadata:
    decode = SimpleNamespace()  # non-None decode stub
    prefill = SimpleNamespace(chunks=[object()]) if has_prefill else None
    meta = object.__new__(DeepseekV32IndexerMetadata)
    meta.num_decodes = num_decodes
    meta.num_decode_tokens = num_decode_tokens
    meta.decode = decode  # type: ignore[assignment]
    meta.prefill = prefill  # type: ignore[assignment]
    return meta


def test_overlap_decode_indexer_guards(monkeypatch: pytest.MonkeyPatch):
    """Verify every safety guard for side-stream decode indexer overlap."""
    monkeypatch.setattr(attn_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(attn_mod, "dbo_enabled", lambda: False)
    monkeypatch.setattr(attn_mod.envs, "VLLM_SPARSE_INDEXER_TP_SPLIT", False)

    attn = _make_stub_attn()
    idx_meta = _make_decode_idx_meta()
    layer_meta = SimpleNamespace(
        num_actual_tokens=16, shardq=None, dcp_prefill_gather=None
    )
    fc = SimpleNamespace(
        attn_metadata={"idx_k_0": idx_meta},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
    )

    # Pure decode in FULL mode -> eligible.
    assert (
        attn._get_overlap_decode_indexer_metadata(True, True, layer_meta, fc)
        is idx_meta
    )

    # Disabled on has_indexer=False, prepare_mqa_query=False, PCP, DBO, sparse_mha.
    assert (
        attn._get_overlap_decode_indexer_metadata(False, True, layer_meta, fc) is None
    )
    assert (
        attn._get_overlap_decode_indexer_metadata(True, False, layer_meta, fc) is None
    )
    assert (
        _make_stub_attn(use_pcp=True)._get_overlap_decode_indexer_metadata(
            True, True, layer_meta, fc
        )
        is None
    )
    assert (
        _make_stub_attn(use_sparse_mha=True)._get_overlap_decode_indexer_metadata(
            True, True, layer_meta, fc
        )
        is None
    )
    monkeypatch.setattr(attn_mod, "dbo_enabled", lambda: True)
    assert attn._get_overlap_decode_indexer_metadata(True, True, layer_meta, fc) is None
    monkeypatch.setattr(attn_mod, "dbo_enabled", lambda: False)

    # Disabled on prefill / mixed batch / shardq / dcp_prefill_gather / zero tokens.
    fc_prefill = SimpleNamespace(
        attn_metadata={"idx_k_0": _make_decode_idx_meta(has_prefill=True)},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    assert (
        attn._get_overlap_decode_indexer_metadata(True, True, layer_meta, fc_prefill)
        is None
    )
    for bad_layer_meta in (
        SimpleNamespace(num_actual_tokens=0, shardq=None, dcp_prefill_gather=None),
        SimpleNamespace(num_actual_tokens=16, shardq=object(), dcp_prefill_gather=None),
        SimpleNamespace(num_actual_tokens=16, shardq=None, dcp_prefill_gather=object()),
    ):
        assert (
            attn._get_overlap_decode_indexer_metadata(True, True, bad_layer_meta, fc)
            is None
        )

    # Disabled during piecewise BreakableCUDAGraphCapture, allowed in FULL capture.
    fake_cap = SimpleNamespace(_capturing=True)
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "current", classmethod(lambda cls: fake_cap)
    )
    fc_pw = SimpleNamespace(
        attn_metadata={"idx_k_0": idx_meta},
        cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
    )
    assert (
        attn._get_overlap_decode_indexer_metadata(True, True, layer_meta, fc_pw) is None
    )
    assert (
        attn._get_overlap_decode_indexer_metadata(True, True, layer_meta, fc)
        is idx_meta
    )
    monkeypatch.setattr(
        BreakableCUDAGraphCapture, "current", classmethod(lambda cls: None)
    )

    # Disabled when VLLM_SPARSE_INDEXER_TP_SPLIT=1 with dcp_world_size==1 and TP>1.
    monkeypatch.setattr(attn_mod.envs, "VLLM_SPARSE_INDEXER_TP_SPLIT", True)
    monkeypatch.setattr(attn_mod, "get_tensor_model_parallel_world_size", lambda: 8)
    assert (
        _make_stub_attn(dcp_world_size=1)._get_overlap_decode_indexer_metadata(
            True, True, layer_meta, fc
        )
        is None
    )
    # Still allowed when dcp_world_size > 1 (TP split only applies when DCP=1).
    assert (
        attn._get_overlap_decode_indexer_metadata(True, True, layer_meta, fc)
        is idx_meta
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("index_rope_interleave", [True, False])
@pytest.mark.parametrize("force_triton", [False, True])
def test_fused_indexer_q_bit_exact_against_fused_q(
    monkeypatch: pytest.MonkeyPatch,
    index_rope_interleave: bool,
    force_triton: bool,
):
    """`fused_indexer_q` (CuTeDSL SM100+ and Triton fallback) matches `fused_q`
    bit-for-bit on both `index_q_fp8` and `index_weights_out`."""
    from vllm.models.deepseek_v32.common.kernels import fused_indexer_q, fused_q
    from vllm.models.deepseek_v32.nvidia.ops import fused_q_cutedsl

    if force_triton:
        monkeypatch.setattr(
            fused_q_cutedsl, "is_fused_q_cutedsl_supported", lambda *a, **kw: False
        )
        monkeypatch.setattr(
            fused_q_cutedsl,
            "is_fused_indexer_q_cutedsl_supported",
            lambda *a, **kw: False,
        )

    device = torch.device("cuda")
    torch.manual_seed(217)
    num_tokens, num_q_heads, num_idx_heads = 32, 8, 32
    positions = torch.randint(0, 4096, (num_tokens,), dtype=torch.int64, device=device)
    q_pe = torch.randn(num_tokens, num_q_heads, 64, dtype=torch.bfloat16, device=device)
    ql_nope = torch.randn(
        num_tokens, num_q_heads, 512, dtype=torch.bfloat16, device=device
    )
    cos_sin = torch.randn(4096, 64, dtype=torch.float32, device=device)
    index_q = torch.randn(
        num_tokens, num_idx_heads, 128, dtype=torch.bfloat16, device=device
    )
    index_weights = torch.randn(
        num_tokens, num_idx_heads, dtype=torch.bfloat16, device=device
    )
    q_scale = torch.ones(1, dtype=torch.float32, device=device)
    softmax_scale = 128.0**-0.5
    head_scale = 32.0**-0.5

    ref_q_fp8, ref_w_out, _ = fused_q(
        positions,
        q_pe,
        cos_sin,
        index_q,
        cos_sin,
        ql_nope,
        q_scale,
        index_weights,
        softmax_scale,
        head_scale,
        has_indexer=True,
        index_rope_interleave=index_rope_interleave,
        quantize_mqa=False,
    )
    got_q_fp8, got_w_out = fused_indexer_q(
        positions,
        index_q,
        cos_sin,
        index_weights,
        softmax_scale,
        head_scale,
        index_rope_interleave=index_rope_interleave,
    )
    assert torch.equal(got_q_fp8.view(torch.uint8), ref_q_fp8.view(torch.uint8))
    assert torch.equal(got_w_out, ref_w_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_side_stream_overlap_full_cudagraph_500_replays_bit_exact():
    """Verify side-stream fork/join (`wq_b + fused_indexer_q` vs `q_b + fused_q`)
    coexists cleanly with `L2Prefetcher` inside a FULL CUDA Graph across 500
    replays and matches sequential execution bit-for-bit."""
    from vllm.model_executor.layers.fused_moe.l2_prefetch import get_l2_prefetcher
    from vllm.models.deepseek_v32.common.kernels import fused_indexer_q, fused_q

    device = torch.device("cuda")
    torch.manual_seed(2170)
    M = 64
    q_c = torch.randn(M, 2048, dtype=torch.bfloat16, device=device)
    w_q_b = torch.randn(8 * 256, 2048, dtype=torch.bfloat16, device=device) * 0.02
    w_wq_b = torch.randn(32 * 128, 2048, dtype=torch.bfloat16, device=device) * 0.02
    positions = torch.randint(0, 2048, (M,), dtype=torch.int64, device=device)
    cos_sin = torch.randn(2048, 64, dtype=torch.float32, device=device)
    idx_w = torch.randn(M, 32, dtype=torch.bfloat16, device=device)
    q_scale = torch.ones(1, dtype=torch.float32, device=device)
    ql_nope = torch.randn(M, 8, 512, dtype=torch.bfloat16, device=device)
    prefetch_w = torch.randn(1024, 1024, dtype=torch.bfloat16, device=device)
    prefetcher = get_l2_prefetcher()

    def _run_seq():
        q = torch.nn.functional.linear(q_c, w_q_b).view(M, 8, 256)
        _, qp = q.split([192, 64], dim=-1)
        iq = torch.nn.functional.linear(q_c, w_wq_b).view(M, 32, 128)
        return fused_q(
            positions,
            qp,
            cos_sin,
            iq,
            cos_sin,
            ql_nope,
            q_scale,
            idx_w,
            128.0**-0.5,
            32.0**-0.5,
            has_indexer=True,
            index_rope_interleave=True,
            quantize_mqa=False,
        )

    out_iq = torch.empty(M, 32, 128, dtype=torch.float8_e4m3fn, device=device)
    out_iw = torch.empty(M, 32, dtype=torch.float32, device=device)
    out_mqa = torch.empty(M, 8, 64, dtype=torch.bfloat16, device=device)

    def _run_overlap():
        main_s = torch.cuda.current_stream(device)
        side_s, ev_fork, ev_join = attn_mod._get_indexer_overlap_state(device, main_s)
        ev_fork.record(main_s)
        side_s.wait_event(ev_fork)
        with torch.cuda.stream(side_s):
            iq = torch.nn.functional.linear(q_c, w_wq_b).view(M, 32, 128)
            iq_fp8, iw_out = fused_indexer_q(
                positions,
                iq,
                cos_sin,
                idx_w,
                128.0**-0.5,
                32.0**-0.5,
                index_rope_interleave=True,
            )
            out_iq.copy_(iq_fp8)
            out_iw.copy_(iw_out)
            ev_join.record(side_s)
        q = torch.nn.functional.linear(q_c, w_q_b).view(M, 8, 256)
        _, qp = q.split([192, 64], dim=-1)
        fused_q(
            positions,
            qp,
            cos_sin,
            None,
            None,
            ql_nope,
            q_scale,
            None,
            0.0,
            0.0,
            has_indexer=False,
            index_rope_interleave=True,
            quantize_mqa=False,
            q_pe_out=out_mqa,
        )
        main_s.wait_event(ev_join)
        if prefetcher is not None and prefetcher.fork((prefetch_w,)):
            prefetcher.join()

    ref_iq, ref_iw, ref_mqa = _run_seq()
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            _run_overlap()
        capture_stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=capture_stream):
            _run_overlap()
        for _ in range(500):
            g.replay()
        capture_stream.synchronize()

    assert torch.equal(out_iq.view(torch.uint8), ref_iq.view(torch.uint8))
    assert torch.equal(out_iw, ref_iw)
    assert torch.equal(out_mqa, ref_mqa)
