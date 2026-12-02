# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for decode sparse-indexer side-stream overlap & fused_indexer_q."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import vllm.models.deepseek_v32.attention as attn_mod
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLAPrefillMetadata,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillMetadata,
)
from vllm.v1.attention.backends.mla.indexer_overlap import IndexerOverlapPlan
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute


@pytest.mark.parametrize(
    "blocker",
    [
        None,
        "cuda",
        "use_pcp",
        "shardq_active",
        "tensor_parallel_scoring",
        "num_decodes",
        "num_decode_tokens",
        "has_prefill_chunks",
    ],
)
def test_overlap_plan_is_built_from_batch_eligibility(blocker):
    batch = dict(
        cuda=True,
        use_pcp=False,
        shardq_active=False,
        tensor_parallel_scoring=False,
        num_decodes=4,
        num_decode_tokens=16,
        has_prefill_chunks=False,
    )
    if blocker == "cuda":
        batch[blocker] = False
    elif blocker in ("num_decodes", "num_decode_tokens"):
        batch[blocker] = 0
    elif blocker is not None:
        batch[blocker] = True
    plan = IndexerOverlapPlan.for_batch(**batch)
    assert plan is (
        IndexerOverlapPlan.DECODE if blocker is None else IndexerOverlapPlan.DISABLED
    )


@pytest.mark.parametrize(
    "blocker",
    [
        None,
        "dbo_active",
        "compiling",
        "piecewise_capture",
        "attention_reads_sparse_indices",
        "attention_has_tokens",
        "attention_gathers_context",
    ],
)
def test_overlap_plan_preserves_runtime_stream_constraints(blocker):
    state = dict(
        dbo_active=False,
        compiling=False,
        piecewise_capture=False,
        attention_reads_sparse_indices=True,
        attention_has_tokens=True,
        attention_gathers_context=False,
    )
    if blocker is not None:
        state[blocker] = not state[blocker]
    assert IndexerOverlapPlan.DECODE.permits_execution(**state) == (blocker is None)
    assert not IndexerOverlapPlan.DISABLED.permits_execution(**state)


@pytest.mark.parametrize(
    "state",
    [
        "planned",
        "empty_prefill",
        "mixed_prefill",
        "disabled",
        "dbo",
        "piecewise",
        "full_capture",
        "mha",
        "dense_skip",
    ],
)
def test_attention_consumes_planned_decode_metadata(monkeypatch, state):
    rows = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([16], dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int64)
    blocks = torch.zeros((1, 1), dtype=torch.int32)
    indexer = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=16,
        slot_mapping=slots,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=blocks,
            seq_lens=seq_lens,
            decode_lens=torch.ones(1, dtype=torch.int32),
            requires_padding=False,
            schedule_metadata=torch.empty(0, dtype=torch.int32),
        ),
        overlap_plan=IndexerOverlapPlan.for_batch(
            cuda=True,
            use_pcp=False,
            shardq_active=False,
            tensor_parallel_scoring=False,
            num_decodes=1,
            num_decode_tokens=1,
            has_prefill_chunks=False,
        ),
    )
    if state == "disabled":
        indexer = replace(indexer, overlap_plan=IndexerOverlapPlan.DISABLED)
    elif state == "mixed_prefill":
        indexer = replace(
            indexer,
            prefill=DeepseekV32IndexerPrefillMetadata(chunks=[object()]),  # type: ignore[list-item]
        )
    elif state == "empty_prefill":
        indexer = replace(indexer, prefill=DeepseekV32IndexerPrefillMetadata(chunks=[]))
    attention: MLACommonMetadata = MLACommonMetadata(
        num_reqs=1,
        max_query_len=1,
        max_seq_len=16,
        num_actual_tokens=1,
        query_start_loc=rows,
        slot_mapping=slots,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
    )
    dense_attention = replace(
        attention,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        prefill=SparseMLAPrefillMetadata(
            block_table=blocks,
            query_start_loc=rows,
            max_query_len=1,
            route=SparseMLAPrefillRoute.DENSE_MHA,
        ),
    )
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={"indexer": indexer, "dense": dense_attention},
        slot_mapping={},
        cudagraph_runtime_mode=(
            CUDAGraphMode.FULL if state == "full_capture" else CUDAGraphMode.PIECEWISE
        ),
    )
    monkeypatch.setattr(attn_mod, "dbo_enabled", lambda: state == "dbo")
    # Exercise vLLM's capture lifecycle with CUDA's native graph mocked.
    capture = state in ("piecewise", "full_capture")
    with (
        patch("torch.cuda.CUDAGraph"),
        patch("torch.cuda.is_current_stream_capturing", return_value=capture),
        BreakableCUDAGraphCapture() if capture else nullcontext(),
    ):
        selected = attn_mod.DeepseekV32Attention._get_overlap_decode_indexer_metadata(
            "indexer",
            True,
            dense_attention if state == "mha" else attention,
            context,
            "dense" if state == "dense_skip" else "",
        )
    assert selected is (
        indexer if state in ("planned", "empty_prefill", "full_capture") else None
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
