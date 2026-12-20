# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Wave 7B prefill bundle (7B-1 through 7B-5)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
from vllm.distributed.device_communicators.pcie_transport import (
    PcieCollectiveRouter,
    TransportContext,
)
from vllm.model_executor.layers.activation import SituAndMul
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    gate_sigmoid_mul_mxfp8_swizzled_reference,
    mxfp8_quantize_b12x_swizzled_reference,
    situ_and_mul_mxfp8_swizzled_reference,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.sparse_indexer.prefill import run_prefill
from vllm.models.kimi_k3.nvidia.dsa import KimiK3DSAIndexer
from vllm.models.kimi_k3.nvidia.model import (
    KimiMLP,
    KimiMoE,
    _sp_all_gather_hidden_list,
)
from vllm.models.kimi_k3.nvidia.ops import dsa_indexer as dsa_indexer_ops
from vllm.models.kimi_k3.nvidia.ops import dsa_indexer_mxfp4 as dsa_indexer_mxfp4_ops
from vllm.v1.attention.backends.mla import (
    flashinfer_mla_sparse_sm120 as sm120_mla,
)
from vllm.v1.attention.backends.mla.indexer import (
    DCPIndexerKVGatherMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)


class _FnModule(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def forward(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


def _make_situ_and_mul(
    beta: float = 1.0, linear_beta: float | None = None
) -> SituAndMul:
    op = SituAndMul.__new__(SituAndMul)
    torch.nn.Module.__init__(op)
    op.beta = float(beta)
    op.linear_beta = None if linear_beta is None else float(linear_beta)
    return op


def _dequant_b12x_swizzled(
    codes: torch.Tensor, scales_1d: torch.Tensor, num_tokens: int, width: int
) -> torch.Tensor:
    """Invert `F8_128x4` 1D swizzled UE8M0 scales and E4M3 codes to FP32."""
    padded_n = codes.shape[1]
    m_tiles = (codes.shape[0] + 127) // 128
    k_tiles = padded_n // 128
    sf_5d = scales_1d.view(m_tiles, k_tiles, 32, 4, 4)
    # Undo permute(0, 3, 2, 1, 4) -> (m_tiles, 4 [r4], 32 [r32], k_tiles, 4 [k4])
    sf_2d = (
        sf_5d.permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(m_tiles * 128, padded_n // 32)[:num_tokens]
    )
    scale_f32 = (sf_2d.to(torch.int32) << 23).view(torch.float32)
    vals = codes[:num_tokens].to(torch.float32).view(num_tokens, padded_n // 32, 32)
    return (vals * scale_f32[..., None]).view(num_tokens, padded_n)[:, :width]


# ---------------------------------------------------------------------------
# 7B-1: _sp_all_gather_hidden_list
# ---------------------------------------------------------------------------


def test_sp_all_gather_splits_when_packed_exceeds_dma_ring_limit(monkeypatch):
    """4 x 112 MiB packed (448 MiB) > 128 MiB DMA limit -> 4 per-tensor AGs."""
    tp_size = 8
    local_rows = 2048
    hidden = 3584
    full_tokens = 16380

    # Allocate tiny tensors whose logical nbytes we control via a thin wrapper
    # or real bf16 tensors scaled down with matching max_numel.
    # Use 64 x 256 bf16 (32 KiB/rank -> 256 KiB gathered per tensor, 1 MiB packed)
    # and set max_numel so max_dma_bytes = 512 KiB (single <= 512 KiB < packed).
    local_rows = 64
    hidden = 256
    full_tokens = 500
    tensors = [
        torch.arange(local_rows * hidden, dtype=torch.bfloat16).view(local_rows, hidden)
        + i
        for i in range(4)
    ]
    fake_ring = SimpleNamespace(disabled=False, max_numel=(512 << 10) // 2)
    fake_tp = SimpleNamespace(
        world_size=tp_size,
        device_communicator=SimpleNamespace(pcie_dma_ring=fake_ring),
    )
    calls: list[tuple[int, int]] = []

    def fake_sp_ag(t: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(t.shape))
        return t.repeat(tp_size, 1)

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.get_tp_group", lambda: fake_tp
    )
    monkeypatch.setattr("vllm.models.kimi_k3.nvidia.model.sp_all_gather", fake_sp_ag)

    out = _sp_all_gather_hidden_list(tensors, full_tokens)
    assert len(calls) == 4
    assert all(c == (local_rows, hidden) for c in calls)
    assert len(out) == 4
    for i, t in enumerate(out):
        assert t.shape == (full_tokens, hidden)
        torch.testing.assert_close(t, tensors[i].repeat(tp_size, 1)[:full_tokens])


def test_sp_all_gather_keeps_packed_for_small_decode_batch(monkeypatch):
    """Decode batch well below DMA limit stays a single cat + sp_all_gather."""
    tp_size = 8
    local_rows = 8
    hidden = 256
    full_tokens = 60
    tensors = [torch.randn(local_rows, hidden, dtype=torch.bfloat16) for _ in range(4)]
    fake_ring = SimpleNamespace(disabled=False, max_numel=(128 << 20) // 2)
    fake_tp = SimpleNamespace(
        world_size=tp_size,
        device_communicator=SimpleNamespace(pcie_dma_ring=fake_ring),
    )
    calls: list[tuple[int, int]] = []

    def fake_sp_ag(t: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(t.shape))
        return t.repeat(tp_size, 1)

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.get_tp_group", lambda: fake_tp
    )
    monkeypatch.setattr("vllm.models.kimi_k3.nvidia.model.sp_all_gather", fake_sp_ag)

    out = _sp_all_gather_hidden_list(tensors, full_tokens)
    assert calls == [(local_rows, hidden * 4)]
    for i, t in enumerate(out):
        assert t.shape == (full_tokens, hidden)
        torch.testing.assert_close(t, tensors[i].repeat(tp_size, 1)[:full_tokens])


# ---------------------------------------------------------------------------
# 7B-2: Pure-prefill DCP KV-gather compact query slicing & skip_topk_clear
# ---------------------------------------------------------------------------


def _make_dcp_chunk(
    token_start: int,
    token_end: int,
    dcp_world_size: int,
    dcp_rank: int,
    *,
    with_gather: bool = True,
    total_seq_lens: int = 128,
) -> DeepseekV32IndexerPrefillChunkMetadata:
    chunk_rows = token_end - token_start
    shard_q_rows = (chunk_rows + dcp_world_size - 1) // dcp_world_size
    local_q_start = min(dcp_rank * shard_q_rows, chunk_rows)
    local_q_end = min(local_q_start + shard_q_rows, chunk_rows)
    kv_gather = (
        DCPIndexerKVGatherMetadata(
            shard_rows=64,
            num_shard_rows=64,
            shard_req_starts=torch.tensor([0, 64], dtype=torch.int32),
            cp_interleave=1,
            local_q_start=local_q_start,
            local_q_end=local_q_end,
            shard_q_rows=shard_q_rows,
            local_cu_seqlen_ks=torch.zeros(
                max(0, local_q_end - local_q_start), dtype=torch.int32
            ),
            local_cu_seqlen_ke=torch.full(
                (max(0, local_q_end - local_q_start),),
                total_seq_lens,
                dtype=torch.int32,
            ),
            local_cu_seqlens_q=None,
            local_q_causal_offsets=None,
            compress_ratio=1,
        )
        if with_gather
        else None
    )
    return DeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.zeros((1, 4), dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(chunk_rows, dtype=torch.int32),
        cu_seqlen_ke=torch.full((chunk_rows,), total_seq_lens, dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, total_seq_lens], dtype=torch.int32),
        total_seq_lens=total_seq_lens,
        token_start=token_start,
        token_end=token_end,
        token_to_seq=torch.zeros(chunk_rows, dtype=torch.int32),
        num_reqs=1,
        max_seqlen_k=total_seq_lens,
        max_global_seqlen_k=total_seq_lens,
        local_cu_seq_lens=torch.tensor(
            [0, total_seq_lens // dcp_world_size], dtype=torch.int32
        ),
        local_total_seq_lens=total_seq_lens // dcp_world_size,
        max_local_total_seq_lens=total_seq_lens // dcp_world_size,
        dcp_kv_gather=kv_gather,
    )


def _make_stub_indexer(
    *,
    dcp_world_size: int = 8,
    topk_tokens: int = 16,
    buf_cols: int = 16,
    use_pcp: bool = False,
    use_shardq: bool = False,
) -> KimiK3DSAIndexer:
    idx = KimiK3DSAIndexer.__new__(KimiK3DSAIndexer)
    torch.nn.Module.__init__(idx)
    idx.use_fused_k_insert = True
    idx.dcp_world_size = dcp_world_size
    idx.use_pcp = use_pcp
    idx.topk_tokens = topk_tokens
    idx.topk_indices_buffer = torch.full((2048, buf_cols), -1, dtype=torch.int32)
    idx.dcp_rank = 0
    idx.k_cache = SimpleNamespace(
        prefix="layer.0.k_cache",
        use_shardq=use_shardq,
        kv_cache=torch.ones((1, 16, 132), dtype=torch.uint8),
    )
    return idx


def _make_meta(
    chunks: list[DeepseekV32IndexerPrefillChunkMetadata],
    *,
    num_tokens: int,
    num_decodes: int = 0,
    num_decode_tokens: int = 0,
) -> DeepseekV32IndexerMetadata:
    return DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([c.total_seq_lens for c in chunks], dtype=torch.int32),
        max_seq_len=max(c.total_seq_lens for c in chunks),
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_prefills=len(chunks),
        num_prefill_tokens=num_tokens - num_decode_tokens,
        prefill=DeepseekV32IndexerPrefillMetadata(chunks=chunks),
    )


def test_dcp_kv_gather_plan_single_chunk_and_multichunk(monkeypatch):
    idx = _make_stub_indexer(dcp_world_size=8, topk_tokens=16, buf_cols=16)

    # Single chunk: returns zero-copy slice + skip_topk_clear=True
    c0 = _make_dcp_chunk(0, 1024, dcp_world_size=8, dcp_rank=3)
    meta = _make_meta([c0], num_tokens=1024)
    fc = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        attn_metadata={"layer.0.k_cache": meta},
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.dsa.get_forward_context", lambda: fc
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    rows, skip_clear = idx._dcp_kv_gather_plan(1024, torch.device("cpu"))
    assert rows == slice(384, 512)
    assert skip_clear is True

    # Multi-chunk non-divisible: exact concatenated indices across chunks
    c1 = _make_dcp_chunk(0, 501, dcp_world_size=8, dcp_rank=2)
    c2 = _make_dcp_chunk(501, 1003, dcp_world_size=8, dcp_rank=2)
    meta_mc = _make_meta([c1, c2], num_tokens=1003)
    fc.attn_metadata = {"layer.0.k_cache": meta_mc}
    rows_mc, skip_clear_mc = idx._dcp_kv_gather_plan(1003, torch.device("cpu"))
    assert isinstance(rows_mc, torch.Tensor)
    expected = torch.cat(
        [
            torch.arange(c1.dcp_kv_gather.local_q_start, c1.dcp_kv_gather.local_q_end),
            torch.arange(
                501 + c2.dcp_kv_gather.local_q_start,
                501 + c2.dcp_kv_gather.local_q_end,
            ),
        ]
    )
    torch.testing.assert_close(rows_mc, expected)
    assert skip_clear_mc is True


def test_dcp_kv_gather_plan_safety_fallbacks(monkeypatch):
    idx = _make_stub_indexer(dcp_world_size=8, topk_tokens=16, buf_cols=16)

    # Tail chunk missing dcp_kv_gather -> disabled cleanly
    c1 = _make_dcp_chunk(0, 512, dcp_world_size=8, dcp_rank=0, with_gather=True)
    c2 = _make_dcp_chunk(512, 600, dcp_world_size=8, dcp_rank=0, with_gather=False)
    meta = _make_meta([c1, c2], num_tokens=600)
    fc = SimpleNamespace(
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        attn_metadata={"layer.0.k_cache": meta},
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.dsa.get_forward_context", lambda: fc
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert idx._dcp_kv_gather_plan(600, torch.device("cpu")) == (None, False)

    # Mixed batch (num_decodes > 0) -> disabled
    c_only = _make_dcp_chunk(0, 512, dcp_world_size=8, dcp_rank=0, with_gather=True)
    meta_mixed = _make_meta(
        [c_only], num_tokens=513, num_decodes=1, num_decode_tokens=1
    )
    fc.attn_metadata = {"layer.0.k_cache": meta_mixed}
    assert idx._dcp_kv_gather_plan(513, torch.device("cpu")) == (None, False)

    # CUDA graph replay mode -> disabled
    meta_pure = _make_meta([c_only], num_tokens=512)
    fc.attn_metadata = {"layer.0.k_cache": meta_pure}
    fc.cudagraph_runtime_mode = CUDAGraphMode.FULL
    assert idx._dcp_kv_gather_plan(512, torch.device("cpu")) == (None, False)

    # CUDA graph warmup (is_current_stream_capturing() == False) -> disabled
    from vllm.forward_context import cudagraph_capture_warmup
    from vllm.platforms import current_platform

    fc.cudagraph_runtime_mode = CUDAGraphMode.NONE
    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        assert idx._dcp_kv_gather_plan(512, torch.device("cpu")) == (None, False)

    # CUDA graph stream capture -> disabled
    monkeypatch.setattr(current_platform, "is_current_stream_capturing", lambda: True)
    assert idx._dcp_kv_gather_plan(512, torch.device("cpu")) == (None, False)


@pytest.mark.parametrize(
    "chunk_spans,dcp_world_size,dcp_rank",
    [
        ([(0, 65)], 4, 1),  # 1-chunk non-divisible
        ([(0, 35), (35, 73)], 4, 2),  # multi-chunk non-divisible
        ([(0, 10)], 8, 7),  # local_m == 0 tail rank
    ],
)
def test_run_prefill_compact_dcp_kv_gather_matches_full(
    monkeypatch, chunk_spans, dcp_world_size, dcp_rank
):
    """Compact `q_quant`/`weights` feeds the exact same local slices to the
    scorer as full `q_quant`/`weights` and never skips collectives on empty rank."""
    num_tokens = chunk_spans[-1][1]
    num_heads = 4
    head_dim = 128
    topk_tokens = 8
    chunks = [
        _make_dcp_chunk(s, e, dcp_world_size, dcp_rank, total_seq_lens=64)
        for s, e in chunk_spans
    ]
    meta = _make_meta(chunks, num_tokens=num_tokens)
    fc = SimpleNamespace(
        attn_metadata={"k": meta},
        no_compile_layers={},
    )

    class _FakeWS:
        def get_simultaneous(self, *specs):
            return [torch.zeros(shape, dtype=dtype) for shape, dtype in specs]

    class _FakeGatherWS:
        def get_slot(self, ubatch_id, shard_rows):
            shard = torch.zeros((shard_rows, 132), dtype=torch.uint8)
            gathered = torch.zeros(
                (dcp_world_size * shard_rows, 132), dtype=torch.uint8
            )
            return shard, gathered

    seen_calls: list[dict] = []

    class _FakeScorer:
        @classmethod
        def for_gathered_prefill(cls, num_rows, *args, **kwargs):
            obj = cls()
            obj.num_rows = num_rows
            return obj

        def score_gathered_prefill(
            self,
            q_local,
            q_scale_local,
            k_quant,
            k_scale,
            weights_local,
            local_topk_valid,
            *args,
        ):
            seen_calls.append(
                {
                    "num_rows": self.num_rows,
                    "q_local": q_local.clone(),
                    "weights_local": weights_local.clone(),
                }
            )
            # Encode row checksum into local_topk_valid to verify output parity.
            local_topk_valid.copy_(
                weights_local[:, :1].to(torch.int32).expand_as(local_topk_valid)
            )

    ag_calls: list[int] = []

    def _fake_ag_topk(local_topk, out, wire_positions, dcp_group, **kwargs):
        ag_calls.append(out.shape[0])
        out.fill_(42)

    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill.current_workspace_manager",
        lambda: _FakeWS(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill.use_sm120_dsa_indexer",
        lambda *a, **kw: False,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.get_dcp_group",
        lambda: SimpleNamespace(world_size=dcp_world_size),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.get_indexer_dcp_gather_workspace",
        lambda *a, **kw: _FakeGatherWS(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.pack_local_indexer_kv",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.dcp_all_gather_into",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.deinterleave_indexer_kv",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.IndexerScorer",
        _FakeScorer,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.all_gather_topk_indices",
        _fake_ag_topk,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill_gather.mqa_logits_use_mx_scales",
        lambda: False,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.sparse_indexer.prefill.mqa_logits_use_mx_scales",
        lambda: False,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    q_full = torch.arange(num_tokens * num_heads * head_dim, dtype=torch.int8).view(
        num_tokens, num_heads, head_dim
    )
    w_full = torch.arange(num_tokens * num_heads, dtype=torch.float32).view(
        num_tokens, num_heads
    )
    kv_cache = torch.zeros((4, 16, 132), dtype=torch.uint8)
    buf_full = torch.full((num_tokens, topk_tokens), -1, dtype=torch.int32)

    run_prefill(
        meta,
        fc,
        "k",
        kv_cache,
        q_full,
        None,
        w_full,
        buf_full,
        head_dim=head_dim,
        quant_block_size=head_dim,
        topk_tokens=topk_tokens,
        max_model_len=4096,
        use_fp4_cache=False,
        dcp_rank=dcp_rank,
        dcp_world_size=dcp_world_size,
        cp_kv_cache_interleave_size=1,
        dcp_direct_topk_max_rows=0,
        candidate_blocks=None,
        candidate_block_size=0,
        candidate_write=False,
        topk_backend="auto",
        logits_dtype=torch.float32,
        fused_mqa_topk=False,
    )
    full_calls = list(seen_calls)
    full_ag = list(ag_calls)
    seen_calls.clear()
    ag_calls.clear()

    # Build compact q/w identically to KimiK3DSAIndexer._dcp_kv_gather_plan
    local_indices = [
        torch.arange(
            c.token_start + c.dcp_kv_gather.local_q_start,
            c.token_start + c.dcp_kv_gather.local_q_end,
            dtype=torch.long,
        )
        for c in chunks
        if c.dcp_kv_gather.local_q_end > c.dcp_kv_gather.local_q_start
    ]
    if local_indices:
        row_idx = torch.cat(local_indices)
        q_compact = q_full[row_idx]
        w_compact = w_full[row_idx]
    else:
        q_compact = q_full[:0]
        w_compact = w_full[:0]

    buf_compact = torch.full((num_tokens, topk_tokens), -1, dtype=torch.int32)
    run_prefill(
        meta,
        fc,
        "k",
        kv_cache,
        q_compact,
        None,
        w_compact,
        buf_compact,
        head_dim=head_dim,
        quant_block_size=head_dim,
        topk_tokens=topk_tokens,
        max_model_len=4096,
        use_fp4_cache=False,
        dcp_rank=dcp_rank,
        dcp_world_size=dcp_world_size,
        cp_kv_cache_interleave_size=1,
        dcp_direct_topk_max_rows=0,
        candidate_blocks=None,
        candidate_block_size=0,
        candidate_write=False,
        topk_backend="auto",
        logits_dtype=torch.float32,
        fused_mqa_topk=False,
    )

    assert ag_calls == full_ag == [e - s for s, e in chunk_spans]
    assert len(seen_calls) == len(full_calls)
    for got, exp in zip(seen_calls, full_calls):
        assert got["num_rows"] == exp["num_rows"]
        torch.testing.assert_close(got["q_local"], exp["q_local"])
        torch.testing.assert_close(got["weights_local"], exp["weights_local"])
    torch.testing.assert_close(buf_compact, buf_full)


def test_k_norm_quant_insert_skip_topk_clear_grid(monkeypatch):
    """skip_topk_clear=True launches (num_tokens, 1) instead of (num_tokens, 2)."""
    grids_fp8: list[tuple[int, int]] = []
    grids_fp4: list[tuple[int, int]] = []

    class _FakeKernel:
        def __init__(self, sink):
            self._sink = sink

        def __getitem__(self, grid):
            self._sink.append(grid)
            return lambda *args, **kwargs: None

    monkeypatch.setattr(
        dsa_indexer_ops, "_indexer_k_norm_quant_insert_kernel", _FakeKernel(grids_fp8)
    )
    monkeypatch.setattr(dsa_indexer_ops, "mqa_logits_use_mx_scales", lambda: False)
    monkeypatch.setattr(
        dsa_indexer_mxfp4_ops,
        "_mxfp4_k_norm_quant_insert_kernel",
        _FakeKernel(grids_fp4),
    )
    fake_triton = SimpleNamespace(
        next_power_of_2=lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()
    )
    monkeypatch.setattr(dsa_indexer_ops, "triton", fake_triton)
    monkeypatch.setattr(dsa_indexer_mxfp4_ops, "triton", fake_triton)

    k = torch.zeros((64, 128), dtype=torch.bfloat16)
    w = torch.ones(128, dtype=torch.float32)
    b = torch.zeros(128, dtype=torch.float32)
    slots = torch.arange(64, dtype=torch.int64)
    topk_buf = torch.empty((64, 2048), dtype=torch.int32)
    kv_fp8 = torch.zeros((8, 16, 132), dtype=torch.uint8)
    kv_fp4 = torch.zeros((8, 16, 68), dtype=torch.uint8)

    dsa_indexer_ops.indexer_k_norm_quant_insert(
        k, w, b, 1e-6, slots, kv_fp8, topk_buf, 64, skip_topk_clear=False
    )
    dsa_indexer_ops.indexer_k_norm_quant_insert(
        k, w, b, 1e-6, slots, kv_fp8, topk_buf, 64, skip_topk_clear=True
    )
    assert grids_fp8 == [(64, 2), (64, 1)]

    dsa_indexer_mxfp4_ops.mxfp4_k_norm_quant_insert(
        k, w, b, 1e-6, slots, kv_fp4, topk_buf, 64, skip_topk_clear=False
    )
    dsa_indexer_mxfp4_ops.mxfp4_k_norm_quant_insert(
        k, w, b, 1e-6, slots, kv_fp4, topk_buf, 64, skip_topk_clear=True
    )
    assert grids_fp4 == [(64, 2), (64, 1)]


# ---------------------------------------------------------------------------
# 7B-3: Lossless non-BF16 AG bypasses lossy compressed ag_codec curve
# ---------------------------------------------------------------------------


def test_pcie_router_raw_uint8_ag_bypasses_lossy_ag_codec_curve():
    """With ag_codec='mxfp8_ring' calibrated against BF16 codec overhead,
    a 2 MiB uint8 DCP gather (compressed=False) must still route to DMA while
    BF16 compressed gathers respect the curve and tiny <256 KiB stay on NCCL."""
    # Curve says nccl below 8 MiB, dma_ring at >= 8 MiB (calibrated for mxfp8_ring).
    ag_curve = StrategyCurve.from_items([(1 << 20, "nccl"), (8 << 20, "dma_ring")])

    class _FakeRing:
        sharded_min_bytes = 1 << 20
        ag_codec = "mxfp8_ring"
        curves = {"all_gather": ag_curve}

        def supports_sharded(self, inp, full_numel, *, min_bytes=1):
            return full_numel * 2 <= (128 << 20)

    router = PcieCollectiveRouter(world_size=8, dma_ring=_FakeRing())

    # 2 MiB full gather (256 KiB per rank) in uint8 -> bypasses lossy curve -> True
    u8_2mb = torch.empty((256 << 10,), dtype=torch.uint8)
    assert router.can_dma_gather(u8_2mb, TransportContext.SM_FREE, allow_subfloor=True)

    # Same 2 MiB in bfloat16 -> uses compressed mxfp8_ring -> respects curve -> False
    bf16_2mb = torch.empty((128 << 10,), dtype=torch.bfloat16)
    assert not router.can_dma_gather(
        bf16_2mb, TransportContext.SM_FREE, allow_subfloor=True
    )

    # 16 MiB in bfloat16 -> above curve crossover -> True
    bf16_16mb = torch.empty((1 << 20,), dtype=torch.bfloat16)
    assert router.can_dma_gather(
        bf16_16mb, TransportContext.SM_FREE, allow_subfloor=False
    )

    # 64 KiB full gather in uint8 -> below 256 KiB subfloor -> False
    u8_64kb = torch.empty((8 << 10,), dtype=torch.uint8)
    assert not router.can_dma_gather(
        u8_64kb, TransportContext.SM_FREE, allow_subfloor=True
    )


# ---------------------------------------------------------------------------
# 7B-4: SITU + gate*sigmoid MXFP8 numerical accuracy & dispatch wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("linear_beta", [25.0, None])
@pytest.mark.parametrize("padded_width", [0, 256])
def test_situ_and_mul_mxfp8_reference_accuracy_and_overflow_safety(
    linear_beta, padded_width
):
    """Exact SITU formula + extreme magnitudes (±50, ±100, ±1e4) never produce
    NaN/Inf and reconstruct BF16 SITU accurately from F8_128x4 swizzled scales."""
    torch.manual_seed(7)
    m, n = 135, 128
    m_pad = (m + 15) & ~15
    x = torch.randn((m, 2 * n), dtype=torch.bfloat16) * 2.5
    # Inject extreme values in dedicated group 0 to verify tanh overflow protection
    x[0, :32] = torch.tensor([50.0, -50.0, 100.0, -100.0] * 8, dtype=torch.bfloat16)
    x[0, n : n + 32] = torch.tensor(
        [100.0, -100.0, 1e4, -1e4] * 8, dtype=torch.bfloat16
    )
    x[1, :] = 0.0  # all-zero row -> UE8M0 scale = 127

    codes, scales = situ_and_mul_mxfp8_swizzled_reference(
        x, beta=1.0, linear_beta=linear_beta, padded_width=padded_width, m_pad=m_pad
    )
    eff_n = padded_width if padded_width > 0 else n
    assert codes.shape == (m_pad, eff_n)
    assert codes.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.uint8
    assert scales.shape == (((m_pad + 127) // 128) * (eff_n // 128) * 512,)

    recon = _dequant_b12x_swizzled(codes, scales, m, n)
    assert torch.isfinite(recon).all()

    ref_act = (
        _make_situ_and_mul(beta=1.0, linear_beta=linear_beta).forward_native(x).float()
    )
    assert torch.isfinite(ref_act).all()
    # Compare against per-group scale (FP8 E4M3 has 3 mantissa bits -> <=6.25% step).
    group_amax = (
        ref_act.view(m, n // 32, 32)
        .abs()
        .amax(dim=-1, keepdim=True)
        .expand(m, n // 32, 32)
        .reshape(m, n)
    )
    rel_err = (recon - ref_act).abs() / group_amax.clamp_min(1e-3)
    assert rel_err.max().item() < 0.08
    # Normal rows also satisfy tight element-wise accuracy on significant values.
    normal_rel = (recon[2:] - ref_act[2:]).abs() / ref_act[2:].abs().clamp_min(0.1)
    assert normal_rel.max().item() < 0.08
    # Zero row stays exact zero
    assert (recon[1] == 0.0).all()
    # Padded rows & padded columns stay zero
    if m_pad > m:
        assert (codes[m:].to(torch.float32) == 0.0).all()
    if padded_width > n:
        assert (codes[:, n:].to(torch.float32) == 0.0).all()


def test_gate_sigmoid_mul_mxfp8_reference_accuracy():
    torch.manual_seed(11)
    m, k = 140, 256
    m_pad = (m + 15) & ~15
    attn_out = torch.randn((m, k), dtype=torch.bfloat16)
    gate = torch.randn((m, k), dtype=torch.bfloat16) * 4.0
    gate[0, :4] = torch.tensor([50.0, -50.0, 100.0, -100.0], dtype=torch.bfloat16)

    codes, scales = gate_sigmoid_mul_mxfp8_swizzled_reference(
        attn_out, gate, m_pad=m_pad
    )
    assert codes.shape == (m_pad, k)
    recon = _dequant_b12x_swizzled(codes, scales, m, k)
    assert torch.isfinite(recon).all()

    ref = (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).float()
    rel_err = (recon - ref).abs() / ref.abs().clamp_min(1e-3)
    assert rel_err.max().item() < 0.08

    # Also cross-check mxfp8_quantize_b12x_swizzled_reference matches identical codes
    codes2, scales2 = mxfp8_quantize_b12x_swizzled_reference(
        ref.to(torch.bfloat16), m_pad=m_pad
    )
    torch.testing.assert_close(codes.view(torch.uint8), codes2.view(torch.uint8))
    torch.testing.assert_close(scales, scales2)


def test_kimi_mlp_process_weights_and_fused_situ_dispatch(monkeypatch):
    """KimiMLP enables prequantized down_proj for B12xMxfp8LinearKernel+SituAndMul
    and routes through situ_and_mul_mxfp8_swizzled instead of unfused act_fn."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel

    mlp = KimiMLP.__new__(KimiMLP)
    torch.nn.Module.__init__(mlp)
    mlp.shard_sequence_parallel = False
    mlp.gemm_rs_ar = None
    mlp.act_fn = _make_situ_and_mul(beta=1.0, linear_beta=25.0)
    mlp._down_proj_padded_k = 0
    mlp._can_fuse_down_proj_mxfp8 = False

    down_proj = RowParallelLinear.__new__(RowParallelLinear)
    torch.nn.Module.__init__(down_proj)
    down_proj.input_is_parallel = True
    down_proj.bias = None
    down_proj.requires_unquantized_input = False
    down_proj.quant_method = SimpleNamespace(
        kernel=B12xMxfp8LinearKernel.__new__(B12xMxfp8LinearKernel)
    )
    down_proj.b12x_mxfp8_packed_weight = SimpleNamespace(
        in_features=3072, padded_in_features=3072
    )
    down_proj.b12x_mxfp8_padded_k_weight = None
    mlp.down_proj = down_proj

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.current_platform.is_cuda", lambda: True
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.current_platform.is_device_capability_family",
        lambda fam: fam == 120,
    )

    mlp.process_weights_after_loading()
    assert mlp._can_fuse_down_proj_mxfp8 is True
    assert getattr(down_proj, "prequantized_input", False) is True

    # Verify forward dispatches into situ_and_mul_mxfp8_swizzled and hands
    # QuantizedActivation straight to down_proj.
    fake_qa = QuantizedActivation(
        data=torch.zeros((64, 3072), dtype=torch.float8_e4m3fn),
        scale=torch.zeros((1 * 24 * 512,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((64, 3072)),
        quant_key=kMxfp8Dynamic,
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    gu_out = torch.zeros((64, 6144), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    mlp.gate_up_proj = _FnModule(lambda inp: (gu_out, None))

    fused_calls: list[dict] = []

    def _fake_situ_mxfp8(x, *, beta=1.0, linear_beta=None, padded_width=0):
        fused_calls.append(
            {"shape": tuple(x.shape), "beta": beta, "linear_beta": linear_beta}
        )
        return fake_qa

    down_inputs: list[object] = []
    mlp.down_proj = _FnModule(
        lambda inp: (
            down_inputs.append(inp) or torch.zeros((64, 3584), dtype=torch.bfloat16),
            None,
        )
    )

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation.situ_and_mul_mxfp8_swizzled",
        _fake_situ_mxfp8,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.torch.cuda.is_current_stream_capturing",
        lambda: False,
    )

    out = mlp.forward(torch.zeros((64, 3584), dtype=torch.bfloat16))
    assert out.shape == (64, 3584)
    assert fused_calls == [{"shape": (64, 6144), "beta": 1.0, "linear_beta": 25.0}]
    assert down_inputs == [fake_qa]


def test_kimi_moe_shares_single_mxfp8_quant_across_down_and_shared(monkeypatch):
    """KimiMoE quantizes hidden_states ONCE and shares the QuantizedActivation
    between routed_expert_down_proj and shared_experts_input while gate stays BF16."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel

    def _make_mxfp8_linear(in_feat: int):
        lin = torch.nn.Module()
        lin.bias = None
        lin.requires_unquantized_input = False
        lin.quant_method = SimpleNamespace(
            kernel=B12xMxfp8LinearKernel.__new__(B12xMxfp8LinearKernel)
        )
        lin.b12x_mxfp8_packed_weight = SimpleNamespace(
            in_features=in_feat, padded_in_features=in_feat
        )
        return lin

    moe = KimiMoE.__new__(KimiMoE)
    torch.nn.Module.__init__(moe)
    moe.use_mega_moe = False
    moe.routed_expert_down_proj = _make_mxfp8_linear(3584)
    se = torch.nn.Module()
    se.shard_sequence_parallel = False
    se.gate_up_proj = _make_mxfp8_linear(3584)
    moe.shared_experts = se
    moe.experts = SimpleNamespace()
    moe._can_share_mxfp8_input = False
    moe._down_proj_stream = None
    moe._down_proj_events = (None, None)

    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.current_platform.is_cuda", lambda: True
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.current_platform.is_device_capability_family",
        lambda fam: fam == 120,
    )

    moe.process_weights_after_loading()
    assert moe._can_share_mxfp8_input is True
    assert getattr(moe.routed_expert_down_proj, "prequantized_input", False) is True
    assert getattr(se.gate_up_proj, "prequantized_input", False) is True

    # Shard sequence parallel must disable shared quant
    se.shard_sequence_parallel = True
    moe.process_weights_after_loading()
    assert moe._can_share_mxfp8_input is False
    se.shard_sequence_parallel = False
    moe.process_weights_after_loading()
    assert moe._can_share_mxfp8_input is True

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    hidden = torch.zeros((64, 3584), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    shared_qa = QuantizedActivation(
        data=torch.zeros((64, 3584), dtype=torch.float8_e4m3fn),
        scale=torch.zeros((1 * 28 * 512,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((64, 3584)),
        quant_key=kMxfp8Dynamic,
    )

    quant_calls: list[int] = []

    def _fake_quant(x):
        quant_calls.append(x.shape[0])
        return shared_qa

    seen: dict[str, object] = {}
    moe.gate = _FnModule(
        lambda x: (
            seen.__setitem__("gate", x) or torch.zeros((64, 912), dtype=torch.bfloat16),
            None,
        )
    )
    moe.routed_expert_down_proj = _FnModule(
        lambda x: (
            seen.__setitem__("down_proj", x)
            or torch.zeros((64, 1536), dtype=torch.bfloat16),
            None,
        )
    )
    moe.experts = _FnModule(
        lambda *, hidden_states, router_logits, shared_experts_input: (
            seen.__setitem__("shared_experts_input", shared_experts_input)
            or torch.zeros((64, 3584), dtype=torch.bfloat16)
        )
    )

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation.quantize_mxfp8_activation_swizzled",
        _fake_quant,
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.nvidia.model.torch.cuda.is_current_stream_capturing",
        lambda: False,
    )

    out = moe.forward(hidden)
    assert out.shape == (64, 3584)
    assert quant_calls == [64]
    assert isinstance(seen["gate"], torch.Tensor)
    assert seen["gate"].data_ptr() == hidden.data_ptr()
    assert seen["gate"].dtype == torch.bfloat16
    assert seen["down_proj"] is shared_qa
    assert seen["shared_experts_input"] is shared_qa


def test_mla_wrapper_fuses_gate_sigmoid_mul_mxfp8(monkeypatch):
    """MultiHeadLatentAttentionWrapper fuses `attn_out * sigmoid(gate)` + MXFP8
    into `o_proj` on SM120 B12xMxfp8LinearKernel."""
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper

    wrapper = MultiHeadLatentAttentionWrapper.__new__(MultiHeadLatentAttentionWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.q_lora_rank = None
    wrapper.kv_lora_rank = 512
    wrapper.qk_nope_head_dim = 512
    wrapper.qk_rope_head_dim = 64
    wrapper.qk_head_dim = 576
    wrapper.v_head_dim = 512
    wrapper.num_heads = 12
    wrapper.rotary_emb = None
    wrapper.indexer = None
    wrapper.is_sparse = False
    wrapper.skip_topk = True
    wrapper.fuse_qkv_rmsnorm = False
    wrapper.dcp_q_replicate = False
    wrapper._can_fuse_gate_o_proj_mxfp8 = False

    o_proj = torch.nn.Module()
    o_proj.bias = None
    o_proj.input_is_parallel = True
    o_proj.requires_unquantized_input = False
    o_proj.quant_method = SimpleNamespace(
        kernel=B12xMxfp8LinearKernel.__new__(B12xMxfp8LinearKernel)
    )
    o_proj.b12x_mxfp8_packed_weight = SimpleNamespace(
        in_features=6144, padded_in_features=6144
    )
    wrapper.o_proj = o_proj
    wrapper.g_proj = torch.nn.Module()

    monkeypatch.setattr(
        "vllm.model_executor.layers.mla.current_platform.is_cuda", lambda: True
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.mla.current_platform.is_device_capability_family",
        lambda fam: fam == 120,
    )

    wrapper.process_weights_after_loading()
    assert wrapper._can_fuse_gate_o_proj_mxfp8 is True
    assert getattr(o_proj, "prequantized_input", False) is True

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    m = 64
    attn_out = torch.zeros((m, 6144), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    gate_out = torch.zeros((m, 6144), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    fused_qa = QuantizedActivation(
        data=torch.zeros((m, 6144), dtype=torch.float8_e4m3fn),
        scale=torch.zeros((1 * 48 * 512,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((m, 6144)),
        quant_key=kMxfp8Dynamic,
    )

    wrapper.kv_a_proj_with_mqa = _FnModule(
        lambda h: (
            torch.zeros((m, 576), dtype=torch.bfloat16),
            None,
        )
    )
    wrapper.kv_a_layernorm = _FnModule(lambda x: x)
    wrapper.q_proj = _FnModule(
        lambda h: (
            torch.zeros((m, 12 * 576), dtype=torch.bfloat16),
            None,
        )
    )
    wrapper.mla_attn = _FnModule(lambda *a, **kw: attn_out)
    wrapper.g_proj = _FnModule(lambda h: (gate_out, None))
    o_seen: list[object] = []
    wrapper.o_proj = _FnModule(
        lambda x: (
            o_seen.append(x) or torch.zeros((m, 3584), dtype=torch.bfloat16),
            None,
        )
    )

    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.utils.mxfp8_activation.gate_sigmoid_mul_mxfp8_swizzled",
        lambda a, g: fused_qa,
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.mla.torch.cuda.is_current_stream_capturing",
        lambda: False,
    )

    out = wrapper.forward(
        torch.arange(m, dtype=torch.int64),
        torch.zeros((m, 3584), dtype=torch.bfloat16),
    )
    assert out.shape == (m, 3584)
    assert o_seen == [fused_qa]


# ---------------------------------------------------------------------------
# 7B-5: Dynamic H=12 probe in FlashInferMLASparseSM120Impl._run_sparse_kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("native_h12,expected_q_heads", [(True, 12), (False, 16)])
def test_sm120_sparse_mla_dynamic_h12_probe(monkeypatch, native_h12, expected_q_heads):
    """When FlashInfer C++ planner supports H=12, _run_sparse_kernel passes
    12 heads directly without F.pad; when absent (old AOT), pads 12 -> 16."""
    sm120_mla._sm120_fp8_prefill_supports_heads.cache_clear()

    def _resolve_model_type(d_qk, fmt):
        assert d_qk == 576, f"expected absorbed d_qk=576, got {d_qk}"
        return 0

    fake_exec = types.ModuleType("flashinfer.mla._sparse_mla_sm120._execution")
    fake_exec.resolve_model_type = _resolve_model_type
    fake_policy = types.ModuleType("flashinfer.mla._sparse_mla_sm120._policy")
    fake_policy._PREFILL_IMPL_AUTO = 0
    fake_policy.prefill_variant = lambda mt, heads, topk, pbs, has_extra, pref: (
        1 if (native_h12 and heads == 12) else None
    )
    fake_pkg = types.ModuleType("flashinfer.mla._sparse_mla_sm120")
    fake_pkg._execution = fake_exec
    fake_pkg._policy = fake_policy

    with mock.patch.dict(
        sys.modules,
        {
            "flashinfer": types.ModuleType("flashinfer"),
            "flashinfer.mla": types.ModuleType("flashinfer.mla"),
            "flashinfer.mla._sparse_mla_sm120": fake_pkg,
            "flashinfer.mla._sparse_mla_sm120._execution": fake_exec,
            "flashinfer.mla._sparse_mla_sm120._policy": fake_policy,
        },
    ):
        impl = sm120_mla.FlashInferMLASparseSM120Impl.__new__(
            sm120_mla.FlashInferMLASparseSM120Impl
        )
        impl.kv_cache_dtype = "fp8_ds_mla"
        impl.kv_lora_rank = 512
        impl.qk_nope_head_dim = 128
        impl.qk_rope_head_dim = 64
        impl.kv_scale_format = "auto"
        impl.scale = 1.0
        impl.need_to_return_lse_for_decode = False

        seen_heads: list[int] = []

        def _fake_fi_call(*, query, out, **kwargs):
            seen_heads.append(int(query.shape[2]))
            out.fill_(1.0)

        monkeypatch.setattr(
            "vllm.utils.flashinfer.flashinfer_trtllm_batch_decode_with_kv_cache_mla",
            _fake_fi_call,
        )
        monkeypatch.setattr(
            sm120_mla,
            "_get_workspace_buffer",
            lambda dev: torch.empty(16, dtype=torch.uint8),
        )

        q = torch.randn((128, 12, 576), dtype=torch.bfloat16)
        kv_cache = torch.zeros((4, 64, 656), dtype=torch.uint8)
        topk_idx = torch.zeros((128, 2048), dtype=torch.int32)

        out, lse = impl._run_sparse_kernel(
            q, kv_cache, topk_idx, valid_counts=None, return_lse=False, is_decode=False
        )
        assert seen_heads == [expected_q_heads]
        assert out.shape == (128, 12, 512)
        assert lse is None

    sm120_mla._sm120_fp8_prefill_supports_heads.cache_clear()


@pytest.mark.parametrize("native_h96", [True, False])
@pytest.mark.parametrize("return_lse", [True, False])
def test_sm120_sparse_mla_h96_probe_and_early_q_in_release(
    monkeypatch, native_h96, return_lse
):
    """Verify H=96 (TP8 x DCP8 gathered query):
    1. When FlashInfer supports HEAD(96), `_sm120_fp8_prefill_supports_heads`
       returns True for both `return_lse=True` and `return_lse=False` (5th arg
       to `prefill_variant` is `has_extra=False`), running with 96 heads directly.
    2. When falling back to 128 heads (`native_h96=False`), padded `q_in` is
       released BEFORE `output[:, :96, :].contiguous()` allocates.
    """
    import weakref

    sm120_mla._sm120_fp8_prefill_supports_heads.cache_clear()

    seen_policy_args: list[tuple] = []

    def _resolve_model_type(d_qk, fmt):
        assert d_qk == 576, f"expected absorbed d_qk=576, got {d_qk}"
        return 0

    fake_exec = types.ModuleType("flashinfer.mla._sparse_mla_sm120._execution")
    fake_exec.resolve_model_type = _resolve_model_type
    fake_policy = types.ModuleType("flashinfer.mla._sparse_mla_sm120._policy")
    fake_policy._PREFILL_IMPL_AUTO = 0

    def _prefill_variant(mt, heads, topk, pbs, has_extra, pref):
        seen_policy_args.append((mt, heads, topk, pbs, has_extra, pref))
        return 2 if (native_h96 and heads == 96) else None

    fake_policy.prefill_variant = _prefill_variant
    fake_pkg = types.ModuleType("flashinfer.mla._sparse_mla_sm120")
    fake_pkg._execution = fake_exec
    fake_pkg._policy = fake_policy

    padded_q_ref: list[weakref.ref[torch.Tensor]] = []
    q_in_freed_before_contiguous: list[bool] = []
    orig_pad = torch.nn.functional.pad

    def _tracking_pad(tensor, pad, *args, **kwargs):
        padded = orig_pad(tensor, pad, *args, **kwargs)
        padded_q_ref.append(weakref.ref(padded))
        return padded

    class _CheckingOutput(torch.Tensor):
        def contiguous(self, *args, **kwargs):
            if padded_q_ref:
                q_in_freed_before_contiguous.append(padded_q_ref[0]() is None)
            return super().contiguous(*args, **kwargs).as_subclass(torch.Tensor)

    class _TrackingQuery(torch.Tensor):
        def new_empty(self, size, *args, **kwargs):
            t = super().new_empty(size, *args, **kwargs)
            if len(size) == 3 and size[2] == 512:
                return t.as_subclass(_CheckingOutput)
            return t.as_subclass(torch.Tensor)

    with mock.patch.dict(
        sys.modules,
        {
            "flashinfer": types.ModuleType("flashinfer"),
            "flashinfer.mla": types.ModuleType("flashinfer.mla"),
            "flashinfer.mla._sparse_mla_sm120": fake_pkg,
            "flashinfer.mla._sparse_mla_sm120._execution": fake_exec,
            "flashinfer.mla._sparse_mla_sm120._policy": fake_policy,
        },
    ):
        impl = sm120_mla.FlashInferMLASparseSM120Impl.__new__(
            sm120_mla.FlashInferMLASparseSM120Impl
        )
        impl.kv_cache_dtype = "fp8_ds_mla"
        impl.kv_lora_rank = 512
        impl.qk_nope_head_dim = 128
        impl.qk_rope_head_dim = 64
        impl.kv_scale_format = "auto"
        impl.scale = 1.0
        impl.need_to_return_lse_for_decode = True

        seen_heads: list[int] = []
        seen_return_lse: list[bool] = []

        def _fake_fi_call(*, query, out, return_lse=False, lse=None, **kwargs):
            seen_heads.append(int(query.shape[2]))
            seen_return_lse.append(bool(return_lse))
            out.fill_(1.0)
            if lse is not None:
                lse.fill_(0.0)

        monkeypatch.setattr(
            "vllm.utils.flashinfer.flashinfer_trtllm_batch_decode_with_kv_cache_mla",
            _fake_fi_call,
        )
        monkeypatch.setattr(
            sm120_mla,
            "_get_workspace_buffer",
            lambda dev: torch.empty(16, dtype=torch.uint8),
        )
        monkeypatch.setattr(
            sm120_mla,
            "_finish_dcp_partials",
            lambda output, lse, valid_counts: None,
        )
        monkeypatch.setattr(torch.nn.functional, "pad", _tracking_pad)

        q = torch.randn((128, 96, 576), dtype=torch.bfloat16).as_subclass(
            _TrackingQuery
        )
        kv_cache = torch.zeros((4, 64, 656), dtype=torch.uint8)
        topk_idx = torch.zeros((128, 2048), dtype=torch.int32)
        valid_counts = (
            torch.full((128,), 2048, dtype=torch.int32) if return_lse else None
        )

        out, lse = impl._run_sparse_kernel(
            q,
            kv_cache,
            topk_idx,
            valid_counts=valid_counts,
            return_lse=return_lse,
            is_decode=False,
        )
        assert seen_policy_args == [(0, 96, 2048, 64, False, 0)]
        assert seen_heads == [96 if native_h96 else 128]
        assert seen_return_lse == [return_lse]
        assert out.shape == (128, 96, 512)
        if return_lse:
            assert lse is not None and lse.shape == (128, 96)
        else:
            assert lse is None
        if not native_h96:
            assert q_in_freed_before_contiguous == [True]
        else:
            assert padded_q_ref == []

    sm120_mla._sm120_fp8_prefill_supports_heads.cache_clear()
