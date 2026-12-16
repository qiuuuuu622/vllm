# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL on SM120 prefill."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import vllm.model_executor.layers.sparse_indexer.runtime as rt
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)

_SENTINEL = 777777


def _make_chunk(
    token_start: int,
    token_end: int,
    *,
    local_total_seq_lens: int = 128,
    has_sm120_bounds: bool = True,
    pcp_deinterleave_idx: torch.Tensor | None = None,
) -> DeepseekV32IndexerPrefillChunkMetadata:
    n = max(1, token_end - token_start)
    z = torch.zeros(n, dtype=torch.int32)
    return DeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        cu_seqlen_ks=z,
        cu_seqlen_ke=z,
        cu_seq_lens=torch.tensor([0, local_total_seq_lens], dtype=torch.int32),
        token_to_seq=z,
        total_seq_lens=local_total_seq_lens,
        max_seqlen_k=local_total_seq_lens,
        token_start=token_start,
        token_end=token_end,
        num_reqs=1,
        local_cu_seq_lens=torch.tensor([0, local_total_seq_lens], dtype=torch.int32),
        local_total_seq_lens=local_total_seq_lens,
        max_local_total_seq_lens=local_total_seq_lens,
        pcp_deinterleave_idx=pcp_deinterleave_idx,
        cu_seqlens_q=(
            torch.tensor([0, token_end - token_start], dtype=torch.int32)
            if has_sm120_bounds
            else None
        ),
        q_causal_offsets=(
            torch.tensor([0], dtype=torch.int64) if has_sm120_bounds else None
        ),
    )


def _run_prefill_case(
    monkeypatch,
    *,
    num_tokens: int,
    topk_tokens: int,
    chunks: list[DeepseekV32IndexerPrefillChunkMetadata],
    skip_env: str = "1",
    buf_cols: int | None = None,
    q_rows: int | None = None,
    dcp_world_size: int = 1,
    has_decode: bool = False,
    shardq_gather_indices: torch.Tensor | None = None,
    sm120_eligible: bool = True,
    use_fp4_cache: bool = True,
    topk_backend: str = "auto",
) -> bool:
    """Invoke `sparse_attn_indexer` and return True iff the pre-fill was skipped."""
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL", skip_env)

    prefill_meta = DeepseekV32IndexerPrefillMetadata(
        chunks=chunks,
        max_prefill_seq_len=max((c.max_seqlen_k for c in chunks), default=0),
        shardq_gather_indices=shardq_gather_indices,
    )
    meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([128], dtype=torch.int32),
        max_seq_len=128,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
        num_decodes=1 if has_decode else 0,
        num_decode_tokens=1 if has_decode else 0,
        num_prefills=1,
        num_prefill_tokens=num_tokens - (1 if has_decode else 0),
        decode=SimpleNamespace() if has_decode else None,
        prefill=prefill_meta,
    )
    fwd_ctx = SimpleNamespace(
        attn_metadata={"layer0": meta},
        cudagraph_runtime_mode=None,
    )

    cols = topk_tokens if buf_cols is None else buf_cols
    topk_buf = torch.full((num_tokens + 4, cols), _SENTINEL, dtype=torch.int32)
    hidden = torch.empty((num_tokens, 64), dtype=torch.bfloat16)
    q_quant = torch.empty(
        (num_tokens if q_rows is None else q_rows, 32, 64), dtype=torch.uint8
    )
    q_scale = (
        torch.empty((q_quant.shape[0], 32, 4), dtype=torch.uint8)
        if use_fp4_cache
        else None
    )
    weights = torch.empty((q_quant.shape[0], 32), dtype=torch.float32)
    kv_cache = torch.empty((1, 64), dtype=torch.uint8)

    observed_pre_fill_skipped: list[bool] = []

    def _fake_run_prefill(*_args, **_kwargs) -> None:
        # Check buffer state immediately upon entering run_prefill:
        # untouched _SENTINEL means runtime.py skipped the redundant -1 fill.
        observed_pre_fill_skipped.append(
            bool((topk_buf[:num_tokens] == _SENTINEL).all().item())
        )

    with (
        mock.patch.object(rt, "get_forward_context", return_value=fwd_ctx),
        mock.patch.object(rt, "use_fused_mqa_topk", return_value=False),
        mock.patch.object(rt, "mqa_logits_use_mx_scales", return_value=False),
        mock.patch.object(rt, "run_prefill", side_effect=_fake_run_prefill),
        mock.patch.object(rt, "run_decode_indexer_local", return_value=None),
        mock.patch.object(rt, "finish_decode_indexer_local", return_value=None),
        mock.patch(
            "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
            "use_sm120_dsa_indexer",
            return_value=sm120_eligible,
        ),
    ):
        rt.sparse_attn_indexer(
            hidden_states=hidden,
            k_cache_prefix="layer0",
            kv_cache=kv_cache,
            q_quant=q_quant,
            q_scale=q_scale,
            k=None,
            weights=weights,
            quant_block_size=128,
            scale_fmt="ue8m0",
            topk_tokens=topk_tokens,
            head_dim=128,
            max_model_len=131072,
            total_seq_lens=131072,
            topk_indices_buffer=topk_buf,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
            use_fp4_cache=use_fp4_cache,
            dcp_rank=0,
            dcp_world_size=dcp_world_size,
            skip_topk_buffer_clear=False,
            topk_backend=topk_backend,
        )

    assert len(observed_pre_fill_skipped) == 1
    # Trailing rows beyond hidden_states.shape[0] must never be modified.
    assert bool((topk_buf[num_tokens:] == _SENTINEL).all().item())
    if not observed_pre_fill_skipped[0]:
        assert bool((topk_buf[:num_tokens] == -1).all().item())
    return observed_pre_fill_skipped[0]


def test_prefill_skip_fill_enabled_single_and_multi_chunk(monkeypatch) -> None:
    """Pure SM120 fused prefill skips the redundant -1 fill for single-chunk,
    multi-chunk, short-seq (len < topk), and empty-KV chunks when chunks
    contiguously cover [0, hidden_states.shape[0])."""
    # Single chunk with short seqlen (64 < topk=512): SM120 kernel writes -1 tail.
    assert _run_prefill_case(
        monkeypatch,
        num_tokens=64,
        topk_tokens=512,
        chunks=[_make_chunk(0, 64, local_total_seq_lens=64)],
        skip_env="1",
    )

    # Multi-chunk contiguous coverage including an empty-KV chunk (explicit fill_(-1)).
    assert _run_prefill_case(
        monkeypatch,
        num_tokens=100,
        topk_tokens=2048,
        chunks=[
            _make_chunk(0, 40, local_total_seq_lens=4096),
            _make_chunk(40, 50, local_total_seq_lens=0, has_sm120_bounds=False),
            _make_chunk(50, 100, local_total_seq_lens=128),
        ],
        skip_env="1",
    )


def test_prefill_skip_fill_respects_env_off(monkeypatch) -> None:
    """Explicit VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL=0 preserves -1 fill."""
    assert not _run_prefill_case(
        monkeypatch,
        num_tokens=64,
        topk_tokens=512,
        chunks=[_make_chunk(0, 64, local_total_seq_lens=1024)],
        skip_env="0",
    )


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        (
            "trailing_cg_pad_rows",
            dict(num_tokens=64, chunks=[_make_chunk(0, 48)]),
        ),
        (
            "leading_uncovered_rows",
            dict(num_tokens=64, chunks=[_make_chunk(8, 64)]),
        ),
        (
            "gap_between_chunks",
            dict(num_tokens=64, chunks=[_make_chunk(0, 24), _make_chunk(32, 64)]),
        ),
        (
            "wider_topk_buffer",
            dict(num_tokens=64, chunks=[_make_chunk(0, 64)], buf_cols=640),
        ),
        (
            "shorter_q_quant",
            dict(num_tokens=64, chunks=[_make_chunk(0, 64)], q_rows=32),
        ),
        (
            "dcp_enabled",
            dict(num_tokens=64, chunks=[_make_chunk(0, 64)], dcp_world_size=2),
        ),
        (
            "mixed_prefill_decode",
            dict(num_tokens=64, chunks=[_make_chunk(1, 64)], has_decode=True),
        ),
        (
            "shardq_enabled",
            dict(
                num_tokens=64,
                chunks=[_make_chunk(0, 64)],
                shardq_gather_indices=torch.arange(64, dtype=torch.int64),
            ),
        ),
        (
            "missing_sm120_bounds",
            dict(
                num_tokens=64,
                chunks=[_make_chunk(0, 64, has_sm120_bounds=False)],
            ),
        ),
        (
            "pcp_deinterleave_chunk",
            dict(
                num_tokens=64,
                chunks=[
                    _make_chunk(
                        0,
                        64,
                        pcp_deinterleave_idx=torch.arange(64, dtype=torch.int64),
                    )
                ],
            ),
        ),
        (
            "non_sm120_backend",
            dict(
                num_tokens=64,
                chunks=[_make_chunk(0, 64)],
                sm120_eligible=False,
            ),
        ),
    ],
)
def test_prefill_skip_fill_safety_guards(monkeypatch, name: str, kwargs: dict) -> None:
    """Any partial coverage, extra buffer columns, mixed batch, DCP/PCP/ShardQ,
    or non-SM120 fallback must keep the pre-fill to avoid stale indices."""
    assert not _run_prefill_case(
        monkeypatch,
        topk_tokens=512,
        skip_env="1",
        **kwargs,
    ), f"Unexpectedly skipped pre-fill for guard case: {name}"


def test_decode_skip_fill_preserved(monkeypatch) -> None:
    """Existing SM120 pure-decode skip-fill behavior remains intact."""
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL", "1")
    num_tokens = 8
    topk_tokens = 512
    decode_meta = SimpleNamespace(
        indices=None,
        requires_padding=False,
        decode_lens=torch.ones(4, dtype=torch.int32),
        seq_lens=torch.full((4, 2), 128, dtype=torch.int32),
    )
    meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.full((4,), 128, dtype=torch.int32),
        max_seq_len=128,
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
        num_decodes=4,
        num_decode_tokens=num_tokens,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode_meta,
        prefill=None,
    )
    fwd_ctx = SimpleNamespace(
        attn_metadata={"layer0": meta},
        cudagraph_runtime_mode=None,
    )
    topk_buf = torch.full((num_tokens, topk_tokens), _SENTINEL, dtype=torch.int32)
    observed: list[bool] = []

    def _fake_decode(*_args, **_kwargs):
        observed.append(bool((topk_buf == _SENTINEL).all().item()))
        return None

    with (
        mock.patch.object(rt, "get_forward_context", return_value=fwd_ctx),
        mock.patch.object(rt, "use_fused_mqa_topk", return_value=False),
        mock.patch.object(rt, "run_decode_indexer_local", side_effect=_fake_decode),
        mock.patch.object(rt, "finish_decode_indexer_local", return_value=None),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.sm120_decode."
            "_fused_sm120_indexer",
            return_value=True,
        ),
    ):
        rt.sparse_attn_indexer(
            hidden_states=torch.empty((num_tokens, 64), dtype=torch.bfloat16),
            k_cache_prefix="layer0",
            kv_cache=torch.empty((1, 64), dtype=torch.uint8),
            q_quant=torch.empty((num_tokens, 32, 64), dtype=torch.uint8),
            q_scale=torch.empty((num_tokens, 32, 4), dtype=torch.uint8),
            k=None,
            weights=torch.empty((num_tokens, 32), dtype=torch.float32),
            quant_block_size=128,
            scale_fmt="ue8m0",
            topk_tokens=topk_tokens,
            head_dim=128,
            max_model_len=131072,
            total_seq_lens=131072,
            topk_indices_buffer=topk_buf,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
            use_fp4_cache=True,
            dcp_rank=0,
            dcp_world_size=1,
            skip_topk_buffer_clear=False,
            topk_backend="auto",
        )

    assert observed == [True]
