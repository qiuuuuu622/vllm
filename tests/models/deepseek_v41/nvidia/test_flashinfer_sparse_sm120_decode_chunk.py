# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for SM120 chunked sparse-MLA decode on DeepSeek-V4.1."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch

import vllm.envs as envs
from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as fi_sparse_mod
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferSM120Attention,
)
from vllm.v1.attention.backends.mla.sparse_utils import sm120_decode_row_chunks


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("num_tokens", "chunk_size", "expected"),
    [
        (0, 64, []),
        (128, 0, [slice(0, 128)]),
        (128, -1, [slice(0, 128)]),
        (64, 64, [slice(0, 64)]),
        (128, 64, [slice(0, 64), slice(64, 128)]),
        (192, 64, [slice(0, 64), slice(64, 128), slice(128, 192)]),
        (100, 64, [slice(0, 64), slice(64, 100)]),
    ],
)
def test_sm120_decode_row_chunks(
    num_tokens: int,
    chunk_size: int,
    expected: list[slice],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert list(sm120_decode_row_chunks(num_tokens, chunk_size)) == expected
    monkeypatch.setattr(envs, "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK", chunk_size)
    assert list(sm120_decode_row_chunks(num_tokens)) == expected


def _make_sm120_attn(
    *,
    swa_only: bool,
    padded_heads: int = 16,
    head_dim: int = 512,
    q_dtype: torch.dtype = torch.bfloat16,
) -> tuple[DeepseekV4FlashInferSM120Attention, torch.Tensor, torch.Tensor | None]:
    attn = object.__new__(DeepseekV4FlashInferSM120Attention)
    swa_kv = torch.zeros((4, 64, 528), dtype=torch.uint8)
    compressed_kv = None if swa_only else torch.zeros((4, 16, 288), dtype=torch.uint8)
    attn.compress_ratio = 0 if swa_only else 4
    attn.index_source_layer_id = 0
    attn.kv_mxfp8 = True
    attn.kv_cache_torch_dtype = q_dtype
    attn.scale = 0.125
    attn.attn_sink = torch.linspace(0.1, 1.6, padded_heads, dtype=torch.float32)
    attn._kv_cache_format = (
        "fp8_dsv41_inline" if swa_only else "fp8_dsv41_inline_fp4_ca"
    )
    attn.swa_cache_layer = types.SimpleNamespace(kv_cache=swa_kv)  # type: ignore[assignment]
    attn.topk_indices_buffer = (
        None if swa_only else torch.zeros((256, 32), dtype=torch.int32)
    )
    return attn, swa_kv, compressed_kv


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("num_tokens", "chunk_size", "expected_sizes"),
    [
        (128, 64, [64, 64]),
        (192, 64, [64, 64, 64]),
        (100, 64, [64, 36]),
        (64, 64, [64]),
        (128, 0, [128]),
    ],
)
@pytest.mark.parametrize("swa_only", [False, True])
def test_dsv41_sm120_forward_decode_chunking_and_alignment(
    num_tokens: int,
    chunk_size: int,
    expected_sizes: list[int],
    swa_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_forward_decode` honors `VLLM_SPARSE_MLA_SM120_DECODE_CHUNK`,
    aligns every per-token argument across chunks, and writes back into `output`."""
    num_heads = 12
    padded_heads = 16
    head_dim = 512
    swa_width = 16
    extra_topk = 32

    attn, swa_kv, compressed_kv = _make_sm120_attn(
        swa_only=swa_only,
        padded_heads=padded_heads,
        head_dim=head_dim,
    )
    workspace = torch.zeros(1024, dtype=torch.uint8)
    monkeypatch.setattr(
        DeepseekV4FlashInferSM120Attention,
        "_get_workspace",
        staticmethod(lambda _device: workspace),
    )
    monkeypatch.setattr(envs, "VLLM_SPARSE_MLA_SM120_DECODE_CHUNK", chunk_size)

    # Distinct per-row fingerprints so any misaligned slice fails immediately.
    row_ids = torch.arange(num_tokens, dtype=torch.int32)
    q = (
        row_ids.to(torch.bfloat16)
        .view(num_tokens, 1, 1)
        .expand(num_tokens, num_heads, head_dim)
        .contiguous()
    )
    output = torch.full(
        (num_tokens, padded_heads, head_dim), -1.0, dtype=torch.bfloat16
    )
    swa_indices = row_ids.view(num_tokens, 1) * 100 + torch.arange(
        swa_width, dtype=torch.int32
    ).view(1, swa_width)
    swa_lens = row_ids + 1

    extra_global = row_ids.view(num_tokens, 1) * 1000 + torch.arange(
        extra_topk, dtype=torch.int32
    ).view(1, extra_topk)
    extra_lens = row_ids + 7

    swa_metadata = types.SimpleNamespace(
        num_decodes=num_tokens,
        num_decode_tokens=num_tokens,
        decode_swa_indices=swa_indices,
        decode_swa_lens=swa_lens,
        is_valid_token=torch.ones(num_tokens, dtype=torch.bool),
        token_to_req_indices=row_ids,
    )
    attn_metadata = None
    if not swa_only:
        assert attn.topk_indices_buffer is not None
        assert compressed_kv is not None
        key = (
            attn.index_source_layer_id,
            attn.compress_ratio,
            attn.topk_indices_buffer[:num_tokens].data_ptr(),
            num_tokens,
            compressed_kv.stride(0) // compressed_kv.stride(1),
        )
        attn_metadata = types.SimpleNamespace(
            block_table=torch.zeros((num_tokens, 4), dtype=torch.int32),
            block_size=64,
            decode_global_topk={key: (extra_global, extra_lens)},
        )

    recorded: list[dict[str, Any]] = []

    def _fake_decode(**kwargs: Any) -> torch.Tensor:
        q_chunk = kwargs["query"]
        out_chunk = kwargs["out"]
        assert q_chunk.is_contiguous()
        assert kwargs["sparse_indices"].is_contiguous()
        assert kwargs["swa_topk_lens"].is_contiguous()
        if kwargs["extra_sparse_indices"] is not None:
            assert kwargs["extra_sparse_indices"].is_contiguous()
            assert kwargs["extra_sparse_topk_lens"].is_contiguous()

        recorded.append(
            {
                "rows": q_chunk.shape[0],
                "q": q_chunk.clone(),
                "swa_indices": kwargs["sparse_indices"].clone(),
                "swa_lens": kwargs["swa_topk_lens"].clone(),
                "extra_indices": (
                    None
                    if kwargs["extra_sparse_indices"] is None
                    else kwargs["extra_sparse_indices"].clone()
                ),
                "extra_lens": (
                    None
                    if kwargs["extra_sparse_topk_lens"] is None
                    else kwargs["extra_sparse_topk_lens"].clone()
                ),
                "swa_kv_cache": kwargs["swa_kv_cache"],
                "compressed_kv_cache": kwargs["compressed_kv_cache"],
                "workspace_buffer": kwargs["workspace_buffer"],
                "bmm1_scale": kwargs["bmm1_scale"],
                "sinks": kwargs["sinks"],
                "kv_layout": kwargs["kv_layout"],
                "kv_cache_format": kwargs["kv_cache_format"],
                "backend": kwargs["backend"],
            }
        )
        # Encode chunk index + per-row lens into output to verify in-place slice writes.
        chunk_tag = float(len(recorded))
        out_chunk.copy_(
            kwargs["swa_topk_lens"]
            .to(torch.bfloat16)
            .view(-1, 1, 1)
            .expand_as(out_chunk)
            + chunk_tag * 1000.0
        )
        return out_chunk

    monkeypatch.setattr(
        fi_sparse_mod,
        "flashinfer_trtllm_batch_decode_sparse_mla_dsv4",
        _fake_decode,
    )

    attn._forward_decode(
        q=q,
        kv_cache=compressed_kv,
        swa_metadata=swa_metadata,  # type: ignore[arg-type]
        attn_metadata=attn_metadata,  # type: ignore[arg-type]
        swa_only=swa_only,
        output=output,
    )

    assert [call["rows"] for call in recorded] == expected_sizes

    offset = 0
    for idx, call in enumerate(recorded, start=1):
        end = offset + call["rows"]
        sl = slice(offset, end)

        assert call["q"].shape == (call["rows"], padded_heads, head_dim)
        assert torch.equal(call["q"][:, :num_heads, :], q[sl])
        assert torch.count_nonzero(call["q"][:, num_heads:, :]) == 0
        assert torch.equal(call["swa_indices"], swa_indices[sl])
        assert torch.equal(call["swa_lens"], swa_lens[sl])
        assert call["workspace_buffer"] is workspace
        assert call["swa_kv_cache"].data_ptr() == swa_kv.data_ptr()
        assert call["bmm1_scale"] == attn.scale
        assert call["sinks"] is attn.attn_sink
        assert call["kv_layout"] == "NHD"
        assert call["kv_cache_format"] == attn._kv_cache_format
        assert call["backend"] == "sparse"

        if swa_only:
            assert call["compressed_kv_cache"] is None
            assert call["extra_indices"] is None
            assert call["extra_lens"] is None
        else:
            assert compressed_kv is not None
            assert call["compressed_kv_cache"].data_ptr() == compressed_kv.data_ptr()
            assert torch.equal(
                call["extra_indices"], extra_global[sl].view(call["rows"], 1, -1)
            )
            assert torch.equal(call["extra_lens"], extra_lens[sl])

        expected_out = (
            swa_lens[sl]
            .to(torch.bfloat16)
            .view(-1, 1, 1)
            .expand(call["rows"], padded_heads, head_dim)
            + float(idx) * 1000.0
        )
        assert torch.equal(output[sl], expected_out)
        offset = end

    assert offset == num_tokens
