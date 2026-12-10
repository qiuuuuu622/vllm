# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM120 DeepSeek-V4.1 MXFP4 DSA indexer end-to-end plumbing."""

from __future__ import annotations

import contextlib
import types
from typing import Any
from unittest import mock

import pytest
import torch

from vllm.config import AttentionConfig, KernelConfig
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    sm120_dsa_indexer_prefill,
    warmup_sm120_dsa_indexer_decode,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.layers.sparse_indexer.decode import run_decode_indexer_local
from vllm.model_executor.layers.sparse_indexer.prefill import run_prefill
from vllm.model_executor.layers.sparse_indexer.profile import reserve_workspace
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
    dsa_indexer_uses_fp4,
)


def _fake_vllm_config(
    *,
    indexer_kv_dtype: str = "mxfp4",
    text_model_type: str | None = "deepseek_v41_text",
    root_model_type: str | None = "deepseek_v41",
    topk_backend: str = "auto",
    dcp_size: int = 1,
):
    return types.SimpleNamespace(
        attention_config=AttentionConfig(indexer_kv_dtype=indexer_kv_dtype),
        kernel_config=KernelConfig(sparse_indexer_topk_backend=topk_backend),
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(model_type=text_model_type),
            hf_config=types.SimpleNamespace(model_type=root_model_type),
        ),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=dcp_size),
    )


@pytest.mark.parametrize(
    ("text_model_type", "root_model_type"),
    [
        ("deepseek_v41_text", "deepseek_v41"),
        ("deepseek_v41", None),
        (None, "deepseek_v41"),
        ("deepseek_v4_text", "deepseek_v4"),
        ("deepseek_v4", None),
    ],
)
def test_dsa_indexer_uses_fp4_accepts_deepseek_v41_on_sm120(
    text_model_type: str | None,
    root_model_type: str | None,
):
    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform.is_rocm",
            return_value=False,
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform."
            "is_device_capability_family",
            side_effect=lambda family: family == 120,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sm120_dsa_indexer",
            return_value=True,
        ),
    ):
        assert dsa_indexer_uses_fp4(
            _fake_vllm_config(
                text_model_type=text_model_type,
                root_model_type=root_model_type,
                topk_backend="auto",
            )
        )
        assert dsa_indexer_uses_fp4(
            _fake_vllm_config(
                text_model_type=text_model_type,
                root_model_type=root_model_type,
                topk_backend="flashinfer_sm120",
            )
        )
        with pytest.raises(ValueError, match="sparse_indexer_topk_backend"):
            dsa_indexer_uses_fp4(
                _fake_vllm_config(
                    text_model_type=text_model_type,
                    root_model_type=root_model_type,
                    topk_backend="per_row",
                )
            )
        with pytest.raises(ValueError, match="DCP"):
            dsa_indexer_uses_fp4(
                _fake_vllm_config(
                    text_model_type=text_model_type,
                    root_model_type=root_model_type,
                    dcp_size=2,
                )
            )


@pytest.mark.parametrize("family", [100, 120])
def test_dsa_indexer_uses_fp4_model_gate_is_sm120_only(family: int):
    # SM100 (B200/B300) serves the MXFP4 indexer for every DSA model; SM120
    # lists the models FlashInfer's sm120_dsa_indexer is wired for.
    kimi = _fake_vllm_config(text_model_type="kimi_k31", root_model_type="kimi_k31")
    with (
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform.is_rocm",
            return_value=False,
        ),
        mock.patch(
            "vllm.v1.attention.backends.mla.indexer.current_platform."
            "is_device_capability_family",
            side_effect=lambda f: f == family,
        ),
        mock.patch(
            "vllm.utils.flashinfer.has_flashinfer_sm120_dsa_indexer",
            return_value=True,
        ),
    ):
        assert dsa_indexer_uses_fp4(_fake_vllm_config())
        if family == 120:
            with pytest.raises(ValueError, match="DeepSeek-V4/V4.1"):
                dsa_indexer_uses_fp4(kimi)
        else:
            assert dsa_indexer_uses_fp4(kimi)


def test_sm120_dsa_indexer_prefill_forwards_candidates_and_mxfp4_scales():
    fake_dsa_mod = mock.MagicMock()
    with mock.patch.dict("sys.modules", {"flashinfer.dsa_indexer": fake_dsa_mod}):
        q = torch.zeros((6, 32, 64), dtype=torch.int8)
        q_scale = torch.zeros((6, 32), dtype=torch.int32)
        k = torch.zeros((32, 64), dtype=torch.int8)
        k_scale = torch.zeros((32,), dtype=torch.int32)
        weights = torch.ones((6, 32), dtype=torch.float32)
        cu_q = torch.tensor([0, 6], dtype=torch.int32)
        cu_k = torch.tensor([0, 32], dtype=torch.int32)
        offsets = torch.tensor([0], dtype=torch.int64)
        topk_dst = torch.empty((6, 512), dtype=torch.int32)
        cand_out = torch.empty((6, 2048), dtype=torch.int32)
        cand_in = torch.zeros((6, 2048), dtype=torch.int32)

        sm120_dsa_indexer_prefill(
            q,
            k,
            k_scale,
            weights,
            cu_q,
            cu_k,
            offsets,
            ratio=1,
            max_seqlen_k=32,
            topk_dst=topk_dst,
            q_scale=q_scale,
            candidate_out=cand_out,
            candidate_block_size=8,
        )
        _, kw_src = fake_dsa_mod.dsa_indexer_det_topk.call_args
        assert kw_src["q_scale"] is q_scale
        assert kw_src["ratio"] == 1
        assert kw_src["candidate_out"] is cand_out
        assert kw_src["candidate_blocks"] is None
        assert kw_src["candidate_block_size"] == 8

        fake_dsa_mod.reset_mock()
        sm120_dsa_indexer_prefill(
            q,
            k,
            k_scale,
            weights,
            cu_q,
            cu_k,
            offsets,
            ratio=2,
            max_seqlen_k=32,
            topk_dst=topk_dst,
            q_scale=q_scale,
            candidate_blocks=cand_in,
            candidate_block_size=8,
        )
        _, kw_cons = fake_dsa_mod.dsa_indexer_det_topk.call_args
        assert kw_cons["ratio"] == 2
        assert kw_cons["candidate_blocks"] is cand_in
        assert kw_cons["candidate_out"] is None
        assert kw_cons["candidate_block_size"] == 8


class _StopScoring(Exception):
    pass


@pytest.mark.parametrize(
    ("compress_ratio", "candidate_write", "has_candidates", "enable_dbo", "sm120"),
    [
        (2, False, False, False, True),
        (1, True, True, True, True),
        (1, False, True, False, True),
        # Without FlashInfer's SM120 indexer (e.g. SM100/B300) MXFP4 prefill
        # keeps the DeepGEMM logits path.
        (2, True, True, True, False),
    ],
)
def test_run_prefill_routes_sm120_mxfp4_with_ratio_candidates_and_dbo(
    compress_ratio: int,
    candidate_write: bool,
    has_candidates: bool,
    enable_dbo: bool,
    sm120: bool,
):
    num_tokens = 8
    num_heads = 32
    head_dim = 128
    topk_tokens = 16
    num_keys = 16

    chunk = DeepseekV32IndexerPrefillChunkMetadata(
        cu_seqlen_ks=torch.zeros(num_tokens, dtype=torch.int32),
        cu_seqlen_ke=torch.full((num_tokens,), num_keys, dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, num_keys], dtype=torch.int32),
        token_to_seq=torch.zeros(num_tokens, dtype=torch.int32),
        total_seq_lens=num_keys,
        max_seqlen_k=num_keys,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        token_start=0,
        token_end=num_tokens,
        num_reqs=1,
        req_start=0,
        skip_kv_gather=False,
        local_cu_seq_lens=torch.tensor([0, num_keys], dtype=torch.int32),
        local_total_seq_lens=num_keys,
        max_local_total_seq_lens=num_keys,
        cu_seqlens_q=torch.tensor([0, num_tokens], dtype=torch.int32),
        q_causal_offsets=torch.tensor([0], dtype=torch.int64),
    )
    meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([num_keys * compress_ratio], dtype=torch.int32),
        max_seq_len=num_keys * compress_ratio,
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=num_tokens,
        prefill=DeepseekV32IndexerPrefillMetadata(
            chunks=[chunk], max_prefill_seq_len=num_keys * compress_ratio
        ),
        decode=None,
    )

    kv_cache = torch.zeros((2, 64, 68), dtype=torch.uint8)
    q_quant = torch.zeros((num_tokens, num_heads, 64), dtype=torch.uint8)
    q_scale = torch.full((num_tokens, num_heads), 0x7F7F7F7F, dtype=torch.int32)
    weights = torch.ones((num_tokens, num_heads), dtype=torch.float32)
    # Use a wider buffer to exercise the non-contiguous topk_indices copy-back.
    topk_buf = torch.full((num_tokens, topk_tokens + 4), -1, dtype=torch.int32)
    cand_buf = (
        torch.full((num_tokens, 8), -1, dtype=torch.int32) if has_candidates else None
    )

    class _FakeWorkspace:
        def get_simultaneous(self, *specs):
            return [torch.zeros(shape, dtype=dtype) for shape, dtype in specs]

    captured: dict[str, Any] = {}

    def _fake_sm120_prefill(
        q,
        k,
        k_scale,
        w,
        cu_q,
        cu_k,
        offsets,
        ratio,
        max_seqlen_k,
        topk_dst,
        q_scale=None,
        *,
        candidate_blocks=None,
        candidate_out=None,
        candidate_block_size=8,
    ):
        captured["q"] = q
        captured["k"] = k
        captured["k_scale"] = k_scale
        captured["q_scale"] = q_scale
        captured["ratio"] = ratio
        captured["candidate_blocks"] = candidate_blocks
        captured["candidate_out"] = candidate_out
        captured["candidate_block_size"] = candidate_block_size
        topk_dst.fill_(7)
        if candidate_out is not None:
            candidate_out.fill_(3)

    fwd_ctx = types.SimpleNamespace(attn_metadata={"layer.indexer": meta})
    with (
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill."
            "current_workspace_manager",
            return_value=_FakeWorkspace(),
        ),
        mock.patch(
            "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
            "has_flashinfer_sm120_dsa_indexer",
            return_value=sm120,
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill."
            "sm120_dsa_indexer_prefill",
            side_effect=_fake_sm120_prefill,
        ) as sm120_mock,
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill.fp8_fp4_mqa_logits",
            side_effect=_StopScoring,
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill.ops."
            "cp_gather_indexer_k_quant_cache",
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill.dbo_enabled",
            return_value=enable_dbo,
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill.dbo_wait_comm_stream",
        ) as wait_mock,
        pytest.raises(_StopScoring) if not sm120 else contextlib.nullcontext(),
    ):
        run_prefill(
            meta,
            fwd_ctx,
            "layer.indexer",
            kv_cache,
            q_quant,
            q_scale,
            weights,
            topk_buf,
            head_dim=head_dim,
            quant_block_size=128,
            topk_tokens=topk_tokens,
            max_model_len=1024,
            use_fp4_cache=True,
            dcp_rank=0,
            dcp_world_size=1,
            cp_kv_cache_interleave_size=1,
            dcp_direct_topk_max_rows=0,
            candidate_blocks=cand_buf,
            candidate_block_size=8,
            candidate_write=candidate_write,
            topk_backend="auto",
            logits_dtype=torch.float32,
            fused_mqa_topk=False,
            compress_ratio=compress_ratio,
        )

    if not sm120:
        sm120_mock.assert_not_called()
        wait_mock.assert_not_called()
        return
    assert captured["ratio"] == compress_ratio
    assert captured["q"].dtype == torch.int8
    assert captured["k"].dtype == torch.int8
    assert captured["k_scale"].dtype == torch.int32
    assert captured["k_scale"].shape == (num_keys,)
    assert captured["q_scale"].dtype == torch.int32
    assert captured["q_scale"].shape == (num_tokens, num_heads)
    assert torch.all(topk_buf[:, :topk_tokens] == 7)
    if candidate_write:
        assert captured["candidate_out"] is not None
        assert captured["candidate_blocks"] is None
        assert cand_buf is not None and torch.all(cand_buf == 3)
    elif has_candidates:
        assert captured["candidate_blocks"] is not None
        assert captured["candidate_out"] is None
    else:
        assert captured["candidate_blocks"] is None
        assert captured["candidate_out"] is None
    assert wait_mock.call_count == (1 if enable_dbo else 0)


def test_run_prefill_empty_chunk_clears_candidate_blocks():
    chunk = DeepseekV32IndexerPrefillChunkMetadata(
        cu_seqlen_ks=torch.zeros(4, dtype=torch.int32),
        cu_seqlen_ke=torch.zeros(4, dtype=torch.int32),
        cu_seq_lens=torch.zeros(2, dtype=torch.int32),
        token_to_seq=torch.zeros(4, dtype=torch.int32),
        total_seq_lens=0,
        max_seqlen_k=0,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        token_start=0,
        token_end=4,
        num_reqs=1,
        req_start=0,
        skip_kv_gather=False,
        local_cu_seq_lens=torch.zeros(2, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
        q_causal_offsets=torch.tensor([0], dtype=torch.int64),
    )
    meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([1], dtype=torch.int32),
        max_seq_len=1,
        slot_mapping=torch.zeros(4, dtype=torch.int64),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=4,
        prefill=DeepseekV32IndexerPrefillMetadata(
            chunks=[chunk], max_prefill_seq_len=1
        ),
        decode=None,
    )
    topk_buf = torch.full((4, 16), 99, dtype=torch.int32)
    cand_buf = torch.full((4, 8), 55, dtype=torch.int32)

    class _FakeWorkspace:
        def get_simultaneous(self, *specs):
            return [torch.zeros(shape, dtype=dtype) for shape, dtype in specs]

    fwd_ctx = types.SimpleNamespace(attn_metadata={"layer.indexer": meta})
    with (
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill."
            "current_workspace_manager",
            return_value=_FakeWorkspace(),
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.prefill.use_sm120_dsa_indexer",
            return_value=True,
        ),
    ):
        run_prefill(
            meta,
            fwd_ctx,
            "layer.indexer",
            torch.zeros((1, 64, 68), dtype=torch.uint8),
            torch.zeros((4, 32, 64), dtype=torch.uint8),
            torch.zeros((4, 32), dtype=torch.int32),
            torch.ones((4, 32), dtype=torch.float32),
            topk_buf,
            head_dim=128,
            quant_block_size=128,
            topk_tokens=16,
            max_model_len=1024,
            use_fp4_cache=True,
            dcp_rank=0,
            dcp_world_size=1,
            cp_kv_cache_interleave_size=1,
            dcp_direct_topk_max_rows=0,
            candidate_blocks=cand_buf,
            candidate_block_size=8,
            candidate_write=True,
            topk_backend="auto",
            logits_dtype=torch.float32,
            fused_mqa_topk=False,
            compress_ratio=1,
        )
    assert torch.all(topk_buf == -1)
    assert torch.all(cand_buf == -1)


class _StopDecode(Exception):
    pass


@pytest.mark.parametrize("sm120", [True, False])
@pytest.mark.parametrize(
    ("q_scale_dtype", "q_scale_dims"),
    [
        # DeepSeek-V4/V4.1 and Kimi-K3.1 MXFP4 Q: four UE8M0 bytes per head
        # packed as one int32 ([T, H]).
        (torch.int32, (32,)),
        # Raw UE8M0 bytes per 32-element block ([T, H, 4]).
        (torch.uint8, (32, 4)),
        (torch.float32, (32,)),
    ],
)
def test_decode_padded_q_scale_keeps_producer_dtype(
    sm120: bool,
    q_scale_dtype: torch.dtype,
    q_scale_dims: tuple[int, ...],
):
    # Two requests with unequal decode lengths (2 and 3 -> next_n=3) trigger
    # `needs_padded_path=True`, which packs q_scale through pack_seq_triton.
    decode_lens = torch.tensor([2, 3], dtype=torch.int32)
    num_decode_tokens = 5
    num_heads = 32
    head_dim = 128

    decode_meta = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        seq_lens=torch.tensor([[10, 11, 0], [20, 21, 22]], dtype=torch.int32),
        decode_lens=decode_lens,
        requires_padding=True,
        schedule_metadata=torch.empty(0, dtype=torch.int32),
    )
    meta = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([11, 22], dtype=torch.int32),
        max_seq_len=22,
        slot_mapping=torch.zeros(num_decode_tokens, dtype=torch.int64),
        num_decodes=2,
        num_decode_tokens=num_decode_tokens,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=decode_meta,
    )

    kv_cache = torch.zeros((4, 64, 68), dtype=torch.uint8)
    q_quant = (
        torch.arange(num_decode_tokens * num_heads * 64, dtype=torch.int64)
        .remainder(256)
        .to(torch.uint8)
        .reshape(num_decode_tokens, num_heads, 64)
    )
    # Arbitrary bit patterns (NaN payloads included for float32).
    q_scale = (
        torch.randint(
            0,
            256,
            (num_decode_tokens, num_heads * 4),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(0),
        )
        .view(q_scale_dtype)
        .reshape(num_decode_tokens, *q_scale_dims)
    )
    weights = torch.ones((num_decode_tokens, num_heads), dtype=torch.float32)
    topk_buf = torch.full((num_decode_tokens, 16), -1, dtype=torch.int32)

    pack_dtypes: list[torch.dtype] = []

    def _cpu_pack_seq(x: torch.Tensor, lengths: torch.Tensor, pad_value=0):
        pack_dtypes.append(x.dtype)
        max_len = int(lengths.max().item())
        out = torch.full(
            (lengths.numel(), max_len, *x.shape[1:]), pad_value, dtype=x.dtype
        )
        offset = 0
        for b, ln in enumerate(lengths.tolist()):
            out[b, :ln] = x[offset : offset + ln]
            offset += ln
        return out

    captured: dict[str, torch.Tensor] = {}

    def _fake_sm120_decode(q, q_s, w, kv, bt, sl, topk_rows, *args, **kwargs):
        captured["q_scale"] = q_s
        topk_rows.fill_(5)

    def _fake_paged_logits(q, *args, **kwargs):
        captured["q_scale"] = q[1]
        raise _StopDecode

    decode_mod = "vllm.model_executor.layers.sparse_indexer.decode"
    with (
        mock.patch(f"{decode_mod}.pack_seq_triton", side_effect=_cpu_pack_seq),
        mock.patch(
            f"{decode_mod}.mqa_logits_mx_inputs",
            side_effect=lambda q, qs, w, dt: (qs, w),
        ),
        mock.patch(f"{decode_mod}._fused_sm120_indexer", return_value=sm120),
        mock.patch(
            f"{decode_mod}._fused_sm120_decode_topk", side_effect=_fake_sm120_decode
        ),
        mock.patch(
            f"{decode_mod}.fp8_fp4_paged_mqa_logits", side_effect=_fake_paged_logits
        ),
        mock.patch(f"{decode_mod}.dbo_enabled", return_value=True),
        mock.patch(f"{decode_mod}.dbo_wait_comm_stream") as wait_mock,
    ):
        try:
            run_decode_indexer_local(
                meta,
                kv_cache,
                q_quant,
                q_scale,
                weights,
                topk_tokens=16,
                head_dim=head_dim,
                max_model_len=256,
                topk_indices_buffer=topk_buf,
                use_fp4_cache=True,
            )
        except _StopDecode:
            assert not sm120

    # The SM120 cooperative kernel alone drains the DBO comm stream.
    assert wait_mock.call_count == int(sm120)
    # Q values and scale bytes take the uint8 kernel the MXFP4 cache warms.
    assert pack_dtypes[:2] == [torch.uint8, torch.uint8]
    packed = captured["q_scale"]
    assert packed.dtype == q_scale_dtype
    assert packed.shape == (2, 3, *q_scale_dims)
    assert torch.equal(packed[0, :2].view(torch.uint8), q_scale[:2].view(torch.uint8))
    assert torch.equal(packed[1].view(torch.uint8), q_scale[2:5].view(torch.uint8))
    assert torch.all(packed[0, 2].view(torch.uint8) == 0)
    if sm120:
        assert torch.all(topk_buf == 5)


@pytest.mark.parametrize("sm120", [True, False])
def test_warmup_and_reserve_workspace_preallocate_candidate_slot(sm120: bool):
    ws_calls: list[tuple[torch.device, int, int]] = []

    def _fake_decode_long_ws(dev: torch.device, rows: int, slot: int = 0):
        ws_calls.append((dev, rows, slot))

    fake_api = types.SimpleNamespace(_decode_long_ws=_fake_decode_long_ws)
    cuda_dev = torch.device("cuda", 0)
    with (
        mock.patch.dict(
            "sys.modules", {"flashinfer.experimental.sm120_dsa_indexer._api": fake_api}
        ),
        mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
    ):
        warmup_sm120_dsa_indexer_decode(cuda_dev, 64, has_candidate_source=False)
        warmup_sm120_dsa_indexer_decode(cuda_dev, 64, has_candidate_source=True)

    assert ws_calls == [(cuda_dev, 64, 0), (cuda_dev, 64, 0), (cuda_dev, 64, 1)]

    # reserve_workspace warms the SM120 decode state, slot 1 for a candidate
    # source, and nothing elsewhere.
    class _FakeWorkspace:
        def get_simultaneous(self, *specs):
            return [torch.empty((0,), dtype=dtype) for _, dtype in specs]

    fake_vllm_cfg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=16, max_num_batched_tokens=256
        ),
        num_speculative_tokens=4,
    )
    with (
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.profile."
            "get_current_vllm_config_or_none",
            return_value=fake_vllm_cfg,
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.profile._fused_sm120_indexer",
            return_value=sm120,
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.profile."
            "warmup_sm120_dsa_indexer_decode",
        ) as warmup_mock,
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.profile."
            "current_workspace_manager",
            return_value=_FakeWorkspace(),
        ),
        mock.patch(
            "vllm.model_executor.layers.sparse_indexer.profile.current_platform."
            "fp8_dtype",
            return_value=torch.float8_e4m3fn,
        ),
    ):
        reserve_workspace(
            torch.zeros((8, 5120), dtype=torch.bfloat16),
            torch.zeros((8, 32, 64), dtype=torch.uint8),
            total_seq_lens=1024,
            head_dim=128,
            use_fp4_cache=True,
            use_pcp=False,
            dcp_world_size=1,
            cp_kv_cache_interleave_size=1,
            fused_mqa_topk=False,
            fp32_decode_logits=True,
            chunk_decode=False,
            decode_budget=0,
            max_model_len=4096,
            logits_dtype=torch.float32,
            candidate_write=True,
        )

    if sm120:
        warmup_mock.assert_called_once_with(
            torch.device("cpu"), 80, has_candidate_source=True
        )
    else:
        warmup_mock.assert_not_called()


def test_sparse_attn_indexer_forwards_compress_ratio():
    indexer = object.__new__(SparseAttnIndexer)
    indexer.k_cache = types.SimpleNamespace(
        prefix="layer.indexer", kv_cache=torch.empty(0)
    )
    indexer.quant_block_size = 128
    indexer.scale_fmt = "ue8m0"
    indexer.topk_tokens = 512
    indexer.head_dim = 128
    indexer.max_model_len = 2048
    indexer.max_total_seq_len = 2048
    indexer.topk_indices_buffer = torch.empty((4, 512), dtype=torch.int32)
    indexer.skip_k_cache_insert = True
    indexer.use_pcp = False
    indexer.pcp_shard_decode_requests = False
    indexer.dense_mha_metadata_layer_name = ""
    indexer.use_fp4_cache = True
    indexer.dcp_rank = 0
    indexer.dcp_world_size = 1
    indexer._parallel_config = types.SimpleNamespace(cp_kv_cache_interleave_size=1)
    indexer.skip_topk_buffer_clear = False
    indexer.candidate_blocks = None
    indexer.candidate_block_size = 8
    indexer.candidate_write = False
    indexer.topk_backend = "auto"
    indexer.logits_dtype = torch.float32
    indexer.dcp_direct_topk_max_rows = 0
    indexer.cp_group_name = None
    indexer.compress_ratio = 2

    with mock.patch.object(
        torch.ops.vllm, "sparse_attn_indexer", return_value=indexer.topk_indices_buffer
    ) as op_mock:
        indexer.forward_cuda(
            torch.zeros((4, 5120), dtype=torch.bfloat16),
            (
                torch.zeros((4, 32, 64), dtype=torch.uint8),
                torch.zeros((4, 32), dtype=torch.int32),
            ),
            None,
            torch.ones((4, 32), dtype=torch.float32),
        )
    assert op_mock.call_args.kwargs["compress_ratio"] == 2
