# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest import mock

import pytest
import torch

from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer import (
    sm120_dsa_indexer_decode,
    sm120_dsa_indexer_prefill,
    use_sm120_dsa_indexer,
)
from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
from vllm.models.glm5next.nvidia.sparse_indexer import (
    _decode_topk_tp_split,
    sparse_attn_indexer_kpool,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120), reason="SM120 DeepGEMM"
)
def test_deepgemm_fp8_kpool_pages_read_written_keys():
    from vllm.models.glm5next.common.sparse_indexer import kv_cache_as_quant_view
    from vllm.models.glm5next.nvidia.ops.kpool_compress import (
        kpool_compress_and_write_cache,
    )
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    # A pool repeated with its neighbor gives ties at the selection boundary.
    pos = torch.arange(65, device="cuda")
    keys = torch.zeros(65, 4, 128, device="cuda", dtype=torch.bfloat16)
    keys[:, :, 0] = (pos // 2 + 1)[:, None]
    scores, ape = torch.zeros_like(keys), torch.zeros(4, 128, device="cuda")
    q = torch.ones(1, 3, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.zeros(3, 32, device="cuda")
    weights[:, 0] = 1
    lens = torch.tensor([[63, 64, 65]], dtype=torch.int32, device="cuda")
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    for page in (32, 64):
        blocks = 128 // page
        table = torch.arange(blocks, 0, -1, device="cuda", dtype=torch.int32).view(
            1, -1
        )
        cache = torch.zeros(blocks + 1, 2, page, 132, device="cuda", dtype=torch.uint8)[
            :, 0
        ]
        slots = table[0, pos // page].long() * page + pos % page
        k, scale = kpool_compress_and_write_cache(
            cache, keys, scores, ape, slots, 4, return_compressed=True
        )
        meta = get_paged_mqa_logits_metadata(lens, page, sms)
        logits = fp8_fp4_paged_mqa_logits(
            (q, None),
            kv_cache_as_quant_view(cache, 128, False),
            weights,
            lens,
            table,
            meta,
            max_model_len=128,
        )
        ref = k.float().sum(dim=-1) * scale
        for row, length in enumerate((63, 64, 65)):
            valid = logits[row, :length]
            torch.testing.assert_close(valid, ref[:length], rtol=0, atol=0)
            ids = valid.topk(4).indices
            torch.testing.assert_close(
                ref[ids], ref[:length].topk(4).values, rtol=0, atol=0
            )


def _compute_segment_bounds_reference(
    query_start_loc: torch.Tensor,
    uncompressed_seq_lens: torch.Tensor,
    start_idx: int,
    end_idx: int,
    qs_start: int,
    qs_stop: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror of build_prefill_chunk_metadata's segment-bound calculation."""
    local_qsl = query_start_loc[start_idx : end_idx + 1] - query_start_loc[start_idx]
    req_q_start = local_qsl[:-1]
    req_q_end = local_qsl[1:]
    req_q_len = req_q_end - req_q_start
    slice_start = req_q_start.clamp(min=qs_start, max=qs_stop)
    slice_end = req_q_end.clamp(min=qs_start, max=qs_stop)
    seg_q_lens = (slice_end - slice_start).to(torch.int32)
    cu_seqlens_q = torch.empty(
        end_idx - start_idx + 1, dtype=torch.int32, device=query_start_loc.device
    )
    cu_seqlens_q[:1] = 0
    torch.cumsum(seg_q_lens, dim=0, out=cu_seqlens_q[1:])
    start_pos = uncompressed_seq_lens[start_idx:end_idx] - req_q_len
    q_causal_offsets = (start_pos + (slice_start - req_q_start)).to(torch.int64)
    return cu_seqlens_q, q_causal_offsets


def test_kernel_config_and_dense_fallback():
    cfg = KernelConfig(sparse_indexer_topk_backend="flashinfer_sm120")
    assert cfg.sparse_indexer_topk_backend == "flashinfer_sm120"

    topk = SparseIndexerTopk("flashinfer_sm120")
    logits = torch.zeros((4, 1024), dtype=torch.float32)
    with mock.patch.object(topk, "_resolve_auto", return_value="per_row") as auto_mock:
        assert topk.resolve_backend(logits, 512, 4) == "per_row"
        auto_mock.assert_called_once_with(logits, 512, 4)


def test_use_sm120_dsa_indexer_gating():
    with mock.patch(
        "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
        "has_flashinfer_sm120_dsa_indexer",
        return_value=True,
    ):
        assert use_sm120_dsa_indexer(
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=512,
            full_context=True,
        )
        assert use_sm120_dsa_indexer(
            "flashinfer_sm120",
            num_heads=64,
            head_dim=128,
            topk=2048,
            full_context=True,
        )
        assert not use_sm120_dsa_indexer(
            "auto", num_heads=32, head_dim=128, topk=512, full_context=True
        )
        assert not use_sm120_dsa_indexer(
            "flashinfer_sm120",
            num_heads=16,
            head_dim=128,
            topk=512,
            full_context=True,
        )
        assert not use_sm120_dsa_indexer(
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=512,
            full_context=False,
        )
        assert not use_sm120_dsa_indexer(
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=512,
            full_context=True,
            use_mx_scales=True,
        )
        assert not use_sm120_dsa_indexer(
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=4097,
            full_context=True,
        )


@pytest.mark.parametrize(
    ("query_lens", "seq_lens", "qs_start", "qs_stop", "compress_ratio"),
    [
        ([16], [16], 0, 16, 4),
        ([12], [100], 0, 12, 4),
        ([10, 7, 13], [40, 23, 101], 0, 30, 4),
        ([10, 7, 13], [40, 23, 101], 6, 22, 4),
        ([10, 7, 13], [40, 23, 101], 17, 30, 4),
        ([8, 9], [16, 32], 3, 11, 1),
    ],
)
def test_segment_bounds_match_per_row_causal_formula(
    query_lens: list[int],
    seq_lens: list[int],
    qs_start: int,
    qs_stop: int,
    compress_ratio: int,
):
    qsl = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(0)
    uncompressed = torch.tensor(seq_lens, dtype=torch.int32)
    compressed = uncompressed // compress_ratio
    cu_seqlens_k = torch.cat([torch.zeros(1, dtype=torch.int32), compressed.cumsum(0)])

    cu_seqlens_q, q_causal_offsets = _compute_segment_bounds_reference(
        qsl, uncompressed, 0, len(query_lens), qs_start, qs_stop
    )

    # Build ground truth per-row (ks, ke) using BuildPrefillChunkMetadataKernel's
    # exact formula: global_ctx = start_pos + 1 + offset, len = global_ctx // ratio.
    expected_ks: list[int] = []
    expected_ke: list[int] = []
    for b, (ql, sl) in enumerate(zip(query_lens, seq_lens)):
        start_pos = sl - ql
        row_start = int(cu_seqlens_k[b].item())
        for off in range(ql):
            abs_pos = int(qsl[b].item()) + off
            if qs_start <= abs_pos < qs_stop:
                expected_ks.append(row_start)
                expected_ke.append(row_start + (start_pos + 1 + off) // compress_ratio)

    assert int(cu_seqlens_q[-1].item()) == len(expected_ks)
    # Verify sm120_dsa_indexer's visibility rule:
    # j < Lk and j < (offset + u + 1) // ratio
    actual_ks: list[int] = []
    actual_ke: list[int] = []
    for s in range(len(query_lens)):
        seg_q_start = int(cu_seqlens_q[s].item())
        seg_q_end = int(cu_seqlens_q[s + 1].item())
        seg_k_start = int(cu_seqlens_k[s].item())
        seg_k_len = int(cu_seqlens_k[s + 1].item()) - seg_k_start
        offset = int(q_causal_offsets[s].item())
        for u in range(seg_q_end - seg_q_start):
            visible = min(seg_k_len, (offset + u + 1) // compress_ratio)
            actual_ks.append(seg_k_start)
            actual_ke.append(seg_k_start + visible)

    assert actual_ks == expected_ks
    assert actual_ke == expected_ke


def test_sm120_dsa_indexer_prefill_and_decode_wrappers():
    fake_dsa_mod = mock.MagicMock()
    with mock.patch.dict("sys.modules", {"flashinfer.dsa_indexer": fake_dsa_mod}):
        q_prefill = torch.zeros((8, 32, 128), dtype=torch.float8_e4m3fn)
        k_prefill = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)
        k_scale = torch.ones((64,), dtype=torch.float32)
        w_prefill = torch.ones((8, 32), dtype=torch.float32)
        cu_q = torch.tensor([0, 8], dtype=torch.int32)
        cu_k = torch.tensor([0, 64], dtype=torch.int32)
        offsets = torch.tensor([248], dtype=torch.int64)
        dst_prefill = torch.empty((8, 512), dtype=torch.int32)

        sm120_dsa_indexer_prefill(
            q_prefill,
            k_prefill,
            k_scale,
            w_prefill,
            cu_q,
            cu_k,
            offsets,
            ratio=4,
            max_seqlen_k=64,
            topk_dst=dst_prefill,
        )
        _, kwargs = fake_dsa_mod.dsa_indexer_det_topk.call_args
        assert kwargs["backend"] == "sm120"
        assert kwargs["return_scores"] is False
        assert kwargs["top_k"] == 512
        assert kwargs["ratio"] == 4
        assert kwargs["max_seqlen_k"] == 64
        assert kwargs["indices"] is dst_prefill

        fake_dsa_mod.reset_mock()

        q_dec = torch.zeros((4, 4, 32, 128), dtype=torch.float8_e4m3fn)
        kv_cache = torch.zeros((16, 896, 1, 132), dtype=torch.uint8)
        w_dec = torch.ones((16, 32), dtype=torch.float32)
        seq_lens = torch.full((4, 4), 1024, dtype=torch.int32)
        block_table = torch.zeros((4, 4), dtype=torch.int32)
        dst_dec = torch.empty((16, 512), dtype=torch.int32)

        sm120_dsa_indexer_decode(q_dec, kv_cache, w_dec, seq_lens, block_table, dst_dec)
        args, kwargs = fake_dsa_mod.dsa_indexer_det_topk.call_args
        assert args[0] is q_dec
        assert args[1] is kv_cache
        assert args[2] is w_dec
        assert args[3] is None and args[4] is None
        assert kwargs["backend"] == "sm120"
        assert kwargs["return_scores"] is False
        assert kwargs["top_k"] == 512
        assert kwargs["block_table"] is block_table
        assert kwargs["context_lens"] is seq_lens
        assert kwargs["indices"] is dst_dec


def test_decode_topk_tp_split_uses_sm120_path():
    q = torch.zeros((4, 2, 32, 128), dtype=torch.float8_e4m3fn)
    kv_cache = torch.zeros((8, 64, 1, 132), dtype=torch.uint8)
    weights = torch.ones((8, 32), dtype=torch.float32)
    seq_lens = torch.full((4, 2), 64, dtype=torch.int32)
    block_table = torch.zeros((4, 2), dtype=torch.int32)
    topk_dst = torch.full((8, 512), -1, dtype=torch.int32)

    def _fake_decode(q_in, kv_in, w_in, sl_in, bt_in, dst_in, q_scale=None):
        assert q_in.shape == (2, 2, 32, 128)
        assert w_in.shape == (4, 32)
        assert sl_in.shape == (2, 2)
        assert bt_in.shape == (2, 2)
        dst_in.fill_(42)

    with (
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer."
            "get_tensor_model_parallel_world_size",
            return_value=2,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.sm120_dsa_indexer_decode",
            side_effect=_fake_decode,
        ) as sm120_mock,
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.tp_all_gather",
            side_effect=lambda t: torch.cat([t, t], dim=0),
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.fp8_fp4_paged_mqa_logits",
            side_effect=AssertionError("DeepGEMM must not run on SM120 path"),
        ),
    ):
        _decode_topk_tp_split(
            (q, None),
            kv_cache,
            weights,
            seq_lens,
            block_table,
            topk_dst,
            select_k=512,
            max_pool_len=128,
            max_seq_len=512,
            logits_dtype=torch.float32,
            topk_backend="flashinfer_sm120",
            use_sm120=True,
        )

    sm120_mock.assert_called_once()
    assert torch.all(topk_dst == 42)


def test_sparse_attn_indexer_kpool_dummy_run_warms_sm120_decode_ws():
    fake_ctx = mock.MagicMock()
    fake_ctx.attn_metadata = None
    fake_ws = mock.MagicMock()

    hidden_states = torch.zeros((16, 4096), dtype=torch.bfloat16)
    kv_cache = torch.zeros((4, 64, 132), dtype=torch.uint8)
    q_quant = torch.zeros((16, 32, 128), dtype=torch.float8_e4m3fn)
    weights = torch.ones((16, 32), dtype=torch.float32)
    topk_buf = torch.full((16, 2048), -1, dtype=torch.int32)

    with (
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.get_forward_context",
            return_value=fake_ctx,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.current_workspace_manager",
            return_value=fake_ws,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.get_current_vllm_config_or_none",
            return_value=None,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.use_fused_mqa_topk",
            return_value=False,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.use_sm120_dsa_indexer",
            return_value=True,
        ),
        mock.patch(
            "vllm.models.glm5next.nvidia.sparse_indexer.warmup_sm120_dsa_indexer_decode"
        ) as warmup_mock,
    ):
        out = sparse_attn_indexer_kpool(
            hidden_states=hidden_states,
            k_cache_prefix="layer.0.indexer",
            kv_cache=kv_cache,
            q_quant=q_quant,
            q_scale=None,
            k=torch.zeros((16, 128), dtype=torch.bfloat16),
            weights=weights,
            quant_block_size=128,
            scale_fmt=None,
            topk_tokens=2048,
            head_dim=128,
            max_pool_len=1024,
            total_seq_lens=1024,
            topk_indices_buffer=topk_buf,
            skip_k_cache_insert=True,
            index_kpool=4,
            topk_backend="flashinfer_sm120",
        )

    assert out is topk_buf
    warmup_mock.assert_called_once_with(hidden_states.device, 16)
