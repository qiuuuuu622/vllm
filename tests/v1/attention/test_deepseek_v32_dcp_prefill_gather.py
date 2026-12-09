# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DCP prefill KV gather metadata and wire thresholds."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention.sparse_mla_attention import DCPPrefillGather


def test_dcp_query_token_wire_bytes_and_gather_threshold() -> None:
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadataBuilder,
    )
    from vllm.v1.attention.ops.dcp import MLADCPManager
    from vllm.v1.attention.ops.dcp_combine_policy import DCPCombinePolicy

    def _make_manager(
        *,
        num_heads: int = 8,
        world_size: int = 8,
        query_dtype: torch.dtype = torch.bfloat16,
        output_dtype: torch.dtype = torch.bfloat16,
        v_head_dim: int | None = 256,
        has_v_up_proj: bool = True,
        has_v_first_int8: bool = True,
        v_first_int8_max_tokens: int = 512,
        dcp_q_replicate: bool = False,
        dma_rs_codec: str = "",
        dma_min_bytes: int = 8 << 20,
    ) -> MLADCPManager:
        dma_ring = (
            SimpleNamespace(
                disabled=False, rs_codec=dma_rs_codec, sharded_min_bytes=dma_min_bytes
            )
            if dma_rs_codec
            else None
        )
        group = SimpleNamespace(
            world_size=world_size,
            device_communicator=SimpleNamespace(pcie_dma_ring=dma_ring),
        )
        mgr = object.__new__(MLADCPManager)
        mgr.group = group  # type: ignore[assignment]
        mgr.num_heads = num_heads
        mgr.query_head_dim = 576
        mgr.output_head_dim = 512
        mgr.v_head_dim = v_head_dim
        mgr.query_dtype = query_dtype
        mgr.output_dtype = output_dtype
        mgr.use_a2a = False
        mgr.dcp_q_replicate = dcp_q_replicate
        mgr.v_up_proj_combine = object() if has_v_up_proj else None  # type: ignore[assignment]
        mgr.v_first_int8_rs = (  # type: ignore[assignment]
            SimpleNamespace(max_tokens=v_first_int8_max_tokens)
            if has_v_first_int8
            else None
        )
        mgr.policy = DCPCombinePolicy(
            group=group,
            total_heads=num_heads * world_size,
            head_dim_l=512,
            v_head_dim=v_head_dim,
            query_head_dim=576,
            output_dtype=output_dtype,
            query_dtype=query_dtype,
            use_a2a=False,
            has_v_first_int8=has_v_first_int8,
            v_first_int8_max_tokens=v_first_int8_max_tokens,
        )
        return mgr

    # SM120 GLM-5.3 with max_num_seqs=128: BF16 Q + INT8 v_first (<=128)
    # vs full latent combine cost (>128, where int8 workspace is bypassed).
    sm120_mgr = _make_manager(v_first_int8_max_tokens=128)
    assert sm120_mgr.query_token_wire_bytes(128) == 64 * (576 * 2 + 256 + 4 + 4)
    assert sm120_mgr.query_token_wire_bytes(256) == 64 * (576 * 2 + 512 * 2 + 4)
    assert sm120_mgr.query_token_wire_bytes(512) == 64 * (576 * 2 + 512 * 2 + 4)

    # Without v_up_proj_combine: falls back to full latent BF16 RS.
    latent_mgr = _make_manager(has_v_up_proj=False)
    assert latent_mgr.query_token_wire_bytes(128) == 64 * (576 * 2 + 512 * 2 + 4)

    # FP8 query backend + INT8 v_first.
    fp8_q_mgr = _make_manager(
        query_dtype=torch.float8_e4m3fn, v_first_int8_max_tokens=128
    )
    assert fp8_q_mgr.query_token_wire_bytes(128) == 64 * (576 * 1 + 256 + 4 + 4)
    assert fp8_q_mgr.query_token_wire_bytes(256) == 64 * (576 * 1 + 512 * 2 + 4)

    # Replicated query skips query AG bytes; DMA INT8 RS halves large output RS.
    qrep_mgr = _make_manager(dcp_q_replicate=True, v_first_int8_max_tokens=128)
    assert qrep_mgr.query_token_wire_bytes(128) == 64 * (256 + 4 + 4)
    dma_i8_mgr = _make_manager(
        dma_rs_codec="i8_ring", dma_min_bytes=1 << 20, v_first_int8_max_tokens=128
    )
    assert dma_i8_mgr.query_token_wire_bytes(1024) == 64 * (576 * 2 + 512 + 16 + 4)

    # DCP world_size < TP world_size scales by DCP heads, not TP heads.
    dcp4_mgr = _make_manager(num_heads=8, world_size=4, v_first_int8_max_tokens=128)
    assert dcp4_mgr.query_token_wire_bytes(128) == 32 * (576 * 2 + 256 + 4 + 4)

    # End-to-end threshold check on 32K/64K NVFP4 (416 B/row):
    # - 32K+128 (~13.7 MB gather): B=128 uses INT8 v_first (~11.6 MB) -> skips gather.
    # - 64K+256 (~27.4 MB gather): B=256 exceeds max_tokens=128 (~35.7 MB) -> gathers.
    builder = object.__new__(SparseMLACommonMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.dcp_world_size = 8
    builder.cp_kv_cache_interleave_size = 1
    builder.dcp_gather_shard_rows = 16384
    builder._dcp_gather_row_bytes = 416
    builder._dcp_query_token_bytes = 139520
    builder.dcp_manager = sm120_mgr
    builder.kv_cache_spec = SimpleNamespace(block_size=256)  # type: ignore[assignment]

    def _meta(ctx_len: int, num_tokens: int) -> SimpleNamespace:
        return SimpleNamespace(
            num_reqs=1,
            num_actual_tokens=num_tokens,
            seq_lens_cpu_upper_bound=torch.tensor([ctx_len], dtype=torch.int32),
            block_table_tensor=torch.arange(64, dtype=torch.int32).unsqueeze(0),
        )

    assert builder._build_dcp_prefill_gather(_meta(32768, 128)) is None  # type: ignore[arg-type]
    assert builder._build_dcp_prefill_gather(_meta(65536, 128)) is None  # type: ignore[arg-type]
    assert builder._build_dcp_prefill_gather(_meta(65536, 256)) is not None  # type: ignore[arg-type]
    assert builder._build_dcp_prefill_gather(_meta(65536, 512)) is not None  # type: ignore[arg-type]


def test_dcp_prefill_gather_local_row_indices_hoisted() -> None:
    gather = DCPPrefillGather(
        workspace_starts=torch.tensor([0], dtype=torch.int32),
        local_blocks=torch.tensor([2, 2, 5, 5], dtype=torch.int32),
        local_offsets=torch.tensor([0, 1, 0, 3], dtype=torch.int32),
        num_rows=4,
        shard_rows=64,
    )
    rows_64 = gather.local_row_indices(64)
    assert rows_64.dtype == torch.int64
    assert torch.equal(rows_64, torch.tensor([128, 129, 320, 323], dtype=torch.int64))
    # Repeated calls with the same stride return the exact cached tensor.
    assert gather.local_row_indices(64) is rows_64
    # Different stride produces its own cached entry.
    rows_128 = gather.local_row_indices(128)
    assert rows_128 is not rows_64
    assert torch.equal(rows_128, torch.tensor([256, 257, 640, 643], dtype=torch.int64))


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for Triton sparse_mla_index_remap kernel",
)
def test_index_group_remap_cache_dcp_gathered_local_and_dbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.attention.backends.mla import index_group as ig_mod
    from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

    device = torch.device("cuda")
    num_tokens, topk = 16, 128
    logical = torch.full((2 * num_tokens, topk), -1, dtype=torch.int32, device=device)
    logical[:num_tokens, :4] = torch.arange(4, dtype=torch.int32, device=device)
    logical[num_tokens:, :4] = torch.arange(4, 8, dtype=torch.int32, device=device)

    builder = SparseMLAIndexGroupBuilder(logical, max_decode_rows=4)
    group, idx0 = builder.register_layer(True)
    g1, idx1 = builder.register_layer(False)
    g2, idx2 = builder.register_layer(False)
    g3, idx3 = builder.register_layer(False)
    assert g1 is group and g2 is group and g3 is group
    assert (idx0, idx1, idx2, idx3) == (0, 1, 2, 3)

    req_ids = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    ws_starts = torch.tensor([0], dtype=torch.int32, device=device)

    gather_calls = 0
    orig_convert = ig_mod.triton_convert_req_index_to_global_index

    def _spy_convert(*args: object, **kwargs: object) -> object:
        nonlocal gather_calls
        gather_calls += 1
        return orig_convert(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        ig_mod, "triton_convert_req_index_to_global_index", _spy_convert
    )

    # Interleaved DBO u0 / u1: each ubatch launches once at layer 0, hits cache
    # at layers 1..3, and clears its slot after layer 3.
    cur_ubatch = 0
    monkeypatch.setattr(ig_mod, "dbo_current_ubatch_id", lambda: cur_ubatch)

    cur_ubatch = 0
    group.set_logical_topk_ready(0)
    cur_ubatch = 1
    group.set_logical_topk_ready(0)

    out_u: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    for layer_idx in (0, 1, 2, 3):
        for u in (0, 1):
            cur_ubatch = u
            topk_u = logical[u * num_tokens : (u + 1) * num_tokens]
            res = group.convert_dcp_gathered_topk(
                layer_idx,
                req_ids,
                block_table,
                topk_u,
                block_size=64,
                block_stride_rows=64,
                workspace_starts=ws_starts,
                workspace_rank_stride=64,
                dcp_size=8,
                dcp_rank=0,
                cp_kv_cache_interleave_size=1,
            )
            out_u[u].append(res)

    assert gather_calls == 2  # 1 per ubatch across 4 layers (8 calls -> 2 kernels)
    assert not group._remap_cache  # popped after final layer of each ubatch
    for u in (0, 1):
        ref = orig_convert(
            req_ids,
            block_table,
            logical[u * num_tokens : (u + 1) * num_tokens],
            BLOCK_SIZE=64,
            BLOCK_STRIDE_ROWS=64,
            NUM_TOPK_TOKENS=topk,
            HAS_PREFILL_WORKSPACE=True,
            prefill_workspace_request_ids=req_ids,
            prefill_workspace_starts=ws_starts,
            prefill_workspace_rank_stride=64,
            dcp_size=8,
            dcp_rank=0,
            cp_kv_cache_interleave_size=1,
        )
        assert isinstance(ref, torch.Tensor)
        for res in out_u[u]:
            assert torch.equal(res, ref)
    assert not torch.equal(out_u[0][0], out_u[1][0])

    # Invalidation on next step: mutating logical buffer + set_logical_topk_ready(0)
    # forces recomputation even with identical tensor data_ptr/shape.
    cur_ubatch = 0
    logical[:num_tokens, 0] = 7
    group.set_logical_topk_ready(0)
    new_l0 = group.convert_dcp_gathered_topk(
        0,
        req_ids,
        block_table,
        logical[:num_tokens],
        block_size=64,
        block_stride_rows=64,
        workspace_starts=ws_starts,
        workspace_rank_stride=64,
        dcp_size=8,
        dcp_rank=0,
        cp_kv_cache_interleave_size=1,
    )
    new_l1 = group.convert_dcp_gathered_topk(
        1,
        req_ids,
        block_table,
        logical[:num_tokens],
        block_size=64,
        block_stride_rows=64,
        workspace_starts=ws_starts,
        workspace_rank_stride=64,
        dcp_size=8,
        dcp_rank=0,
        cp_kv_cache_interleave_size=1,
    )
    assert gather_calls == 3
    assert new_l1 is new_l0
    assert not torch.equal(new_l0, out_u[0][0])

    # DCP local filter path also caches across shared-indexer layers.
    filter_calls = 0
    orig_filter = ig_mod.triton_filter_and_convert_dcp_index

    def _spy_filter(*args: object, **kwargs: object) -> object:
        nonlocal filter_calls
        filter_calls += 1
        return orig_filter(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ig_mod, "triton_filter_and_convert_dcp_index", _spy_filter)
    group.set_logical_topk_ready(0)
    f_outs = [
        group.filter_and_convert_dcp_topk(
            layer_idx,
            req_ids,
            block_table,
            logical[:num_tokens],
            dcp_size=8,
            dcp_rank=0,
            cp_kv_cache_interleave_size=1,
            block_size=64,
            block_stride_rows=64,
            return_valid_counts=True,
        )
        for layer_idx in (0, 1, 2, 3)
    ]
    assert filter_calls == 1
    assert not group._remap_cache
    for res in f_outs[1:]:
        assert res is f_outs[0]


def test_dcp_prefill_gather_metadata_for_512_aligned_split_ubatches() -> None:
    """u0 and u1 of a 512-aligned DCP8 split build exact, zero-waste gather layouts."""
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadataBuilder,
    )

    builder = SparseMLACommonMetadataBuilder.__new__(SparseMLACommonMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.dcp_world_size = 8
    builder.cp_kv_cache_interleave_size = 64
    builder.dcp_gather_shard_rows = 20480
    builder._dcp_gather_row_bytes = 656
    builder._dcp_query_token_bytes = 64 * 2180
    builder.kv_cache_spec = SimpleNamespace(block_size=64)  # type: ignore[assignment]

    # Single request: 65536 cached + 16384 new
    # -> u0 (8192 q, 73728 seq), u1 (8192 q, 81920 seq).
    block_table = torch.arange(1, 161, dtype=torch.int32).unsqueeze(0)
    for num_tokens, seq_len in ((8192, 73728), (8192, 81920)):
        common = SimpleNamespace(
            num_reqs=1,
            num_actual_tokens=num_tokens,
            seq_lens_cpu_upper_bound=torch.tensor([seq_len], dtype=torch.int32),
            block_table_tensor=block_table,
        )
        gather = builder._build_dcp_prefill_gather(common)  # type: ignore[arg-type]
        assert gather is not None
        expected_rows = seq_len // 8
        assert gather.num_rows == expected_rows
        assert gather.shard_rows == expected_rows
        assert gather.workspace_starts.tolist() == [0]
        assert gather.local_blocks.shape == (expected_rows,)
        assert gather.local_offsets.shape == (expected_rows,)
        # Every block referenced belongs to the request's prefix of blocks.
        assert gather.local_blocks[-1].item() == expected_rows // 64
