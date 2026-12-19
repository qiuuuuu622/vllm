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
        use_a2a: bool = False,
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
        mgr.use_a2a = use_a2a
        mgr.dcp_q_replicate = dcp_q_replicate
        # Only the All-to-All combine up-projects before the collective.
        mgr.v_up_proj_combine = object() if use_a2a else None  # type: ignore[assignment]
        mgr.policy = DCPCombinePolicy(
            group=group,
            total_heads=num_heads * world_size,
            head_dim_l=512,
            v_head_dim=v_head_dim,
            query_head_dim=576,
            output_dtype=output_dtype,
            query_dtype=query_dtype,
        )
        return mgr

    # ag_rs: BF16 query all-gather + BF16 latent reduce-scatter + FP32 LSE.
    latent_mgr = _make_manager()
    assert latent_mgr.query_token_wire_bytes(128) == 64 * (576 * 2 + 512 * 2 + 4)

    # a2a moves V instead of L per head once v_first wins (>= 16 tokens here).
    a2a_mgr = _make_manager(use_a2a=True)
    assert a2a_mgr.query_token_wire_bytes(8) == 64 * (576 * 2 + 512 * 2 + 4)
    assert a2a_mgr.query_token_wire_bytes(128) == 64 * (576 * 2 + 256 * 2 + 4)

    # FP8 query backend.
    fp8_q_mgr = _make_manager(query_dtype=torch.float8_e4m3fn)
    assert fp8_q_mgr.query_token_wire_bytes(128) == 64 * (576 * 1 + 512 * 2 + 4)

    # Replicated query skips query AG bytes; DMA INT8 RS halves large output RS.
    qrep_mgr = _make_manager(dcp_q_replicate=True)
    assert qrep_mgr.query_token_wire_bytes(128) == 64 * (512 * 2 + 4)
    dma_i8_mgr = _make_manager(dma_rs_codec="i8_ring", dma_min_bytes=1 << 20)
    assert dma_i8_mgr.query_token_wire_bytes(1024) == 64 * (576 * 2 + 512 + 16 + 4)

    # DCP world_size < TP world_size scales by DCP heads, not TP heads.
    dcp4_mgr = _make_manager(num_heads=8, world_size=4)
    assert dcp4_mgr.query_token_wire_bytes(128) == 32 * (576 * 2 + 512 * 2 + 4)

    # End-to-end threshold check on 32K/64K NVFP4 (416 B/row), 139520 B/query:
    # - 32K (~13.6 MB gather): B=64 (~8.9 MB) skips, B=128 (~17.9 MB) gathers.
    # - 64K (~27.3 MB gather): B=128 skips, B=256 (~35.7 MB) gathers.
    builder = object.__new__(SparseMLACommonMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.dcp_world_size = 8
    builder.cp_kv_cache_interleave_size = 1
    builder.dcp_gather_shard_rows = 16384
    builder._dcp_gather_row_bytes = 416
    builder._dcp_query_token_bytes = 139520
    builder.dcp_manager = latent_mgr
    builder.kv_cache_spec = SimpleNamespace(block_size=256)  # type: ignore[assignment]

    def _meta(ctx_len: int, num_tokens: int) -> SimpleNamespace:
        return SimpleNamespace(
            num_reqs=1,
            num_actual_tokens=num_tokens,
            seq_lens_cpu_upper_bound=torch.tensor([ctx_len], dtype=torch.int32),
            block_table_tensor=torch.arange(64, dtype=torch.int32).unsqueeze(0),
        )

    assert builder._build_dcp_prefill_gather(_meta(32768, 64)) is None  # type: ignore[arg-type]
    assert builder._build_dcp_prefill_gather(_meta(32768, 128)) is not None  # type: ignore[arg-type]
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


@pytest.mark.parametrize(
    (
        "cp_interleave",
        "expected_pack_rows",
        "expected_645k_rows",
        "expected_645k_shard",
    ),
    [
        # interleave=1: 645,408 / 8 = 80,676 rows -> 64-row aligned 80,704 (> 32,832).
        (1, 32_832, 80_676, 80_704),
        # K3.1 interleave=1152: pack cap = 51,840 (414,720 tok); 645,408 -> 81,792.
        (1152, 51_840, 81_792, 81_792),
    ],
)
def test_dcp_prefill_gather_645k_uncapped_vs_pack_cap_and_growth(
    monkeypatch: pytest.MonkeyPatch,
    cp_interleave: int,
    expected_pack_rows: int,
    expected_645k_rows: int,
    expected_645k_shard: int,
) -> None:
    """With default `VLLM_DCP_GATHER_MAX_TOKENS=262144`:
    - startup pre-allocation (`apply_token_cap=True`) stays capped at 262K;
    - a single 645,408-token prompt (`shard_rows > 51,840`) stays on
      `dcp_prefill_gather` (up to uncapped `max_model_len=1M`) via on-demand
      `_DCPGatherWorkspace.get_slot()` growth;
    - multi-request batches of individually `<= pack` prompts (e.g. two 250K
      prompts) preserve the startup pack cap and do not grow the workspace;
    - steps exceeding `max_model_len` are still rejected."""
    from vllm.config import CacheConfig, ParallelConfig
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadataBuilder,
        dcp_prefill_gather_shard_rows,
    )
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        _DCPGatherWorkspace,
    )

    monkeypatch.delenv("VLLM_DCP_GATHER_MAX_TOKENS", raising=False)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1_048_576),
        cache_config=CacheConfig(block_size=64),
        kv_transfer_config=None,
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=cp_interleave,
            _allow_auto_resolve_cp_interleave_size=False,
            distributed_executor_backend="external_launcher",
        ),
    )

    pack_rows = dcp_prefill_gather_shard_rows(cfg)  # type: ignore[arg-type]
    max_rows = dcp_prefill_gather_shard_rows(
        cfg,  # type: ignore[arg-type]
        apply_token_cap=False,
    )
    assert pack_rows == expected_pack_rows
    assert pack_rows < expected_645k_shard < max_rows

    builder = SparseMLACommonMetadataBuilder.__new__(SparseMLACommonMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.dcp_world_size = 8
    builder.cp_kv_cache_interleave_size = cp_interleave
    builder.dcp_gather_pack_shard_rows = pack_rows
    builder.dcp_gather_max_shard_rows = max_rows
    builder.dcp_gather_shard_rows = pack_rows
    builder._dcp_gather_row_bytes = 656
    builder._dcp_query_token_bytes = 96 * 2180  # K3.1 H=96 BF16 AG+RS+LSE
    builder.dcp_manager = None
    builder.kv_cache_spec = SimpleNamespace(block_size=64)  # type: ignore[assignment]

    def _common(seq_lens: list[int], num_tokens: int) -> SimpleNamespace:
        max_blocks = max(s // 8 // 64 + 4 for s in seq_lens)
        return SimpleNamespace(
            num_reqs=len(seq_lens),
            num_actual_tokens=num_tokens,
            seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
            block_table_tensor=torch.zeros(
                (len(seq_lens), max_blocks), dtype=torch.int32
            ),
        )

    # 1. Single 645,408-token prompt with 8K prefill chunk stays on gather.
    gather_645k = builder._build_dcp_prefill_gather(
        _common([645_408], 8192)  # type: ignore[arg-type]
    )
    assert gather_645k is not None
    assert gather_645k.num_rows == expected_645k_rows
    assert gather_645k.shard_rows == expected_645k_shard
    assert gather_645k.shard_rows > pack_rows

    # 2. Multi-request batch of two 250K prompts (each <= pack, sum > pack)
    #    preserves the startup multi-request packing cap.
    assert (
        builder._build_dcp_prefill_gather(
            _common([250_000, 250_000], 8192)  # type: ignore[arg-type]
        )
        is None
    )

    # 3. Multi-request batch within startup pack cap succeeds.
    gather_2x100k = builder._build_dcp_prefill_gather(
        _common([100_000, 100_000], 8192)  # type: ignore[arg-type]
    )
    assert gather_2x100k is not None
    assert gather_2x100k.shard_rows <= pack_rows

    # 4. Co-scheduled 645K + 2K residual/SJF step stays on gather (within 1M)
    #    while 2x645K (> max_model_len ceiling) is rejected.
    gather_645k_plus_2k = builder._build_dcp_prefill_gather(
        _common([645_408, 2_048], 8192)  # type: ignore[arg-type]
    )
    assert gather_645k_plus_2k is not None
    assert pack_rows < gather_645k_plus_2k.shard_rows <= max_rows
    assert (
        builder._build_dcp_prefill_gather(
            _common([645_408, 645_408], 16_384)  # type: ignore[arg-type]
        )
        is None
    )

    # 5. `_DCPGatherWorkspace.get_slot()` pre-allocated at startup pack cap
    #    grows on demand to serve the 645K shard (tiny row_bytes=1 for CPU RAM).
    ws = _DCPGatherWorkspace(
        shard_rows=pack_rows, world_size=8, row_bytes=1, slots=1, device="cpu"
    )
    assert ws[0][0].shape == (pack_rows, 1)
    shard, gathered = ws.get_slot(0, gather_645k.shard_rows)
    assert shard.shape == (expected_645k_shard, 1)
    assert gathered.shape == (8 * expected_645k_shard, 1)


def test_dcp_prefill_gather_cudagraph_warmup_and_capture_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#67 Rule #3: on-demand workspace growth past `dcp_gather_pack_shard_rows`
    must be disabled identically in CUDA graph warmup and capture, decode-only
    batches must never activate `dcp_prefill_gather`, and `sparse_mla_attention`
    must not use bare `is_current_stream_capturing()`."""
    import inspect

    import vllm.model_executor.layers.attention.sparse_mla_attention as sparse_mla
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import cudagraph_capture_warmup

    # AST/source guard: never check bare is_current_stream_capturing() directly.
    src = inspect.getsource(sparse_mla)
    assert "is_current_stream_capturing" not in src
    assert "in_cudagraph_capture_or_warmup" in src

    builder = sparse_mla.SparseMLACommonMetadataBuilder.__new__(
        sparse_mla.SparseMLACommonMetadataBuilder
    )
    builder.metadata_cls = sparse_mla.SparseMLACommonMetadata
    builder.device = torch.device("cpu")
    builder.dcp_world_size = 8
    builder.cp_kv_cache_interleave_size = 1152
    builder.dcp_gather_pack_shard_rows = 51_840
    builder.dcp_gather_max_shard_rows = 149_760
    builder.dcp_gather_shard_rows = 51_840
    builder.supports_dcp_mixed_prefill_gather = False
    builder._dcp_gather_row_bytes = 656
    builder._dcp_query_token_bytes = 96 * 2180
    builder.dcp_manager = None
    builder._prefill_backend = None
    builder.topk_tokens = 2048
    builder.reorder_batch_threshold = 5
    builder.use_pcp = False
    builder.use_shardq = False
    builder.use_sp_shardq = False
    builder.dcp_shardq = None
    builder.req_id_per_token_buffer = torch.zeros(512, dtype=torch.int32)
    builder.kv_cache_spec = SimpleNamespace(block_size=64)  # type: ignore[assignment]
    builder.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        attention_config=SimpleNamespace(hisparse_config=None),
    )

    common_645k = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=8192,
        seq_lens_cpu_upper_bound=torch.tensor([645_408], dtype=torch.int32),
        block_table_tensor=torch.zeros((1, 1280), dtype=torch.int32),
    )
    # Eager outside capture/warmup -> accepts 645K via on-demand growth.
    assert (
        builder._build_dcp_prefill_gather(common_645k)  # type: ignore[arg-type]
        is not None
    )

    # Inside CUDA graph warmup (FULL or PIECEWISE) -> blocks on-demand growth.
    for cg_mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
        with cudagraph_capture_warmup(cg_mode):
            assert (
                builder._build_dcp_prefill_gather(common_645k)  # type: ignore[arg-type]
                is None
            )

    # Inside actual CUDA graph capture -> matches warmup identically (returns None).
    monkeypatch.setattr(sparse_mla, "in_cudagraph_capture_or_warmup", lambda: True)
    assert (
        builder._build_dcp_prefill_gather(common_645k)  # type: ignore[arg-type]
        is None
    )
    monkeypatch.undo()

    # Pure decode batch (SM120 FULL_DECODE_ONLY + DSpark spec=4 -> 5 tokens/req):
    # dcp_prefill_gather is always None across eager, warmup, and capture.
    qsl = torch.tensor([0, 5, 10], dtype=torch.int32)
    seq = torch.tensor([645_408, 645_408], dtype=torch.int32)
    decode_common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=10,
        max_query_len=5,
        max_seq_len=645_408,
        max_logits_per_req=None,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=seq,
        seq_lens_cpu_upper_bound=seq,
        block_table_tensor=torch.zeros((2, 1280), dtype=torch.int32),
        slot_mapping=torch.arange(10, dtype=torch.int64),
        causal=True,
        token_to_req_indices=lambda buf: buf[:10],
    )
    assert builder.build(0, decode_common).dcp_prefill_gather is None  # type: ignore[arg-type]
    with cudagraph_capture_warmup(CUDAGraphMode.FULL):
        assert builder.build(0, decode_common).dcp_prefill_gather is None  # type: ignore[arg-type]
