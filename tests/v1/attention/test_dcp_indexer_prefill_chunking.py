# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for rank-invariant local-K prefill chunking and max_seqlen_k
under pure DCP (0rz/vllm#157)."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm.model_executor.layers.sparse_indexer.dcp_aggregate as dcp_aggregate
import vllm.model_executor.layers.sparse_indexer.dcp_exchange as dcp_exchange
import vllm.model_executor.layers.sparse_indexer.dcp_workspace as dcp_workspace
import vllm.model_executor.layers.sparse_indexer.prefill as prefill
import vllm.model_executor.layers.sparse_indexer.prefill_gather as prefill_gather
import vllm.model_executor.layers.sparse_indexer.runtime as runtime
import vllm.v1.attention.backends.mla.indexer as mla_indexer
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
    build_prefill_chunk_metadata,
    dense_logits_rows,
)
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens


def _cpu_build_prefill_chunk_metadata_kernel(
    query_start_loc: torch.Tensor,
    uncompressed_seq_lens: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    row_start_cu: torch.Tensor,
    token_to_seq: torch.Tensor,
    cu_seq_len_ks: torch.Tensor,
    cu_seq_len_ke: torch.Tensor,
    qs_start: int,
    qs_stop: int,
    dcp_rank: int,
    dcp_world: int,
    dcp_interleave: int,
    *,
    num_reqs: int,
    COMPRESS_RATIO: int = 1,
    positions: torch.Tensor | None = None,
) -> None:
    """Exact CPU mirror of `BuildPrefillChunkMetadataKernel.kernel`."""
    for batch_idx in range(num_reqs):
        q_start = int(query_start_loc[batch_idx])
        q_end = int(query_start_loc[batch_idx + 1])
        q_len = q_end - q_start
        seq_start = int(cu_seq_lens[batch_idx])
        seq_end = int(cu_seq_lens[batch_idx + 1])
        row_start = int(row_start_cu[batch_idx])
        uncompressed = int(uncompressed_seq_lens[batch_idx])
        start_pos = uncompressed - q_len

        token_to_seq[seq_start:seq_end] = batch_idx
        if q_len == 0:
            continue
        offsets = torch.arange(q_len, dtype=torch.int32)
        abs_pos = q_start + offsets
        mask = (abs_pos >= qs_start) & (abs_pos < qs_stop)
        if not mask.any():
            continue
        out_pos = (abs_pos[mask] - qs_start).to(torch.int64)
        if positions is not None:
            global_ctx = positions[abs_pos[mask].to(torch.int64)] + 1
        else:
            global_ctx = start_pos + 1 + offsets[mask]
        len_per_token = torch.div(global_ctx, COMPRESS_RATIO, rounding_mode="floor")
        if dcp_world > 1:
            len_per_token = get_dcp_local_seq_lens(
                len_per_token, dcp_world, dcp_rank, dcp_interleave
            )
        cu_seq_len_ks[out_pos] = row_start
        cu_seq_len_ke[out_pos] = row_start + len_per_token.to(torch.int32)


@pytest.fixture
def cpu_chunk_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mla_indexer,
        "_BUILD_PREFILL_CHUNK_METADATA_KERNEL",
        _cpu_build_prefill_chunk_metadata_kernel,
    )
    monkeypatch.setattr(mla_indexer, "PIN_MEMORY", False)
    monkeypatch.setattr(mla_indexer, "async_tensor_h2d", lambda t, device: t.to(device))


def _make_builder(
    *,
    dcp_world_size: int = 1,
    dcp_rank: int = 0,
    use_pcp: bool = False,
    cp_interleave: int = 64,
    compress_ratio: int = 1,
    max_prefill_buffer_size: int = 40 * 1_048_576,
) -> DeepseekV32IndexerMetadataBuilder:
    builder = DeepseekV32IndexerMetadataBuilder.__new__(
        DeepseekV32IndexerMetadataBuilder
    )
    builder.device = torch.device("cpu")
    builder.dcp_world_size = dcp_world_size
    builder.dcp_rank = dcp_rank
    builder.pcp_world_size = 2 if use_pcp else 1
    builder.use_pcp = use_pcp
    builder.cp_group = None
    builder.pcp_rank = 0
    builder.cp_kv_cache_interleave_size = cp_interleave
    builder.compress_ratio = compress_ratio
    builder.compressed_cp_interleave_size = (
        cp_interleave // compress_ratio
        if dcp_world_size > 1 and compress_ratio > 1
        else cp_interleave
    )
    builder.use_shardq = False
    builder.decode_threshold = 1
    builder.use_flattening = True
    builder.supports_varlen = True
    builder.max_prefill_buffer_size = max_prefill_buffer_size
    builder.fused_mqa_topk_eligible = False
    builder.sm120_dsa_indexer_eligible = False
    builder.kv_cache_spec = SimpleNamespace(num_states=64)
    builder.compressed_slot_mapping_buffer = torch.zeros(16384, dtype=torch.int64)
    return builder


def _make_common_metadata(
    seq_lens: list[int],
    query_lens: list[int],
    *,
    req_idx: np.ndarray | None = None,
    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None,
) -> CommonAttentionMetadata:
    qsl = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(torch.tensor(query_lens, dtype=torch.int32), dim=0)
    seq_t = torch.tensor(seq_lens, dtype=torch.int32)
    num_tokens = int(qsl[-1])
    return CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=seq_t,
        seq_lens_cpu_upper_bound=seq_t,
        num_reqs=len(seq_lens),
        num_actual_tokens=num_tokens,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=torch.zeros((len(seq_lens), 1), dtype=torch.int32),
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
        req_idx=req_idx,
        dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
    )


@pytest.mark.parametrize("cp_interleave", [1, 64, 128])
@pytest.mark.parametrize(
    "seq_lens,query_lens",
    [
        ([80_000], [4608]),
        ([84_000], [4608]),
        ([50, 80_001, 13_337, 65_535, 131_072], [50, 2048, 1024, 512, 4096]),
    ],
)
def test_dcp8_rank_invariance_and_bounds(
    cpu_chunk_kernel: None,
    monkeypatch: pytest.MonkeyPatch,
    cp_interleave: int,
    seq_lens: list[int],
    query_lens: list[int],
) -> None:
    """Every DCP8 rank plans identical chunk_specs, identical max_seqlen_k,
    and identical max_global_seqlen_k; local row lengths never exceed
    max_seqlen_k and each chunk stays in one dense logits window."""
    monkeypatch.setattr(mla_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    common = _make_common_metadata(seq_lens, query_lens)
    world = 8

    per_rank_signatures = []
    for rank in range(world):
        builder = _make_builder(
            dcp_world_size=world,
            dcp_rank=rank,
            cp_interleave=cp_interleave,
        )
        meta = builder.build(0, common)
        assert meta.prefill is not None
        chunks = meta.prefill.chunks
        assert chunks

        sig = []
        for chunk in chunks:
            req_slice = slice(chunk.req_start, chunk.req_start + chunk.num_reqs)
            expected_local = get_dcp_local_seq_lens(
                common.seq_lens[req_slice], world, None, cp_interleave
            )
            assert chunk.max_seqlen_k == int(expected_local.max())
            assert chunk.max_global_seqlen_k == int(common.seq_lens[req_slice].max())
            assert chunk.max_local_total_seq_lens == int(expected_local.sum(0).max())
            assert chunk.local_total_seq_lens == int(expected_local[:, rank].sum())
            # Tight upper bound on cu_seqlen_ke - cu_seqlen_ks on every rank.
            row_lens = chunk.cu_seqlen_ke - chunk.cu_seqlen_ks
            assert int(row_lens.max()) <= chunk.max_seqlen_k
            # Pure DCP chunks must execute in a single dense logits window.
            rows = chunk.token_end - chunk.token_start
            assert rows <= dense_logits_rows(chunk.max_seqlen_k)
            sig.append(
                (
                    chunk.req_start,
                    chunk.num_reqs,
                    chunk.token_start,
                    chunk.token_end,
                    chunk.skip_kv_gather,
                    chunk.max_seqlen_k,
                    chunk.max_global_seqlen_k,
                    chunk.max_local_total_seq_lens,
                )
            )
        per_rank_signatures.append(sig)

    for rank in range(1, world):
        assert per_rank_signatures[rank] == per_rank_signatures[0]


@pytest.mark.parametrize(
    ("seq_len", "cp_interleave", "expected_local_max"),
    [
        (80_000, 1, 10_000),
        (80_000, 64, 10_048),
        (81_920, 64, 10_240),
        (84_000, 1, 10_500),
        (84_000, 64, 10_528),
    ],
)
def test_dcp8_80k_4608_rows_collapses_from_three_chunks_to_one(
    cpu_chunk_kernel: None,
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    cp_interleave: int,
    expected_local_max: int,
) -> None:
    """80K/84K prompt x 4608 rows with 512 MiB logits budget splits into 3
    chunks at DCP1, but collapses to 1 chunk at DCP8 with local max_seqlen_k
    and preserved global max_global_seqlen_k."""
    monkeypatch.setattr(mla_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    common = _make_common_metadata([seq_len], [4608])

    meta_dcp1 = _make_builder(dcp_world_size=1, cp_interleave=cp_interleave).build(
        0, common
    )
    assert meta_dcp1.prefill is not None
    assert len(meta_dcp1.prefill.chunks) == 3
    for chunk in meta_dcp1.prefill.chunks:
        assert chunk.max_seqlen_k == seq_len
        assert chunk.max_global_seqlen_k == seq_len

    for rank in (0, 3, 7):
        meta_dcp8 = _make_builder(
            dcp_world_size=8, dcp_rank=rank, cp_interleave=cp_interleave
        ).build(0, common)
        assert meta_dcp8.prefill is not None
        assert len(meta_dcp8.prefill.chunks) == 1
        chunk = meta_dcp8.prefill.chunks[0]
        assert (chunk.token_start, chunk.token_end) == (0, 4608)
        assert chunk.max_seqlen_k == expected_local_max
        assert chunk.max_global_seqlen_k == seq_len


def test_dcp8_workspace_subadditivity_bound(
    cpu_chunk_kernel: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sum_i max_r local(i, r) >= max_r sum_i local(i, r) =
    max_local_total_seq_lens keeps every chunk within workspace_size."""
    monkeypatch.setattr(mla_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    world, interleave = 8, 64
    # Global sum = 30_000 > workspace_size = 5_000, while local max sum fits
    # cleanly in 1-2 chunks and always satisfies max_local_total_seq_lens <= ws.
    seq_lens = [5_001, 5_002, 5_003, 5_004, 5_005, 4_985]
    query_lens = [64] * len(seq_lens)
    workspace_size = 2_500
    common = _make_common_metadata(seq_lens, query_lens)

    meta = _make_builder(
        dcp_world_size=world,
        dcp_rank=0,
        cp_interleave=interleave,
        max_prefill_buffer_size=workspace_size,
    ).build(0, common)
    assert meta.prefill is not None
    assert len(meta.prefill.chunks) >= 2
    for chunk in meta.prefill.chunks:
        req_slice = slice(chunk.req_start, chunk.req_start + chunk.num_reqs)
        local = get_dcp_local_seq_lens(
            common.seq_lens[req_slice], world, None, interleave
        )
        sum_of_rank_maxes = int(local.max(dim=1).values.sum())
        max_of_rank_sums = int(local.sum(dim=0).max())
        assert chunk.max_local_total_seq_lens == max_of_rank_sums
        assert max_of_rank_sums <= sum_of_rank_maxes <= workspace_size


def test_dcp8_compressed_kpool_uses_compressed_interleave(
    cpu_chunk_kernel: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With KV compression (e.g. kpool=4, cp_interleave=64 -> compressed=16),
    chunk planning and build_prefill_chunk_metadata agree on local lengths."""
    monkeypatch.setattr(mla_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    monkeypatch.setattr(
        mla_indexer,
        "get_compressed_slot_mapping",
        lambda num_tokens, slot_mapping, *a, **kw: slot_mapping,
    )
    seq_lens = [80_000]
    query_lens = [4608]
    common = _make_common_metadata(seq_lens, query_lens)
    builder = _make_builder(
        dcp_world_size=8, dcp_rank=5, cp_interleave=64, compress_ratio=4
    )
    meta = builder.build(0, common)
    assert meta.prefill is not None
    assert len(meta.prefill.chunks) == 1
    chunk = meta.prefill.chunks[0]
    assert chunk.max_global_seqlen_k == 20_000
    # 20_000 = 156 * (8 * 16) + 32 -> ranks 0..1 get 156*16 + 16 = 2_512.
    assert chunk.max_seqlen_k == 2_512


def test_pcp_dcp_keeps_global_max_seqlen_k(
    cpu_chunk_kernel: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under PCP+DCP (pcp_plan is not None), KV is all-gathered before scoring,
    so max_seqlen_k remains equal to max_global_seqlen_k."""
    monkeypatch.setattr(mla_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    world, interleave = 8, 64
    seq_lens = [80_000]
    query_lens = [4608]
    shard_rows = get_dcp_local_seq_lens(
        torch.tensor(seq_lens, dtype=torch.int32), world, 0, interleave
    )
    common = _make_common_metadata(
        seq_lens,
        query_lens,
        req_idx=np.array([0]),
        dcp_local_seq_lens_cpu_upper_bound=shard_rows,
    )
    builder = _make_builder(
        dcp_world_size=world, dcp_rank=3, use_pcp=True, cp_interleave=interleave
    )
    meta = builder.build(0, common)
    assert meta.prefill is not None
    # PCP+DCP budgets against global seq_lens (80K), so 4608 rows still splits
    # into 3 chunks and max_seqlen_k stays global (80_000).
    assert len(meta.prefill.chunks) == 3
    for chunk in meta.prefill.chunks:
        assert chunk.pcp_deinterleave_idx is not None
        assert chunk.max_seqlen_k == 80_000
        assert chunk.max_global_seqlen_k == 80_000


@pytest.mark.parametrize(
    ("seq_len", "expected_local_max", "expected_u16_wire"),
    [
        (80_000, 10_048, False),
        (65_536, 8_192, False),
        (65_535, 8_192, True),
        (64_000, 8_000, True),
    ],
)
def test_sparse_attn_indexer_uses_local_logits_and_global_wire_bound(
    cpu_chunk_kernel: None,
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    expected_local_max: int,
    expected_u16_wire: bool,
) -> None:
    """End-to-end prefill check: fp8_fp4_mqa_logits receives local
    chunk.max_seqlen_k while _merge_dcp_topk_global receives global
    chunk.max_global_seqlen_k as wire_num_positions (preventing u16 truncation
    at 80K)."""
    rows, topk, head_dim = 256, 512, 128
    qsl = torch.tensor([0, rows], dtype=torch.int32)
    seq_t = torch.tensor([seq_len], dtype=torch.int32)
    chunk = build_prefill_chunk_metadata(
        0,
        1,
        qsl,
        qsl,
        seq_t,
        seq_t,
        seq_t,
        torch.zeros((1, 1), dtype=torch.int32),
        compress_ratio=1,
        dcp_rank=0,
        dcp_world_size=8,
        cp_kv_cache_interleave_size=64,
    )
    assert chunk is not None
    assert chunk.max_seqlen_k == expected_local_max
    assert chunk.max_global_seqlen_k == seq_len

    seen_mqa_max_seqlen_k: list[int] = []
    seen_ag_dtypes: list[torch.dtype] = []

    def _fake_mqa_logits(q_in, _kv_in, _w, _ks, _ke, max_seqlen_k, **_kw):
        seen_mqa_max_seqlen_k.append(max_seqlen_k)
        return torch.zeros((q_in[0].shape[0], 16), dtype=torch.float32)

    class _FakeTopk:
        def prefill_takes_bf16_logits(self, *_a, **_kw) -> bool:
            return False

        def forward_prefill(self, _logits, _rs, _re, out, _k) -> None:
            out.fill_(-1)

        def uses_deterministic_topk(self, _k: int) -> bool:
            return False

    class _FakeWs:
        def get_simultaneous(self, *specs):
            return [torch.zeros(shape, dtype=dtype) for shape, dtype in specs]

    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    monkeypatch.setattr(runtime, "use_fused_mqa_topk", lambda **kw: False)
    monkeypatch.setattr(prefill, "dcp_shardq_context", lambda *_a: None)
    monkeypatch.setattr(prefill, "current_workspace_manager", lambda: _FakeWs())
    monkeypatch.setattr(
        prefill.ops, "cp_gather_indexer_k_quant_cache", lambda *a, **kw: None
    )
    for _indexer_module in (prefill, runtime):
        monkeypatch.setattr(_indexer_module, "mqa_logits_use_mx_scales", lambda: False)
    monkeypatch.setattr(prefill, "mqa_logits_mx_inputs", lambda _q, qs, w, _dt: (qs, w))
    monkeypatch.setattr(prefill, "fp8_fp4_mqa_logits", _fake_mqa_logits)
    monkeypatch.setattr(prefill, "as_fp32_logits", lambda logits, _re: logits)
    monkeypatch.setattr(prefill, "get_indexer_topk", lambda _b: _FakeTopk())
    monkeypatch.setattr(prefill.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(prefill.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        prefill.current_platform, "fp8_dtype", lambda: torch.float8_e4m3fn
    )
    monkeypatch.setattr(
        dcp_aggregate, "_assert_cutedsl_dcp_merge_supported", lambda *a: None
    )
    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    fake_cutedsl = SimpleNamespace(
        dcp_topk_score_bits=lambda _dt: 32,
        dcp_topk_id_bits=lambda n: max(1, min(32, (n - 1).bit_length())),
        pack_dcp_topk_candidates_compact_cutedsl=lambda _l, _t, p, **_kw: p.zero_(),
        pack_dcp_topk_candidates_cutedsl=lambda *a, **kw: None,
        stable_topk_from_gathered_candidates_cutedsl=lambda g, k, **kw: torch.full(
            (g.shape[1], k), -1, dtype=torch.int32
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl",
        fake_cutedsl,
    )

    def _fake_ag(inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
        assert dim == 0
        seen_ag_dtypes.append(inp.dtype)
        return inp.repeat(8, *([1] * (inp.dim() - 1)))

    for _indexer_module in (
        dcp_aggregate,
        dcp_exchange,
        dcp_workspace,
        prefill_gather,
    ):
        monkeypatch.setattr(
            _indexer_module,
            "get_dcp_group",
            lambda: SimpleNamespace(
                all_to_all_single=lambda inp: inp.clone(),
                all_gather=_fake_ag,
            ),
        )

    meta = DeepseekV32IndexerMetadata(
        seq_lens=seq_t,
        max_seq_len=seq_len,
        slot_mapping=torch.arange(rows, dtype=torch.int64),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=rows,
        prefill=DeepseekV32IndexerPrefillMetadata([chunk], max_prefill_seq_len=seq_len),
        decode=None,
    )
    monkeypatch.setattr(
        runtime,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"k": meta},
            cudagraph_runtime_mode=None,
            no_compile_layers={},
        ),
    )

    topk_buf = torch.full((rows, topk), -1, dtype=torch.int32)
    runtime.sparse_attn_indexer(
        hidden_states=torch.zeros((rows, 16)),
        k_cache_prefix="k",
        kv_cache=torch.zeros((1, 64, head_dim + 4), dtype=torch.uint8),
        q_quant=torch.zeros((rows, 32, head_dim), dtype=torch.float8_e4m3fn),
        q_scale=None,
        k=None,
        weights=torch.zeros((rows, 32), dtype=torch.float32),
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=topk,
        head_dim=head_dim,
        max_model_len=1_048_576,
        total_seq_lens=16_384,
        topk_indices_buffer=topk_buf,
        skip_k_cache_insert=True,
        use_pcp=False,
        pcp_shard_decode_requests=False,
        dense_mha_metadata_layer_name="",
        dcp_rank=0,
        dcp_world_size=8,
        cp_kv_cache_interleave_size=64,
    )

    assert seen_mqa_max_seqlen_k == [expected_local_max]
    assert seen_ag_dtypes == [torch.bfloat16 if expected_u16_wire else torch.int32]


def test_kimi_stage_keys_uses_max_global_seqlen_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`kimi_k3` `stage_keys` divides global seqlen by world; with local
    `max_seqlen_k` it must read `max_global_seqlen_k` so it does not divide
    by `world` twice."""
    import vllm.models.kimi_k3.amd.ops.fp4_indexer_prefill as kimi_fp4

    seen_grids: list[tuple[int, ...]] = []

    class _FakeKernel:
        def __getitem__(self, grid):
            seen_grids.append(grid)
            return lambda *a, **kw: None

    monkeypatch.setattr(kimi_fp4, "_pack_keys", _FakeKernel())
    monkeypatch.setattr(kimi_fp4, "_stage_keys", _FakeKernel())
    monkeypatch.setattr(
        kimi_fp4,
        "get_dcp_group",
        lambda: SimpleNamespace(all_gather=lambda x, dim=0: x.repeat(8, 1)),
    )

    chunk = DeepseekV32IndexerPrefillChunkMetadata(
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        cu_seqlen_ks=torch.zeros(1, dtype=torch.int32),
        cu_seqlen_ke=torch.tensor([10_000], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 80_000], dtype=torch.int32),
        token_to_seq=torch.zeros(80_000, dtype=torch.int32),
        total_seq_lens=80_000,
        max_seqlen_k=10_000,
        max_global_seqlen_k=80_000,
        token_start=0,
        token_end=1,
        num_reqs=1,
        local_cu_seq_lens=torch.tensor([0, 10_000], dtype=torch.int32),
        local_total_seq_lens=10_000,
        max_local_total_seq_lens=10_000,
    )
    kimi_fp4.stage_keys(
        torch.zeros((1, 68), dtype=torch.uint8),
        chunk,
        world=8,
        interleave=64,
    )
    # local_width = ceil(80_000 / 512) * 64 = 10_048 -> cdiv(10_048, 32) = 314
    assert seen_grids[0] == (1, 314)
