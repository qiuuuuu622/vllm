# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DCP Indexer KV AllGather, M/W sharded scoring, and u20 wire codec."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.kernels.attention.dsa.dcp_topk_wire as wire
import vllm.model_executor.layers.sparse_indexer.prefill_gather as prefill_gather
import vllm.model_executor.layers.sparse_indexer.scorer as scorer
import vllm.v1.attention.backends.mla.indexer as mla_indexer
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
    DCP_INDEXER_GATHER_ROW_GROUP,
    DCP_INDEXER_KV_GATHER_MIN_ROWS,
    close_indexer_dcp_gather_workspaces,
    deinterleave_indexer_kv,
    get_indexer_dcp_gather_workspace,
    indexer_kv_row_layout,
    pack_local_indexer_kv,
)
from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
    DCP_TOPK_U16_SENTINEL,
    DCP_TOPK_U20_SENTINEL,
    all_gather_topk_indices,
    dcp_topk_u20_packed_cols,
    dcp_topk_wire_format,
    pack_topk_u20,
    unpack_topk_u20,
)
from vllm.model_executor.layers.sparse_indexer.scorer import IndexerScorer
from vllm.v1.attention.backends.mla.indexer import build_prefill_chunk_metadata
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens


def _cpu_build_chunk_kernel(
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
        global_ctx = (
            positions[abs_pos[mask].to(torch.int64)] + 1
            if positions is not None
            else start_pos + 1 + offsets[mask]
        )
        len_per_token = torch.div(global_ctx, COMPRESS_RATIO, rounding_mode="floor")
        if dcp_world > 1:
            len_per_token = get_dcp_local_seq_lens(
                len_per_token, dcp_world, dcp_rank, dcp_interleave
            )
        cu_seq_len_ks[out_pos] = row_start
        cu_seq_len_ke[out_pos] = row_start + len_per_token.to(torch.int32)


@pytest.mark.parametrize(
    ("num_positions", "expected"),
    [
        (0, "u16"),
        (1, "u16"),
        (65534, "u16"),
        (DCP_TOPK_U16_SENTINEL, "u16"),
        (65536, "u20"),
        (81920, "u20"),
        (131072, "u20"),
        (204800, "u20"),
        (1048574, "u20"),
        (DCP_TOPK_U20_SENTINEL, "u20"),
        (1048576, "i32"),
        (2000000, "i32"),
        (None, "i32"),
    ],
)
def test_dcp_topk_wire_format_boundaries(num_positions: int | None, expected: str):
    assert dcp_topk_wire_format(num_positions) == expected


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    ("rows", "cols"),
    [
        (1, 1),
        (3, 7),
        (5, 8),
        (7, 9),
        (13, 15),
        (16, 17),
        (33, 64),
        (65, 512),
        (259, 2048),
    ],
)
def test_u20_pack_unpack_roundtrip_and_edge_values(
    device_type: str, rows: int, cols: int
):
    """Exact u20 roundtrip across edge IDs (0, 65535, 65536, 1048574), -1
    sentinels, arbitrary row/col shapes, and strided destination buffers."""
    device = torch.device(device_type)
    torch.manual_seed(210 + rows * 31 + cols)

    data = torch.randint(0, 1048575, (rows, cols), dtype=torch.int32, device=device)
    # Inject -1 sentinels and exact boundary values across every 8-element lane.
    edge_vals = [0, 1, 65534, 65535, 65536, 1048573, 1048574, -1]
    for lane, val in enumerate(edge_vals):
        if lane < cols:
            data[0, lane] = val
    if rows > 1:
        data[1, :] = -1
    if rows > 2:
        data[2, ::2] = -1
        data[2, 1::2] = 1048574

    packed = pack_topk_u20(data)
    assert packed.shape == (rows, dcp_topk_u20_packed_cols(cols))
    assert packed.dtype == torch.int32
    if cols == 2048:
        # 8 x 20b -> 5 x u32 = 2.5 B/idx (-37.5% wire bytes vs int32).
        assert packed.nbytes * 8 == data.nbytes * 5

    unpacked = unpack_topk_u20(packed, cols)
    assert torch.equal(unpacked, data)

    # Strided destination buffer (e.g. topk_indices_buffer[:, :cols]).
    wide_buf = torch.full((rows, cols + 16), -77, dtype=torch.int32, device=device)
    unpack_topk_u20(packed, cols, out=wide_buf[:, :cols])
    assert torch.equal(wide_buf[:, :cols], data)
    assert torch.all(wide_buf[:, cols:] == -77)

    # Verify CUDA and CPU pack outputs are bit-for-bit identical.
    if device_type == "cuda":
        packed_cpu = pack_topk_u20(data.cpu())
        assert torch.equal(packed.cpu(), packed_cpu)


@pytest.mark.parametrize(
    "device_type",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("cp_interleave", [1, 16, 64])
@pytest.mark.parametrize("use_fp4_cache", [False, True])
def test_pack_and_deinterleave_indexer_kv_exact(
    device_type: str,
    world_size: int,
    cp_interleave: int,
    use_fp4_cache: bool,
):
    """Multi-request variable-length KV pack + rank-major AG + deinterleave
    reconstructs the exact global `(k_quant, k_scale)` byte for byte."""
    device = torch.device(device_type)
    torch.manual_seed(210 + world_size + cp_interleave + int(use_fp4_cache))
    block_size = 64
    head_dim = 128
    val_bytes, scale_bytes, row_bytes = indexer_kv_row_layout(
        head_dim, head_dim, use_fp4_cache
    )
    # Include short (< interleave), non-aligned, and multi-cycle requests.
    seq_lens = [17, 65, 513, 1024, 300]
    num_reqs = len(seq_lens)
    total_seq = sum(seq_lens)
    cu_seq_lens = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )

    ref_vals = torch.randint(
        0, 256, (total_seq, val_bytes), dtype=torch.uint8, device=device
    )
    ref_scales = torch.randint(
        0, 256, (total_seq, scale_bytes), dtype=torch.uint8, device=device
    )

    local_lens = get_dcp_local_seq_lens(
        torch.tensor(seq_lens, dtype=torch.int32),
        world_size,
        None,
        cp_interleave,
    )
    shard_caps = local_lens[:, 0].to(torch.int32)
    num_shard_rows = int(shard_caps.sum().item())
    shard_rows = (
        (num_shard_rows + DCP_INDEXER_GATHER_ROW_GROUP - 1)
        // DCP_INDEXER_GATHER_ROW_GROUP
        * DCP_INDEXER_GATHER_ROW_GROUP
    )
    shard_req_starts = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    torch.cumsum(shard_caps.to(device), dim=0, out=shard_req_starts[1:])

    # Distribute global tokens into per-rank paged caches with non-trivial
    # multi-layer block stride and shuffled physical block IDs.
    max_blocks = max(1, (int(shard_caps.max().item()) + block_size - 1) // block_size)
    num_phys_blocks = num_reqs * max_blocks + 4
    group_size = world_size * cp_interleave

    shards = []
    for rank in range(world_size):
        # Strided 2-layer allocation so kv_cache.stride(0) > block_size * row_bytes.
        backing = torch.zeros(
            (num_phys_blocks, 2, block_size, row_bytes),
            dtype=torch.uint8,
            device=device,
        )
        kv_cache = backing[:, 0]
        perm = torch.randperm(num_phys_blocks, dtype=torch.int32, device=device)
        block_table = perm[: num_reqs * max_blocks].view(num_reqs, max_blocks)

        local_cu = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
        torch.cumsum(
            local_lens[:, rank].to(device=device, dtype=torch.int32),
            0,
            out=local_cu[1:],
        )

        # Populate each rank's owned slots in its paged kv_cache.
        offset = 0
        for r, seq_len in enumerate(seq_lens):
            for t in range(seq_len):
                cycle, rem = divmod(t, group_size)
                owner, in_grp = divmod(rem, cp_interleave)
                if owner != rank:
                    continue
                loc = cycle * cp_interleave + in_grp
                blk = int(block_table[r, loc // block_size].item())
                in_blk = loc % block_size
                blk_flat = kv_cache[blk].reshape(-1)
                v0 = in_blk * val_bytes
                s0 = block_size * val_bytes + in_blk * scale_bytes
                blk_flat[v0 : v0 + val_bytes] = ref_vals[offset + t]
                blk_flat[s0 : s0 + scale_bytes] = ref_scales[offset + t]
            offset += seq_len

        shard = torch.full(
            (shard_rows, row_bytes), 0xAB, dtype=torch.uint8, device=device
        )
        pack_local_indexer_kv(
            kv_cache,
            shard,
            block_table,
            local_cu,
            shard_req_starts,
            num_shard_rows,
            val_bytes,
            scale_bytes,
        )
        shards.append(shard)

    gathered = torch.cat(shards, dim=0)
    out_vals = torch.empty_like(ref_vals)
    out_scales = torch.empty_like(ref_scales)
    deinterleave_indexer_kv(
        gathered,
        out_vals,
        out_scales,
        cu_seq_lens,
        shard_req_starts,
        total_seq,
        shard_rows,
        world_size,
        cp_interleave,
        val_bytes,
        scale_bytes,
    )
    assert torch.equal(out_vals, ref_vals)
    assert torch.equal(out_scales, ref_scales)


@pytest.mark.parametrize(
    ("seq_lens", "query_lens", "cp_interleave"),
    [
        ([81_920], [512], 64),
        ([81_920], [259], 64),
        ([50, 80_001, 13_337, 65_535, 131_072], [50, 128, 100, 33, 200], 64),
        ([1000, 2000, 3000], [100, 100, 57], 1),
    ],
)
def test_build_prefill_chunk_dcp_kv_gather_metadata_and_causal_bounds(
    monkeypatch: pytest.MonkeyPatch,
    seq_lens: list[int],
    query_lens: list[int],
    cp_interleave: int,
):
    """All DCP8 ranks agree on shard geometry and produce exact global causal
    bounds for both dense `(ks, ke)` and SM120 `(cu_seqlens_q, q_causal_offsets)`."""
    monkeypatch.setattr(
        mla_indexer, "_BUILD_PREFILL_CHUNK_METADATA_KERNEL", _cpu_build_chunk_kernel
    )
    monkeypatch.setattr(mla_indexer, "PIN_MEMORY", False)
    monkeypatch.setattr(mla_indexer, "async_tensor_h2d", lambda t, device: t.to(device))

    world = 8
    total_q = sum(query_lens)
    assert total_q >= DCP_INDEXER_KV_GATHER_MIN_ROWS
    qsl = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(0)
    seq_t = torch.tensor(seq_lens, dtype=torch.int32)
    bt = torch.zeros((len(seq_lens), 1), dtype=torch.int32)

    # Ground truth per-token global (ks, ke) over all queries.
    cu_k = [0]
    for s in seq_lens:
        cu_k.append(cu_k[-1] + s)
    expected_ks: list[int] = []
    expected_ke: list[int] = []
    for r, (ql, sl) in enumerate(zip(query_lens, seq_lens)):
        cached = sl - ql
        for off in range(ql):
            expected_ks.append(cu_k[r])
            expected_ke.append(cu_k[r] + cached + off + 1)

    gathered_ks: list[int] = []
    gathered_ke: list[int] = []
    sigs = []
    for rank in range(world):
        chunk = build_prefill_chunk_metadata(
            0,
            len(seq_lens),
            qsl,
            qsl,
            seq_t,
            seq_t,
            seq_t,
            bt,
            compress_ratio=1,
            dcp_rank=rank,
            dcp_world_size=world,
            cp_kv_cache_interleave_size=cp_interleave,
            enable_dcp_kv_gather=True,
            dcp_kv_gather_max_shard_rows=200_000,
            dcp_kv_gather_max_total_keys=1_000_000,
        )
        assert chunk is not None
        g = chunk.dcp_kv_gather
        assert g is not None
        assert g.shard_rows % DCP_INDEXER_GATHER_ROW_GROUP == 0
        sigs.append(
            (
                g.num_shard_rows,
                g.shard_rows,
                g.shard_q_rows,
                g.shard_req_starts.tolist(),
            )
        )

        local_m = g.local_q_end - g.local_q_start
        assert g.local_cu_seqlen_ks.shape == (local_m,)
        assert g.local_cu_seqlen_ke.shape == (local_m,)
        gathered_ks.extend(g.local_cu_seqlen_ks.tolist())
        gathered_ke.extend(g.local_cu_seqlen_ke.tolist())

        # Verify SM120 segment bounds reproduce the exact same per-row causal range.
        assert g.local_cu_seqlens_q is not None
        assert g.local_q_causal_offsets is not None
        assert int(g.local_cu_seqlens_q[-1].item()) == local_m
        sm120_ks: list[int] = []
        sm120_ke: list[int] = []
        for s in range(len(seq_lens)):
            qs0 = int(g.local_cu_seqlens_q[s].item())
            qs1 = int(g.local_cu_seqlens_q[s + 1].item())
            off0 = int(g.local_q_causal_offsets[s].item())
            for u in range(qs1 - qs0):
                sm120_ks.append(cu_k[s])
                sm120_ke.append(cu_k[s] + min(seq_lens[s], off0 + u + 1))
        assert sm120_ks == g.local_cu_seqlen_ks.tolist()
        assert sm120_ke == g.local_cu_seqlen_ke.tolist()

    assert all(sig == sigs[0] for sig in sigs)
    assert gathered_ks == expected_ks
    assert gathered_ke == expected_ke


@pytest.mark.parametrize(
    ("num_rows", "max_seq_len", "expected_sm120"),
    [
        (256, 66_560, False),
        (1536, 66_560, False),
        (4608, 81_920, False),
        (8191, 98_304, False),
        (8192, 81_920, True),
        (16384, 81_920, True),
        (512, 98_305, True),
        (1536, 131_072, True),
        (16384, 204_800, True),
    ],
)
def test_sm120_fused_vs_dense_dispatch_thresholds(
    monkeypatch: pytest.MonkeyPatch,
    num_rows: int,
    max_seq_len: int,
    expected_sm120: bool,
):
    monkeypatch.setattr(
        "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
        "has_flashinfer_sm120_dsa_indexer",
        lambda: True,
    )
    assert IndexerScorer.for_gathered_prefill(
        num_rows,
        max_seq_len,
        "auto",
        num_heads=32,
        head_dim=128,
        topk=2048,
    ) is (IndexerScorer.SM120 if expected_sm120 else IndexerScorer.DEEP_GEMM)


@pytest.mark.parametrize(
    ("num_rows", "max_seq_len"),
    [
        (256, 4_096),
        (1536, 32_768),
        (4096, 65_536),
        (8191, 98_304),
    ],
)
def test_sm120_explicit_backend_bypasses_deep_gemm_preference(
    monkeypatch: pytest.MonkeyPatch,
    num_rows: int,
    max_seq_len: int,
):
    """Explicit `--kernel-config '{"sparse_indexer_topk_backend":"flashinfer_sm120"}'`
    must select the fused SM120 kernel even inside DeepGEMM's preferred envelope,
    while keeping ragged-bounds / MX-scale / availability guards intact."""
    monkeypatch.setattr(
        "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
        "has_flashinfer_sm120_dsa_indexer",
        lambda: True,
    )
    assert (
        IndexerScorer.for_gathered_prefill(
            num_rows,
            max_seq_len,
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=2048,
        )
        is IndexerScorer.SM120
    )
    assert (
        IndexerScorer.for_gathered_prefill(
            num_rows,
            max_seq_len,
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=2048,
            has_ragged_bounds=False,
        )
        is IndexerScorer.DEEP_GEMM
    )
    assert (
        IndexerScorer.for_gathered_prefill(
            num_rows,
            max_seq_len,
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=2048,
            use_mx_scales=True,
        )
        is IndexerScorer.DEEP_GEMM
    )
    monkeypatch.setattr(
        "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
        "has_flashinfer_sm120_dsa_indexer",
        lambda: False,
    )
    assert (
        IndexerScorer.for_gathered_prefill(
            num_rows,
            max_seq_len,
            "flashinfer_sm120",
            num_heads=32,
            head_dim=128,
            topk=2048,
        )
        is IndexerScorer.DEEP_GEMM
    )


def test_indexer_num_heads_from_config_resolves_nested_dsa_config() -> None:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
        indexer_num_heads_from_config,
    )

    assert indexer_num_heads_from_config(None) == 0
    assert indexer_num_heads_from_config(SimpleNamespace(index_n_heads=64)) == 64
    assert (
        indexer_num_heads_from_config(
            SimpleNamespace(dsa_config=SimpleNamespace(index_num_heads=32))
        )
        == 32
    )


@pytest.mark.parametrize("use_sm120", [False, True])
def test_dbo_wait_comm_stream_called_only_before_sm120_fused(
    monkeypatch: pytest.MonkeyPatch,
    use_sm120: bool,
):
    """Deadlock guard: `dbo_wait_comm_stream()` must execute before
    `sm120_dsa_indexer_prefill`, and must NOT serialize the DBO-safe dense path."""
    monkeypatch.setattr(
        mla_indexer, "_BUILD_PREFILL_CHUNK_METADATA_KERNEL", _cpu_build_chunk_kernel
    )
    monkeypatch.setattr(mla_indexer, "PIN_MEMORY", False)
    monkeypatch.setattr(mla_indexer, "async_tensor_h2d", lambda t, device: t.to(device))

    rows = 8192 if use_sm120 else 512
    seq_len = 81_920 if use_sm120 else 1024
    topk = 16
    qsl = torch.tensor([0, rows], dtype=torch.int32)
    seq_t = torch.tensor([seq_len], dtype=torch.int32)
    bt = torch.zeros((1, (seq_len + 63) // 64), dtype=torch.int32)
    chunk = build_prefill_chunk_metadata(
        0,
        1,
        qsl,
        qsl,
        seq_t,
        seq_t,
        seq_t,
        bt,
        compress_ratio=1,
        dcp_rank=0,
        dcp_world_size=8,
        cp_kv_cache_interleave_size=64,
        enable_dcp_kv_gather=True,
        dcp_kv_gather_max_shard_rows=20_000,
        dcp_kv_gather_max_total_keys=200_000,
    )
    assert chunk is not None and chunk.dcp_kv_gather is not None

    events: list[str] = []
    monkeypatch.setattr(
        IndexerScorer,
        "for_gathered_prefill",
        lambda *a, **kw: IndexerScorer.SM120 if use_sm120 else IndexerScorer.DEEP_GEMM,
    )
    monkeypatch.setattr(
        scorer, "dbo_wait_comm_stream", lambda: events.append("wait_comm")
    )
    monkeypatch.setattr(wire, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw))
    monkeypatch.setattr(prefill_gather, "pack_local_indexer_kv", lambda *a, **kw: None)
    monkeypatch.setattr(
        prefill_gather, "deinterleave_indexer_kv", lambda *a, **kw: None
    )
    monkeypatch.setattr(prefill_gather, "mqa_logits_use_mx_scales", lambda: False)
    monkeypatch.setattr(scorer, "mqa_logits_mx_inputs", lambda _q, qs, w, _dt: (qs, w))

    def _fake_sm120(*a, **kw) -> None:
        events.append("sm120_prefill")
        a[9].fill_(0)

    def _fake_dense(q_in, *a, **kw) -> torch.Tensor:
        events.append("dense_logits")
        return torch.zeros((q_in[0].shape[0], 32), dtype=torch.float32)

    monkeypatch.setattr(scorer, "sm120_dsa_indexer_prefill", _fake_sm120)
    monkeypatch.setattr(scorer, "fp8_fp4_mqa_logits", _fake_dense)
    monkeypatch.setattr(scorer, "as_fp32_logits", lambda logits, _re: logits)

    class _FakeTopk:
        def prefill_takes_bf16_logits(self, *_a, **_kw) -> bool:
            return False

        def forward_prefill(self, _logits, _rs, _re, out, _k) -> None:
            events.append("dense_topk")
            out.fill_(0)

    monkeypatch.setattr(scorer, "get_indexer_topk", lambda _b: _FakeTopk())

    def _fake_ag_into(out_t: torch.Tensor, in_t: torch.Tensor) -> torch.Tensor:
        events.append("ag_into")
        out_t.copy_(in_t.repeat(8, *([1] * (in_t.dim() - 1))))
        return out_t

    fake_group = SimpleNamespace(
        unique_name="dcp:test_guard",
        world_size=8,
        all_gather_into=_fake_ag_into,
    )
    monkeypatch.setattr(prefill_gather, "get_dcp_group", lambda: fake_group)

    try:
        topk_out = torch.full((rows, topk), -1, dtype=torch.int32)
        prefill_gather._run_dcp_kv_gathered_prefill_chunk(
            chunk=chunk,
            kv_cache=torch.zeros((1, 64, 132), dtype=torch.uint8),
            k_quant_full=torch.zeros((seq_len, 128), dtype=torch.uint8),
            k_scale_full=torch.zeros((seq_len, 4), dtype=torch.uint8),
            q_slice=torch.zeros((rows, 32, 128), dtype=torch.float8_e4m3fn),
            q_scale_slice=None,
            weights_slice=torch.ones((rows, 32), dtype=torch.float32),
            topk_indices=topk_out,
            quant_block_size=128,
            topk_tokens=topk,
            head_dim=128,
            max_model_len=1_048_576,
            use_fp4_cache=False,
            dcp_world_size=8,
            topk_backend="auto",
            logits_dtype=torch.float32,
            k_gathered_at=None,
        )
    finally:
        close_indexer_dcp_gather_workspaces("dcp:test_guard")

    if use_sm120:
        assert events == ["ag_into", "wait_comm", "sm120_prefill", "ag_into"]
    else:
        assert "wait_comm" not in events
        assert events[0] == "ag_into"
        assert "dense_logits" in events
        assert "dense_topk" in events
        assert events[-1] == "ag_into"


def test_indexer_dcp_gather_workspace_shared_across_dbo_and_non_dbo():
    """Workspace cache ignores `slots` in the key so a 2-slot DBO workspace is
    reused by non-DBO steps without allocating a second buffer."""
    fake_group = SimpleNamespace(unique_name="dcp:test_ws_share", world_size=8)
    try:
        ws_dbo = get_indexer_dcp_gather_workspace(
            fake_group, 128, 132, slots=2, device="cpu"
        )
        ws_non_dbo = get_indexer_dcp_gather_workspace(
            fake_group, 64, 132, slots=1, device="cpu"
        )
        assert ws_non_dbo is ws_dbo
        assert len(ws_dbo.slots) == 2
        s0, g0 = ws_dbo.get_slot(0, 64)
        s1, g1 = ws_dbo.get_slot(1, 64)
        assert s0.shape == (64, 132) and g0.shape == (512, 132)
        assert s0.data_ptr() != s1.data_ptr()
        assert g0.data_ptr() != g1.data_ptr()
    finally:
        close_indexer_dcp_gather_workspaces("dcp:test_ws_share")


def test_all_gather_topk_indices_uses_all_gather_into_and_u20():
    """Verify `all_gather_topk_indices` routes through `all_gather_into` with
    u20 bitpacked words for 65536..1048575 and preserves -1 sentinels."""
    world = 8
    rows, topk = 259, 64
    shard_rows = (rows + world - 1) // world
    torch.manual_seed(210)
    full_ref = torch.randint(0, 1048575, (rows, topk), dtype=torch.int32)
    full_ref[0, 0] = 0
    full_ref[0, 1] = 65535
    full_ref[0, 2] = 65536
    full_ref[0, 3] = 1048574
    full_ref[0, 4] = -1
    full_ref[-1, :] = -1

    padded = torch.full((world * shard_rows, topk), -1, dtype=torch.int32)
    padded[:rows] = full_ref
    per_rank = [padded[r * shard_rows : (r + 1) * shard_rows] for r in range(world)]
    packed_all = torch.cat([pack_topk_u20(p) for p in per_rank], dim=0)

    seen_shapes: list[tuple[int, ...]] = []

    def _ag_into(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(src.shape))
        dst.copy_(packed_all)
        return dst

    grp = SimpleNamespace(world_size=world, all_gather_into=_ag_into)
    out = torch.empty((rows, topk), dtype=torch.int32)
    all_gather_topk_indices(per_rank[0], out, 81_920, grp, use_handoff=False)
    assert seen_shapes == [(shard_rows, dcp_topk_u20_packed_cols(topk))]
    assert torch.equal(out, full_ref)


def test_all_gather_topk_indices_u16_uses_uint8_bytes_not_bf16():
    """`u16` wire format must transfer raw `uint8` bytes (never `bfloat16`) so
    `PcieTransport._dma_gather_unchecked` bypasses lossy BF16 AG codecs
    (mxfp8_ring/fp8_ring/fp4_ring) and preserves every 16-bit index bit-exactly."""
    world = 8
    rows, topk = 259, 64
    shard_rows = (rows + world - 1) // world
    torch.manual_seed(211)
    full_ref = torch.randint(0, DCP_TOPK_U16_SENTINEL, (rows, topk), dtype=torch.int32)
    # Include bit patterns that are BF16 +/-Inf, NaN, and subnormals.
    full_ref[0, 0] = 0
    full_ref[0, 1] = 1
    full_ref[0, 2] = 0x7F80  # BF16 +Inf (32640)
    full_ref[0, 3] = 0x7FC0  # BF16 qNaN (32704)
    full_ref[0, 4] = 0xFF80  # BF16 -Inf (65408)
    full_ref[0, 5] = DCP_TOPK_U16_SENTINEL - 1  # 65534
    full_ref[0, 6] = -1
    full_ref[-1, :] = -1

    padded = torch.full((world * shard_rows, topk), -1, dtype=torch.int32)
    padded[:rows] = full_ref
    per_rank = [padded[r * shard_rows : (r + 1) * shard_rows] for r in range(world)]
    packed_all = torch.cat(
        [
            torch.where(p < 0, DCP_TOPK_U16_SENTINEL, p)
            .to(torch.uint16)
            .contiguous()
            .view(torch.uint8)
            .reshape(shard_rows, -1)
            for p in per_rank
        ],
        dim=0,
    )

    seen_dtypes: list[torch.dtype] = []
    seen_shapes: list[tuple[int, ...]] = []

    def _ag_into(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
        seen_dtypes.append(src.dtype)
        seen_shapes.append(tuple(src.shape))
        assert src.dtype == torch.uint8
        assert dst.dtype == torch.uint8
        dst.copy_(packed_all)
        return dst

    grp = SimpleNamespace(world_size=world, all_gather_into=_ag_into)
    out = torch.empty((rows, topk), dtype=torch.int32)
    all_gather_topk_indices(
        per_rank[0], out, DCP_TOPK_U16_SENTINEL, grp, use_handoff=False
    )
    assert seen_dtypes == [torch.uint8]
    assert seen_shapes == [(shard_rows, topk * 2)]
    assert torch.equal(out, full_ref)


def test_indexer_topk_from_config_resolves_nested_dsa_config() -> None:
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
        indexer_topk_from_config,
    )

    assert indexer_topk_from_config(None) == 0
    assert indexer_topk_from_config(SimpleNamespace(index_topk=2048)) == 2048
    assert (
        indexer_topk_from_config(
            SimpleNamespace(dsa_config=SimpleNamespace(index_topk=2048))
        )
        == 2048
    )


def test_for_gathered_prefill_per_row_stays_on_deep_gemm_at_long_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit `per_row` must stay on DeepGEMM even at M>=8192 and KV>96K so
    SM120 fused indexer is never invoked unless requested or `auto`."""
    monkeypatch.setattr(
        "vllm.model_executor.kernels.attention.dsa.sm120_dsa_indexer."
        "has_flashinfer_sm120_dsa_indexer",
        lambda: True,
    )
    assert (
        IndexerScorer.for_gathered_prefill(
            8192,
            131_072,
            "per_row",
            num_heads=32,
            head_dim=128,
            topk=2048,
        )
        is IndexerScorer.DEEP_GEMM
    )
    assert (
        IndexerScorer.for_gathered_prefill(
            8192,
            131_072,
            "auto",
            num_heads=32,
            head_dim=128,
            topk=2048,
        )
        is IndexerScorer.SM120
    )


def test_k31_blhnc_pack_deinterleave_with_interleave_1152_and_prefix_hit() -> None:
    """Verify Kimi-K3.1 BLHNC strided cache (block_size=64, interleave=1152,
    DCP=8) pack + deinterleave round-trips bit-exactly across multiple blocks."""
    world_size = 8
    cp_interleave = 1152
    block_size = 64
    head_dim = 128
    val_bytes, scale_bytes, row_bytes = indexer_kv_row_layout(head_dim, head_dim, False)
    seq_lens = [10_500, 3_000]
    num_reqs = len(seq_lens)
    total_seq = sum(seq_lens)
    group_size = world_size * cp_interleave

    torch.manual_seed(311)
    ref_vals = torch.randint(0, 256, (total_seq, val_bytes), dtype=torch.uint8)
    ref_scales = torch.randint(0, 256, (total_seq, scale_bytes), dtype=torch.uint8)

    local_lens = torch.zeros((num_reqs, world_size), dtype=torch.int32)
    for r, sl in enumerate(seq_lens):
        for t in range(sl):
            owner = (t // cp_interleave) % world_size
            local_lens[r, owner] += 1

    shard_caps = local_lens[:, 0]
    shard_req_starts = torch.zeros(num_reqs + 1, dtype=torch.int32)
    torch.cumsum(shard_caps, 0, out=shard_req_starts[1:])
    num_shard_rows = int(shard_caps.sum().item())
    shard_rows = (
        (num_shard_rows + DCP_INDEXER_GATHER_ROW_GROUP - 1)
        // DCP_INDEXER_GATHER_ROW_GROUP
        * DCP_INDEXER_GATHER_ROW_GROUP
    )
    cu_seq_lens = torch.tensor([0, *seq_lens], dtype=torch.int32).cumsum(0)
    max_blocks = (int(shard_caps.max().item()) + block_size - 1) // block_size
    num_phys_blocks = num_reqs * max_blocks + 3

    shards = []
    for rank in range(world_size):
        # Strided BLHNC-like backing: 3x block stride > block_size * row_bytes.
        backing = torch.zeros(
            (num_phys_blocks, 3, block_size, row_bytes), dtype=torch.uint8
        )
        kv_cache = backing[:, 1]
        perm = torch.randperm(num_phys_blocks, dtype=torch.int32)
        block_table = perm[: num_reqs * max_blocks].view(num_reqs, max_blocks)
        local_cu = torch.zeros(num_reqs + 1, dtype=torch.int32)
        torch.cumsum(local_lens[:, rank], 0, out=local_cu[1:])

        offset = 0
        for r, sl in enumerate(seq_lens):
            for t in range(sl):
                cycle, rem = divmod(t, group_size)
                owner, in_grp = divmod(rem, cp_interleave)
                if owner != rank:
                    continue
                loc = cycle * cp_interleave + in_grp
                blk = int(block_table[r, loc // block_size].item())
                in_blk = loc % block_size
                blk_flat = kv_cache[blk].reshape(-1)
                v0 = in_blk * val_bytes
                s0 = block_size * val_bytes + in_blk * scale_bytes
                blk_flat[v0 : v0 + val_bytes] = ref_vals[offset + t]
                blk_flat[s0 : s0 + scale_bytes] = ref_scales[offset + t]
            offset += sl

        shard = torch.full((shard_rows, row_bytes), 0xCD, dtype=torch.uint8)
        pack_local_indexer_kv(
            kv_cache,
            shard,
            block_table,
            local_cu,
            shard_req_starts,
            num_shard_rows,
            val_bytes,
            scale_bytes,
        )
        shards.append(shard)

    gathered = torch.cat(shards, dim=0)
    out_vals = torch.empty_like(ref_vals)
    out_scales = torch.empty_like(ref_scales)
    deinterleave_indexer_kv(
        gathered,
        out_vals,
        out_scales,
        cu_seq_lens,
        shard_req_starts,
        total_seq,
        shard_rows,
        world_size,
        cp_interleave,
        val_bytes,
        scale_bytes,
    )
    assert torch.equal(out_vals, ref_vals)
    assert torch.equal(out_scales, ref_scales)


def test_run_prefill_global_to_local_fallback_re_gathers_local_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug B regression: when a `dcp_kv_gather` chunk (global K) is followed by
    a tail sub-chunk (`dcp_kv_gather=None, skip_kv_gather=True`) with DBO off
    (`dbo_yield_count() == 0`), `run_prefill` must NOT reuse global K rows for
    local DCP scoring."""
    from vllm.model_executor.layers.sparse_indexer import prefill as prefill_mod

    k_quant_full = torch.zeros((64, 128), dtype=torch.uint8)
    k_scale_full = torch.zeros((64, 4), dtype=torch.uint8)

    class _FakeWorkspaceManager:
        def get_simultaneous(self, *_specs):
            return (k_quant_full, k_scale_full)

    monkeypatch.setattr(
        prefill_mod, "current_workspace_manager", lambda: _FakeWorkspaceManager()
    )
    monkeypatch.setattr(
        prefill_mod.current_platform, "fp8_dtype", lambda: torch.uint8
    )
    monkeypatch.setattr(prefill_mod.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(prefill_mod, "use_sm120_dsa_indexer", lambda *a, **k: False)
    monkeypatch.setattr(prefill_mod, "mqa_logits_use_mx_scales", lambda: False)
    monkeypatch.setattr(prefill_mod, "dbo_yield_count", lambda: 0)
    monkeypatch.setattr(prefill_mod, "dcp_shardq_context", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        prefill_mod, "mqa_logits_mx_inputs", lambda _q, qs, w, _d: (qs, w)
    )

    events: list[str] = []

    def _fake_dcp_gathered(**kwargs):
        events.append(f"global_gather:in={kwargs['k_gathered_at']}")
        return 0

    def _fake_local_gather(*_args, **_kwargs):
        events.append("local_gather")

    def _fake_mqa_logits(q_in, *_args, **_kwargs):
        return torch.zeros((q_in[0].shape[0], 8), dtype=torch.float32)

    class _FakeTopk:
        def prefill_takes_bf16_logits(self, *_a, **_k) -> bool:
            return False

        def uses_deterministic_topk(self, *_a, **_k) -> bool:
            return False

        def forward_prefill(self, _logits, _rs, _re, out, _k) -> None:
            out.fill_(0)

    class _FakeAgg:
        def __init__(self, *_a, **_k):
            pass

        def merge(self, *_a, **_k):
            events.append("local_merge")

    monkeypatch.setattr(
        prefill_mod, "_run_dcp_kv_gathered_prefill_chunk", _fake_dcp_gathered
    )
    monkeypatch.setattr(
        prefill_mod.ops, "cp_gather_indexer_k_quant_cache", _fake_local_gather
    )
    monkeypatch.setattr(prefill_mod, "fp8_fp4_mqa_logits", _fake_mqa_logits)
    monkeypatch.setattr(prefill_mod, "as_fp32_logits", lambda logits, _re: logits)
    monkeypatch.setattr(prefill_mod, "get_indexer_topk", lambda _b: _FakeTopk())
    monkeypatch.setattr(prefill_mod, "DcpTopkAggregator", _FakeAgg)

    chunk0 = SimpleNamespace(
        token_start=0,
        token_end=256,
        total_seq_lens=64,
        max_local_total_seq_lens=8,
        local_total_seq_lens=8,
        max_seqlen_k=8,
        max_global_seqlen_k=64,
        dcp_kv_gather=SimpleNamespace(),
        pcp_deinterleave_idx=None,
        skip_kv_gather=False,
        cu_seqlen_ks=torch.zeros(256, dtype=torch.int32),
        cu_seqlen_ke=torch.full((256,), 8, dtype=torch.int32),
        local_cu_seq_lens=torch.tensor([0, 8], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    chunk1 = SimpleNamespace(
        token_start=256,
        token_end=260,
        total_seq_lens=64,
        max_local_total_seq_lens=8,
        local_total_seq_lens=8,
        max_seqlen_k=8,
        max_global_seqlen_k=64,
        dcp_kv_gather=None,
        pcp_deinterleave_idx=None,
        skip_kv_gather=True,
        cu_seqlen_ks=torch.zeros(4, dtype=torch.int32),
        cu_seqlen_ke=torch.full((4,), 8, dtype=torch.int32),
        local_cu_seq_lens=torch.tensor([0, 8], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
    )
    meta = SimpleNamespace(
        num_decode_tokens=0,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        prefill=SimpleNamespace(
            chunks=[chunk0, chunk1],
            shardq_gather_indices=None,
        ),
    )
    fwd_ctx = SimpleNamespace(attn_metadata={})
    topk_buf = torch.full((260, 8), -1, dtype=torch.int32)
    prefill_mod.run_prefill(
        meta,
        fwd_ctx,
        "layer0.k_cache",
        torch.zeros((1, 64, 132), dtype=torch.uint8),
        torch.zeros((260, 32, 128), dtype=torch.uint8),
        None,
        torch.ones((260, 32), dtype=torch.float32),
        topk_buf,
        head_dim=128,
        quant_block_size=128,
        topk_tokens=8,
        max_model_len=1024,
        use_fp4_cache=False,
        dcp_rank=0,
        dcp_world_size=8,
        cp_kv_cache_interleave_size=1152,
        dcp_direct_topk_max_rows=0,
        candidate_blocks=None,
        candidate_block_size=0,
        candidate_write=False,
        topk_backend="per_row",
        logits_dtype=torch.float32,
        fused_mqa_topk=False,
    )
    assert events == ["global_gather:in=None", "local_gather", "local_merge"]
