# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ROCm pure-prefill DCP KV gather (MLA + Indexer), quantized routed
MoE input preservation under merged front, and Kimi-K3 prefill-only DBO."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import vllm.models.kimi_k3.amd.dsa as kimi_dsa
import vllm.models.kimi_k3.amd.linear as kimi_linear
import vllm.models.kimi_k3.amd.specialized_decode.runtime as spec_runtime
import vllm.models.kimi_k3.amd.specialized_decode.runtime.decode as spec_decode
import vllm.models.kimi_k3.common.dsa_cache as dsa_cache
import vllm.v1.attention.backends.mla.indexer as mla_indexer
import vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse as rocm_mla
import vllm.v1.attention.ops.rocm_aiter_mla_sparse as rocm_ops
from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
    DCP_INDEXER_KV_GATHER_MIN_ROWS,
    close_indexer_dcp_gather_workspaces,
    indexer_head_dim_from_config,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    DCPGatherWorkspace,
    DCPPrefillGather,
)
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner
from vllm.models.kimi_k3.amd.specialized_decode.runtime import MAX_ROWS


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
        uncomp_len = int(uncompressed_seq_lens[batch_idx])
        seq_start = int(cu_seq_lens[batch_idx])
        seq_end = int(cu_seq_lens[batch_idx + 1])
        row_start = int(row_start_cu[batch_idx])
        start_pos = uncomp_len - q_len
        for off in range(q_len):
            abs_pos = q_start + off
            if qs_start <= abs_pos < qs_stop:
                out_pos = abs_pos - qs_start
                cu_seq_len_ks[out_pos] = row_start
                gctx = (
                    int(positions[abs_pos]) + 1
                    if positions is not None
                    else start_pos + 1 + off
                )
                lpt = gctx // COMPRESS_RATIO
                if dcp_world > 1:
                    base = (lpt // dcp_interleave // dcp_world) * dcp_interleave
                    rem = lpt - base * dcp_world
                    rem = min(max(rem - dcp_rank * dcp_interleave, 0), dcp_interleave)
                    lpt = base + rem
                cu_seq_len_ke[out_pos] = row_start + lpt
        token_to_seq[seq_start:seq_end] = batch_idx


class _FakeDCPGroup:
    """In-process rank-0..W-1 all_gather_into simulator over prebuilt shards."""

    def __init__(
        self,
        shards_by_rank: list[torch.Tensor],
        rank: int,
        unique_name: str = "dcp:test_rocm_gather",
    ) -> None:
        self._shards = shards_by_rank
        self.rank_in_group = rank
        self.world_size = len(shards_by_rank)
        self.unique_name = unique_name

    def all_gather_into(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        shard_rows = input_.shape[0]
        for r in range(self.world_size):
            src = input_ if r == self.rank_in_group else self._shards[r]
            output[r * shard_rows : (r + 1) * shard_rows].copy_(src)


def test_indexer_head_dim_from_config_resolves_nested_dsa_config() -> None:
    assert indexer_head_dim_from_config(None) == 0
    assert indexer_head_dim_from_config(SimpleNamespace(index_head_dim=128)) == 128
    assert (
        indexer_head_dim_from_config(
            SimpleNamespace(dsa_config=SimpleNamespace(index_head_dim=128))
        )
        == 128
    )


def test_kimi_k3_indexer_builder_dcp_kv_gather_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_builder = object.__new__(mla_indexer.DeepseekV32IndexerMetadataBuilder)
    kimi_builder = object.__new__(dsa_cache.KimiK3IndexerMetadataBuilder)
    kimi_builder.vllm_config = SimpleNamespace()

    # On ROCm, base DeepseekV32 builder stays off (SHUFFLE layout), while
    # KimiK3 (block-flat NORMAL) opts in for FP8 and stays off for FP4.
    monkeypatch.setattr(mla_indexer.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(dsa_cache.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(dsa_cache, "kimi_k3_indexer_uses_fp4", lambda _cfg: False)
    assert base_builder._supports_dcp_kv_gather() is False
    assert kimi_builder._supports_dcp_kv_gather() is True

    monkeypatch.setattr(dsa_cache, "kimi_k3_indexer_uses_fp4", lambda _cfg: True)
    assert kimi_builder._supports_dcp_kv_gather() is False

    # On CUDA, both base DeepseekV32 and KimiK3 FP8 opt in; KimiK3 FP4 stays off.
    monkeypatch.setattr(mla_indexer.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(dsa_cache.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(dsa_cache.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(dsa_cache, "kimi_k3_indexer_uses_fp4", lambda _cfg: False)
    assert base_builder._supports_dcp_kv_gather() is True
    assert kimi_builder._supports_dcp_kv_gather() is True

    monkeypatch.setattr(dsa_cache, "kimi_k3_indexer_uses_fp4", lambda _cfg: True)
    assert kimi_builder._supports_dcp_kv_gather() is False


def test_rocm_dcp_kv_gathered_indexer_matches_full_context_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_run_rocm_dcp_kv_gathered_prefill_chunk` over a strided BLHNC
    cache produces exact global top-k indices matching full-context scoring."""
    monkeypatch.setattr(
        mla_indexer, "_BUILD_PREFILL_CHUNK_METADATA_KERNEL", _cpu_build_chunk_kernel
    )
    monkeypatch.setattr(
        rocm_ops, "rocm_fp8_mqa_logits", rocm_ops.fp8_mqa_logits_torch
    )
    # Use deterministic torch top-k on CPU in place of AITER / _C GPU ops.
    monkeypatch.setattr(
        "vllm._aiter_ops.rocm_aiter_ops.is_indexer_top_k_supported",
        lambda **_kwargs: True,
    )

    def _cpu_aiter_topk(
        logits: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        indices: torch.Tensor,
        topk_tokens: int,
    ) -> None:
        for i in range(logits.shape[0]):
            s, e = int(row_starts[i]), int(row_ends[i])
            width = e - s
            k = min(width, topk_tokens)
            indices[i].fill_(-1)
            if k > 0:
                top_local = torch.topk(logits[i, s:e], k, dim=-1).indices
                indices[i, :k] = top_local + s

    monkeypatch.setattr(
        "vllm._aiter_ops.rocm_aiter_ops.indexer_top_k_prefill", _cpu_aiter_topk
    )
    monkeypatch.setattr(
        rocm_ops,
        "_localize_aiter_prefill_topk",
        lambda indices, row_starts: indices.copy_(
            torch.where(indices < 0, indices, indices - row_starts.unsqueeze(1))
        ),
    )

    world = 4
    interleave = 1
    block_size = 16
    head_dim = 128
    num_heads = 4
    topk = 8
    # Two requests with total M >= DCP_INDEXER_KV_GATHER_MIN_ROWS (256).
    q_lens = [160, 128]
    seq_lens_list = [192, 160]
    total_q = sum(q_lens)
    total_k = sum(seq_lens_list)
    assert total_q >= DCP_INDEXER_KV_GATHER_MIN_ROWS

    torch.manual_seed(42)
    q = torch.randn(total_q, num_heads, head_dim, dtype=torch.float32).to(
        rocm_ops.FP8_DTYPE
    )
    weights = torch.rand(total_q, num_heads, dtype=torch.float32) + 0.1
    k_fp8_global = torch.randn(total_k, head_dim, dtype=torch.float32).to(
        rocm_ops.FP8_DTYPE
    )
    k_scale_global = torch.rand(total_k, dtype=torch.float32) + 0.5

    # Build strided BLHNC-like per-rank caches (extra padding bytes between blocks)
    # so cache_block_stride > block_size * 132 is exercised.
    row_bytes = head_dim + 4
    block_bytes = block_size * row_bytes
    strided_block_bytes = block_bytes + 512
    max_local_blocks = 8
    num_blocks = len(seq_lens_list) * max_local_blocks
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(
        len(seq_lens_list), max_local_blocks
    )

    per_rank_caches: list[torch.Tensor] = []
    for r in range(world):
        backing = torch.zeros((num_blocks, strided_block_bytes), dtype=torch.uint8)
        kv_cache = backing[:, :block_bytes].view(num_blocks, block_size, row_bytes)
        k_off = 0
        for req_i, seq_len in enumerate(seq_lens_list):
            local_pos = 0
            for t in range(seq_len):
                if (t // interleave) % world == r:
                    blk = int(block_table[req_i, local_pos // block_size])
                    off = local_pos % block_size
                    blk_flat = backing[blk, :block_bytes]
                    blk_flat[off * head_dim : (off + 1) * head_dim] = (
                        k_fp8_global[k_off + t].view(torch.uint8)
                    )
                    s_base = block_size * head_dim + off * 4
                    blk_flat[s_base : s_base + 4] = (
                        k_scale_global[k_off + t : k_off + t + 1].view(torch.uint8)
                    )
                    local_pos += 1
            k_off += seq_len
        per_rank_caches.append(kv_cache)

    query_start_loc = torch.tensor([0, q_lens[0], total_q], dtype=torch.int32)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)

    chunks = [
        mla_indexer.build_prefill_chunk_metadata(
            0,
            len(seq_lens_list),
            query_start_loc,
            query_start_loc,
            seq_lens,
            seq_lens,
            seq_lens,
            block_table,
            compress_ratio=1,
            dcp_rank=r,
            dcp_world_size=world,
            cp_kv_cache_interleave_size=interleave,
            enable_dcp_kv_gather=True,
            dcp_kv_gather_max_shard_rows=256,
            dcp_kv_gather_max_total_keys=1024,
        )
        for r in range(world)
    ]
    assert all(c is not None and c.dcp_kv_gather is not None for c in chunks)

    # Pre-pack each rank's KV shard and simulate two-collective 2a-shard across
    # all ranks to obtain rank 0's final global top-k indices.
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_kv_gather import (
        DCP_INDEXER_GATHER_ROW_GROUP,
        pack_local_indexer_kv,
    )

    kv_shards: list[torch.Tensor] = []
    for r in range(world):
        c = chunks[r]
        assert c is not None and c.dcp_kv_gather is not None
        shard = torch.zeros((c.dcp_kv_gather.shard_rows, row_bytes), dtype=torch.uint8)
        pack_local_indexer_kv(
            per_rank_caches[r],
            shard,
            c.block_table,
            c.local_cu_seq_lens,
            c.dcp_kv_gather.shard_req_starts,
            c.dcp_kv_gather.num_shard_rows,
            head_dim,
            4,
        )
        wire_rows = c.dcp_kv_gather.shard_rows // DCP_INDEXER_GATHER_ROW_GROUP
        kv_shards.append(shard.view(wire_rows, row_bytes * DCP_INDEXER_GATHER_ROW_GROUP))

    # Run each rank's scoring pass while capturing its packed wire top-k shard.
    wire_shards: list[torch.Tensor] = []

    def _capture_wire_group(rank: int):
        class _TwoPhaseGroup(_FakeDCPGroup):
            def __init__(self) -> None:
                super().__init__(kv_shards, rank, "dcp:test_rocm_2a")
                self._call = 0

            def all_gather_into(
                self, output: torch.Tensor, input_: torch.Tensor
            ) -> None:
                self._call += 1
                if self._call == 1:
                    super().all_gather_into(output, input_)
                else:
                    wire_shards.append(input_.clone())
                    if len(wire_shards) == world:
                        for rr in range(world):
                            rows = input_.shape[0]
                            output[rr * rows : (rr + 1) * rows].copy_(wire_shards[rr])

        return _TwoPhaseGroup()

    out_topk = torch.full((total_q, topk), -1, dtype=torch.int32)
    try:
        for r in range(world):
            c = chunks[r]
            assert c is not None
            monkeypatch.setattr(rocm_ops, "get_dcp_group", lambda rr=r: _capture_wire_group(rr))
            k_fp8_buf = torch.empty((total_k, head_dim), dtype=rocm_ops.FP8_DTYPE)
            k_scale_buf = torch.empty((total_k, 4), dtype=torch.uint8)
            rocm_ops._run_rocm_dcp_kv_gathered_prefill_chunk(
                chunk=c,
                kv_cache=per_rank_caches[r],
                k_fp8_full=k_fp8_buf,
                k_scale_full=k_scale_buf,
                q_slice=q,
                weights_slice=weights,
                topk_indices=out_topk,
                quant_block_size=head_dim,
                topk_tokens=topk,
                head_dim=head_dim,
                max_model_len=4096,
                dcp_world_size=world,
                compress_ratio=1,
                k_gathered_at=None,
            )
    finally:
        close_indexer_dcp_gather_workspaces("dcp:test_rocm_2a")

    # Reference full-context scoring.
    cu_ks = torch.empty(total_q, dtype=torch.int32)
    cu_ke = torch.empty(total_q, dtype=torch.int32)
    cu_seq_lens = torch.tensor([0, seq_lens_list[0], total_k], dtype=torch.int32)
    _cpu_build_chunk_kernel(
        query_start_loc,
        seq_lens,
        cu_seq_lens,
        cu_seq_lens,
        torch.empty(total_k, dtype=torch.int32),
        cu_ks,
        cu_ke,
        0,
        total_q,
        0,
        1,
        1,
        num_reqs=len(seq_lens_list),
    )
    ref_logits = rocm_ops.fp8_mqa_logits_torch(
        q, (k_fp8_global, k_scale_global.unsqueeze(-1)), weights, cu_ks, cu_ke
    )
    ref_topk = torch.full((total_q, topk), -1, dtype=torch.int32)
    _cpu_aiter_topk(ref_logits, cu_ks, cu_ke, ref_topk, topk)
    ref_topk = torch.where(ref_topk < 0, ref_topk, ref_topk - cu_ks.unsqueeze(1))

    assert torch.equal(out_topk.sort(dim=-1).values, ref_topk.sort(dim=-1).values)


def test_rocm_mla_forward_mqa_dcp_gathered_maps_slots_and_slices_dbo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `ROCMAiterMLASparseImpl.forward_mqa_dcp_gathered` packs local KV
    rows, hands off all_gather_into, remaps global top-k into gathered workspace
    slots, compacts CSR, and invokes `triton_sparse_mla_fwd(..., return_lse=False)`."""
    world = 2
    rank = 1
    row_bytes = 656
    block_size = 4
    shard_rows = 8
    num_tokens = 3
    num_heads = 2
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    topk = 4

    impl = object.__new__(rocm_mla.ROCMAiterMLASparseImpl)
    impl.dcp_world_size = world
    impl.dcp_rank = rank
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope_head_dim
    impl.scale = 0.125
    impl.q_concat_buffer = torch.zeros(
        (8, num_heads, kv_lora_rank + qk_rope_head_dim), dtype=torch.bfloat16
    )
    impl.topk_indices_buffer = torch.full((8, topk), -1, dtype=torch.int32)
    # Place this microbatch's rows at DBO token_offset=4.
    impl.topk_indices_buffer[4:7] = torch.tensor(
        [
            [0, 1, 2, -1],
            [0, 3, -1, -1],
            [1, 2, 3, 4],
        ],
        dtype=torch.int32,
    )
    impl.dcp_gather_workspace = DCPGatherWorkspace(
        shard_rows=shard_rows,
        world_size=world,
        row_bytes=row_bytes,
        slots=2,
        device=torch.device("cpu"),
    )

    kv_cache = torch.arange(
        2 * block_size * row_bytes, dtype=torch.uint8
    ).view(2, block_size, row_bytes)
    peer_shard = torch.full((shard_rows, row_bytes), 77, dtype=torch.uint8)
    fake_group = _FakeDCPGroup([peer_shard, torch.empty_like(peer_shard)], rank=rank)

    monkeypatch.setattr(rocm_mla, "get_dcp_group", lambda: fake_group)
    monkeypatch.setattr(rocm_mla, "dbo_current_ubatch_id", lambda: 1)
    monkeypatch.setattr(rocm_mla, "dbo_token_rows", lambda t: t[4:])
    monkeypatch.setattr(
        rocm_mla,
        "dbo_comm_handoff",
        lambda fn, *args, **kwargs: fn(*args, **kwargs),
    )

    # Stub the GPU Triton index-remap + CSR-compact + sparse MLA kernel on CPU.
    def _cpu_convert(
        req_id,
        block_table,
        token_indices,
        *,
        HAS_PREFILL_WORKSPACE,
        prefill_workspace_starts,
        prefill_workspace_rank_stride,
        dcp_size,
        cp_kv_cache_interleave_size,
        return_valid_counts,
        **_kwargs,
    ):
        assert HAS_PREFILL_WORKSPACE and return_valid_counts
        out = torch.full_like(token_indices, -1)
        counts = torch.zeros(token_indices.shape[0], dtype=torch.int32)
        group = dcp_size * cp_kv_cache_interleave_size
        for r_i in range(token_indices.shape[0]):
            req = int(req_id[r_i])
            w_start = int(prefill_workspace_starts[req])
            k_out = 0
            for c_i in range(token_indices.shape[1]):
                tok = int(token_indices[r_i, c_i])
                if tok >= 0:
                    cycle, rem = divmod(tok, group)
                    owner, in_grp = divmod(rem, cp_kv_cache_interleave_size)
                    loc = cycle * cp_kv_cache_interleave_size + in_grp
                    out[r_i, k_out] = (
                        owner * prefill_workspace_rank_stride + w_start + loc
                    )
                    k_out += 1
            counts[r_i] = k_out
        return out, counts

    def _cpu_compact(indices, counts):
        indptr = torch.zeros(indices.shape[0] + 1, dtype=torch.int32)
        torch.cumsum(counts, dim=0, out=indptr[1:])
        packed = torch.cat([indices[i, : int(counts[i])] for i in range(indices.shape[0])])
        return indptr, packed

    captured: dict[str, object] = {}

    def _fake_triton_sparse_mla(
        q, kv, out, scale, indptr, packed, *, has_invalid, return_lse, **_kwargs
    ):
        captured["q_shape"] = tuple(q.shape)
        captured["kv_shape"] = tuple(kv.shape)
        captured["indptr"] = indptr.clone()
        captured["packed"] = packed.clone()
        captured["has_invalid"] = has_invalid
        captured["return_lse"] = return_lse
        out.fill_(1.5)
        return None

    monkeypatch.setattr(rocm_mla, "convert_dcp_gathered_req_index", _cpu_convert)
    monkeypatch.setattr(rocm_mla, "_compact_dcp_indices", _cpu_compact)
    monkeypatch.setattr(
        rocm_mla.rocm_aiter_ops, "triton_sparse_mla_fwd", _fake_triton_sparse_mla
    )

    gather = DCPPrefillGather(
        workspace_starts=torch.tensor([0], dtype=torch.int32),
        local_blocks=torch.tensor([0, 0, 1], dtype=torch.int32),
        local_offsets=torch.tensor([0, 1, 0], dtype=torch.int32),
        num_rows=3,
        shard_rows=shard_rows,
    )
    attn_metadata = SimpleNamespace(
        block_size=block_size,
        topk_start=0,
        req_id_per_token=torch.zeros(num_tokens, dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        cp_kv_cache_interleave_size=1,
        attn_out_dtype=torch.bfloat16,
    )
    q = torch.randn(num_tokens, num_heads, kv_lora_rank + qk_rope_head_dim, dtype=torch.bfloat16)

    out = impl.forward_mqa_dcp_gathered(q, kv_cache, attn_metadata, gather, layer=None)
    assert out.shape == (num_tokens, num_heads, kv_lora_rank)
    assert torch.all(out == 1.5)
    assert captured["kv_shape"] == (world * shard_rows, 1, row_bytes)
    assert captured["has_invalid"] is False
    assert captured["return_lse"] is False
    assert torch.equal(captured["indptr"], torch.tensor([0, 3, 5, 9], dtype=torch.int32))
    # Interleave 1, world 2, shard_rows 8: tok 0->0, 1->8, 2->1, 3->9, 4->2.
    assert torch.equal(
        captured["packed"],
        torch.tensor([0, 8, 1, 0, 9, 8, 1, 9, 2], dtype=torch.int32),
    )
    # Verify ubatch slot 1 gathered buffer holds peer rank 0 + rank 1 local rows.
    _, gathered_slot1 = impl.dcp_gather_workspace[1]
    assert torch.equal(gathered_slot1[:shard_rows], peer_shard)
    assert torch.equal(gathered_slot1[shard_rows + 2], kv_cache[1, 0])


def test_kimi_k3_dsa_prefill_score_only_guard() -> None:
    scores = torch.empty((16, 4), dtype=torch.float32)
    chunk_no_gather = SimpleNamespace(dcp_kv_gather=None)
    chunk_with_gather = SimpleNamespace(dcp_kv_gather=SimpleNamespace())
    meta_plain = SimpleNamespace(
        num_prefills=1,
        use_pcp=False,
        prefill=SimpleNamespace(shardq_gather_indices=None, chunks=[chunk_no_gather]),
    )
    meta_kv_gather = SimpleNamespace(
        num_prefills=1,
        use_pcp=False,
        prefill=SimpleNamespace(
            shardq_gather_indices=None, chunks=[chunk_with_gather]
        ),
    )
    mla_with_gather = SimpleNamespace(dcp_prefill_gather=SimpleNamespace())
    mla_no_gather = SimpleNamespace(dcp_prefill_gather=None)

    assert kimi_dsa._can_use_dcp_prefill_scores(meta_plain, 8, scores, mla_no_gather)
    assert not kimi_dsa._can_use_dcp_prefill_scores(
        meta_plain, 8, scores, mla_with_gather
    )
    assert not kimi_dsa._can_use_dcp_prefill_scores(
        meta_kv_gather, 8, scores, mla_no_gather
    )


def test_kimi_k3_dbo_prefill_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. KimiK3DeltaAttention shares split prefill slot across DBO microbatches.
    assert KimiK3DeltaAttention.shares_split_prefill_slot is True

    # 2. _new_block_residual slices via dbo_token_rows so ubatch 1 doesn't
    #    clobber ubatch 0's attn_res block bank.
    bank = torch.zeros((16, 4, 8), dtype=torch.bfloat16)
    fake_ws = SimpleNamespace(get_persistent=lambda *_args: bank)
    monkeypatch.setattr(kimi_linear, "is_workspace_manager_initialized", lambda: True)
    monkeypatch.setattr(kimi_linear, "current_workspace_manager", lambda: fake_ws)

    model = object.__new__(kimi_linear.KimiLinearModel)
    model.max_num_batched_tokens = 16
    x = torch.empty((8, 8), dtype=torch.bfloat16)

    monkeypatch.setattr(kimi_linear, "dbo_token_rows", lambda t: t[0:])
    b0 = model._new_block_residual(x, 4)
    monkeypatch.setattr(kimi_linear, "dbo_token_rows", lambda t: t[8:])
    b1 = model._new_block_residual(x, 4)
    b0.fill_(1.0)
    b1.fill_(2.0)
    assert torch.all(bank[:8] == 1.0)
    assert torch.all(bank[8:] == 2.0)

    # 3. specialized_decode allows prefill-only DBO (decode threshold > MAX_ROWS)
    #    and guards SpecializedDecode.plan() with dbo_enabled().
    def _vllm_cfg(use_ubatching: bool, decode_threshold: int):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                enable_sleep_mode=False,
                dtype=torch.bfloat16,
                hf_text_config=SimpleNamespace(
                    hidden_size=7168,
                    num_attention_heads=96,
                    num_hidden_layers=93,
                    attn_res_block_size=8,
                ),
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                enable_eplb=False,
                decode_context_parallel_size=8,
                prefill_context_parallel_size=1,
                use_ubatching=use_ubatching,
                dbo_decode_token_threshold=decode_threshold,
            ),
            cache_config=SimpleNamespace(
                cache_dtype="fp8_ds_mla",
                mamba_cache_dtype="auto",
                mamba_ssm_cache_dtype="float32",
                use_replayssm=False,
                use_kda_recoverssm=False,
                enable_prefix_caching=True,
                mamba_cache_mode="align",
            ),
            speculative_config=None,
            offload_config=SimpleNamespace(
                uva=SimpleNamespace(cpu_offload_gb=0),
                prefetch=SimpleNamespace(offload_group_size=0),
            ),
            kv_transfer_config=None,
            lora_config=None,
            aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
            weight_transfer_config=None,
            compilation_config=SimpleNamespace(mode=0),
        )

    reasons_prefill_dbo = spec_runtime.unsupported(
        _vllm_cfg(use_ubatching=True, decode_threshold=MAX_ROWS + 1)
    )
    assert not any("DBO" in r for r in reasons_prefill_dbo)

    reasons_decode_dbo = spec_runtime.unsupported(
        _vllm_cfg(use_ubatching=True, decode_threshold=MAX_ROWS)
    )
    assert any("DBO" in r for r in reasons_decode_dbo)

    sd = object.__new__(spec_decode.SpecializedDecode)
    sd._kv = object()
    monkeypatch.setattr(spec_decode, "dbo_enabled", lambda: True)
    assert sd.plan(torch.zeros(4, dtype=torch.int64), None) is None


def test_merged_front_core_defers_quantized_routed_input() -> None:
    """Verify `_merged_front_core` preserves `enable_quantized_routed_input`
    deferral at M >= 8192 instead of gathering BF16 activations."""
    called: dict[str, object] = {}

    runner = object.__new__(ROCmLatentMoERunner)
    runner._quantized_routed_input = True
    runner.routed_input_transform = SimpleNamespace(
        _token_group=object(), min_sharded_tokens=8192
    )

    def _apply_transform(_x):
        raise AssertionError("Should defer routed input projection at M >= 8192")

    def _forward_impl(routed_input, router_logits, shared_input):
        called["routed_shape"] = tuple(routed_input.shape)
        called["shared_is_routed"] = routed_input is shared_input
        return shared_input, router_logits

    runner.apply_routed_input_transform = _apply_transform  # type: ignore[method-assign]
    runner._forward_impl = _forward_impl  # type: ignore[method-assign]

    block = object.__new__(kimi_linear.KimiMoE)
    object.__setattr__(block, "experts", runner)
    object.__setattr__(block, "gate", lambda x: (torch.zeros((x.shape[0], 4)), None))

    x = torch.zeros((8192, 7168), dtype=torch.bfloat16)
    block._merged_front_core(x)
    assert called["routed_shape"] == (8192, 7168)
    assert called["shared_is_routed"] is True
