# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for mixed-batch DCP prefill KV gather split and ROCm coalesced
DCP query all-gather fallback."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.model_executor.layers.attention.mla_attention as mla_attn_mod
import vllm.model_executor.layers.attention.sparse_mla_attention as sparse_mla
import vllm.v1.attention.ops.dcp as dcp_ops
from vllm.model_executor.layers.attention import mla_dcp
from vllm.model_executor.layers.attention.mla_projection import MLAProjection
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    DCPGatherWorkspace,
    DCPPrefillGather,
    SparseMLACommonMetadataBuilder,
    SparseMLAPrefillRoute,
)


def _make_sparse_builder(
    *,
    dcp_world_size: int = 8,
    dcp_gather_shard_rows: int = 8192,
    supports_mixed: bool = True,
    use_ubatching: bool = False,
) -> SparseMLACommonMetadataBuilder[Any]:
    builder = object.__new__(SparseMLACommonMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.dcp_world_size = dcp_world_size
    builder.cp_kv_cache_interleave_size = 1
    builder.dcp_gather_shard_rows = dcp_gather_shard_rows
    builder.supports_dcp_mixed_prefill_gather = supports_mixed and not use_ubatching
    builder._dcp_gather_row_bytes = 656
    builder._dcp_query_token_bytes = 96 * 576 * 2  # 110,592 bytes/token
    builder.dcp_manager = None
    builder.kv_cache_spec = SimpleNamespace(block_size=4)
    return builder


def _make_mixed_common_metadata(
    *,
    decode_seq_lens: list[int],
    prefill_seq_lens: list[int],
    decode_q_lens: list[int] | None = None,
    prefill_q_lens: list[int] | None = None,
) -> SimpleNamespace:
    if decode_q_lens is None:
        decode_q_lens = [1] * len(decode_seq_lens)
    if prefill_q_lens is None:
        prefill_q_lens = list(prefill_seq_lens)
    seq_lens = torch.tensor(decode_seq_lens + prefill_seq_lens, dtype=torch.int32)
    q_lens = decode_q_lens + prefill_q_lens
    qsl_list = [0]
    for ql in q_lens:
        qsl_list.append(qsl_list[-1] + ql)
    num_reqs = len(seq_lens)
    max_blocks = max(int(s) for s in seq_lens) // 4 + 2
    block_table = torch.arange(num_reqs * max_blocks, dtype=torch.int32).view(
        num_reqs, max_blocks
    )
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=qsl_list[-1],
        seq_lens_cpu_upper_bound=seq_lens,
        seq_lens=seq_lens,
        query_start_loc=torch.tensor(qsl_list, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor(qsl_list, dtype=torch.int32),
        block_table_tensor=block_table,
    )


def test_build_dcp_prefill_gather_mixed_batch_slices_prefill_only() -> None:
    """Mixed-batch `_build_dcp_prefill_gather` must gather ONLY prefill context
    rows, ignore decode context lengths in the byte-cost gate, and zero-pad
    `workspace_starts` so global `req_id_per_token` indexes directly."""
    builder = _make_sparse_builder(dcp_world_size=8, dcp_gather_shard_rows=4096)
    # Two long-context decodes (64K each, would overflow gather workspace if
    # included!) + two prefill requests (256 and 128 tokens).
    common = _make_mixed_common_metadata(
        decode_seq_lens=[65536, 65536],
        prefill_seq_lens=[256, 128],
        decode_q_lens=[2, 3],
        prefill_q_lens=[256, 128],
    )
    gather = builder._build_dcp_prefill_gather(
        common,
        num_decodes=2,
        num_decode_tokens=5,
    )
    assert gather is not None
    assert gather.num_decodes == 2
    assert gather.num_decode_tokens == 5
    # Prefill capacities per rank (world=8, interleave=1): 256/8=32, 128/8=16 -> 48.
    assert gather.num_rows == 48
    assert gather.shard_rows == 64
    # workspace_starts indexed by global req_id: [0, 0, 0, 32].
    assert torch.equal(
        gather.workspace_starts, torch.tensor([0, 0, 0, 32], dtype=torch.int32)
    )
    # local_blocks must come from reqs 2 and 3 (never decode reqs 0 or 1).
    decode_max_block = int(common.block_table_tensor[:2].max())
    assert int(gather.local_blocks.min()) > decode_max_block


def test_build_dcp_prefill_gather_mixed_respects_env_and_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `VLLM_DCP_MIXED_PREFILL_GATHER`, `use_ubatching`, and `DENSE_MHA`
    gating inside `SparseMLACommonMetadataBuilder.build`."""
    builder = _make_sparse_builder(dcp_world_size=8, dcp_gather_shard_rows=4096)
    builder.metadata_cls = sparse_mla.SparseMLACommonMetadata
    builder._prefill_backend = None
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            use_ubatching=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=8,
        ),
    )
    builder.topk_tokens = 2048
    builder.reorder_batch_threshold = 4
    builder.use_pcp = False
    builder.use_shardq = False
    builder.use_sp_shardq = False
    builder.dcp_shardq = None
    builder.req_id_per_token_buffer = torch.zeros(512, dtype=torch.int32)

    common = _make_mixed_common_metadata(
        decode_seq_lens=[128, 128],
        prefill_seq_lens=[256],
        decode_q_lens=[1, 2],
        prefill_q_lens=[256],
    )
    common.max_query_len = 256
    common.max_seq_len = 256
    common.max_logits_per_req = None
    common.slot_mapping = torch.arange(common.num_actual_tokens, dtype=torch.int64)
    common.causal = True
    common.token_to_req_indices = lambda buf: buf[: common.num_actual_tokens]

    monkeypatch.setattr(sparse_mla.envs, "VLLM_DCP_MIXED_PREFILL_GATHER", True)
    meta_on = builder.build(0, common)
    assert meta_on.dcp_prefill_gather is not None
    assert meta_on.dcp_prefill_gather.num_decode_tokens == 3
    assert meta_on.dcp_prefill_gather.num_decodes == 2

    # Env switch off -> None for mixed batch.
    monkeypatch.setattr(sparse_mla.envs, "VLLM_DCP_MIXED_PREFILL_GATHER", False)
    meta_off = builder.build(0, common)
    assert meta_off.dcp_prefill_gather is None

    # DBO / unsupported mixed -> None even with env switch on.
    monkeypatch.setattr(sparse_mla.envs, "VLLM_DCP_MIXED_PREFILL_GATHER", True)
    builder.supports_dcp_mixed_prefill_gather = False
    meta_no_mixed = builder.build(0, common)
    assert meta_no_mixed.dcp_prefill_gather is None

    # DENSE_MHA prefill route -> must NOT build dcp_prefill_gather.
    builder.supports_dcp_mixed_prefill_gather = True
    builder._prefill_backend = SimpleNamespace(prepare_metadata=lambda _p: None)
    builder.model_config = SimpleNamespace(dtype=torch.bfloat16)
    builder.topk_mask_workspace = None
    monkeypatch.setattr(
        builder,
        "_build_chunked_context_fields",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        builder,
        "_prefill_route",
        lambda *_args, **_kwargs: SparseMLAPrefillRoute.DENSE_MHA,
    )
    meta_dense = builder.build(0, common)
    assert meta_dense.dcp_prefill_gather is None


def test_rocm_forward_mqa_dcp_gathered_offsets_mixed_decode_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `gather.num_decode_tokens > 0`, `forward_mqa_dcp_gathered` must
    slice `topk_indices_buffer` and `req_id_per_token` past the leading decode
    tokens and index padded `workspace_starts` by global req id."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev=None: SimpleNamespace(gcnArchName="gfx950"),
        )
    rocm_mla = importlib.import_module(
        "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
    )
    world, rank, row_bytes, block_size, shard_rows = 2, 0, 656, 4, 8
    n_dec, n_prefill, num_heads, kv_lora_rank, qk_rope = 2, 2, 2, 512, 64
    topk = 4

    impl = object.__new__(rocm_mla.ROCMAiterMLASparseImpl)
    impl.dcp_world_size = world
    impl.dcp_rank = rank
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = qk_rope
    impl.scale = 0.125
    impl.q_concat_buffer = torch.zeros(
        (8, num_heads, kv_lora_rank + qk_rope), dtype=torch.bfloat16
    )
    impl.topk_indices_buffer = torch.full((6, topk), -1, dtype=torch.int32)
    # Rows 0..1 are decode tokens (sentinel 99 must never be read here).
    impl.topk_indices_buffer[0:2] = 99
    # Rows 2..3 are prefill tokens (req_id 1 and req_id 2).
    impl.topk_indices_buffer[2:4] = torch.tensor(
        [[0, 1, -1, -1], [0, 2, 3, -1]], dtype=torch.int32
    )
    impl.dcp_gather_workspace = DCPGatherWorkspace(
        shard_rows=shard_rows,
        world_size=world,
        row_bytes=row_bytes,
        slots=1,
        device=torch.device("cpu"),
    )

    class _NoOpGroup:
        def all_gather_into(self, output: torch.Tensor, input_: torch.Tensor) -> None:
            output[: input_.shape[0]].copy_(input_)

    monkeypatch.setattr(rocm_mla, "get_dcp_group", lambda: _NoOpGroup())
    monkeypatch.setattr(rocm_mla, "dbo_current_ubatch_id", lambda: 0)
    monkeypatch.setattr(rocm_mla, "dbo_token_rows", lambda t: t)
    monkeypatch.setattr(
        rocm_mla,
        "dbo_comm_handoff",
        lambda fn, *args, **kwargs: fn(*args, **kwargs),
    )

    seen: dict[str, Any] = {}

    def _fake_convert(req_id, _bt, token_indices, **kwargs):
        seen["req_id"] = req_id.clone()
        seen["token_indices"] = token_indices.clone()
        seen["workspace_starts"] = kwargs["prefill_workspace_starts"].clone()
        counts = (token_indices >= 0).sum(dim=-1).to(torch.int32)
        return token_indices, counts

    def _fake_compact(indices, counts):
        indptr = torch.zeros(indices.shape[0] + 1, dtype=torch.int32)
        torch.cumsum(counts, dim=0, out=indptr[1:])
        packed = torch.cat(
            [indices[i, : int(counts[i])] for i in range(indices.shape[0])]
        )
        return indptr, packed

    monkeypatch.setattr(rocm_mla, "convert_dcp_gathered_req_index", _fake_convert)
    monkeypatch.setattr(rocm_mla, "_compact_dcp_indices", _fake_compact)
    monkeypatch.setattr(
        rocm_mla.rocm_aiter_ops,
        "triton_sparse_mla_fwd",
        lambda _q, _kv, out, *_a, **_kw: out.fill_(2.0),
    )

    gather = DCPPrefillGather(
        workspace_starts=torch.tensor([0, 0, 4], dtype=torch.int32),
        local_blocks=torch.tensor([0, 1], dtype=torch.int32),
        local_offsets=torch.tensor([0, 1], dtype=torch.int32),
        num_rows=2,
        shard_rows=shard_rows,
        num_decode_tokens=n_dec,
        num_decodes=1,
    )
    attn_metadata = SimpleNamespace(
        block_size=block_size,
        topk_start=0,
        # Global req IDs: 2 decode tokens of req 0, then 1 token of req 1, 1 of req 2.
        req_id_per_token=torch.tensor([0, 0, 1, 2], dtype=torch.int32),
        block_table=torch.zeros((3, 2), dtype=torch.int32),
        cp_kv_cache_interleave_size=1,
        attn_out_dtype=torch.bfloat16,
    )
    kv_cache = torch.zeros((2, block_size, row_bytes), dtype=torch.uint8)
    q_prefill = torch.zeros(
        (n_prefill, num_heads, kv_lora_rank + qk_rope), dtype=torch.bfloat16
    )

    out = impl.forward_mqa_dcp_gathered(
        q_prefill,
        kv_cache,
        attn_metadata,
        gather,
        layer=None,  # type: ignore[arg-type]
    )
    assert out.shape == (n_prefill, num_heads, kv_lora_rank)
    assert torch.all(out == 2.0)
    assert torch.equal(seen["req_id"], torch.tensor([1, 2], dtype=torch.int32))
    assert torch.equal(
        seen["token_indices"],
        torch.tensor([[0, 1, -1, -1], [0, 2, 3, -1]], dtype=torch.int32),
    )
    assert torch.equal(
        seen["workspace_starts"], torch.tensor([0, 0, 4], dtype=torch.int32)
    )


@pytest.mark.parametrize("use_fused_v_up_proj", [False, True])
@pytest.mark.parametrize("with_gate", [False, True])
def test_mla_attention_forward_dcp_mixed_prefill_gather_split(
    use_fused_v_up_proj: bool,
    with_gate: bool,
) -> None:
    """Verify the mixed DCP prefill-gather route sends ONLY decode tokens
    through `query_gather` + `forward_mqa` + `combine`/`v_up_proj_combine` and
    routes prefill tokens through `forward_mqa_dcp_gathered` + `_v_up_proj`."""
    n_dec, n_prefill = 3, 5
    n_total = n_dec + n_prefill
    local_heads, dcp_world, head_dim, v_dim = 2, 4, 16, 8
    calls: dict[str, Any] = {}

    attn = object.__new__(mla_attn_mod.MLAAttention)
    attn.num_heads = local_heads
    attn.v_head_dim = v_dim
    attn._fused_decode_query_heads = lambda _m: None  # type: ignore[method-assign]

    def _fake_prepare(
        q_in: torch.Tensor,
        *,
        qrep_decode: bool,
        fused_q_heads: int | None,
        gather_query: bool,
        gather_dcp_query: bool,
    ) -> torch.Tensor:
        calls["prepare_shape"] = tuple(q_in.shape)
        calls["gather_dcp_query"] = gather_dcp_query
        return q_in.clone()

    def _fake_query_gather(q_dec: torch.Tensor) -> torch.Tensor:
        calls["query_gather_shape"] = tuple(q_dec.shape)
        return q_dec.repeat(1, dcp_world, 1)

    def _fake_combine(
        out_in: torch.Tensor,
        lse_in: torch.Tensor,
        *,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor:
        calls["combine_shape"] = tuple(out_in.shape)
        calls["combine_seq_lens"] = seq_lens.clone()
        calls["combine_qsl"] = query_start_loc.clone()
        return out_in[:, :local_heads, :]

    def _fake_v_up_proj_combine(
        out_in: torch.Tensor,
        lse_in: torch.Tensor,
        w_uv: Any,
        dst: torch.Tensor,
        *,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> None:
        calls["fused_combine_shape"] = tuple(out_in.shape)
        calls["combine_seq_lens"] = seq_lens.clone()
        calls["combine_qsl"] = query_start_loc.clone()
        dst.fill_(3.0)

    def _fake_v_up_proj(
        x_in: torch.Tensor,
        *,
        out: torch.Tensor,
        output_gate: torch.Tensor | None = None,
    ) -> bool:
        calls.setdefault("v_up_proj_shapes", []).append(tuple(x_in.shape))
        out.copy_(x_in[..., :v_dim].reshape(out.shape))
        return False

    class _FakeImpl:
        dcp_world_size = dcp_world
        is_sparse = True

        def forward_mqa(self, dec_q, _kv, _meta, _layer):
            calls["forward_mqa_shape"] = tuple(dec_q.shape)
            out = torch.full((dec_q.shape[0], dec_q.shape[1], head_dim), 3.0)
            lse = torch.zeros((dec_q.shape[0], dec_q.shape[1]))
            return out, lse

        def forward_mqa_dcp_gathered(self, pref_q, _kv, _meta, _gather, _layer):
            calls["forward_mqa_dcp_gathered_shape"] = tuple(pref_q.shape)
            return torch.full((pref_q.shape[0], pref_q.shape[1], head_dim), 7.0)

    attn._prepare_mqa_query = _fake_prepare  # type: ignore[method-assign]
    attn._v_up_proj = _fake_v_up_proj  # type: ignore[method-assign]
    attn.projection = MLAProjection()
    attn.use_pcp = False
    attn.kv_b_proj = SimpleNamespace()  # type: ignore[assignment]
    attn.W_UV_dcp = torch.empty(0) if use_fused_v_up_proj else None
    attn.impl = _FakeImpl()  # type: ignore[assignment]
    attn.dcp_manager = SimpleNamespace(  # type: ignore[assignment]
        query_gather=_fake_query_gather,
        combine=_fake_combine,
        v_up_proj_combine=_fake_v_up_proj_combine,
    )

    q = torch.ones((n_total, local_heads, head_dim))
    output = torch.zeros((n_total, local_heads * v_dim))
    output_gate = torch.zeros((n_total, local_heads * v_dim)) if with_gate else None
    dcp_gather = DCPPrefillGather(
        workspace_starts=torch.tensor([0, 0, 0], dtype=torch.int32),
        local_blocks=torch.tensor([0], dtype=torch.int32),
        local_offsets=torch.tensor([0], dtype=torch.int32),
        num_rows=1,
        shard_rows=64,
        num_decode_tokens=n_dec,
        num_decodes=2,
    )
    meta = SimpleNamespace(
        decode=None,
        num_decodes=2,
        seq_lens=torch.tensor([100, 200, 500], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 3, 8], dtype=torch.int32),
        dcp_prefill_gather=dcp_gather,
    )

    assert mla_dcp.forward_mqa_route(
        attn,
        q,
        torch.empty(0),
        meta,  # type: ignore[arg-type]
        output,
        output_gate,
        n_total,
        use_mha=False,
        shardq=None,
        mqa_q_prepared=None,
        q_dcp_replicated=None,
    )

    assert calls["prepare_shape"] == (n_total, local_heads, head_dim)
    assert calls["gather_dcp_query"] is False
    # Only the 3 decode tokens enter query_gather + forward_mqa + combine.
    assert calls["query_gather_shape"] == (n_dec, local_heads, head_dim)
    assert calls["forward_mqa_shape"] == (n_dec, local_heads * dcp_world, head_dim)
    assert torch.equal(
        calls["combine_seq_lens"], torch.tensor([100, 200], dtype=torch.int32)
    )
    assert torch.equal(calls["combine_qsl"], torch.tensor([0, 1, 3], dtype=torch.int32))
    # Only the 5 prefill tokens enter forward_mqa_dcp_gathered with local heads.
    assert calls["forward_mqa_dcp_gathered_shape"] == (
        n_prefill,
        local_heads,
        head_dim,
    )
    expected_dec = 1.5 if with_gate else 3.0  # sigmoid(0) = 0.5
    expected_pref = 3.5 if with_gate else 7.0
    torch.testing.assert_close(
        output[:n_dec], torch.full_like(output[:n_dec], expected_dec)
    )
    torch.testing.assert_close(
        output[n_dec:], torch.full_like(output[n_dec:], expected_pref)
    )


def test_rocm_coalesced_query_gather_gating_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ROCm coalesced query gather engages only when AITER IPC custom
    all-gather declines the tensor and dispatches `all_gather_into` + coalesced
    transpose without invoking `group.all_gather(..., dim=1)`."""
    mgr = object.__new__(dcp_ops.MLADCPManager)
    mgr.padded_num_heads = None

    aiter_should_custom = False
    dispatched: dict[str, Any] = {}

    class _FakeGroup:
        world_size = 4
        device_communicator = SimpleNamespace(
            use_aiter_tp_all_gather=True,
            aiter_ar_comm=SimpleNamespace(
                should_custom_ag=lambda _q: aiter_should_custom
            ),
        )

        def all_gather_into(self, output: torch.Tensor, input_: torch.Tensor) -> None:
            dispatched["all_gather_into"] = (tuple(output.shape), tuple(input_.shape))
            t = input_.shape[0]
            for r in range(self.world_size):
                output[r * t : (r + 1) * t].copy_(input_ + r)

        def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
            dispatched["fallback_all_gather"] = (tuple(input_.shape), dim)
            return torch.cat([input_ + r for r in range(self.world_size)], dim=dim)

    mgr.group = _FakeGroup()  # type: ignore[assignment]
    monkeypatch.setattr(dcp_ops.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        dcp_ops.torch.cuda, "is_current_stream_capturing", lambda: False
    )

    q = torch.arange(2 * 3 * 4, dtype=torch.bfloat16).view(2, 3, 4)

    # On CPU tensor (`is_cuda == False`), gating returns False safely.
    assert mgr._can_use_rocm_coalesced_query_gather(q) is False

    # Force ROCm CUDA path via mock and verify exact `[W, T, H, D] -> [T, W*H, D]`
    # equivalence with reference `dim=1` gather.
    monkeypatch.setattr(mgr, "_can_use_rocm_coalesced_query_gather", lambda _q: True)
    monkeypatch.setattr(
        dcp_ops,
        "_transpose_dcp_gathered_query",
        lambda raw: raw.movedim(0, 1).reshape(
            raw.shape[1], raw.shape[0] * raw.shape[2], raw.shape[3]
        ),
    )
    out = mgr._gather_query(q)
    assert dispatched["all_gather_into"] == ((8, 3, 4), (2, 3, 4))
    assert "fallback_all_gather" not in dispatched
    expected = torch.cat([q + r for r in range(4)], dim=1)
    torch.testing.assert_close(out, expected)

    # When AITER IPC custom AG accepts the tensor,
    # `_can_use_rocm_coalesced_query_gather` must decline so small batches stay
    # on IPC custom AG.
    aiter_should_custom = True
    fake_cuda_q = SimpleNamespace(
        is_cuda=True, ndim=3, shape=(2, 3, 4), is_contiguous=lambda: True
    )
    assert (
        dcp_ops.MLADCPManager._can_use_rocm_coalesced_query_gather(
            mgr,
            fake_cuda_q,  # type: ignore[arg-type]
        )
        is False
    )
    aiter_should_custom = False
    assert (
        dcp_ops.MLADCPManager._can_use_rocm_coalesced_query_gather(
            mgr,
            fake_cuda_q,  # type: ignore[arg-type]
        )
        is True
    )
