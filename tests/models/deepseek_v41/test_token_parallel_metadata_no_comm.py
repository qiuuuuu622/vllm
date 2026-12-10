# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU parity tests for zero-comm token-parallel indexer/compressor metadata
and tight compressor `prev_rows` sizing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.deepseek_v41 import compressor as compressor_mod
from vllm.models.deepseek_v41.compressor import (
    CompressorMetadata,
    CompressorMetadataBuilder,
    DeepseekCompressor,
)
from vllm.models.deepseek_v41.nvidia import model_state as model_state_mod
from vllm.models.deepseek_v41.nvidia.model_state import (
    TokenParallelAttnMetadata,
    token_parallel_cache_slot_mappings,
    token_parallel_compressor_links,
    token_parallel_shard,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla import indexer as indexer_mod
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.worker.utils import AttentionGroup


def test_token_parallel_cache_slot_mappings_covers_indexer_and_skips_all_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`token_parallel_cache_slot_mappings` precomputes compressed slots for
    `DeepseekV32IndexerMetadataBuilder` (with DCP params) and passes them via
    `TokenParallelAttnMetadata`, eliminating `cp_group.all_gather` in `build`."""
    calls: list[dict[str, object]] = []
    precomputed = torch.tensor([10, -1, 11, -1, 12, -1, 13, -1], dtype=torch.int64)

    def _fake_compressed(
        num_tokens,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size,
        compress_ratio,
        *,
        out=None,
        dcp_world_size=1,
        cp_interleave=1,
    ):
        calls.append(
            {
                "num_tokens": num_tokens,
                "block_size": block_size,
                "compress_ratio": compress_ratio,
                "dcp_world_size": dcp_world_size,
                "cp_interleave": cp_interleave,
            }
        )
        return precomputed

    monkeypatch.setattr(
        model_state_mod, "get_compressed_slot_mapping", _fake_compressed
    )

    builder = object.__new__(DeepseekV32IndexerMetadataBuilder)
    builder.compress_ratio = 2
    builder.dcp_world_size = 2
    builder.cp_kv_cache_interleave_size = 64
    builder.kv_cache_spec = SimpleNamespace(num_states=32)
    builder.use_pcp = True
    builder.pcp_world_size = 4
    builder.pcp_rank = 1
    all_gather_mock = Mock(
        side_effect=AssertionError("must not call cp_group.all_gather")
    )
    builder.cp_group = SimpleNamespace(all_gather=all_gather_mock)  # type: ignore[assignment]

    group = AttentionGroup(
        backend=None,  # type: ignore[arg-type]
        layer_names=["indexer"],
        kv_cache_spec=None,  # type: ignore[arg-type]
        kv_cache_group_id=0,
        metadata_builders=[builder],
    )
    batch = SimpleNamespace(
        num_reqs_after_padding=1,
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
    )
    slots = torch.arange(8, dtype=torch.int64).unsqueeze(0)
    block_tables = (torch.tensor([[1, 2]], dtype=torch.int32),)

    mapping = token_parallel_cache_slot_mappings(
        [[group]], 0, batch, block_tables, slots
    )
    assert id(builder) in mapping
    assert mapping[id(builder)] is precomputed
    assert calls == [
        {
            "num_tokens": 8,
            "block_size": 32,
            "compress_ratio": 2,
            "dcp_world_size": 2,
            "cp_interleave": 64,
        }
    ]

    extra = TokenParallelAttnMetadata(
        replay_start=None,
        cache_positions=torch.arange(8, dtype=torch.int64),
        cache_slot_mappings=mapping,
    ).get_extra_attn_kwargs(builder, num_reqs=1)
    assert extra == {"cache_slot_mapping": precomputed}

    # Build on an empty shard (`num_actual_tokens == 0`) using `cache_slot_mapping`:
    # zero `get_compressed_slot_mapping` and zero `cp_group.all_gather` calls.
    monkeypatch.setattr(
        indexer_mod,
        "get_compressed_slot_mapping",
        Mock(side_effect=AssertionError("must not recompute compressed slots")),
    )
    common = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 0], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 0], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([4], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=0,
        max_query_len=0,
        max_seq_len=4,
        block_table_tensor=block_tables[0],
        slot_mapping=slots[0],
        causal=True,
    )
    md = builder.build(0, common, **extra)
    assert md.slot_mapping is precomputed
    all_gather_mock.assert_not_called()


@pytest.mark.parametrize(
    ("query_lens", "num_padded", "base_positions", "null_reqs"),
    [
        ([7695], 7696, [0], ()),  # C=1 long prefill (Burst 0 shape)
        ([2180], 2184, [13], ()),  # C=1 odd start position (Burst 1 shape)
        ([5, 3], 8, [0, 1], ()),  # Tiny multi-req across 8 ranks
        ([700, 9, 513], 1280, [10, 0, 7], (1,)),  # Trailing empty shard + null block
    ],
)
@pytest.mark.parametrize("tail_size", [1, 8])
def test_token_parallel_compressor_links_match_all_gather_and_shrink_prev_rows(
    query_lens: list[int],
    num_padded: int,
    base_positions: list[int],
    null_reqs: tuple[int, ...],
    tail_size: int,
) -> None:
    """`token_parallel_compressor_links` reproduces every rank's ring writes and
    `prev_rows` lookups bit-exactly with zero `cp_group.all_gather`, while
    shrinking `gather_tokens` from `2 * max_num_seqs` to `max_shard_reqs`."""
    tp_size = 8
    capacity = 8
    max_num_seqs = 16
    num_reqs = len(query_lens)
    qsl = np.concatenate(([0], np.cumsum(query_lens))).astype(np.int32)
    num_tokens = int(qsl[-1])
    shard = -(-num_padded // tp_size)

    # Distinct physical ring block per request (0 for null-block requests).
    block_table = torch.tensor(
        [[0 if i in null_reqs else (i + 3)] for i in range(num_reqs)],
        dtype=torch.int32,
    )
    positions_list = [
        torch.arange(base, base + qlen, dtype=torch.int64)
        for base, qlen in zip(base_positions, query_lens)
    ]
    full_positions = torch.cat(positions_list)
    cache_positions = torch.nn.functional.pad(
        full_positions, (0, tp_size * shard - num_tokens)
    )

    # Unique per-token payload simulating kv_score rows.
    torch.manual_seed(123)
    full_kv_score = torch.randn((tp_size * shard, 4), dtype=torch.float32)

    builder = object.__new__(CompressorMetadataBuilder)
    builder.capacity = capacity
    builder.pcp_size = tp_size
    builder.tail_size = tail_size
    builder.device = torch.device("cpu")
    builder.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs)
    )
    group = AttentionGroup(
        backend=None,  # type: ignore[arg-type]
        layer_names=["comp_state"],
        kv_cache_spec=None,  # type: ignore[arg-type]
        kv_cache_group_id=0,
        metadata_builders=[builder],
    )

    links = token_parallel_compressor_links(
        [[group]],
        0,
        qsl,
        num_tokens,
        num_padded,
        tp_size,
        (block_table,),
        cache_positions,
    )
    assert id(builder) in links
    precomputed_keys, tight_num_rows = links[id(builder)]

    # Verify `TokenParallelAttnMetadata` routes both kwargs to the builder.
    extra = TokenParallelAttnMetadata(
        replay_start=None,
        cache_positions=cache_positions,
        cache_slot_mappings={},
        compressor_links=links,
    ).get_extra_attn_kwargs(builder, num_reqs=num_reqs)
    assert extra == {"pcp_all_keys": precomputed_keys, "pcp_num_rows": tight_num_rows}

    # For C=1 (`max_num_seqs=16`), `tight_num_rows == 1` vs legacy `32` (32x smaller).
    if num_reqs == 1:
        assert tight_num_rows == 1

    # Build per-rank inputs matching `_ring_slot_mapping_kernel`.
    rank_inputs = []
    for rank in range(tp_size):
        selected, local_lens, _, _ = token_parallel_shard(
            qsl, num_tokens, num_padded, tp_size, rank
        )
        local_qsl = np.concatenate(([0], np.cumsum(local_lens))).astype(np.int32)
        local_pos = cache_positions[rank * shard : (rank + 1) * shard]
        local_slots = torch.full((shard,), -1, dtype=torch.int64)
        for j, req in enumerate(selected):
            b = int(block_table[req, 0])
            if b != 0:
                lo, hi = int(local_qsl[j]), int(local_qsl[j + 1])
                local_slots[lo:hi] = b * capacity + local_pos[lo:hi] % capacity
        rank_inputs.append(
            (
                len(selected),
                torch.from_numpy(local_qsl),
                local_pos,
                local_slots,
                full_kv_score[rank * shard : (rank + 1) * shard],
            )
        )

    # 1. Reference path: legacy `cp_group.all_gather(local_keys)` (2 * max_num_seqs).
    ref_local_keys: list[torch.Tensor] = []

    def _collect_ref(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        ref_local_keys.append(tensor.clone())
        # Placeholder return during pass 1; real linking runs in pass 2 below.
        return tensor.repeat(tp_size)

    builder.cp_group = SimpleNamespace(all_gather=_collect_ref)  # type: ignore[assignment]
    for r_num_reqs, r_qsl, r_pos, r_slots, _ in rank_inputs:
        md_tmp = CompressorMetadata(
            slot_mapping=r_slots,
            query_start_loc=r_qsl,
            token_to_req_indices=torch.empty(0, dtype=torch.int32),
        )
        builder._link_pcp_chunks(md_tmp, r_num_reqs, r_pos)
    ref_gathered_keys = torch.cat(ref_local_keys, dim=0)

    builder.cp_group = SimpleNamespace(  # type: ignore[assignment]
        all_gather=lambda t, dim=0: ref_gathered_keys
    )
    ref_mds: list[CompressorMetadata] = []
    for r_num_reqs, r_qsl, r_pos, r_slots, _ in rank_inputs:
        md = CompressorMetadata(
            slot_mapping=r_slots,
            query_start_loc=r_qsl,
            token_to_req_indices=torch.empty(0, dtype=torch.int32),
        )
        builder._link_pcp_chunks(md, r_num_reqs, r_pos)
        ref_mds.append(md)

    # 2. New zero-comm path: poison `cp_group.all_gather` so any collective fails!
    opt_gather_mock = Mock(
        side_effect=AssertionError("must not call cp_group.all_gather")
    )
    builder.cp_group = SimpleNamespace(all_gather=opt_gather_mock)  # type: ignore[assignment]
    opt_mds: list[CompressorMetadata] = []
    for r_num_reqs, r_qsl, r_pos, r_slots, _ in rank_inputs:
        md = CompressorMetadata(
            slot_mapping=r_slots,
            query_start_loc=r_qsl,
            token_to_req_indices=torch.empty(0, dtype=torch.int32),
        )
        builder._link_pcp_chunks(
            md, r_num_reqs, r_pos, all_keys=precomputed_keys, num_rows=tight_num_rows
        )
        opt_mds.append(md)
    opt_gather_mock.assert_not_called()

    # Simulate runtime `prev_rows = cp_group.all_gather(kv_score[gather_tokens])`.
    ref_prev_rows = torch.cat(
        [
            kv[md.gather_tokens]
            for (_, _, _, _, kv), md in zip(rank_inputs, ref_mds)
            if md.gather_tokens is not None
        ],
        dim=0,
    )
    opt_prev_rows = torch.cat(
        [
            kv[md.gather_tokens]
            for (_, _, _, _, kv), md in zip(rank_inputs, opt_mds)
            if md.gather_tokens is not None
        ],
        dim=0,
    )
    assert opt_prev_rows.shape[0] == tp_size * tight_num_rows * tail_size
    assert opt_prev_rows.shape[0] <= ref_prev_rows.shape[0]

    # Compare written state_cache slots & values and per-request predecessor rows.
    for rank, (ref_md, opt_md) in enumerate(zip(ref_mds, opt_mds)):
        assert ref_md.ring_write_slots is not None
        assert opt_md.ring_write_slots is not None
        assert ref_md.prev_row_indices is not None
        assert opt_md.prev_row_indices is not None

        def _ring_map(slots_t: torch.Tensor, rows_t: torch.Tensor) -> dict[int, list]:
            return {
                int(s): rows_t[i].tolist()
                for i, s in enumerate(slots_t.tolist())
                if s >= 0
            }

        assert _ring_map(opt_md.ring_write_slots, opt_prev_rows) == _ring_map(
            ref_md.ring_write_slots, ref_prev_rows
        ), f"ring writes mismatch on rank {rank}"

        assert len(opt_md.prev_row_indices) == len(ref_md.prev_row_indices)
        for ref_idx, opt_idx in zip(
            ref_md.prev_row_indices.tolist(), opt_md.prev_row_indices.tolist()
        ):
            assert (opt_idx >= 0) == (ref_idx >= 0), f"prev presence mismatch r={rank}"
            if ref_idx >= 0:
                torch.testing.assert_close(
                    opt_prev_rows[opt_idx], ref_prev_rows[ref_idx], rtol=0, atol=0
                )


def test_deepseek_compressor_forward_reuses_pre_gathered_prev_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeepseekCompressor.forward(..., prev_rows=...)` reuses rows gathered by
    `gather_prev_rows` without issuing a second `cp_group.all_gather`."""
    gathered = torch.randn((4, 8), dtype=torch.float32)
    gather_mock = Mock(return_value=gathered)

    comp = object.__new__(DeepseekCompressor)
    comp.head_dim = 4
    comp.compress_ratio = 2
    comp.rms_norm_eps = 1e-6
    comp.pcp_size = 2
    comp.pcp_rank = 0
    comp.cp_group = SimpleNamespace(all_gather=gather_mock)  # type: ignore[assignment]
    comp.k_cache_prefix = "k_cache"
    comp.norm = SimpleNamespace(weight=torch.ones(4, dtype=torch.bfloat16))  # type: ignore[assignment]
    comp.state_cache = SimpleNamespace(  # type: ignore[assignment]
        prefix="state_cache", kv_cache=torch.zeros((2, 8, 8), dtype=torch.float32)
    )
    comp._static_forward_context = {}

    state_meta = CompressorMetadata(
        slot_mapping=torch.arange(4, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        token_to_req_indices=torch.zeros(4, dtype=torch.int32),
        gather_tokens=torch.tensor([2, 3], dtype=torch.int64),
        ring_write_slots=torch.tensor([0, -1, 1, -1], dtype=torch.int64),
        prev_row_indices=torch.tensor([-1], dtype=torch.int64),
    )

    seen_prev: list[torch.Tensor | None] = []
    seen_saved: list[torch.Tensor] = []
    monkeypatch.setattr(
        compressor_mod,
        "fused_save_compress_norm",
        lambda *args, **kwargs: seen_prev.append(kwargs["prev_rows"]),
    )
    monkeypatch.setattr(
        compressor_mod,
        "save_ring_rows",
        lambda rows, slots, cache: seen_saved.append(rows),
    )

    kv_score = torch.randn((4, 8), dtype=torch.float32)
    positions = torch.arange(4, dtype=torch.int64)
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={"state_cache": state_meta},  # type: ignore[dict-item]
        slot_mapping={},
    )
    with override_forward_context(ctx):
        pre = comp.gather_prev_rows(kv_score)
        assert pre is gathered
        assert gather_mock.call_count == 1
        comp.forward(kv_score, positions, prev_rows=pre)

    # `forward` must not trigger a second all_gather when `prev_rows` is supplied.
    assert gather_mock.call_count == 1
    assert seen_prev == [gathered]
    assert seen_saved == [gathered]
