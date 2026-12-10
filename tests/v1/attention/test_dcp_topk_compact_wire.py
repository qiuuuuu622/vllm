# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for 4-byte compact DCP sparse-indexer top-k wire and per-chunk
uint16 winning-ID wire (issue #154)."""

import struct
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce as pcie_ipc
import vllm.model_executor.kernels.attention.dsa.dcp_topk_plan as dcp_topk_plan
import vllm.model_executor.kernels.attention.dsa.indexer_layout as indexer_layout
import vllm.model_executor.layers.sparse_attn_indexer as sai
import vllm.model_executor.layers.sparse_indexer.dcp_aggregate as dcp_aggregate
import vllm.model_executor.layers.sparse_indexer.dcp_exchange as dcp_exchange
import vllm.model_executor.layers.sparse_indexer.dcp_workspace as dcp_workspace
import vllm.model_executor.layers.sparse_indexer.decode as decode
import vllm.model_executor.layers.sparse_indexer.decode_layout as decode_layout
import vllm.model_executor.layers.sparse_indexer.prefill_gather as prefill_gather
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl


def _ref_pack_compact(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    wire_score_bits: int,
    local_id_bits: int,
    row_starts: torch.Tensor | None = None,
) -> None:
    """Bit-exact PyTorch mirror of `PackDCPTopkCandidatesCompactKernel`."""
    rows, _ = topk_indices.shape
    num_cols = logits.shape[1]
    valid = topk_indices >= 0
    safe_local = topk_indices.clamp(min=0)
    if row_starts is not None:
        score_col = (safe_local + row_starts.unsqueeze(1)).clamp(
            max=max(num_cols - 1, 0)
        )
    else:
        score_col = safe_local.clamp(max=max(num_cols - 1, 0))
    if num_cols == 0:
        scores = torch.full_like(topk_indices, float("-inf"), dtype=torch.float32)
    else:
        row_idx = (
            torch.arange(rows, device=logits.device).unsqueeze(1).expand_as(safe_local)
        )
        scores = torch.where(
            valid,
            logits[row_idx, score_col],
            torch.full_like(topk_indices, float("-inf"), dtype=torch.float32),
        )

    bits_i32 = scores.view(torch.int32)
    bits_u64 = bits_i32.to(torch.int64) & 0xFFFFFFFF
    sign_mask = torch.where(bits_i32 < 0, 0xFFFFFFFF, 0x80000000)
    ordered = bits_u64 ^ sign_mask
    shift = 32 - wire_score_bits
    score_field = (ordered >> shift).clamp(min=1)
    local_id_mask = (1 << local_id_bits) - 1
    packed_u64 = (score_field << shift) | (safe_local.to(torch.int64) & local_id_mask)
    packed_u64 = torch.where(valid, packed_u64, torch.zeros_like(packed_u64))
    packed.copy_(packed_u64.to(torch.int32))


def _ref_reconstruct_global_id(
    local_id: torch.Tensor,
    src_rank: int,
    world_size: int,
    cp_interleave: int,
) -> torch.Tensor:
    return (
        (local_id // cp_interleave) * (world_size * cp_interleave)
        + src_rank * cp_interleave
        + (local_id % cp_interleave)
    )


def _ref_select_compact(
    gathered: torch.Tensor,
    topk: int,
    out: torch.Tensor | None = None,
    score_bits: int = 16,
    id_bits: int = 20,
    local_id_bits: int = 16,
    cp_interleave: int = 1,
) -> torch.Tensor:
    """Bit-exact PyTorch mirror of compact `StableTopKFromGatheredCandidatesKernel`."""
    assert gathered.dim() == 3 and gathered.dtype == torch.int32
    world_size, rows, k = gathered.shape
    assert k == topk
    shift = 32 - score_bits
    local_id_mask = (1 << local_id_bits) - 1
    id_mask = (1 << id_bits) - 1
    used_bits = score_bits + id_bits
    id_shift = 64 - used_bits

    # Decode each rank slice into 64-bit unsigned sort keys matching CuTeDSL.
    all_keys = []
    all_gids = []
    for src_rank in range(world_size):
        words = gathered[src_rank].to(torch.int64) & 0xFFFFFFFF
        score_field = words >> shift
        local_id = words & local_id_mask
        global_id = _ref_reconstruct_global_id(
            local_id, src_rank, world_size, cp_interleave
        )
        valid = score_field != 0
        # Python arbitrary-precision int ranking avoids signed int64 overflow on
        # bit 63 (unsigned uint64 keys in CuTeDSL).
        all_keys.append((valid, score_field, global_id))
        all_gids.append(global_id)

    result = torch.full((rows, topk), -1, dtype=torch.int32, device=gathered.device)
    for r in range(rows):
        row_entries: list[tuple[int, int]] = []
        for src_rank in range(world_size):
            valid, score_field, global_id = all_keys[src_rank]
            v_list = valid[r].tolist()
            sf_list = score_field[r].tolist()
            gid_list = global_id[r].tolist()
            for v, sf, gid in zip(v_list, sf_list, gid_list):
                if not v:
                    row_entries.append((0, -1))
                    continue
                score_key = sf << (64 - score_bits)
                id_key = ((~gid) & id_mask) << id_shift
                key = score_key | id_key
                assert key != 0
                # Decode back from key exactly as radix_pass does.
                decoded_id = (~(key >> id_shift)) & id_mask
                assert decoded_id == gid
                row_entries.append((key, decoded_id))
        row_entries.sort(key=lambda pair: pair[0], reverse=True)
        chosen = [gid for _, gid in row_entries[:topk]]
        result[r] = torch.tensor(chosen, dtype=torch.int32, device=gathered.device)
    if out is not None:
        out.copy_(result)
        return out
    return result


@pytest.mark.parametrize(
    ("num_positions", "world_size", "cp_interleave", "logits_dtype", "expected"),
    [
        # 64K @ DCP8: 8K local -> 13 id bits next to the whole 16-bit BF16 score
        (65536, 8, 64, torch.bfloat16, dcp_topk_plan.DCPTopkCompactWireSpec(16, 13)),
        # 512K @ DCP8: 65536 local -> 16 id bits, the most a BF16 score leaves
        (524288, 8, 1, torch.bfloat16, dcp_topk_plan.DCPTopkCompactWireSpec(16, 16)),
        (524288, 8, 64, torch.bfloat16, dcp_topk_plan.DCPTopkCompactWireSpec(16, 16)),
        # 1M @ DCP8: 131072 local -> 17 id bits would cut the BF16 score -> 8B
        (1048576, 8, 1, torch.bfloat16, None),
        # FP32 scores need all 32 bits -> always the 8B wire
        (65536, 8, 64, torch.float32, None),
        (524288, 8, 64, torch.float32, None),
        (1048576, 8, 64, torch.float32, None),
        (1048576, 4, 64, torch.float32, None),
        # Unbounded or non-DCP -> falls back to 8B wire
        (None, 8, 64, torch.bfloat16, None),
        (524288, 1, 64, torch.bfloat16, None),
    ],
)
def test_compact_wire_spec_selection(
    monkeypatch,
    num_positions: int | None,
    world_size: int,
    cp_interleave: int,
    logits_dtype: torch.dtype,
    expected: dcp_topk_plan.DCPTopkCompactWireSpec | None,
):
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        num_positions, world_size, cp_interleave, logits_dtype
    )
    assert spec == expected


@pytest.mark.parametrize("env_val", ["0", "false", "no", "off", "FALSE"])
def test_compact_wire_env_opt_out(monkeypatch, env_val: str):
    monkeypatch.setenv("VLLM_DCP_TOPK_COMPACT_WIRE", env_val)
    assert (
        dcp_topk_plan.dcp_topk_compact_wire_spec(524288, 8, 64, torch.bfloat16) is None
    )


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("cp_interleave", [1, 3, 64])
@pytest.mark.parametrize("max_model_len", [65536, 524288, 1048576])
def test_compact_wire_bit_roundtrip_and_global_id_reconstruction(
    monkeypatch, world_size: int, cp_interleave: int, max_model_len: int
):
    """Boundary local ids, special float32 scores (negative/zero/inf/NaN), and
    invalid -1 entries round-trip cleanly with exact global_id reconstruction."""
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    local_max = indexer_layout.dcp_decode_logits_width(
        max_model_len, world_size, cp_interleave
    )
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        max_model_len, world_size, cp_interleave, torch.bfloat16
    )
    if local_max > (1 << dcp_topk_plan.DCP_TOPK_COMPACT_MAX_LOCAL_ID_BITS):
        # Local ids wider than the bits a BF16 score leaves (e.g. a non-divisible
        # interleave at 512K/DCP8 pushes rank 0 past 2^16): compact spec must
        # safely decline and fall back to the 8B wire.
        assert spec is None
        return
    assert spec is not None
    id_bits = max(1, (max_model_len - 1).bit_length())

    # Special IEEE-754 scores including -NaN (0xFFFFFFFF) which must clamp to
    # score_field >= 1 so it never aliases the 0 invalid sentinel.
    neg_nan = struct.unpack("<f", struct.pack("<I", 0xFFFFFFFF))[0]
    pos_nan = struct.unpack("<f", struct.pack("<I", 0x7FC00000))[0]
    special_scores = [
        float("inf"),
        3.4e38,
        12.5,
        1e-20,
        0.0,
        -0.0,
        -1e-20,
        -12.5,
        -3.4e38,
        float("-inf"),
        neg_nan,
        pos_nan,
    ]
    n_cands = len(special_scores) + 4  # extra slots for -1 invalid & max id
    logits = torch.zeros((1, n_cands), dtype=torch.float32)
    for i, val in enumerate(special_scores):
        logits[0, i] = val
    logits[0, len(special_scores)] = 100.0
    logits[0, len(special_scores) + 1] = 99.0

    # Test boundary local positions for every rank without allocating 1M logits:
    # pack directly via bit logic and verify exact global_id reconstruction.
    boundary_locals = sorted(
        {
            0,
            1,
            cp_interleave - 1,
            cp_interleave,
            min(local_max - 1, cp_interleave * 2 + 1),
            local_max - 1,
        }
    )
    shift = 32 - spec.wire_score_bits
    local_mask = (1 << spec.local_id_bits) - 1
    for rank in range(world_size):
        for local_id in boundary_locals:
            expected_gid = (
                (local_id // cp_interleave) * (world_size * cp_interleave)
                + rank * cp_interleave
                + (local_id % cp_interleave)
            )
            if expected_gid >= max_model_len:
                continue
            assert local_id <= local_mask
            for score in special_scores:
                s_tensor = torch.tensor([[score]], dtype=torch.float32)
                idx_tensor = torch.tensor([[0]], dtype=torch.int32)
                packed = torch.empty((1, 1), dtype=torch.int32)
                _ref_pack_compact(
                    s_tensor,
                    idx_tensor,
                    packed,
                    spec.wire_score_bits,
                    spec.local_id_bits,
                )
                # Replace local_id bits with boundary local_id to test bit width.
                word = (int(packed.item()) & ~local_mask) | local_id
                score_field = (word & 0xFFFFFFFF) >> shift
                assert score_field >= 1, f"valid score {score} hit invalid sentinel 0"
                decoded_local = word & local_mask
                assert decoded_local == local_id
                decoded_gid = int(
                    _ref_reconstruct_global_id(
                        torch.tensor(decoded_local), rank, world_size, cp_interleave
                    ).item()
                )
                assert decoded_gid == expected_gid
                assert decoded_gid < (1 << id_bits)

    # Verify strict monotonic ordering of finite scores + +/-inf + invalid -1.
    ordered_scores = [
        float("-inf"),
        -3.4e38,
        -100.0,
        -1.0,
        -1e-10,
        -0.0,
        0.0,
        1e-10,
        1.0,
        100.0,
        3.4e38,
        float("inf"),
    ]
    s_t = torch.tensor([ordered_scores], dtype=torch.float32)
    idx_t = torch.arange(len(ordered_scores), dtype=torch.int32).unsqueeze(0)
    packed_t = torch.empty_like(idx_t)
    _ref_pack_compact(s_t, idx_t, packed_t, spec.wire_score_bits, spec.local_id_bits)
    fields = ((packed_t[0].to(torch.int64) & 0xFFFFFFFF) >> shift).tolist()
    assert all(f >= 1 for f in fields)
    assert fields == sorted(fields)
    # Invalid entry packs to exact 0x00000000.
    inv_idx = torch.tensor([[-1]], dtype=torch.int32)
    inv_packed = torch.empty((1, 1), dtype=torch.int32)
    _ref_pack_compact(
        s_t, inv_idx, inv_packed, spec.wire_score_bits, spec.local_id_bits
    )
    assert int(inv_packed.item()) == 0


@pytest.mark.parametrize(
    ("wire_num_positions", "expected_u16_wire"),
    [
        (32768, True),
        (65535, True),
        (65536, False),
        (84000, False),
    ],
)
def test_merge_dcp_topk_global_prefill_wire_num_positions(
    monkeypatch, wire_num_positions: int, expected_u16_wire: bool
):
    """Prefill passing `wire_num_positions=chunk.max_global_seqlen_k` enables
    u16 winning-ID wire whenever chunk max_global_seqlen_k <= 65535 while
    keeping selector `id_bits` static at `max_model_len` (no runtime CuTeDSL
    recompiles)."""
    import sys

    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    monkeypatch.setattr(
        dcp_aggregate, "_assert_cutedsl_dcp_merge_supported", lambda *a, **kw: None
    )
    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    monkeypatch.setattr(sai.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    seen_select_kw: list[dict] = []
    seen_ag_dtypes: list[torch.dtype] = []
    seen_a2a: list[tuple[tuple[int, ...], torch.dtype]] = []

    def _fake_compact_pack(_logits, _topk_idx, packed, **kw):
        packed.zero_()

    def _fake_select(gathered, topk, **kw):
        seen_select_kw.append(kw)
        return torch.full((gathered.shape[1], topk), -1, dtype=torch.int32)

    fake_cutedsl = SimpleNamespace(
        dcp_topk_score_bits=lambda dt: 16 if dt == torch.bfloat16 else 32,
        dcp_topk_id_bits=lambda n: max(1, min(32, (n - 1).bit_length())),
        pack_dcp_topk_candidates_compact_cutedsl=_fake_compact_pack,
        pack_dcp_topk_candidates_cutedsl=lambda *a, **kw: None,
        stable_topk_from_gathered_candidates_cutedsl=_fake_select,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl",
        fake_cutedsl,
    )

    def _fake_a2a(inp):
        seen_a2a.append((tuple(inp.shape), inp.dtype))
        return inp.clone()

    def _fake_ag(inp, dim=0):
        assert dim == 0
        seen_ag_dtypes.append(inp.dtype)
        return inp.repeat(8, *([1] * (inp.dim() - 1)))

    for _indexer_module in (
        sai,
        dcp_aggregate,
        dcp_exchange,
        dcp_workspace,
        prefill_gather,
    ):
        monkeypatch.setattr(
            _indexer_module,
            "get_dcp_group",
            lambda: SimpleNamespace(all_to_all_single=_fake_a2a, all_gather=_fake_ag),
        )

    rows, topk = 256, 512
    logits = torch.zeros((rows, 16), dtype=torch.float32)
    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32)
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits,
        topk_indices,
        topk,
        logits_dtype=torch.bfloat16,
        num_positions=524288,
        wire_num_positions=wire_num_positions,
    )
    assert seen_a2a == [((256, 1024), torch.bfloat16)]
    # Selector id_bits stays static at 19 (512K) regardless of chunk context.
    assert seen_select_kw == [
        {
            "score_bits": 16,
            "id_bits": 19,
            "local_id_bits": 16,
            "cp_interleave": 64,
        }
    ]
    assert seen_ag_dtypes == [torch.bfloat16 if expected_u16_wire else torch.int32]


@pytest.mark.parametrize("rows", [256, 259])
@pytest.mark.parametrize("wire_num_positions", [65535, 84000, 2_000_000])
@pytest.mark.parametrize("ordered", [False, True])
def test_sharded_compact_4byte_wire_end_to_end(
    monkeypatch, rows: int, wire_num_positions: int, ordered: bool
):
    """End-to-end 8-rank lockstep simulation of `_merge_dcp_topk_sharded` with
    compact 4-byte wire (BF16 scores -> bit-exact with 8B FP32 reference) and
    per-chunk `u16` / `u20` / `i32` winning-ID wire."""
    from vllm.model_executor.kernels.attention.dsa.dcp_topk_wire import (
        dcp_topk_wire_format,
        pack_topk_u20,
    )

    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    world_size = 8
    topk = 8
    cp_interleave = 4
    max_model_len = 524288  # 512K @ DCP8 -> 16-bit BF16 score + 16-bit local_id
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        max_model_len, world_size, cp_interleave, torch.bfloat16
    )
    assert spec == dcp_topk_plan.DCPTopkCompactWireSpec(
        wire_score_bits=16, local_id_bits=16
    )
    id_bits = (max_model_len - 1).bit_length()

    torch.manual_seed(154 + rows + wire_num_positions)
    local_cols = 32
    logits_per_rank = []
    local_topk_per_rank = []
    for _ in range(world_size):
        # Quantize scores to BF16 upcast to FP32 so 16-bit compact wire is
        # 100% bit-exact with exact FP32 top-k reference.
        logits = torch.randn(rows, local_cols, dtype=torch.bfloat16).float()
        logits[0, :4] = 3.5  # exact score tie to test deterministic id tie-break
        _, idx = torch.topk(logits, topk, dim=-1)
        idx = idx.to(torch.int32)
        idx[1, :] = -1  # all invalid
        idx[2, topk // 2 :] = -1  # partial invalid
        logits_per_rank.append(logits)
        local_topk_per_rank.append(idx)

    # Compute exact reference over all 8 ranks' candidates.
    rows_padded = ((rows + world_size - 1) // world_size) * world_size
    shard_rows = rows_padded // world_size

    packed_per_rank = []
    for r in range(world_size):
        p = torch.empty((rows_padded, topk), dtype=torch.int32)
        _ref_pack_compact(
            logits_per_rank[r],
            local_topk_per_rank[r],
            p[:rows],
            spec.wire_score_bits,
            spec.local_id_bits,
        )
        if rows_padded > rows:
            p[rows:].zero_()
        packed_per_rank.append(p)

    # Full unsharded reference directly from rank-major compact candidates.
    gathered_ref = torch.stack([p[:rows] for p in packed_per_rank], dim=0)
    expected = _ref_select_compact(
        gathered_ref,
        topk,
        score_bits=spec.wire_score_bits,
        id_bits=id_bits,
        local_id_bits=spec.local_id_bits,
        cp_interleave=cp_interleave,
    )
    # Cross-check against exact Python sort of raw (score, global_id) pairs!
    for r_idx in range(rows):
        pairs = []
        for rank in range(world_size):
            for c in range(topk):
                lid = int(local_topk_per_rank[rank][r_idx, c].item())
                if lid < 0:
                    continue
                sc = float(logits_per_rank[rank][r_idx, lid].item())
                gid = (
                    (lid // cp_interleave) * (world_size * cp_interleave)
                    + rank * cp_interleave
                    + (lid % cp_interleave)
                )
                pairs.append((-sc, gid))
        pairs.sort()
        ref_ids = [gid for _, gid in pairs[:topk]]
        ref_ids += [-1] * (topk - len(ref_ids))
        assert sorted(expected[r_idx].tolist()) == sorted(ref_ids)

    if ordered:
        expected = expected.sort(dim=-1, descending=True).values

    # Simulate all_to_all_single on the 4B BF16-viewed wire.
    a2a_inputs = [p.view(torch.bfloat16) for p in packed_per_rank]
    a2a_outputs = []
    for dst in range(world_size):
        chunks = [
            a2a_inputs[src][dst * shard_rows : (dst + 1) * shard_rows]
            for src in range(world_size)
        ]
        a2a_outputs.append(torch.cat(chunks, dim=0))

    wire_fmt = dcp_topk_wire_format(wire_num_positions)
    ag_inputs = []
    for r in range(world_size):
        local_topk = _ref_select_compact(
            a2a_outputs[r].view(torch.int32).view(world_size, shard_rows, topk),
            topk,
            score_bits=spec.wire_score_bits,
            id_bits=id_bits,
            local_id_bits=spec.local_id_bits,
            cp_interleave=cp_interleave,
        )
        if wire_fmt == "u16":
            ag_inputs.append(
                torch.where(
                    local_topk < 0, dcp_topk_plan._DCP_TOPK_U16_SENTINEL, local_topk
                )
                .to(torch.uint16)
                .view(torch.bfloat16)
            )
        elif wire_fmt == "u20":
            ag_inputs.append(pack_topk_u20(local_topk))
        else:
            ag_inputs.append(local_topk)
    gathered_wire_all = torch.cat(ag_inputs, dim=0)

    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    a2a_shapes_dtypes: list[tuple[tuple[int, ...], torch.dtype]] = []
    ag_dtypes: list[torch.dtype] = []

    for r in range(world_size):
        out_r = local_topk_per_rank[r].clone()

        def _make_group(rank_idx: int):
            def _a2a(inp):
                a2a_shapes_dtypes.append((tuple(inp.shape), inp.dtype))
                assert torch.equal(
                    inp.view(torch.uint8), a2a_inputs[rank_idx].view(torch.uint8)
                )
                return a2a_outputs[rank_idx]

            def _ag(inp, dim=0):
                assert dim == 0
                ag_dtypes.append(inp.dtype)
                assert torch.equal(
                    inp.view(torch.uint8), ag_inputs[rank_idx].view(torch.uint8)
                )
                return gathered_wire_all

            return SimpleNamespace(all_to_all_single=_a2a, all_gather=_ag)

        for _indexer_module in (
            sai,
            dcp_aggregate,
            dcp_exchange,
            dcp_workspace,
            prefill_gather,
        ):
            monkeypatch.setattr(
                _indexer_module, "get_dcp_group", lambda _r=r: _make_group(_r)
            )
        dcp_exchange._merge_dcp_topk_sharded(
            logits_per_rank[r],
            out_r,
            topk,
            r,
            world_size,
            cp_interleave,
            None,
            score_bits=16,
            id_bits=id_bits,
            num_positions=wire_num_positions,
            pack_fn=_ref_pack_compact,
            select_fn=_ref_select_compact,
            compact_spec=spec,
        )
        if ordered:
            out_r.copy_(out_r.sort(dim=-1, descending=True).values)
        assert torch.equal(out_r, expected), f"rank {r} mismatch"

    # Candidate A2A wire is 4B/candidate = (rows_padded, topk * 2) bf16.
    assert all(
        shape == (rows_padded, topk * 2) and dt == torch.bfloat16
        for shape, dt in a2a_shapes_dtypes
    )
    expected_ag_dtype = torch.bfloat16 if wire_fmt == "u16" else torch.int32
    assert all(dt == expected_ag_dtype for dt in ag_dtypes)


def test_merge_dcp_topk_global_decode_dispatches_4b_bf16_wire(monkeypatch):
    """Decode (rows=40, topk=2048, DCP8, max_model_len=512K) with BF16 logits
    uses 4B compact candidates viewed as (40, 4096) bf16 (320 KiB/rank <= 512
    KiB PCIe IPC cap); FP32 logits take the 8B fp32 wire."""
    import sys

    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    monkeypatch.setattr(
        dcp_aggregate, "_assert_cutedsl_dcp_merge_supported", lambda *a, **kw: None
    )
    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )
    monkeypatch.setattr(sai.current_platform, "is_rocm", lambda: False)

    calls: dict[str, list] = {
        "compact_pack": [],
        "legacy_pack": [],
        "select": [],
        "ag": [],
    }

    def _fake_compact_pack(_logits, _topk_idx, packed, **kw):
        calls["compact_pack"].append((tuple(packed.shape), packed.dtype, kw))
        packed.zero_()

    def _fake_legacy_pack(_logits, _topk_idx, packed, *a):
        calls["legacy_pack"].append((tuple(packed.shape), packed.dtype))
        packed.zero_()

    def _fake_select(gathered, topk, **kw):
        calls["select"].append((tuple(gathered.shape), gathered.dtype, kw))
        return kw["out"].fill_(-1)

    fake_cutedsl = SimpleNamespace(
        dcp_topk_score_bits=lambda dt: 16 if dt == torch.bfloat16 else 32,
        dcp_topk_id_bits=lambda n: max(1, min(32, (n - 1).bit_length())),
        pack_dcp_topk_candidates_compact_cutedsl=_fake_compact_pack,
        pack_dcp_topk_candidates_cutedsl=_fake_legacy_pack,
        stable_topk_from_gathered_candidates_cutedsl=_fake_select,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl",
        fake_cutedsl,
    )

    def _fake_ag(inp, dim=0):
        calls["ag"].append((tuple(inp.shape), inp.dtype, inp.nbytes, dim))
        return inp.repeat(8 if inp.shape[0] == 40 else 2, *([1] * (inp.dim() - 1)))

    for _indexer_module in (
        sai,
        dcp_aggregate,
        dcp_exchange,
        dcp_workspace,
        prefill_gather,
    ):
        monkeypatch.setattr(
            _indexer_module,
            "get_dcp_group",
            lambda: SimpleNamespace(all_gather=_fake_ag),
        )

    rows, topk = 40, 2048
    logits = torch.zeros((rows, 16), dtype=torch.float32)
    topk_indices = torch.full((rows, topk), -1, dtype=torch.int32)

    # 1) BF16 logits at 512K @ DCP8 -> 4B wire (320 KiB/rank)
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits, topk_indices, topk, logits_dtype=torch.bfloat16, num_positions=524288
    )
    assert calls["compact_pack"] == [
        (
            (40, 2048),
            torch.int32,
            {"wire_score_bits": 16, "local_id_bits": 16, "row_starts": None},
        )
    ]
    assert calls["legacy_pack"] == []
    assert calls["ag"] == [((40, 4096), torch.bfloat16, 40 * 4096 * 2, 0)]
    assert calls["ag"][0][2] == 320 * 1024 <= 512 * 1024
    sel_shape, sel_dtype, sel_kw = calls["select"][0]
    assert sel_shape == (8, 40, 2048)
    assert sel_dtype == torch.int32
    assert sel_kw["score_bits"] == 16
    assert sel_kw["id_bits"] == 19
    assert sel_kw["local_id_bits"] == 16
    assert sel_kw["cp_interleave"] == 64

    # 2) FP32 logits in the same geometry -> 8B fp32 wire
    for v in calls.values():
        v.clear()
    dcp_aggregate.DcpTopkAggregator(0, 8, 64).merge(
        logits, topk_indices, topk, logits_dtype=torch.float32, num_positions=524288
    )
    assert calls["compact_pack"] == []
    assert calls["legacy_pack"] == [((40, 2048, 2), torch.float32)]
    assert calls["ag"] == [((40, 2048, 2), torch.float32, 640 * 1024, 0)]
    sel_shape, _, sel_kw = calls["select"][0]
    assert sel_shape == (8, 40, 2048, 2)
    assert sel_kw["score_bits"] == 32
    assert "local_id_bits" not in sel_kw


def _floats_from_bits(bits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """FP32 values of the `dtype` encodings `bits` (unsigned, held in int64)."""
    width = torch.finfo(dtype).bits
    signed = bits - (bits >= 1 << (width - 1)).to(torch.int64) * (1 << width)
    return signed.to(torch.int16 if width == 16 else torch.int32).view(dtype).float()


def _near_tie_logits(
    dtype: torch.dtype, rank: int, world_size: int, cp_interleave: int, cols: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """One rank's logits (row 0 near 1.0, row 1 near -1.0) and global ids. The
    scores rise with the global id one unit in the last place of `dtype` at a
    time, so candidates differ only in their lowest score bits."""
    gids = _ref_reconstruct_global_id(
        torch.arange(cols, dtype=torch.int64), rank, world_size, cp_interleave
    )
    one = 0x3F80 if dtype == torch.bfloat16 else 0x3F800000
    minus_one = one | 1 << (torch.finfo(dtype).bits - 1)
    span = world_size * cp_interleave
    rows = [_floats_from_bits(one + gids, dtype)]
    rows.append(_floats_from_bits(minus_one + (span - 1 - gids), dtype))
    return torch.stack(rows), gids


def _exact_pack_8b(logits, topk_indices, packed, rank, world_size, cp_interleave, _rs):
    valid = topk_indices >= 0
    local = topk_indices.clamp(min=0).to(torch.int64)
    gids = _ref_reconstruct_global_id(local, rank, world_size, cp_interleave)
    packed[..., 0] = torch.where(valid, logits.gather(1, local), -float("inf"))
    packed[..., 1] = torch.where(valid, gids, -1).to(torch.float32)


def _exact_select_8b(gathered, topk, out, score_bits, id_bits):
    assert score_bits == 32
    flat = gathered.permute(1, 0, 2, 3).reshape(gathered.shape[1], -1, 2)
    out.fill_(-1)
    for r in range(flat.shape[0]):
        pairs = [(s, int(g)) for s, g in flat[r].tolist() if g >= 0]
        chosen = [g for _, g in sorted(pairs, key=lambda p: (-p[0], p[1]))[:topk]]
        out[r, : len(chosen)] = torch.tensor(chosen, dtype=torch.int32)
    return out


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_merge_matches_exact_top_k_on_low_bit_ties(monkeypatch, logits_dtype):
    """Candidates that differ only in their lowest score bits merge into the
    exact global top-k: FP32 logits take the 8B wire, BF16 logits keep the 4B
    compact wire, whose 16 score bits hold their whole key."""
    import sys

    world_size, cp_interleave, topk, cols = 8, 64, 8, 32
    num_positions = 524288  # 16 local id bits at DCP8
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    monkeypatch.setattr(
        dcp_aggregate, "_assert_cutedsl_dcp_merge_supported", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        dcp_aggregate, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
    )
    monkeypatch.setattr(
        dcp_aggregate, "_lookup_pcie_sharded_dcp_topk_workspace", lambda *a, **kw: None
    )
    packs: list[str] = []

    def _pack_4b(logits, topk_indices, packed, **kw):
        packs.append("4B")
        _ref_pack_compact(
            logits, topk_indices, packed, kw["wire_score_bits"], kw["local_id_bits"]
        )

    def _pack_8b(*args):
        packs.append("8B")
        _exact_pack_8b(*args)

    def _select(gathered, topk, out, local_id_bits=0, **kw):
        if local_id_bits:
            return _ref_select_compact(
                gathered, topk, out, local_id_bits=local_id_bits, **kw
            )
        return _exact_select_8b(gathered, topk, out, **kw)

    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl",
        SimpleNamespace(
            pack_dcp_topk_candidates_compact_cutedsl=_pack_4b,
            pack_dcp_topk_candidates_cutedsl=_pack_8b,
            stable_topk_from_gathered_candidates_cutedsl=_select,
        ),
    )
    ranks = [
        _near_tie_logits(logits_dtype, r, world_size, cp_interleave, cols)
        for r in range(world_size)
    ]
    local_topk = [x.topk(topk, dim=-1).indices.to(torch.int32) for x, _ in ranks]

    def _merge(rank: int, all_gather) -> torch.Tensor:
        monkeypatch.setattr(
            dcp_aggregate,
            "get_dcp_group",
            lambda: SimpleNamespace(all_gather=all_gather),
        )
        out = local_topk[rank].clone()
        dcp_aggregate.DcpTopkAggregator(rank, world_size, cp_interleave).merge(
            ranks[rank][0],
            out,
            topk,
            logits_dtype=logits_dtype,
            num_positions=num_positions,
        )
        return out

    # Collect every rank's wire, then merge each rank against all of them.
    wire: list[torch.Tensor] = []

    def _record(inp, dim=0):
        wire.append(inp.clone())
        return inp.repeat(world_size, *[1] * (inp.dim() - 1))

    for r in range(world_size):
        _merge(r, _record)
    assert packs == ["8B" if logits_dtype == torch.float32 else "4B"] * world_size

    scores = torch.cat([x for x, _ in ranks], dim=1)
    gids = torch.cat([g for _, g in ranks])
    expected = gids[scores.topk(topk, dim=-1).indices].sort(dim=-1).values
    gathered = torch.cat(wire, dim=0)
    for r in range(world_size):
        out = _merge(r, lambda inp, dim=0: gathered)
        assert torch.equal(out.sort(dim=-1).values.to(torch.int64), expected)


def test_dcp_all_gather_widths_registration_for_pcie_ipc(monkeypatch):
    """Compact 4B wire registers (topk * 2, bfloat16) = 4096 BF16 width in
    `dcp_all_gather_widths` (halving per-row wire bytes vs float32 = 8192 BF16
    width, so 2x as many rows fit any shard byte cap)."""
    monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
    topk_tokens = 2048
    max_shard_bytes = pcie_ipc._WORKSPACE_MAX_SHARD_BYTES
    assert max_shard_bytes == 2 << 20

    bf16, fp32 = torch.bfloat16, torch.float32
    for max_model_len, world_size, dtype, opt_out, expected_spec, expected_bf16_w in [
        (524288, 8, bf16, False, (4096, torch.bfloat16), 4096),
        (524288, 8, bf16, True, (4096, torch.float32), 8192),
        (1048576, 8, bf16, False, (4096, torch.float32), 8192),
        (524288, 8, fp32, False, (4096, torch.float32), 8192),
    ]:
        if opt_out:
            monkeypatch.setenv("VLLM_DCP_TOPK_COMPACT_WIRE", "0")
        else:
            monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)
        spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
            max_model_len, world_size, 64, dtype
        )
        candidate_width = (
            (topk_tokens * 2, torch.bfloat16)
            if spec is not None
            else (topk_tokens * 2, torch.float32)
        )
        assert candidate_width == expected_spec

        class _FakeIndexer(torch.nn.Module):
            dcp_all_gather_widths = (candidate_width,)

        widths = pcie_ipc.all_gather_widths(
            [_FakeIndexer()],
            torch.bfloat16,
            include_dcp=True,
            include_dcp_prefill=False,
        )
        assert widths == {expected_bf16_w}
        max_rows = (max_shard_bytes // torch.bfloat16.itemsize) // expected_bf16_w
        if expected_bf16_w == 4096:
            assert max_rows == 256
        else:
            assert max_rows == 128


@pytest.mark.parametrize(
    ("max_model_len", "dcp_size", "logits_dtype", "opt_out", "expected_widths"),
    [
        (524288, 8, "bfloat16", False, ((4096, torch.bfloat16), (2048, torch.int32))),
        (524288, 8, "bfloat16", True, ((4096, torch.float32), (2048, torch.int32))),
        (1048576, 8, "bfloat16", False, ((4096, torch.float32), (2048, torch.int32))),
        (524288, 8, "float32", False, ((4096, torch.float32), (2048, torch.int32))),
    ],
)
def test_sparse_attn_indexer_init_sets_dcp_all_gather_widths(
    monkeypatch,
    max_model_len: int,
    dcp_size: int,
    logits_dtype: str,
    opt_out: bool,
    expected_widths: tuple[tuple[int, torch.dtype], ...],
):
    """`SparseAttnIndexer.__init__` registers `(topk * 2, bfloat16)` when the
    compact 4B wire is active on CUDA+CuTeDSL (else float32) alongside
    `(topk, int32)` for owner-sharded decode winning-id all-gather."""
    if opt_out:
        monkeypatch.setenv("VLLM_DCP_TOPK_COMPACT_WIRE", "0")
    else:
        monkeypatch.delenv("VLLM_DCP_TOPK_COMPACT_WIRE", raising=False)

    fake_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            prefill_context_parallel_size=1,
            pcp_shard_decode_requests=False,
            tensor_parallel_size=8,
            dcp_comm_backend="ag_rs",
            use_ubatching=False,
            cp_kv_cache_interleave_size=64,
        ),
        kernel_config=SimpleNamespace(
            sparse_indexer_topk_backend="auto",
            enable_jit_warmup=False,
        ),
        attention_config=SimpleNamespace(
            resolve_indexer_logits_dtype=lambda default: logits_dtype,
        ),
        compilation_config=SimpleNamespace(custom_ops=[]),
    )
    monkeypatch.setattr(sai, "get_current_vllm_config", lambda: fake_cfg)
    for _indexer_module in (sai, decode, decode_layout):
        monkeypatch.setattr(_indexer_module, "get_indexer_topk", lambda backend: None)
    for _indexer_module in (
        sai,
        dcp_aggregate,
        dcp_exchange,
        dcp_workspace,
        prefill_gather,
    ):
        monkeypatch.setattr(
            _indexer_module, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=0)
        )
    monkeypatch.setattr(sai.current_platform, "is_cuda", lambda: True)
    for _indexer_module in (sai, dcp_aggregate, dcp_workspace):
        monkeypatch.setattr(_indexer_module, "has_cutedsl", lambda: True)
    monkeypatch.setattr(sai, "has_deep_gemm", lambda: True)
    # Bypass CustomOp.__init__ platform dispatch resolution in CPU test env.
    monkeypatch.setattr(
        sai.CustomOp, "__init__", lambda self: torch.nn.Module.__init__(self)
    )

    indexer = sai.SparseAttnIndexer(
        k_cache=SimpleNamespace(prefix="k_cache", kv_cache=torch.empty(0)),
        quant_block_size=128,
        scale_fmt="ue8m0",
        topk_tokens=2048,
        head_dim=128,
        max_model_len=max_model_len,
        max_total_seq_len=max_model_len,
        topk_indices_buffer=torch.empty((1, 2048), dtype=torch.int32),
    )
    assert indexer.dcp_all_gather_widths == expected_widths
    assert indexer.dcp_prefill_all_gather_widths == (
        (2048, torch.bfloat16),
        (1280, torch.int32),
        (2048, torch.int32),
        (528, torch.uint8),
    )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not has_cutedsl(),
    reason="This test requires CUDA and CuteDSL",
)
@pytest.mark.parametrize("cp_interleave", [1, 64])
@pytest.mark.parametrize("num_positions", [65536, 524288])
@pytest.mark.parametrize("use_row_starts", [False, True])
def test_cutedsl_compact_pack_and_select_matches_reference(
    cp_interleave: int, num_positions: int, use_row_starts: bool
):
    """GPU test for `pack_dcp_topk_candidates_compact_cutedsl` and compact
    `stable_topk_from_gathered_candidates_cutedsl`."""
    from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
        dcp_topk_id_bits,
        pack_dcp_topk_candidates_compact_cutedsl,
        stable_topk_from_gathered_candidates_cutedsl,
    )

    torch.manual_seed(154)
    device = torch.device("cuda")
    rows, world, topk = 4, 8, 512
    spec = dcp_topk_plan.dcp_topk_compact_wire_spec(
        num_positions, world, cp_interleave, torch.bfloat16
    )
    assert spec is not None
    id_bits = dcp_topk_id_bits(num_positions)
    valid_width = 1024
    width = valid_width + (8 if use_row_starts else 0)
    row_starts = (
        torch.tensor([0, 2, 4, 1], device=device, dtype=torch.int32)
        if use_row_starts
        else None
    )
    row_offsets = (
        row_starts
        if row_starts is not None
        else torch.zeros(rows, device=device, dtype=torch.int32)
    )

    packed_by_rank = []
    ref_packed_by_rank = []
    for _rank in range(world):
        logits = torch.randn((rows, width), device=device, dtype=torch.bfloat16).float()
        logits[1, :] = 2.0  # all tied
        local_topks = []
        for row in range(rows):
            start = int(row_offsets[row].item())
            local_topks.append(
                logits[row, start : start + valid_width].topk(topk).indices
            )
        topk_indices = torch.stack(local_topks).to(torch.int32)
        topk_indices[2, :] = -1  # all invalid
        topk_indices[3, topk // 2 :] = -1  # partial invalid

        packed = torch.empty((rows, topk), device=device, dtype=torch.int32)
        pack_dcp_topk_candidates_compact_cutedsl(
            logits,
            topk_indices,
            packed,
            wire_score_bits=spec.wire_score_bits,
            local_id_bits=spec.local_id_bits,
            row_starts=row_starts,
        )
        ref_packed = torch.empty_like(packed)
        _ref_pack_compact(
            logits,
            topk_indices,
            ref_packed,
            spec.wire_score_bits,
            spec.local_id_bits,
            row_starts=row_starts,
        )
        assert torch.equal(packed, ref_packed)
        packed_by_rank.append(packed)
        ref_packed_by_rank.append(ref_packed)

    # Round-trip through BF16 wire view just like all_gather(dim=0).
    gathered_wire = torch.cat([p.view(torch.bfloat16) for p in packed_by_rank], dim=0)
    gathered = gathered_wire.view(torch.int32).view(world, rows, topk)

    actual = torch.empty((rows, topk), device=device, dtype=torch.int32)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered,
        topk,
        out=actual,
        score_bits=spec.wire_score_bits,
        id_bits=id_bits,
        local_id_bits=spec.local_id_bits,
        cp_interleave=cp_interleave,
    )
    expected = _ref_select_compact(
        torch.stack(ref_packed_by_rank, dim=0).cpu(),
        topk,
        score_bits=spec.wire_score_bits,
        id_bits=id_bits,
        local_id_bits=spec.local_id_bits,
        cp_interleave=cp_interleave,
    )
    for row in range(rows):
        assert sorted(actual[row].cpu().tolist()) == sorted(expected[row].tolist())
