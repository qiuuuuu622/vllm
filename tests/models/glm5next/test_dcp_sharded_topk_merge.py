# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for owner-sharded DCP indexer top-k merge (issue #126)."""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.kernels.attention.dsa.dcp_topk_plan as dcp_topk_plan
import vllm.model_executor.layers.sparse_attn_indexer as sai
import vllm.model_executor.layers.sparse_indexer.dcp_aggregate as dcp_aggregate
import vllm.model_executor.layers.sparse_indexer.dcp_exchange as dcp_exchange
import vllm.model_executor.layers.sparse_indexer.dcp_workspace as dcp_workspace
import vllm.model_executor.layers.sparse_indexer.prefill_gather as prefill_gather
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator


def _ref_pack_candidates(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
) -> None:
    rows, topk = topk_indices.shape
    num_cols = logits.shape[1]
    valid = topk_indices >= 0
    safe_idx = topk_indices.clamp(min=0)
    if row_starts is not None:
        score_col = (safe_idx + row_starts.unsqueeze(1)).clamp(max=max(num_cols - 1, 0))
    else:
        score_col = safe_idx.clamp(max=max(num_cols - 1, 0))
    row_idx = torch.arange(rows, device=logits.device).unsqueeze(1).expand_as(safe_idx)
    scores = torch.where(
        valid,
        logits[row_idx, score_col],
        torch.full_like(topk_indices, float("-inf"), dtype=torch.float32),
    )
    global_ids = (
        (safe_idx // cp_interleave) * (dcp_world_size * cp_interleave)
        + dcp_rank * cp_interleave
        + (safe_idx % cp_interleave)
    )
    global_ids = torch.where(valid, global_ids, torch.full_like(global_ids, -1))
    packed[:, :, 0] = scores
    packed[:, :, 1] = global_ids.to(torch.float32)


def _ref_stable_topk_select(
    gathered: torch.Tensor,
    topk: int,
    out: torch.Tensor | None = None,
    score_bits: int = 32,
    id_bits: int = 32,
) -> torch.Tensor:
    """Reference CPU/GPU stable global top-k matching CuteDSL tie-breaking."""
    del score_bits, id_bits
    ws, rows, k, _ = gathered.shape
    assert k == topk
    # [rows, ws * k]
    flat = gathered.permute(1, 0, 2, 3).reshape(rows, ws * k, 2)
    scores = flat[:, :, 0]
    ids = flat[:, :, 1].to(torch.int64)
    valid = ids >= 0
    # Stable descending sort by score, tie-breaking by smaller global id,
    # invalid entries (-1) strictly last.
    result = torch.full((rows, topk), -1, dtype=torch.int32, device=gathered.device)
    for r in range(rows):
        v = valid[r]
        if not v.any():
            continue
        r_scores = scores[r][v].tolist()
        r_ids = ids[r][v].tolist()
        ranked = sorted(
            zip(r_scores, r_ids),
            key=lambda pair: (-pair[0], pair[1]),
        )
        chosen = [gid for _, gid in ranked[:topk]]
        result[r, : len(chosen)] = torch.tensor(
            chosen, dtype=torch.int32, device=gathered.device
        )
    if out is not None:
        out.copy_(result)
        return out
    return result


@pytest.mark.parametrize("rows", [256, 259])
@pytest.mark.parametrize("num_positions", [65535, 65536, None])
@pytest.mark.parametrize("ordered", [False, True])
def test_sharded_dcp_topk_merge_matches_unsharded_reference(
    monkeypatch, rows: int, num_positions: int | None, ordered: bool
):
    world_size = 4
    topk = 8
    cp_interleave = 4
    local_cols = 40
    torch.manual_seed(42 + rows + (num_positions or 0))

    # Build synthetic per-rank logits and local top-k indices (including
    # -1 invalid padding and high ids near 65534 to test uint16 wire bounds).
    logits_per_rank = []
    local_topk_per_rank = []
    for _ in range(world_size):
        logits = torch.randn(rows, local_cols, dtype=torch.float32)
        # Include tie scores on row 0 and all-invalid candidates on row 1.
        logits[0, :4] = 3.5
        vals, idx = torch.topk(logits, topk, dim=-1)
        idx = idx.to(torch.int32)
        idx[1, :] = -1
        idx[2, topk // 2 :] = -1
        logits_per_rank.append(logits)
        local_topk_per_rank.append(idx)

    # Inject boundary global id 65534 (local_idx = 16382 for rank 3, interleave 4
    # -> (16382//4)*16 + 3*4 + 2 = 65534) when num_positions == 65535.
    if num_positions == 65535:
        big_cols = 16384
        logits_per_rank = [
            torch.full((rows, big_cols), -10.0, dtype=torch.float32)
            for _ in range(world_size)
        ]
        for r in range(world_size):
            logits_per_rank[r][:, :local_cols] = torch.randn(rows, local_cols)
        logits_per_rank[3][3, 16382] = 999.0  # global_id = 65534
        logits_per_rank[0][3, 0] = 998.0  # global_id = 0
        logits_per_rank[0][3, 8192] = 997.0  # global_id = 32768
        local_topk_per_rank = []
        for r in range(world_size):
            _, idx = torch.topk(logits_per_rank[r], topk, dim=-1)
            idx = idx.to(torch.int32)
            idx[1, :] = -1
            idx[2, topk // 2 :] = -1
            local_topk_per_rank.append(idx)

    # Reference: unsharded dim-0 all-gather across all 4 ranks.
    packed_all = []
    for r in range(world_size):
        p = torch.empty((rows, topk, 2), dtype=torch.float32)
        _ref_pack_candidates(
            logits_per_rank[r],
            local_topk_per_rank[r],
            p,
            r,
            world_size,
            cp_interleave,
            None,
        )
        packed_all.append(p)
    gathered_ref = torch.stack(packed_all, dim=0)
    expected = _ref_stable_topk_select(gathered_ref, topk)
    if ordered:
        expected = expected.sort(dim=-1, descending=True).values

    # Sharded execution: simulate 4 ranks in lockstep through the two collectives.
    rows_padded = ((rows + world_size - 1) // world_size) * world_size
    shard_rows = rows_padded // world_size

    a2a_inputs: list[torch.Tensor] = [torch.empty(0)] * world_size
    ag_inputs: list[torch.Tensor] = [torch.empty(0)] * world_size
    wire_dtypes: list[torch.dtype] = []

    # Pass 1: pack on every rank (capture a2a inputs).
    packed_per_rank = []
    for r in range(world_size):
        p = torch.empty((rows_padded, topk, 2), dtype=torch.float32)
        _ref_pack_candidates(
            logits_per_rank[r],
            local_topk_per_rank[r],
            p[:rows],
            r,
            world_size,
            cp_interleave,
            None,
        )
        if rows_padded > rows:
            p[rows:, :, 0].fill_(float("-inf"))
            p[rows:, :, 1].fill_(-1.0)
        packed_per_rank.append(p)
        a2a_inputs[r] = p

    # Real all_to_all_single exchange across the 4 simulated ranks.
    a2a_outputs = []
    for dst in range(world_size):
        chunks = [
            a2a_inputs[src][dst * shard_rows : (dst + 1) * shard_rows]
            for src in range(world_size)
        ]
        a2a_outputs.append(torch.cat(chunks, dim=0))

    # Run _merge_dcp_topk_sharded for each rank by mocking the two collectives
    # using the pre-staged cross-rank buffers.
    # First compute every rank's local_topk wire payload so all_gather sees all 4.
    for r in range(world_size):
        local_topk = _ref_stable_topk_select(
            a2a_outputs[r].view(world_size, shard_rows, topk, 2), topk
        )
        if (
            num_positions is not None
            and num_positions <= dcp_topk_plan._DCP_TOPK_U16_SENTINEL
        ):
            ag_inputs[r] = (
                torch.where(
                    local_topk < 0, dcp_topk_plan._DCP_TOPK_U16_SENTINEL, local_topk
                )
                .to(torch.uint16)
                .view(torch.bfloat16)
            )
        else:
            ag_inputs[r] = local_topk

    gathered_wire_all = torch.cat(ag_inputs, dim=0)

    for _indexer_module in (dcp_aggregate, dcp_exchange):
        monkeypatch.setattr(
            _indexer_module, "dbo_comm_handoff", lambda fn, *a, **kw: fn(*a, **kw)
        )

    for r in range(world_size):
        out_r = local_topk_per_rank[r].clone()

        def _make_group(rank_idx: int):
            def _a2a(inp):
                assert torch.equal(inp, packed_per_rank[rank_idx])
                return a2a_outputs[rank_idx]

            def _ag(inp, dim=0):
                assert dim == 0
                wire_dtypes.append(inp.dtype)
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
            score_bits=32,
            id_bits=16 if num_positions == 65535 else 32,
            num_positions=num_positions,
            pack_fn=_ref_pack_candidates,
            select_fn=_ref_stable_topk_select,
        )
        if ordered:
            out_r.copy_(out_r.sort(dim=-1, descending=True).values)
        assert torch.equal(out_r, expected), f"rank {r} mismatch"
        if num_positions == 65535:
            row3 = set(out_r[3].tolist())
            assert {65534, 0, 32768}.issubset(row3)

    expected_wire_dtype = torch.bfloat16 if num_positions == 65535 else torch.int32
    assert all(dt == expected_wire_dtype for dt in wire_dtypes)


def test_cuda_communicator_all_to_all_single_delegates_to_pynccl():
    calls = []

    class _FakePyNccl:
        disabled = False

        def all_to_all_single(self, out, inp, out_splits, in_splits):
            calls.append((out.shape, inp.shape, out_splits, in_splits))
            out.copy_(inp + 1)

    comm = object.__new__(CudaCommunicator)
    comm.world_size = 4
    comm.pynccl_comm = _FakePyNccl()

    x = torch.arange(32, dtype=torch.float32).view(8, 4)
    y = comm.all_to_all_single(x)
    assert torch.equal(y, x + 1)
    assert calls == [((8, 4), (8, 4), [2, 2, 2, 2], [2, 2, 2, 2])]

    z = comm.all_to_all_single(
        x, output_split_sizes=[1, 3, 2, 2], input_split_sizes=[2, 2, 2, 2]
    )
    assert z.shape == (8, 4)
    assert calls[-1] == ((8, 4), (8, 4), [1, 3, 2, 2], [2, 2, 2, 2])
