# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DP>1 DecoderReplayLayers + DBO mid-request split support."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model
from vllm.models.deepseek_v41.nvidia.model_state import (
    DeepseekV41ModelState,
    _compute_replay_trim_plan,
)
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.ubatch_utils import _slice_input_batch, create_ubatch_slices

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

WINDOW = 128


def _make_cpu_batch(
    query_lens: list[int],
    seq_lens: list[int],
    is_prefilling: list[bool],
    *,
    prefill_lens: list[int] | None = None,
    computed_prefill: list[int] | None = None,
    num_tokens_after_padding: int | None = None,
    first_req_tokens_before: int = 0,
    last_req_tokens_after: int = 0,
) -> InputBatch:
    num_reqs = len(query_lens)
    num_tokens = sum(query_lens)
    num_padded = num_tokens_after_padding or max(num_tokens, 1)
    bufs = InputBuffers(16, max(num_padded, 16), torch.device("cpu"))
    base = InputBatch.make_dummy(max(num_reqs, 1), max(num_tokens, 1), bufs)
    qsl_np = np.array([0, *np.cumsum(query_lens)], dtype=np.int32)
    prefill_len_np = np.array(
        prefill_lens if prefill_lens is not None else seq_lens, dtype=np.int32
    )
    computed_np = np.array(
        computed_prefill
        if computed_prefill is not None
        else [s - q for s, q in zip(seq_lens, query_lens)],
        dtype=np.int32,
    )
    pos_parts = [torch.arange(s - q, s) for q, s in zip(query_lens, seq_lens)]
    if num_padded > num_tokens:
        pos_parts.append(torch.zeros(num_padded - num_tokens, dtype=torch.int64))
    positions = (
        torch.cat(pos_parts)
        if pos_parts
        else torch.zeros(num_padded, dtype=torch.int64)
    )
    return replace(
        base,
        req_ids=[f"req_{i}" for i in range(num_reqs)],
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        idx_mapping=torch.arange(num_reqs, dtype=torch.int64),
        idx_mapping_np=np.arange(num_reqs, dtype=np.intp),
        num_scheduled_tokens=np.array(query_lens, dtype=np.int32),
        num_tokens=num_tokens,
        num_tokens_after_padding=num_padded,
        query_start_loc=torch.from_numpy(qsl_np.copy()),
        query_start_loc_np=qsl_np,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        num_computed_tokens_np=computed_np.copy(),
        prefill_len_np=prefill_len_np,
        num_computed_prefill_tokens_np=computed_np,
        is_prefilling_np=np.array(is_prefilling, dtype=np.bool_),
        has_prefill=any(is_prefilling),
        positions=positions,
        is_padding=torch.arange(num_padded) >= num_tokens,
        first_req_tokens_before=first_req_tokens_before,
        last_req_tokens_after=last_req_tokens_after,
    )


def test_slice_input_batch_sets_first_req_tokens_before_and_clamps_padding():
    # 1. Single 1536-token prefill split evenly across u0 (768) and u1 (768).
    full = _make_cpu_batch(
        [1536],
        [11000],
        [True],
        prefill_lens=[11000],
        computed_prefill=[9464],
        num_tokens_after_padding=1536,
    )
    slices = create_ubatch_slices(full, num_ubatches=2)
    qsl_buf = [torch.zeros(16, dtype=torch.int32) for _ in range(2)]
    seq_buf = [torch.zeros(16, dtype=torch.int32) for _ in range(2)]
    u0 = _slice_input_batch(full, slices[0], qsl_buf[0], seq_buf[0])
    u1 = _slice_input_batch(full, slices[1], qsl_buf[1], seq_buf[1])
    assert u0.first_req_tokens_before == 0
    assert u0.last_req_tokens_after == 768
    assert u0.seq_lens_cpu_upper_bound.tolist() == [10232]
    assert u1.first_req_tokens_before == 768
    assert u1.last_req_tokens_after == 0
    assert u1.seq_lens_cpu_upper_bound.tolist() == [11000]
    assert u1.num_computed_prefill_tokens_np.tolist() == [10232]

    # 2. Shorter DP rank: 500 real tokens padded to 1536 -> u1 starts at 768
    #    (pure padding). first_req_tokens_before must clamp to 500, not 768.
    short = _make_cpu_batch(
        [500],
        [1500],
        [True],
        prefill_lens=[11000],
        computed_prefill=[1000],
        num_tokens_after_padding=1536,
    )
    short_slices = create_ubatch_slices(short, num_ubatches=2)
    u0_s = _slice_input_batch(short, short_slices[0], qsl_buf[0], seq_buf[0])
    u1_s = _slice_input_batch(short, short_slices[1], qsl_buf[1], seq_buf[1])
    assert u0_s.num_tokens == 500
    assert u0_s.last_req_tokens_after == 0
    assert u1_s.num_tokens == 0
    assert u1_s.first_req_tokens_before == 500
    assert u1_s.num_computed_tokens_np.tolist() == [1500]
    assert u1_s.num_computed_prefill_tokens_np.tolist() == [1500]


def test_decoder_replay_supported_allows_dp_gt_1_ubatching_blocks_sp():
    def _check(*, dp: int, ubatching: bool, use_sp: bool) -> bool:
        dummy_self = SimpleNamespace(
            config=SimpleNamespace(
                sliding_window=128,
                num_hidden_layers=40,
                engram_layer_ids=(1, 14),
            ),
            start_layer=0,
            end_layer=40,
            use_sequence_parallel=use_sp,
        )
        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                use_ubatching=ubatching,
                data_parallel_size=dp,
            ),
            speculative_config=None,
        )
        return DeepseekV4Model._decoder_replay_supported(
            dummy_self,  # type: ignore[arg-type]
            cfg,  # type: ignore[arg-type]
            cut=20,
        )

    assert _check(dp=8, ubatching=True, use_sp=False) is True
    assert _check(dp=1, ubatching=True, use_sp=False) is True
    assert _check(dp=8, ubatching=False, use_sp=False) is True
    assert _check(dp=1, ubatching=True, use_sp=True) is False


def test_replay_trim_plan_single_req_split_before_tail():
    # Final 1536-token chunk of an 11000-token prompt split 768 / 768.
    kept0, floor0, _, dummy0, needs0 = _compute_replay_trim_plan(
        query_lens=np.array([768], dtype=np.int32),
        seq_lens=np.array([10232], dtype=np.int32),
        prefilling=np.array([True]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([11000], dtype=np.int32),
        computed=np.array([9464], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=0,
        last_req_tokens_after=768,
    )
    kept1, floor1, _, dummy1, needs1 = _compute_replay_trim_plan(
        query_lens=np.array([768], dtype=np.int32),
        seq_lens=np.array([11000], dtype=np.int32),
        prefilling=np.array([True]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([11000], dtype=np.int32),
        computed=np.array([10232], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=768,
        last_req_tokens_after=0,
    )
    assert floor0.tolist() == floor1.tolist() == [11000 - WINDOW]
    assert kept0.tolist() == [0]
    assert kept1.tolist() == [WINDOW]
    assert not dummy0 and not dummy1
    assert needs0 and needs1

    # Non-final chunk 0..1536 of 11000-token prompt: u0 keeps 0, u1 keeps 1 (pos 1535).
    nf_k0, nf_f0, _, _, nf_n0 = _compute_replay_trim_plan(
        query_lens=np.array([768], dtype=np.int32),
        seq_lens=np.array([768], dtype=np.int32),
        prefilling=np.array([True]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([11000], dtype=np.int32),
        computed=np.array([0], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=0,
        last_req_tokens_after=768,
    )
    nf_k1, nf_f1, _, _, nf_n1 = _compute_replay_trim_plan(
        query_lens=np.array([768], dtype=np.int32),
        seq_lens=np.array([1536], dtype=np.int32),
        prefilling=np.array([True]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([11000], dtype=np.int32),
        computed=np.array([768], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=768,
        last_req_tokens_after=0,
    )
    assert nf_f0.tolist() == nf_f1.tolist() == [1535]
    assert nf_k0.tolist() == [0]
    assert nf_k1.tolist() == [1]
    assert nf_n0 and nf_n1


def test_replay_trim_plan_single_req_split_inside_trailing_window():
    # Step 10800..11000 (200 tokens) split at 100 inside the trailing-128 window:
    # u0 keeps 28 rows [10872..10899], u1 keeps all 100 rows [10900..10999] with
    # floored=True so u1's SWA reads clamp at kv_start=10872.
    kept0, floor0, _, _, needs0 = _compute_replay_trim_plan(
        query_lens=np.array([100], dtype=np.int32),
        seq_lens=np.array([10900], dtype=np.int32),
        prefilling=np.array([True]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([11000], dtype=np.int32),
        computed=np.array([10800], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=0,
        last_req_tokens_after=100,
    )
    kept1, floor1, floored1, _, needs1 = _compute_replay_trim_plan(
        query_lens=np.array([100], dtype=np.int32),
        seq_lens=np.array([11000], dtype=np.int32),
        prefilling=np.array([True]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([11000], dtype=np.int32),
        computed=np.array([10900], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=100,
        last_req_tokens_after=0,
    )
    assert floor0.tolist() == floor1.tolist() == [10872]
    assert kept0.tolist() == [28]
    assert kept1.tolist() == [100]
    assert int(kept0.sum() + kept1.sum()) == WINDOW
    assert floored1.tolist() == [True]
    assert needs0 and needs1


def test_replay_trim_plan_padding_only_and_idle_dp_u1():
    # Padding-only u1 on shorter DP rank: query_lens=[0] must keep 0 (no OOB).
    kept_pad, _, _, dummy_pad, _ = _compute_replay_trim_plan(
        query_lens=np.array([0], dtype=np.int32),
        seq_lens=np.array([500], dtype=np.int32),
        prefilling=np.array([False]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([500], dtype=np.int32),
        computed=np.array([500], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=500,
        last_req_tokens_after=0,
    )
    assert kept_pad.tolist() == [0]
    assert dummy_pad is True

    # Idle DP rank make_dummy(1, 1536) split 768/768: u1 has seq_lens=1536,
    # query_lens=768, first_before=768 -> step_seq_lens == step_query_lens -> dummy!
    kept_idle1, _, _, dummy_idle1, _ = _compute_replay_trim_plan(
        query_lens=np.array([768], dtype=np.int32),
        seq_lens=np.array([1536], dtype=np.int32),
        prefilling=np.array([False]),
        keeps_rows=np.array([False]),
        prefill_len=np.array([1536], dtype=np.int32),
        computed=np.array([768], dtype=np.int32),
        window=WINDOW,
        skip_tail_min_remaining=2 * WINDOW,
        first_req_tokens_before=768,
        last_req_tokens_after=0,
    )
    assert dummy_idle1 is True
    assert kept_idle1.tolist() == [1]


def test_prepare_replay_batch_dp_dbo_empty_u0_and_mixed_filtering_cpu(monkeypatch):
    import vllm.models.deepseek_v41.nvidia.model_state as ms_mod

    device = torch.device("cpu")
    cfg = MagicMock()
    cfg.model_config.enable_prompt_embeds = False
    cfg.model_config.uses_mrope = False
    cfg.model_config.is_multimodal_model = False
    cfg.model_config.supports_multimodal_inputs = False
    cfg.scheduler_config.max_num_seqs = 16
    cfg.scheduler_config.max_num_batched_tokens = 2048
    cfg.scheduler_config.max_num_scheduled_tokens = None
    cfg.scheduler_config.long_prefill_token_threshold = 0
    cfg.speculative_config = None
    cfg.parallel_config.data_parallel_size = 2
    cfg.parallel_config.data_parallel_rank = 0
    cfg.parallel_config.is_moe_model = True
    cfg.parallel_config.enable_expert_parallel = True
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.use_ubatching = True
    cfg.parallel_config.num_ubatches = 2
    cfg.parallel_config.dbo_schedule = "dispatch-combine-overlap"
    cfg.aux_output_config.enable_return_routed_experts = False
    cfg.compilation_config.fast_moe_cold_start = False
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    run_layer_shapes: list[tuple[int, ...]] = []

    def _run_layers(hidden: torch.Tensor) -> tuple[torch.Tensor]:
        run_layer_shapes.append(tuple(hidden.shape))
        return (hidden + 7.0,)

    layers = DecoderReplayLayers(WINDOW, _run_layers, MagicMock(), set(), "swa_first")
    model = SimpleNamespace(token_lookback_depth=0, decoder_replay_layers=layers)
    builds: list[Any] = []

    def _fake_prepare_attn(
        self, input_batch, cg_mode, block_tables, slot_mappings, *a, **kw
    ):
        build = SimpleNamespace(
            batch=input_batch,
            block_tables=block_tables,
            slot_mappings=slot_mappings.clone(),
            replay_start=kw["model_specific_attn_metadata"].replay_start.clone(),
            attn_metadata=object(),
        )
        builds.append(build)
        return {"swa": build.attn_metadata, "swa_first": build.attn_metadata}

    monkeypatch.setattr(DefaultModelState, "prepare_attn", _fake_prepare_attn)

    peer_report = [(True, 1), (True, 128)]
    call_idx = [0]

    def _fake_all_reduce(tensor: torch.Tensor, group: Any) -> None:
        trims, toks = peer_report[call_idx[0]]
        call_idx[0] += 1
        tensor[:, 1] = torch.tensor([int(trims), toks], dtype=torch.int32)

    monkeypatch.setattr(ms_mod.dist, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(ms_mod, "get_dp_group", lambda: SimpleNamespace(cpu_group=None))

    # Pure-CPU replacement for _gather_replay_batch_kernel so we can exercise
    # non-empty mixed-batch filtering without CUDA.
    def _cpu_gather(
        query_start_loc,
        dropped_before,
        kv_floor,
        replay_start,
        positions,
        slot_mappings,
        slot_stride,
        rows_out,
        kept_qsl_out,
        kept_pos_out,
        kept_slots_out,
        kept_slot_stride,
        kept_kv_start_out,
        *,
        NUM_GROUPS: int,
        BLOCK: int,
    ):
        num_reqs = kv_floor.shape[0]
        for req in range(num_reqs):
            begin = int(query_start_loc[req].item())
            end = int(query_start_loc[req + 1].item())
            kb = begin - int(dropped_before[req].item())
            ke = end - int(dropped_before[req + 1].item())
            if req == 0:
                kept_qsl_out[0] = kb
            kept_qsl_out[req + 1] = ke
            kept_kv_start_out[req] = max(
                int(replay_start[req].item()), int(kv_floor[req].item())
            )
            first_row = end - (ke - kb)
            for off in range(kb, ke):
                row = first_row + (off - kb)
                rows_out[off] = row
                kept_pos_out[off] = positions[row]
                for g in range(NUM_GROUPS):
                    kept_slots_out[g, off] = slot_mappings[g, row]

    class _FakeGatherKernel:
        def __getitem__(self, grid):
            return _cpu_gather

    monkeypatch.setattr(ms_mod, "_gather_replay_batch_kernel", _FakeGatherKernel())

    # Replace UVA staging helpers with plain CPU tensors for CPU tests.
    class _CpuStaging:
        def __init__(self, size: int, dtype: torch.dtype):
            self.buf = torch.zeros(size, dtype=dtype)

        def copy_to_uva(self, arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.asarray(arr)).to(dtype=self.buf.dtype)
            self.buf[: t.numel()].copy_(t)
            return self.buf[: t.numel()]

        def copy_to_gpu(
            self, arr: np.ndarray, out: torch.Tensor | None = None
        ) -> torch.Tensor:
            t = torch.from_numpy(np.asarray(arr)).to(dtype=self.buf.dtype)
            if out is not None:
                out.copy_(t)
                return out
            self.buf[: t.numel()].copy_(t)
            return self.buf[: t.numel()]

    monkeypatch.setattr(ms_mod, "UvaBufferPool", _CpuStaging)

    state = DeepseekV41ModelState(cfg, model, None, device)
    for rb_buf in state._replay_batch_buffers:
        rb_buf.slot_mappings = torch.zeros(2, 2048, dtype=torch.int64)
    state._replay_attn_groups = ([], [])

    groups = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["swa"], prefix_cacheable=False, prefix_replay_tokens=WINDOW
            ),
            SimpleNamespace(
                layer_names=["mla"], prefix_cacheable=True, prefix_replay_tokens=0
            ),
        ]
    )
    block_tables = (torch.zeros(4, 4, dtype=torch.int32),) * 2
    slot_mappings = torch.stack([torch.arange(768), torch.arange(768) * 10])

    # Step 1: single 1536-tok prefill split across u0 (prefix-only -> 0 kept -> 1 dummy)
    # and u1 (trailing 128 kept).
    u0 = _make_cpu_batch(
        [768],
        [10232],
        [True],
        prefill_lens=[11000],
        computed_prefill=[9464],
        last_req_tokens_after=768,
    )
    u1 = _make_cpu_batch(
        [768],
        [11000],
        [True],
        prefill_lens=[11000],
        computed_prefill=[10232],
        first_req_tokens_before=768,
    )
    state._prepare_replay_batch(
        u0,
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        [],
        groups,  # type: ignore[arg-type]
        torch.zeros(1, dtype=torch.int32),
        ubatch_idx=0,
    )
    state._prepare_replay_batch(
        u1,
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        [],
        groups,  # type: ignore[arg-type]
        torch.zeros(1, dtype=torch.int32),
        ubatch_idx=1,
    )
    rb0 = layers.get_replay_batch(0)
    rb1 = layers.get_replay_batch(1)
    assert rb0 is not None and rb1 is not None

    # u0: 0 real rows, 1 padded dummy token, PAD_SLOT_ID, all is_padding=True.
    assert rb0.rows.numel() == 0
    assert rb0.num_padded == 1
    assert rb0.forward_context.is_padding is not None
    assert rb0.forward_context.is_padding.tolist() == [True]
    assert rb0.forward_context.dp_metadata is not None
    assert rb0.forward_context.dp_metadata.num_tokens_across_dp_cpu.tolist() == [1, 1]
    assert isinstance(rb0.forward_context.slot_mapping, dict)
    assert torch.all(rb0.forward_context.slot_mapping["swa"] == PAD_SLOT_ID)

    # u1: exact trailing 128 rows [640..767] of u1 (positions 10872..10999).
    assert rb1.rows.tolist() == list(range(768 - WINDOW, 768))
    assert rb1.num_padded is None
    assert rb1.forward_context.dp_metadata is not None
    assert rb1.forward_context.dp_metadata.num_tokens_across_dp_cpu.tolist() == [
        128,
        128,
    ]

    # Synced ubatch_slices carry [1, 128] on BOTH u0 and u1 for RDMA chunk lockstep!
    assert rb0.forward_context.ubatch_slices is not None
    assert rb1.forward_context.ubatch_slices is not None
    assert [s.num_tokens for s in rb0.forward_context.ubatch_slices] == [1, 128]
    assert [s.num_tokens for s in rb1.forward_context.ubatch_slices] == [1, 128]

    # DecoderReplayLayers._run() on empty-row u0 pads to 1 zero row and scatters zeros.
    layers.set_replay_batch(rb0, 0)
    hidden_u0 = torch.ones((768, 8), dtype=torch.bfloat16)
    (out_u0,) = layers._run(hidden_u0)
    assert run_layer_shapes == [(1, 8)]
    assert out_u0.shape == (768, 8)
    assert torch.all(out_u0 == 0)

    # Step 2: Mixed u0 with req 0 finished (200 -> kept 128) + req 1 straddling
    # (568 prefix tokens, last_after=768 -> kept 0). Verify 0-kept req 1 is filtered!
    builds.clear()
    peer_report = [(True, 128)]
    call_idx[0] = 0
    mixed_u0 = _make_cpu_batch(
        [200, 568],
        [200, 568],
        [True, True],
        prefill_lens=[200, 1336],
        computed_prefill=[0, 0],
        last_req_tokens_after=768,
    )
    state._prepare_replay_batch(
        mixed_u0,
        CUDAGraphMode.NONE,
        block_tables,
        slot_mappings,
        [],
        groups,  # type: ignore[arg-type]
        torch.zeros(2, dtype=torch.int32),
        ubatch_idx=0,
    )
    rb_mixed = layers.get_replay_batch(0)
    assert rb_mixed is not None
    assert rb_mixed.rows.tolist() == list(range(200 - WINDOW, 200))
    replay_build = builds[-2]
    assert replay_build.batch.num_reqs == 1
    assert replay_build.batch.query_start_loc_np.tolist() == [0, WINDOW]
    assert replay_build.block_tables[0].shape[0] == 1
    assert replay_build.replay_start.tolist() == [200 - WINDOW]
