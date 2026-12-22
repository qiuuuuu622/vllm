# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for B300 P/D NIXL `pad_spec_decode` Mamba boundary & uniform-q guard."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

import vllm.envs as envs
from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput


def test_pad_spec_skips_subblock_hash_boundary_with_recoverssm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layer 1: Physical `mamba_block_size` (2304) must not be conflated with
    MLA `cache_config.block_size` / `hash_block_size` (64) when RecoverSSM is
    active, while true physical `mamba_block_size` crossings remain guarded."""
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", "1")

    sched = object.__new__(Scheduler)
    sched.mamba_block_size = 2304
    sched.cache_config = SimpleNamespace(
        block_size=64,
        mamba_block_size=2304,
        use_kda_recoverssm=True,
    )
    sched.mamba_partial_cache_hit = True
    sched.mamba_shared_prefix_checkpoint = False
    sched.hash_block_size = 64

    # Prompt 8192 -> remote NIXL prefill computed 8191 tokens (start=8191).
    # Crosses 64-token MLA hash boundary (8191 -> 8193), but stays strictly
    # inside Mamba physical block 3 ([6912, 9216)): 8191 // 2304 == 8193 // 2304 == 3.
    req_8192 = SimpleNamespace(num_computed_tokens=8191, shared_prefix_boundary=0)
    assert sched._pad_spec_skips_mamba_block_split(req_8192, 2) is True

    # True physical Mamba block boundary (2303 + 2 = 2305 across 2304) MUST NOT skip.
    req_2304 = SimpleNamespace(num_computed_tokens=2303, shared_prefix_boundary=0)
    assert sched._pad_spec_skips_mamba_block_split(req_2304, 2) is False

    # Shared-prefix junction right at start + 1 with shared-prefix checkpointing
    # enabled MUST NOT skip.
    sched.mamba_shared_prefix_checkpoint = True
    req_junction = SimpleNamespace(
        num_computed_tokens=8191, shared_prefix_boundary=8192
    )
    assert sched._pad_spec_skips_mamba_block_split(req_junction, 2) is False

    # Without RecoverSSM, partial-cache-hit models conservatively keep hash_block_size.
    sched.mamba_shared_prefix_checkpoint = False
    sched.cache_config.use_kda_recoverssm = False
    assert sched._pad_spec_skips_mamba_block_split(req_8192, 2) is False


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_uniform_q_guard_defers_physical_mamba_boundary_and_drains_without_starvation(
    monkeypatch: pytest.MonkeyPatch,
    async_scheduling: bool,
) -> None:
    """Layer 2: When a 1-token handoff truly crosses a physical Mamba block
    boundary (e.g. start=63 across mamba_block_size=64) while 8 decode requests
    are running at uniform q=3 (K=2):
      - Step T keeps all 8 running requests at uniform q=3 (no [3,...,3,1] mix);
      - Step T+1 runs a 1-step uniform q=1 boundary-admission micro-step that
        batches all queued 1-token boundary requests together (b=2 <= 64, q=1)
        and proposes K=2 real drafts for them;
      - Step T+2 reunites all 10 requests at 100% uniform q=3 (K=2)."""
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", "1")

    block_size = 64
    ladder = [(1, 4, 3), (5, 32, 2)]
    scheduler = create_scheduler(
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        enable_prefix_caching=True,
        block_size=block_size,
        num_speculative_tokens=3,
        num_speculative_tokens_per_batch_size=ladder,
        async_scheduling=async_scheduling,
    )
    scheduler.need_mamba_block_aligned_split = True
    scheduler.mamba_block_size = block_size
    scheduler.cache_config.mamba_block_size = block_size
    scheduler.cache_config.use_kda_recoverssm = True

    # Seed 64-token prefix cache so 65-token waiting requests have start=64 (in-block),
    # and also test simulated NIXL/cached boundary at start=63 (prompt_tokens=64).
    running_reqs = create_requests(
        num_requests=8,
        num_tokens=16,
        same_prompt=False,
        max_tokens=32,
        block_size=block_size,
    )
    for i, req in enumerate(running_reqs):
        req.request_id = f"run_{i}"
        scheduler.add_request(req)

    # Prefill the 8 running requests.
    out0 = scheduler.schedule()
    scheduler.update_from_output(
        out0,
        ModelRunnerOutput(
            req_ids=list(out0.num_scheduled_tokens.keys()),
            sampled_token_ids=[[42] for _ in out0.num_scheduled_tokens],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None for _ in out0.num_scheduled_tokens],
        ),
    )
    # Give all 8 running requests K=2 draft tokens (matching ladder (5, 32, 2)).
    scheduler.update_draft_token_ids(
        DraftTokenIds(
            [r.request_id for r in running_reqs],
            [[101, 102] for _ in running_reqs],
        )
    )
    if async_scheduling:
        for r in running_reqs:
            r.spec_token_ids = [101, 102]

    # Enqueue 2 waiting 1-token NIXL-style boundary requests at start=63
    # (prompt_tokens=64 == block_size=64 -> crosses physical Mamba block 0->1!).
    w0, w1 = create_requests(
        num_requests=2,
        num_tokens=64,
        same_prompt=False,
        max_tokens=16,
        block_size=block_size,
    )
    w0.request_id = "nixl_boundary_0"
    w1.request_id = "nixl_boundary_1"
    for w in (w0, w1):
        # Simulate completed remote KV transfer of 63 tokens (1 prompt token left).
        scheduler.kv_cache_manager.allocate_slots(w, 63)
        w.num_computed_tokens = 63
        scheduler.add_request(w)

    # --- Step T: Running batch MUST stay 100% uniform q=3 (no q=1 mixed in) ---
    out_t = scheduler.schedule()
    assert set(out_t.num_scheduled_tokens.keys()) == {
        r.request_id for r in running_reqs
    }
    assert all(v == 3 for v in out_t.num_scheduled_tokens.values())
    assert all(len(v) == 2 for v in out_t.scheduled_spec_decode_tokens.values())
    assert "nixl_boundary_0" not in out_t.num_scheduled_tokens
    assert scheduler._pad_spec_mamba_split_pending is True

    if not async_scheduling:
        scheduler.update_from_output(
            out_t,
            ModelRunnerOutput(
                req_ids=[r.request_id for r in running_reqs],
                sampled_token_ids=[[50] for _ in running_reqs],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[None for _ in running_reqs],
            ),
        )
        scheduler.update_draft_token_ids(
            DraftTokenIds(
                [r.request_id for r in running_reqs],
                [[201, 202] for _ in running_reqs],
            )
        )

    # --- Step T+1: 1-step uniform q=1 boundary-admission micro-step ---
    # Drains BOTH nixl_boundary_0 and nixl_boundary_1 together at uniform q=1
    # while holding the 8 speculative running requests untouched, and asks the
    # drafter for K=2 drafts so Step T+2 is 100% uniform q=3.
    out_t1 = scheduler.schedule()
    assert set(out_t1.num_scheduled_tokens.keys()) == {
        "nixl_boundary_0",
        "nixl_boundary_1",
    }
    assert out_t1.num_scheduled_tokens == {
        "nixl_boundary_0": 1,
        "nixl_boundary_1": 1,
    }
    assert out_t1.scheduled_spec_decode_tokens == {}
    assert out_t1.num_spec_tokens_to_schedule == 2

    if async_scheduling:
        # Settle Step T, then Step T+1 in FIFO order.
        scheduler.update_from_output(
            out_t,
            ModelRunnerOutput(
                req_ids=[r.request_id for r in running_reqs],
                sampled_token_ids=[[50] for _ in running_reqs],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[None for _ in running_reqs],
            ),
        )
    scheduler.update_from_output(
        out_t1,
        ModelRunnerOutput(
            req_ids=["nixl_boundary_0", "nixl_boundary_1"],
            sampled_token_ids=[[60], [61]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None, None],
        ),
    )
    if not async_scheduling:
        scheduler.update_draft_token_ids(
            DraftTokenIds(
                ["nixl_boundary_0", "nixl_boundary_1"],
                [[301, 302], [303, 304]],
            )
        )

    # --- Step T+2: All 10 requests reunite at 100% uniform q=3! ---
    out_t2 = scheduler.schedule()
    expected_all = {r.request_id for r in running_reqs} | {
        "nixl_boundary_0",
        "nixl_boundary_1",
    }
    assert set(out_t2.num_scheduled_tokens.keys()) == expected_all
    assert all(v == 3 for v in out_t2.num_scheduled_tokens.values())
    assert set(out_t2.scheduled_spec_decode_tokens.keys()) == expected_all
    assert all(len(v) == 2 for v in out_t2.scheduled_spec_decode_tokens.values())


def test_drain_microstep_falls_back_cleanly_when_waiting_cannot_admit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If `_pad_spec_mamba_split_pending` is set but the waiting request is
    aborted or becomes a multi-token prefill before Step T+1, the scheduler
    must fall back immediately and schedule running requests instead of
    emitting an empty 0-token step."""
    monkeypatch.setenv("VLLM_KIMI_K3_B300_PAD_SPEC_LADDER_GUARD", "1")
    scheduler = create_scheduler(
        max_num_seqs=16,
        max_num_batched_tokens=512,
        enable_prefix_caching=True,
        block_size=64,
        num_speculative_tokens=2,
    )
    (r0,) = create_requests(1, num_tokens=16, max_tokens=16, block_size=64)
    r0.request_id = "r0"
    scheduler.add_request(r0)
    out0 = scheduler.schedule()
    scheduler.update_from_output(
        out0,
        ModelRunnerOutput(
            req_ids=["r0"],
            sampled_token_ids=[[11]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None],
        ),
    )
    scheduler.update_draft_token_ids(DraftTokenIds(["r0"], [[21, 22]]))

    # Enqueue a multi-token prefill (cannot enter a q=1 micro-step) and arm pending.
    (w_prefill,) = create_requests(1, num_tokens=128, max_tokens=8, block_size=64)
    w_prefill.request_id = "w_prefill"
    scheduler.add_request(w_prefill)
    scheduler._pad_spec_mamba_split_pending = True

    out1 = scheduler.schedule()
    assert out1.total_num_scheduled_tokens > 0
    assert "r0" in out1.num_scheduled_tokens


def test_deferred_recoverssm_forces_eager_commit_on_prefill_tail_decode() -> None:
    """Layer 1 device-side safety: when a 1-token prompt tail runs as spec-decode
    (`prefill_runs_as_decode_np=True`, e.g. `pad_spec_decode` at 8192 inside a
    2304-token Mamba block), `DeferredRecoverSSM` must mark the row `eager` so
    `S(8192)` is committed immediately before next-step partial-tail CoW."""
    from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
    from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.context import (
        KDADeferredCommitContext,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.state import (
        DeferredRecoverSSMState,
        _build_deferred,
        install_model_state,
    )
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

    builder = KimiK3KDAMetadataBuilder.__new__(KimiK3KDAMetadataBuilder)
    builder.use_recoverssm = True
    builder.num_spec = 2
    builder.recoverssm_context = None
    builder.device = torch.device("cpu")
    builder.kv_cache_spec = MambaSpec(
        block_size=2304,
        shapes=((4, 16), (2, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
    )
    builder.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
    )

    class _Group:
        metadata_builders = [builder]

        def get_metadata_builder(self, ubatch_idx: int = 0):
            return builder

    def _fake_init(self, vllm_config, model, encoder_cache, device):
        self.max_num_reqs = 8
        self.device = device
        self.recoverssm = RecoverSSMState()

    with (
        patch.object(MambaHybridModelState, "__init__", _fake_init),
        patch.object(MambaHybridModelState, "prepare_attn", lambda self, *a, **k: {}),
    ):
        from vllm.models.kimi_k3.nvidia.model_state import KimiK3ModelState

        state = KimiK3ModelState(
            None,
            SimpleNamespace(specialized_decode_config=None),
            None,
            torch.device("cpu"),
        )
        install_model_state(state)
        assert isinstance(state.recoverssm, DeferredRecoverSSMState)

        idx_mapping = torch.tensor([0, 1], dtype=torch.int32)
        prefill_tail_mask = np.array([False, True], dtype=np.bool_)
        input_batch = SimpleNamespace(
            idx_mapping=idx_mapping,
            prefill_runs_as_decode_np=prefill_tail_mask,
        )
        state.prepare_attn(input_batch, None, (), None, [[_Group()]], None)

    # Row 0: steady decode at 7500 (far from 2304 boundary) -> eager=0.
    # Row 1: 1-token prompt tail padded to q=3 at 8194 (8191..8194, far from
    # 2304 boundaries 6912 and 9216, but hits 8192 hash boundary!) -> eager=1.
    qsl = torch.tensor([0, 3, 6], dtype=torch.int32)
    seq_lens = torch.tensor([7500, 8194], dtype=torch.int32)
    m = CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=seq_lens,
        num_reqs=2,
        num_actual_tokens=6,
        max_query_len=3,
        max_seq_len=8194,
        block_table_tensor=torch.zeros((2, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((6,), dtype=torch.int64),
        is_prefilling=torch.tensor([False, False], dtype=torch.bool),
        seq_lens_cpu_upper_bound=seq_lens,
    )
    fake_ctx = KDADeferredCommitContext.__new__(KDADeferredCommitContext)
    deferred = _build_deferred(
        builder,
        m,
        fake_ctx,
        num_spec_decodes=2,
        spec_request_indices=None,
        num_decode_draft_tokens_cpu=torch.tensor([2, 2], dtype=torch.int32),
        state_indices=torch.tensor([10, 11], dtype=torch.int32),
    )
    assert deferred.eager is not None
    assert deferred.eager.tolist() == [0, 1]
