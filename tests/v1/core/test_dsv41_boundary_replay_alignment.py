# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for DSv4.1 boundary-skip CUDA graph / replay budget
alignment (0rz/vllm#409):
1. L20..39 decoder subgraph capture cap aligns with replay budget so 768-token
   steps stay in PIECEWISE CUDA graphs instead of falling back to eager past 736.
2. Redundant `dsv41_max_replay_tokens_per_step >= target - 1` is normalized
   instead of acting as a silent no-op or bloating capture sizes.
3. `boundary_decode_request_sizes` preserves tuned 22-tier D-side request
   buckets instead of dropping them to the coarse encoder token grid.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from vllm.config import CompilationConfig, CUDAGraphMode, KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import resolve_dsv41_boundary_subgraph_plan
from vllm.models.deepseek_v41.nvidia.boundary_skip_cudagraph import (
    BoundarySubgraphCudaGraphManager,
    boundary_decode_request_sizes,
)
from vllm.platforms import current_platform
from vllm.utils.b12x import b12x_plan_capacity
from vllm.v1.worker.gpu import cudagraph_utils as cg_utils

pytestmark = pytest.mark.cpu_test

_PRO6000_22_TIER_BUCKETS = [
    1,
    2,
    4,
    8,
    12,
    15,
    19,
    22,
    25,
    28,
    31,
    35,
    39,
    44,
    49,
    54,
    59,
    64,
    70,
    78,
    86,
    96,
]

_PRO6000_ALT_22_TIER_BUCKETS = [
    1,
    2,
    3,
    5,
    8,
    10,
    12,
    13,
    15,
    18,
    22,
    24,
    26,
    28,
    30,
    34,
    38,
    46,
    55,
    64,
    80,
    96,
]


def _make_dsv41_decode_vllm_config(
    *,
    max_num_seqs: int = 96,
    num_spec: int = 4,
    max_num_batched_tokens: int = 1024,
    decode_req_sizes: list[int] | None = None,
    extra_config: dict[str, Any] | None = None,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
) -> VllmConfig:
    comp = CompilationConfig(cudagraph_mode=cudagraph_mode)
    comp.decode_cudagraph_capture_request_sizes = decode_req_sizes
    comp.use_breakable_cudagraph = True
    return cast(
        VllmConfig,
        SimpleNamespace(
            uses_dsv41_encoder_only_handoff=True,
            is_dsv41_encoder_only_prefill=False,
            num_scheduled_spec_tokens=num_spec,
            compilation_config=comp,
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                max_num_scheduled_tokens=None,
            ),
            model_config=SimpleNamespace(
                max_model_len=4096,
                enforce_eager=False,
                rswa_window=None,
                use_mla=True,
                hf_text_config=SimpleNamespace(sliding_window=128),
                hf_config=SimpleNamespace(sliding_window=128),
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                data_parallel_rank=0,
            ),
            kv_transfer_config=KVTransferConfig(
                kv_connector="NixlConnector",
                kv_role="kv_consumer",
                dsv41_encoder_only_prefill=True,
                kv_connector_extra_config=dict(extra_config or {}),
            ),
            lora_config=None,
        ),
    )


def test_boundary_decoder_cg_covers_768_cliff_and_b12x_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PRO 6000 Decode (`96 * 5 = 480` decode + `2 * 128 = 736` baseline) with
    `target=768` (including `adapt1024` `max=1024, target=768, min=128`) must:
    - capture 768 in `BoundarySubgraphCudaGraphManager` so `dispatch(768)`
      replays PIECEWISE instead of falling back to eager `NONE`,
    - expose 768 to `b12x_plan_capacity`, and
    - keep `D + step_budget(D) <= max(decoder_sizes)` for every `0 <= D <= 480`.
    """
    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: "stub-pool")
    monkeypatch.setattr(
        cg_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    cfg = _make_dsv41_decode_vllm_config(
        max_num_seqs=96,
        num_spec=4,
        max_num_batched_tokens=1024,
        extra_config={
            "dsv41_max_replay_tokens_per_step": 1024,
            "dsv41_replay_target_total_tokens": 768,
            "dsv41_min_replay_tokens_per_step": 128,
        },
    )
    plan = resolve_dsv41_boundary_subgraph_plan(cfg)
    assert plan.max_decode_tokens == 480
    assert plan.max_decoder_tokens == 768
    assert 768 in plan.decoder_sizes
    assert plan.replay_budget is not None
    assert plan.replay_budget.max_tokens_per_step is None

    # b12x load-time regime planning sees the exact same 768 bucket.
    capacity, exact_m = b12x_plan_capacity(cfg)
    assert capacity == 1024
    assert 768 in exact_m

    class _Owner:
        pass

    dec_mgr = BoundarySubgraphCudaGraphManager(
        cfg,
        torch.device("cpu"),
        _Owner(),
        lambda x: (x,),
        plan.decoder_sizes,
        [((), torch.int32, 0)],
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        label="test-decoder-768",
    )
    dec_mgr._graphs_captured = True

    # 736 and 768 both dispatch to PIECEWISE CUDA graphs (no eager cliff at 768).
    for num_tokens in (512, 736, 768):
        desc = dec_mgr.dispatch(16, num_tokens, None, 0)
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE
        assert desc.num_tokens == 768 if num_tokens >= 736 else desc.num_tokens >= 512

    # Every step allowed by the aligned replay budget dispatches to PIECEWISE.
    for decode_tokens in (0, 1, 16, 64, 240, 480):
        replay = plan.replay_budget.step_budget(decode_tokens)
        assert replay is not None
        total = decode_tokens + replay
        assert total <= plan.max_decoder_tokens
        desc = dec_mgr.dispatch(max(1, decode_tokens), total, None, 0)
        assert desc.cg_mode == CUDAGraphMode.PIECEWISE


@pytest.mark.parametrize(
    "tuned_buckets,probe_reqs,expected_bucket",
    [
        (_PRO6000_22_TIER_BUCKETS, 65, 70),
        (_PRO6000_22_TIER_BUCKETS, 35, 35),
        (_PRO6000_ALT_22_TIER_BUCKETS, 35, 38),
        (_PRO6000_ALT_22_TIER_BUCKETS, 47, 55),
    ],
)
def test_boundary_decode_request_sizes_preserves_22_tier_d_buckets(
    monkeypatch: pytest.MonkeyPatch,
    tuned_buckets: list[int],
    probe_reqs: int,
    expected_bucket: int,
) -> None:
    """`boundary_decode_request_sizes` and `BoundarySubgraphCudaGraphManager`
    in `FULL_AND_PIECEWISE` mode must preserve all 22 tuned D-side request
    buckets instead of replacing them with the 12-entry encoder token grid."""
    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: "stub-pool")
    monkeypatch.setattr(
        cg_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    cfg = _make_dsv41_decode_vllm_config(
        max_num_seqs=96,
        num_spec=4,
        max_num_batched_tokens=1024,
        decode_req_sizes=list(tuned_buckets),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
    )
    plan = resolve_dsv41_boundary_subgraph_plan(cfg)
    req_sizes = boundary_decode_request_sizes(cfg, plan.encoder_sizes)
    assert req_sizes == tuned_buckets
    assert len(req_sizes) == 22

    class _Owner:
        pass

    enc_mgr = BoundarySubgraphCudaGraphManager(
        cfg,
        torch.device("cpu"),
        _Owner(),
        lambda ids: (ids.float(),),
        plan.encoder_sizes,
        [((), torch.int32, 0)],
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens={3: 96},
        decode_request_sizes=req_sizes,
        label="test-enc-22-tier",
    )
    enc_mgr._graphs_captured = True

    desc = enc_mgr.dispatch(probe_reqs, probe_reqs * 3, 3, 0, max_query_len=3)
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.num_reqs == expected_bucket
    assert desc.num_tokens == expected_bucket * 3

    # Fallback when decode_cudagraph_capture_request_sizes is None.
    cfg_none = _make_dsv41_decode_vllm_config(
        max_num_seqs=96,
        num_spec=4,
        max_num_batched_tokens=1024,
        decode_req_sizes=None,
    )
    assert boundary_decode_request_sizes(cfg_none, plan.encoder_sizes) == [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        48,
        64,
        80,
        96,
    ]


def test_scheduler_768_mixed_and_idle_burst_stay_within_decoder_cg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end `Scheduler` + `BoundarySubgraphCudaGraphManager` test with
    `max=1024, target=768, min=128` (`max_num_batched_tokens=1024`):
    1. Redundant `max=1024 >= 767` is cleared to None on `sched.replay_budget`.
    2. Idle burst (`8 * 128 = 1024` tokens, `D=0`) is capped at `768` so L20..39
       replays a PIECEWISE CUDA graph instead of overflowing to 1024 eager.
    3. Mixed step (`D=16` decodes + `7 * 128 = 896` replay demand) schedules
       exact `16 + 752 = 768` total tokens and dispatches PIECEWISE (not eager).
    """
    from tests.models.test_deepseek_v41_encoder_only_phase2b import (
        _FakeBoundaryConnector,
        _make_dsv41_scheduler,
        _make_req,
    )

    monkeypatch.setattr(current_platform, "get_global_graph_pool", lambda: "stub-pool")
    monkeypatch.setattr(
        cg_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    conn = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched = _make_dsv41_scheduler(
        connector=conn,
        max_num_seqs=96,
        max_num_batched_tokens=1024,
        max_num_inflight_kv_loads=16,
        max_replay_tokens_per_step=1024,
        replay_target_total_tokens=768,
        min_replay_tokens_per_step=128,
    )
    assert sched.replay_budget is not None
    assert sched.replay_budget.max_tokens_per_step is None
    assert sched.replay_budget.target_total_tokens == 768
    assert sched.replay_budget.max_step_tokens == 768

    plan = resolve_dsv41_boundary_subgraph_plan(sched.vllm_config)
    assert plan.max_decoder_tokens == 768
    assert 768 in plan.decoder_sizes

    class _Owner:
        pass

    dec_mgr = BoundarySubgraphCudaGraphManager(
        _make_dsv41_decode_vllm_config(
            max_num_seqs=96,
            num_spec=0,
            max_num_batched_tokens=1024,
            extra_config={
                "dsv41_max_replay_tokens_per_step": 1024,
                "dsv41_replay_target_total_tokens": 768,
                "dsv41_min_replay_tokens_per_step": 128,
            },
        ),
        torch.device("cpu"),
        _Owner(),
        lambda x: (x,),
        plan.decoder_sizes,
        [((), torch.int32, 0)],
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        label="test-sched-decoder-768",
    )
    dec_mgr._graphs_captured = True

    # 1. Idle burst of 8 * 128 = 1024 replay tokens caps at 768 (on CUDA graph).
    idle_reqs = [_make_req(f"idle_{i}", 512) for i in range(8)]
    for req in idle_reqs:
        sched.add_request(req)
    sched.schedule()
    sched.finished_recving_kv_req_ids.update(r.request_id for r in idle_reqs)

    out_idle = sched.schedule()
    assert out_idle.total_num_scheduled_tokens == 768
    assert (
        dec_mgr.dispatch(
            len(out_idle.num_scheduled_tokens),
            out_idle.total_num_scheduled_tokens,
            None,
            0,
        ).cg_mode
        == CUDAGraphMode.PIECEWISE
    )

    # 2. Fresh scheduler with 16 running decodes + 7 * 128 = 896 replay demand:
    #    mixed step hits 16 + 752 = 768 and stays on PIECEWISE CUDA graph.
    conn2 = _FakeBoundaryConnector(loaded_groups=(0, 1, 3), async_load=True)
    sched2 = _make_dsv41_scheduler(
        connector=conn2,
        max_num_seqs=96,
        max_num_batched_tokens=1024,
        max_num_inflight_kv_loads=16,
        max_replay_tokens_per_step=1024,
        replay_target_total_tokens=768,
        min_replay_tokens_per_step=128,
    )
    for i in range(16):
        d_req = _make_req(f"dec_{i}", 16)
        conn2.per_req_matched[d_req.request_id] = 0
        sched2.add_request(d_req)
    sched2.schedule()
    for r in sched2.running:
        r.append_output_token_ids(1)
        r.num_in_flight_tokens = 0

    mixed_reps = [_make_req(f"mrep_{i}", 512) for i in range(7)]
    for req in mixed_reps:
        sched2.add_request(req)
    sched2.schedule()
    for r in sched2.running:
        if not r.is_prefill_chunk:
            r.append_output_token_ids(1)
        r.num_in_flight_tokens = 0
    sched2.finished_recving_kv_req_ids.update(r.request_id for r in mixed_reps)

    out_mix = sched2.schedule()
    dec_toks = sum(
        toks
        for rid, toks in out_mix.num_scheduled_tokens.items()
        if rid.startswith("dec_")
    )
    rep_toks = sum(
        toks
        for rid, toks in out_mix.num_scheduled_tokens.items()
        if rid.startswith("mrep_")
    )
    assert dec_toks == 16
    assert rep_toks == 752
    assert out_mix.total_num_scheduled_tokens == 768
    desc_mix = dec_mgr.dispatch(
        len(out_mix.num_scheduled_tokens),
        out_mix.total_num_scheduled_tokens,
        None,
        0,
    )
    assert desc_mix.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc_mix.num_tokens == 768
