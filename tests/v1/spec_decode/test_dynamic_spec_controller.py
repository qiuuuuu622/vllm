# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DynamicSpeculationController, config validation,
CUDA Graph query-length resolution, Scheduler wiring, and draft early exit."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.core.utils import create_requests, full_layer, new_kv_cache_group
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.observability import ObservabilityConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.spec_decode.dynamic.controller import DynamicSpeculationController
from vllm.v1.spec_decode.dynamic.early_exit import (
    compute_draft_max_probs,
    compute_draft_top1_margin,
    should_early_exit_draft_step,
)
from vllm.v1.spec_decode.dynamic.utils import (
    build_candidate_depths,
    get_dynamic_sd_candidate_depths,
    get_dynamic_sd_cudagraph_query_lens,
    validate_and_normalize_batch_thresholds,
)
from vllm.v1.worker.gpu import cudagraph_utils as gpu_cudagraph_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)

pytestmark = pytest.mark.cpu_test


def _make_ngram_spec_config(**kwargs) -> SpeculativeConfig:
    defaults = {
        "method": "ngram",
        "num_speculative_tokens": 5,
        "prompt_lookup_max": 4,
    }
    defaults.update(kwargs)
    return SpeculativeConfig(**defaults)


def _make_offline_scheduler(
    speculative_config: SpeculativeConfig,
    *,
    max_num_seqs: int = 128,
    max_num_batched_tokens: int = 8192,
    block_size: int = 16,
    num_gpu_blocks: int = 4096,
) -> Scheduler:
    """Build a real V1 Scheduler on CPU with zero network/model downloads."""
    scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    cache_config = CacheConfig(block_size=block_size, enable_prefix_caching=False)
    cache_config.num_gpu_blocks = num_gpu_blocks
    parallel_config = ParallelConfig()
    observability_config = ObservabilityConfig()
    model_config = SimpleNamespace(
        max_model_len=2048,
        uses_mrope=False,
        is_encoder_decoder=False,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
    )
    vllm_config = SimpleNamespace(
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        lora_config=None,
        model_config=model_config,
        kv_events_config=None,
        ec_events_config=None,
        parallel_config=parallel_config,
        observability_config=observability_config,
        profiler_config=SimpleNamespace(profiler=None),
        watermark_config=None,
        is_mm_encoder_only=False,
        kv_transfer_config=None,
        ec_transfer_config=None,
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        aux_output_config=SimpleNamespace(enabled=False),
        runner_speculative_config=speculative_config,
        speculative_config=speculative_config,
        num_scheduled_spec_tokens=speculative_config.num_speculative_tokens,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
        max_in_flight_tokens=0,
        max_concurrent_batches=1,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer.0"],
                full_layer(
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float16,
                    )
                ),
            )
        ],
    )
    structured_output_manager = SimpleNamespace(
        grammar_init=lambda req: None,
        trim_spec_tokens=lambda req, ids: ids,
        accept_tokens=lambda req, ids: True,
        should_advance=lambda req: False,
    )
    return Scheduler(
        vllm_config=vllm_config,  # type: ignore[arg-type]
        kv_cache_config=kv_cache_config,
        structured_output_manager=structured_output_manager,  # type: ignore[arg-type]
        block_size=block_size,
        collect_stats=False,
    )


def _make_requests(prefix: str, count: int, num_prompt_tokens: int = 8):
    return create_requests(
        num_requests=count,
        num_tokens=num_prompt_tokens,
        max_tokens=256,
        req_ids=[f"{prefix}{i}" for i in range(count)],
    )


# ---------------------------------------------------------------------------
# DynamicSpeculationController tests
# ---------------------------------------------------------------------------


def test_controller_expands_on_high_acceptance_low_batch():
    ctrl = DynamicSpeculationController(
        max_k=6,
        min_k=2,
        ema_alpha=0.35,
        cooldown_steps=3,
        hysteresis=0.05,
        initial_k=3,
    )
    depths = []
    for _ in range(15):
        ctrl.observe_acceptance(num_accepted=6, num_drafted=6)
        depths.append(ctrl.select_num_spec_tokens(active_batch_size=4))

    assert depths[-1] == 6
    assert all(2 <= k <= 6 for k in depths)
    assert all(k in ctrl.candidate_depths for k in depths)


def test_controller_shrinks_on_low_acceptance():
    ctrl = DynamicSpeculationController(
        max_k=6,
        min_k=2,
        ema_alpha=0.35,
        cooldown_steps=3,
        hysteresis=0.05,
        initial_k=5,
    )
    depths = []
    for _ in range(15):
        ctrl.observe_acceptance(num_accepted=0, num_drafted=5)
        depths.append(ctrl.select_num_spec_tokens(active_batch_size=4))

    assert depths[-1] == 2
    assert all(2 <= k <= 6 for k in depths)


def test_controller_shrinks_on_high_batch_even_at_high_acceptance():
    ctrl = DynamicSpeculationController(
        max_k=6,
        min_k=2,
        batch_thresholds=[(32, 5), (64, 4), (128, 2)],
        ema_alpha=0.4,
        cooldown_steps=2,
        hysteresis=0.04,
        initial_k=6,
        initial_acceptance_rate=0.95,
    )
    for _ in range(4):
        ctrl.observe_acceptance(6, 6)
        assert ctrl.select_num_spec_tokens(active_batch_size=8) == 6

    # High concurrency caps K immediately without violating CUDA graph bounds.
    assert ctrl.select_num_spec_tokens(active_batch_size=32) == 5
    assert ctrl.select_num_spec_tokens(active_batch_size=64) == 4
    assert ctrl.select_num_spec_tokens(active_batch_size=128) == 2

    # Dropping back to low concurrency recovers smoothly after cooldown.
    k_step1 = ctrl.select_num_spec_tokens(active_batch_size=8)
    assert k_step1 == 2  # held during cooldown
    k_step2 = ctrl.select_num_spec_tokens(active_batch_size=8)
    assert k_step2 == 6


def test_controller_hysteresis_and_cooldown_prevent_single_step_oscillation():
    # Boundary-straddling acceptance noise stays inside the hysteresis deadband.
    ctrl = DynamicSpeculationController(
        max_k=6,
        min_k=2,
        ema_alpha=0.2,
        cooldown_steps=1,
        hysteresis=0.06,
        initial_k=4,
        initial_acceptance_rate=0.60,
    )
    changes = 0
    prev = ctrl.current_k
    for step in range(20):
        accepted = 4 if step % 2 == 0 else 2
        ctrl.observe_acceptance(accepted, 5)
        k = ctrl.select_num_spec_tokens(active_batch_size=8)
        if k != prev:
            changes += 1
            prev = k
    assert changes == 0

    # Cooldown prevents immediate step-to-step flips even on abrupt regime shifts.
    ctrl_cd = DynamicSpeculationController(
        max_k=6,
        min_k=2,
        ema_alpha=1.0,
        cooldown_steps=4,
        hysteresis=0.02,
        initial_k=4,
        initial_acceptance_rate=0.50,
    )
    ctrl_cd.observe_acceptance(6, 6)
    seq_up = [ctrl_cd.select_num_spec_tokens(active_batch_size=8) for _ in range(4)]
    assert seq_up == [4, 4, 4, 6]
    # Single bad step immediately after expanding does not flip K back down.
    ctrl_cd.observe_acceptance(0, 6)
    assert ctrl_cd.select_num_spec_tokens(active_batch_size=8) == 6
    assert ctrl_cd.select_num_spec_tokens(active_batch_size=8) == 6

    # Batch-boundary oscillation (31 <-> 32) clamps once and does not thrash.
    ctrl2 = DynamicSpeculationController(
        max_k=6,
        min_k=2,
        batch_thresholds=[(32, 5)],
        cooldown_steps=4,
        initial_k=6,
        initial_acceptance_rate=0.95,
    )
    seq = [ctrl2.select_num_spec_tokens(32 if i % 2 == 0 else 31) for i in range(6)]
    assert seq[:4] == [5, 5, 5, 5]


def test_controller_bounds_and_discrete_buckets():
    # Single-value degenerate range.
    ctrl_fixed = DynamicSpeculationController(max_k=3, min_k=3)
    for bs in (1, 16, 64, 256):
        ctrl_fixed.observe_acceptance(0, 3)
        assert ctrl_fixed.select_num_spec_tokens(bs) == 3

    # Large span compresses to bounded discrete CUDA-Graph-friendly buckets.
    depths = build_candidate_depths(min_k=1, max_k=16)
    assert len(depths) <= 6
    assert depths[0] == 1
    assert depths[-1] == 16
    assert list(depths) == sorted(set(depths))


def test_validate_batch_thresholds_errors_and_normalization():
    normalized = validate_and_normalize_batch_thresholds(
        [(64, 3), (16, 5), (128, 4)], min_k=2, max_k=4
    )
    # Sorted by batch size, clamped to [min_k, max_k], monotonically non-increasing.
    assert normalized == ((16, 4), (64, 3), (128, 3))

    with pytest.raises(ValueError, match="non-empty"):
        validate_and_normalize_batch_thresholds([])
    with pytest.raises(ValueError, match="pair"):
        validate_and_normalize_batch_thresholds([(16, 3, 2)])
    with pytest.raises(ValueError, match="Invalid or duplicate"):
        validate_and_normalize_batch_thresholds([(16, 3), (16, 2)])
    with pytest.raises(ValueError, match="Invalid or duplicate"):
        validate_and_normalize_batch_thresholds([(0, 3)])
    with pytest.raises(ValueError, match="must be ints"):
        validate_and_normalize_batch_thresholds([(True, 3)])


# ---------------------------------------------------------------------------
# SpeculativeConfig validation tests
# ---------------------------------------------------------------------------


def test_speculative_config_default_disabled_preserves_behavior():
    cfg = _make_ngram_spec_config(num_speculative_tokens=4)
    assert cfg.dynamic_speculative_tokens is False
    assert cfg.min_speculative_tokens == 1
    assert cfg.draft_confidence_threshold is None
    assert cfg.uses_dynamic_speculative_decoding() is False

    # Synthetic fixed-acceptance mode remains untouched when dynamic is off.
    syn_cfg = _make_ngram_spec_config(
        num_speculative_tokens=4,
        rejection_sample_method="synthetic",
        synthetic_acceptance_length=3.0,
    )
    assert syn_cfg.dynamic_speculative_tokens is False
    assert syn_cfg.uses_dynamic_speculative_decoding() is False
    assert syn_cfg.synthetic_acceptance_rates == [1.0, 1.0, 0.0, 0.0]


def test_speculative_config_validation_rejects_invalid_dynamic_args():
    with pytest.raises(ValueError, match="min_speculative_tokens"):
        _make_ngram_spec_config(
            num_speculative_tokens=3,
            dynamic_speculative_tokens=True,
            min_speculative_tokens=4,
        )

    with pytest.raises(ValueError, match="at most one"):
        _make_ngram_spec_config(
            num_speculative_tokens=4,
            dynamic_speculative_tokens=True,
            num_speculative_tokens_per_batch_size=[(1, 32, 4)],
            dynamic_spec_batch_thresholds=[(32, 2)],
        )

    with pytest.raises(ValueError, match="use_local_argmax_reduction"):
        _make_ngram_spec_config(
            num_speculative_tokens=4,
            draft_confidence_threshold=0.3,
            use_local_argmax_reduction=True,
        )

    with pytest.raises(ValueError):
        _make_ngram_spec_config(num_speculative_tokens=4, dynamic_spec_ema_alpha=0.0)

    with pytest.raises(ValueError):
        _make_ngram_spec_config(
            num_speculative_tokens=4, draft_confidence_threshold=1.0
        )


def test_speculative_config_dynamic_enabled_and_compile_factors():
    base = _make_ngram_spec_config(num_speculative_tokens=6)
    dyn = _make_ngram_spec_config(
        num_speculative_tokens=6,
        dynamic_speculative_tokens=True,
        min_speculative_tokens=2,
        dynamic_spec_batch_thresholds=[(32, 5), (64, 4), (128, 2)],
        dynamic_spec_ema_alpha=0.25,
        dynamic_spec_cooldown_steps=3,
        dynamic_spec_hysteresis=0.06,
        draft_confidence_threshold=0.35,
    )
    assert dyn.uses_dynamic_speculative_decoding() is True
    assert dyn.dynamic_spec_batch_thresholds == [(32, 5), (64, 4), (128, 2)]
    assert base.compile_factors() == dyn.compile_factors()


# ---------------------------------------------------------------------------
# CUDA Graph query-length & dispatch integration tests
# ---------------------------------------------------------------------------


def test_cudagraph_query_lens_cover_all_controller_outputs(monkeypatch):
    spec_cfg = _make_ngram_spec_config(
        num_speculative_tokens=6,
        dynamic_speculative_tokens=True,
        min_speculative_tokens=2,
        dynamic_spec_batch_thresholds=[(16, 5), (32, 4), (64, 2)],
    )
    max_batch_size = 64
    query_lens = get_dynamic_sd_cudagraph_query_lens(
        spec_cfg,
        max_batch_size=max_batch_size,
        max_k=6,
        num_new_sampled_tokens=1,
    )
    assert query_lens == {3: 64, 4: 63, 5: 63, 6: 31, 7: 15}
    assert get_dynamic_sd_candidate_depths(
        spec_cfg, max_batch_size=max_batch_size, max_k=6
    ) == [2, 3, 4, 5, 6]

    # Verify CudaGraphManager dispatches FULL graphs for every reachable (bs, k).
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: None,
    )
    max_capture_tokens = max_batch_size * 7
    compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        cudagraph_capture_sizes=list(range(1, max_capture_tokens + 1)),
    )
    compilation_config.max_cudagraph_capture_size = max_capture_tokens
    compilation_config.post_init_cudagraph_sizes()

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.model_config.max_model_len = 2048
    vllm_config.scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_batch_size,
        max_num_batched_tokens=max_capture_tokens,
    )
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.cache_config = SimpleNamespace(use_kda_recoverssm=False)
    vllm_config.num_speculative_tokens = 6
    vllm_config.speculative_config = spec_cfg
    vllm_config.uniform_decode_query_len = 7

    resolved_q_lens = VllmConfig.get_decode_cudagraph_query_lens(vllm_config, 7)
    assert resolved_q_lens == query_lens
    VllmConfig._split_cudagraph_capture_sizes(
        vllm_config, legacy_sizes=True, target_query_lens=resolved_q_lens
    )
    compilation_config.post_init_cudagraph_sizes()

    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=resolved_q_lens,
    )
    manager._graphs_captured = True

    ctrl = DynamicSpeculationController.from_speculative_config(
        spec_cfg, max_batch_size=max_batch_size
    )
    for bs in (1, 15, 16, 31, 32, 63, 64):
        cap = ctrl.batch_cap(bs)
        for k in ctrl.candidate_depths:
            if k <= cap:
                qlen = k + 1
                desc = manager.dispatch(
                    num_reqs=bs,
                    num_tokens=bs * qlen,
                    uniform_token_count=qlen,
                    num_active_loras=0,
                )
                assert desc.cg_mode == CUDAGraphMode.FULL
                assert desc.uniform_token_count == qlen


# ---------------------------------------------------------------------------
# Scheduler integration tests (offline CPU)
# ---------------------------------------------------------------------------


def test_scheduler_dynamic_spec_controller_adapts_to_batch_and_acceptance():
    spec_cfg = _make_ngram_spec_config(
        num_speculative_tokens=6,
        dynamic_speculative_tokens=True,
        min_speculative_tokens=2,
        dynamic_spec_batch_thresholds=[(8, 4), (16, 2)],
        dynamic_spec_ema_alpha=0.5,
        dynamic_spec_cooldown_steps=2,
        dynamic_spec_hysteresis=0.05,
    )
    scheduler = _make_offline_scheduler(spec_cfg, max_num_seqs=32)
    assert scheduler.dynamic_spec_controller is not None

    # Add 2 requests -> low batch size; feed high acceptance to expand K to 6.
    reqs = _make_requests("r", 2)
    for req in reqs:
        scheduler.add_request(req)

    # First step prefills the 2 prompts.
    out = scheduler.schedule()
    assert len(out.num_scheduled_tokens) == 2
    runner_out = ModelRunnerOutput(
        req_ids=list(out.num_scheduled_tokens.keys()),
        sampled_token_ids=[[42] for _ in out.num_scheduled_tokens],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    scheduler.update_from_output(out, runner_out)

    # Drive repeated full-acceptance decode steps at low concurrency.
    last_k = out.num_spec_tokens_to_schedule
    for _ in range(8):
        for req in reqs:
            req.spec_token_ids = [10] * last_k
        out = scheduler.schedule()
        last_k = out.num_spec_tokens_to_schedule
        req_ids = list(out.num_scheduled_tokens.keys())
        num_sched_spec = len(out.scheduled_spec_decode_tokens[req_ids[0]])
        runner_out = ModelRunnerOutput(
            req_ids=req_ids,
            # 1 bonus + all scheduled spec tokens accepted.
            sampled_token_ids=[[11] * (1 + num_sched_spec) for _ in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        scheduler.update_from_output(out, runner_out)
    assert last_k == 6

    # Drive repeated zero-acceptance decode steps -> shrinks back toward min_k=2.
    for _ in range(8):
        for req in reqs:
            req.spec_token_ids = [10] * last_k
        out = scheduler.schedule()
        last_k = out.num_spec_tokens_to_schedule
        req_ids = list(out.num_scheduled_tokens.keys())
        runner_out = ModelRunnerOutput(
            req_ids=req_ids,
            # Only the 1 bonus token (0 accepted draft tokens).
            sampled_token_ids=[[11] for _ in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        scheduler.update_from_output(out, runner_out)
    assert last_k == 2

    # Re-expand to 6, then spike concurrency to 16 -> immediately caps K to 2.
    for _ in range(8):
        for req in reqs:
            req.spec_token_ids = [10] * last_k
        out = scheduler.schedule()
        last_k = out.num_spec_tokens_to_schedule
        req_ids = list(out.num_scheduled_tokens.keys())
        num_sched_spec = len(out.scheduled_spec_decode_tokens[req_ids[0]])
        runner_out = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[11] * (1 + num_sched_spec) for _ in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        scheduler.update_from_output(out, runner_out)
    assert last_k == 6

    for req in _make_requests("extra", 14):
        scheduler.add_request(req)
    out_high = scheduler.schedule()
    assert len(out_high.num_scheduled_tokens) == 16
    assert out_high.num_spec_tokens_to_schedule == 2


def test_scheduler_disabled_dynamic_spec_preserves_static_k():
    spec_cfg = _make_ngram_spec_config(
        num_speculative_tokens=5,
        dynamic_speculative_tokens=False,
        rejection_sample_method="synthetic",
        synthetic_acceptance_length=3.5,
    )
    scheduler = _make_offline_scheduler(spec_cfg, max_num_seqs=32)
    assert scheduler.dynamic_spec_controller is None
    assert scheduler.dynamic_sd_lookup is None

    for req in _make_requests("s", 16):
        scheduler.add_request(req)
    out = scheduler.schedule()
    assert out.num_spec_tokens_to_schedule == 5


# ---------------------------------------------------------------------------
# Draft confidence early-exit tests
# ---------------------------------------------------------------------------


def test_draft_confidence_metrics_and_early_exit_decision():
    # Peaked logits -> high max prob & high top1-top2 margin.
    peaked = torch.tensor([[10.0, 0.0, 0.0, 0.0], [8.0, 0.0, 0.0, 0.0]])
    probs = compute_draft_max_probs(peaked)
    expected = torch.softmax(peaked, dim=-1).amax(dim=-1)
    assert torch.allclose(probs, expected, atol=1e-5)
    assert probs.min().item() > 0.99
    assert compute_draft_top1_margin(peaked).min().item() > 0.99

    # Flat logits -> low confidence (0.25) and zero margin.
    flat = torch.zeros((2, 4))
    flat_probs = compute_draft_max_probs(flat)
    assert torch.allclose(flat_probs, torch.full((2,), 0.25), atol=1e-6)
    assert torch.allclose(compute_draft_top1_margin(flat), torch.zeros(2), atol=1e-6)

    # NaN row safely maps to 0.0 confidence.
    with_nan = torch.tensor([[float("nan"), 1.0, 0.0], [10.0, 0.0, 0.0]])
    nan_probs = compute_draft_max_probs(with_nan)
    assert nan_probs[0].item() == 0.0
    assert nan_probs[1].item() > 0.99

    # Early-exit respects min_steps and reduce mode.
    mixed = torch.tensor([0.2, 0.8])  # mean=0.5, max=0.8
    assert not should_early_exit_draft_step(
        mixed, threshold=0.6, completed_steps=1, min_steps=2
    )
    assert should_early_exit_draft_step(
        mixed, threshold=0.6, completed_steps=2, min_steps=2, reduce="mean"
    )
    assert not should_early_exit_draft_step(
        mixed, threshold=0.6, completed_steps=2, min_steps=2, reduce="max"
    )


def test_autoregressive_multi_step_decode_early_exits_at_expected_step():
    """Verify AutoRegressiveSpeculator._multi_step_decode halts drafting as soon
    as step confidence falls below threshold and masks remaining slots to -1."""

    class _DummyARSpeculator(AutoRegressiveSpeculator):
        def __init__(self, step_confidences: dict[int, float], threshold: float):
            self.max_num_reqs = 4
            self.num_speculative_steps = 5
            self.min_speculative_steps = 1
            self.draft_confidence_threshold = threshold
            self.step_draft_confidence = torch.ones(4, dtype=torch.float32)
            self.current_draft_step = torch.tensor(0, dtype=torch.int64)
            self.draft_tokens = torch.full((4, 5), 99, dtype=torch.int64)
            self.draft_tokens[:, 0] = 100
            self.idx_mapping = torch.arange(4, dtype=torch.int64)
            self.input_buffers = SimpleNamespace(
                positions=torch.zeros(4, dtype=torch.int64),
                query_start_loc=torch.arange(5, dtype=torch.int32),
            )
            self.last_num_proposed_tokens = 5
            self.executed_steps: list[int] = []
            self._step_confidences = step_confidences

        def _prefill(self, *args, **kwargs):
            pass

        def _prepare_decode_inputs(self, *args, **kwargs):
            pass

        def load_draft_model(self, *args, **kwargs):
            raise NotImplementedError

        def propose(self, *args, **kwargs):
            raise NotImplementedError

        def _decode(
            self,
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            num_speculative_steps,
        ):
            step = int(self.current_draft_step.item())
            self.executed_steps.append(step)
            self.draft_tokens[:num_reqs, step] = 100 + step
            assert self.step_draft_confidence is not None
            self.step_draft_confidence[:num_reqs].fill_(self._step_confidences[step])

    # Steps: 0 (prefill) done, step 1 confident (0.90), step 2 drops below 0.50 ->
    # must stop after step 2 (3 tokens total: steps 0, 1, 2) and skip steps 3, 4.
    spec = _DummyARSpeculator(
        step_confidences={1: 0.90, 2: 0.25, 3: 0.95, 4: 0.95},
        threshold=0.50,
    )
    batch_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=2, num_reqs=2
    )
    spec._multi_step_decode(
        num_reqs=2,
        skip_attn=True,
        batch_desc=batch_desc,
        num_tokens_across_dp=None,
        seq_lens_cpu_upper_bound=torch.tensor([16, 16], dtype=torch.int32),
        num_speculative_steps=5,
        allow_early_exit=True,
    )

    assert spec.executed_steps == [1, 2]
    assert spec.last_num_proposed_tokens == 3
    assert spec.draft_tokens[:2, :3].tolist() == [[100, 101, 102], [100, 101, 102]]
    assert spec.draft_tokens[:2, 3:].tolist() == [[-1, -1], [-1, -1]]
