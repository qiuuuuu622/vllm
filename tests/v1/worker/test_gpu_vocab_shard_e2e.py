# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end Sampler/RejectionSampler, config validation, and statistical tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.worker.test_gpu_vocab_shard import (
    DEVICE,
    make_shard_infos,
    requires_cuda,
    run_tp_sim,
    shard_logits,
)
from tests.v1.worker.test_gpu_vocab_shard_rejection import _make_sharded_draft_caches
from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import VllmConfig
from vllm.model_executor.layers.logits_processor import _topk
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.sample.vocab_shard_ops import sharded_gumbel_sample
from vllm.v1.worker.gpu.spec_decode import vocab_shard_rejection
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection import (
    sharded_rejection_sample,
)


def _make_minimal_sampler(max_reqs: int, vocab_size: int) -> Sampler:
    s = Sampler.__new__(Sampler)
    s.logprobs_mode = "raw_logprobs"
    s.compute_nans = False
    s.use_fp64_gumbel = False
    s.sampling_states = SamplingStates(max_reqs, vocab_size)
    s.req_states = SimpleNamespace(
        prefill_len=SimpleNamespace(
            gpu=torch.zeros(max_reqs, dtype=torch.int32, device=DEVICE)
        )
    )
    s.logit_bias_state = SimpleNamespace(use_logit_bias=np.zeros(max_reqs, dtype=bool))
    s.penalties_state = SimpleNamespace(use_penalty=np.zeros(max_reqs, dtype=bool))
    s.bad_words_state = SimpleNamespace(
        num_bad_words=SimpleNamespace(np=np.zeros(max_reqs, dtype=np.int32))
    )
    s.thinking_budget_state = SimpleNamespace(
        enabled=False,
        use_thinking_budget=np.zeros(max_reqs, dtype=bool),
        apply=lambda _logits, _ctx: None,
    )
    s.logits_processors = []
    s.has_custom_logits_processors = False
    s.logprob_token_ids_state = SimpleNamespace(max_num_token_ids=lambda _idx: 0)
    s.trace_replay_state = None
    s.needs_logits_processing = np.zeros(max_reqs, dtype=bool)
    s.may_mask_logits = np.zeros(max_reqs, dtype=bool)
    s.return_sampling_mask = False
    s.use_flashinfer = False
    s.use_xpu_sampler = False
    return s


def _add_req(sampler: Sampler, req_idx: int, sp: SamplingParams) -> None:
    needs = sampler.sampling_states.add_request(req_idx, sp)
    may_mask = sampler.sampling_states.masks_logits(req_idx)
    sampler.needs_logits_processing[req_idx] = needs or may_mask
    sampler.may_mask_logits[req_idx] = may_mask


def test_config_validate_vocab_sharded_sampling():
    def _cfg(
        tp: int,
        enabled: bool,
        batch_sharded: bool = False,
        use_lora: bool = False,
        lora_targets=None,
    ):
        cfg = VllmConfig.__new__(VllmConfig)
        cfg.parallel_config = SimpleNamespace(
            tensor_parallel_size=tp,
            enable_vocab_sharded_sampling=enabled,
            enable_batch_sharded_sampling=batch_sharded,
        )
        cfg.lora_config = (
            SimpleNamespace(target_modules=lora_targets) if use_lora else None
        )
        return cfg

    _cfg(tp=1, enabled=False)._validate_vocab_sharded_sampling()
    _cfg(tp=4, enabled=True)._validate_vocab_sharded_sampling()
    _cfg(
        tp=4, enabled=True, use_lora=True, lora_targets=["q_proj", "v_proj"]
    )._validate_vocab_sharded_sampling()

    with pytest.raises(ValueError, match="tensor_parallel_size is 1"):
        _cfg(tp=1, enabled=True)._validate_vocab_sharded_sampling()
    with pytest.raises(ValueError, match="mutually exclusive"):
        _cfg(tp=4, enabled=True, batch_sharded=True)._validate_vocab_sharded_sampling()
    with pytest.raises(ValueError, match="LoRA targeting lm_head"):
        _cfg(
            tp=4, enabled=True, use_lora=True, lora_targets=["lm_head"]
        )._validate_vocab_sharded_sampling()
    with pytest.raises(ValueError, match="LoRA targeting lm_head"):
        _cfg(
            tp=4, enabled=True, use_lora=True, lora_targets=None
        )._validate_vocab_sharded_sampling()


@requires_cuda
def test_e2e_sampler_and_rejection_sampler_vocab_sharded():
    _topk(torch.randn(2, 64, device=DEVICE), 2)
    torch.manual_seed(43)
    org_vocab, tp_size, b, k_spec = 4096, 4, 6, 3
    m = b * (k_spec + 1)
    infos, sw = make_shard_infos(org_vocab, tp_size)

    sampler = _make_minimal_sampler(b, org_vocab)
    params = [
        SamplingParams(temperature=0.0, seed=10),
        SamplingParams(temperature=0.8, top_k=32, top_p=0.95, seed=11),
        SamplingParams(temperature=1.0, top_p=0.9, seed=12),
        SamplingParams(temperature=0.7, min_p=0.1, top_k=64, seed=13),
        SamplingParams(temperature=1.2, top_k=128, top_p=0.85, seed=14),
        SamplingParams(temperature=0.9, top_p=1.0, seed=15),
    ]
    for i, sp in enumerate(params):
        _add_req(sampler, i, sp)
    sampler.sampling_states.apply_staged_writes()

    idx_np = np.arange(b, dtype=np.int32)
    idx_gpu = torch.arange(b, dtype=torch.int32, device=DEVICE)
    batch1 = InputBatch.__new__(InputBatch)
    batch1.num_reqs = b
    batch1.idx_mapping = idx_gpu
    batch1.idx_mapping_np = idx_np
    batch1.expanded_idx_mapping = idx_gpu
    batch1.expanded_local_pos = torch.zeros(b, dtype=torch.int32, device=DEVICE)
    batch1.cu_num_logits = torch.arange(b + 1, dtype=torch.int32, device=DEVICE)
    batch1.cu_num_logits_np = np.arange(b + 1, dtype=np.int32)
    batch1.logits_indices = idx_gpu
    batch1.positions = torch.arange(b, dtype=torch.int64, device=DEVICE) + 20
    batch1.input_ids = torch.zeros(b, dtype=torch.int32, device=DEVICE)
    batch1.seq_lens = torch.full((b,), 21, dtype=torch.int32, device=DEVICE)
    batch1.seq_lens_cpu_upper_bound = torch.full((b,), 21, dtype=torch.int32)

    logits1 = torch.randn(b, org_vocab, dtype=torch.bfloat16, device=DEVICE) * 2.5
    logits1[:, :6] += torch.linspace(12.0, 8.0, 6, device=DEVICE, dtype=torch.bfloat16)
    ref1 = sampler(logits1.clone(), batch1)
    sh1 = shard_logits(logits1, infos, sw)
    got1 = run_tp_sim(
        tp_size, lambda r: sampler.sample_vocab_sharded(sh1[r], batch1, infos[r])
    )
    for r in range(tp_size):
        assert torch.equal(got1[r].sampled_token_ids, ref1.sampled_token_ids)

    spec_cfg = SimpleNamespace(
        num_speculative_tokens=k_spec,
        enable_adaptive_verification=False,
        rejection_sample_method="block",
        fly_entropy_threshold=None,
        fly_entropy_top_k=None,
        fly_window_size=None,
        synthetic_acceptance_rates=None,
    )
    rs = RejectionSampler(sampler, spec_cfg, DEVICE)
    batch_r = InputBatch.__new__(InputBatch)
    batch_r.num_reqs = b
    batch_r.idx_mapping = idx_gpu
    batch_r.idx_mapping_np = idx_np
    batch_r.expanded_idx_mapping = idx_gpu.repeat_interleave(k_spec + 1)
    batch_r.expanded_local_pos = torch.arange(
        k_spec + 1, dtype=torch.int32, device=DEVICE
    ).repeat(b)
    batch_r.cu_num_logits = torch.arange(
        0, m + 1, k_spec + 1, dtype=torch.int32, device=DEVICE
    )
    batch_r.cu_num_logits_np = np.arange(0, m + 1, k_spec + 1, dtype=np.int32)
    batch_r.logits_indices = torch.arange(m, dtype=torch.int32, device=DEVICE)
    batch_r.positions = torch.arange(m, dtype=torch.int64, device=DEVICE) + 30
    batch_r.input_ids = torch.randint(0, 8, (m,), dtype=torch.int32, device=DEVICE)
    batch_r.seq_lens = torch.full((b,), 40, dtype=torch.int32, device=DEVICE)
    batch_r.seq_lens_cpu_upper_bound = torch.full((b,), 40, dtype=torch.int32)

    logits_r = torch.randn(m, org_vocab, dtype=torch.bfloat16, device=DEVICE) * 2.5
    logits_r[:, :6] += torch.linspace(12.0, 8.0, 6, device=DEVICE, dtype=torch.bfloat16)
    draft_full = logits_r.view(b, k_spec + 1, org_vocab)[:, :k_spec, :].clone()
    ref_dc = DraftLogitsCache.__new__(DraftLogitsCache)
    ref_dc.row_mapping = None
    ref_dc.values = draft_full
    ref_dc.vocab_sharded = False
    ref_r = rs(logits_r.clone(), batch_r, ref_dc)

    sh_r = shard_logits(logits_r, infos, sw)
    sh_dcs = _make_sharded_draft_caches(draft_full, infos, sw)
    assert rs.can_verify_vocab_sharded(m, batch_r, sh_dcs[0], infos[0])
    got_r = run_tp_sim(
        tp_size,
        lambda r: rs.verify_vocab_sharded(sh_r[r], batch_r, sh_dcs[r], infos[r]),
        extra_modules=(vocab_shard_rejection,),
    )
    for r in range(tp_size):
        assert torch.equal(got_r[r].num_sampled, ref_r.num_sampled)
        for req in range(b):
            n = int(ref_r.num_sampled[req].item())
            assert torch.equal(
                got_r[r].sampled_token_ids[req, :n], ref_r.sampled_token_ids[req, :n]
            )


@requires_cuda
def test_statistical_equivalence_block_rejection_distribution():
    """Verify empirical first-token distribution of sharded probabilistic draft +
    block rejection matches the exact target distribution (TV <= 0.025)."""
    torch.manual_seed(44)
    org_vocab, tp_size, n_trials, k_spec = 64, 4, 16384, 3
    infos, sw = make_shard_infos(org_vocab, tp_size, pad_to=16)

    base_target = torch.randn(org_vocab, dtype=torch.float32, device=DEVICE) * 1.6
    base_draft = (base_target + 0.6 * torch.randn(org_vocab, device=DEVICE)).to(
        torch.bfloat16
    )
    expected_probs = torch.softmax(base_target, dim=-1).cpu().numpy()

    m = n_trials * (k_spec + 1)
    target = base_target.unsqueeze(0).expand(m, -1).contiguous()
    draft_full = (
        base_draft.view(1, 1, org_vocab).expand(n_trials, k_spec, -1).contiguous()
    )
    idx_m = torch.arange(n_trials, dtype=torch.int32, device=DEVICE)
    cu = torch.arange(0, m + 1, k_spec + 1, dtype=torch.int32, device=DEVICE)
    exp_idx = idx_m.repeat_interleave(k_spec + 1)
    exp_pos = torch.arange(k_spec + 1, dtype=torch.int32, device=DEVICE).repeat(
        n_trials
    )
    pos = torch.arange(m, dtype=torch.int64, device=DEVICE) + 1
    temp = torch.ones(n_trials, dtype=torch.float32, device=DEVICE)
    seeds = torch.arange(7000, 7000 + n_trials, dtype=torch.int64, device=DEVICE)

    d_step = base_draft.unsqueeze(0).expand(n_trials, -1).contiguous()
    d_sh = shard_logits(d_step, infos, sw)
    draft_sampled = torch.zeros(m, dtype=torch.int32, device=DEVICE)
    for step in range(k_spec):
        step_pos = torch.full((n_trials,), step, dtype=torch.int64, device=DEVICE)
        draft_tok = run_tp_sim(
            tp_size,
            lambda r, sp=step_pos: sharded_gumbel_sample(
                d_sh[r],
                idx_m.to(torch.int64),
                temp,
                seeds,
                sp,
                shard_info=infos[r],
                apply_temperature=True,
                is_drafting=True,
            ),
        )[0].to(torch.int32)
        draft_sampled[1 + step :: k_spec + 1] = draft_tok

    t_sh = shard_logits(target, infos, sw)
    sh_dcs = _make_sharded_draft_caches(draft_full, infos, sw)
    out_s, _ = run_tp_sim(
        tp_size,
        lambda r: sharded_rejection_sample(
            t_sh[r],
            sh_dcs[r],
            draft_sampled,
            cu,
            pos,
            idx_m,
            exp_idx,
            exp_pos,
            temp,
            seeds,
            k_spec,
            infos[r],
            use_block_verification=True,
        ),
        extra_modules=(vocab_shard_rejection,),
    )[0]
    counts = np.bincount(out_s[:, 0].cpu().numpy(), minlength=org_vocab)
    empirical = counts / n_trials
    tv_dist = 0.5 * float(np.abs(empirical - expected_probs).sum())
    assert tv_dist < 0.025, f"TV distance too large: {tv_dist:.4f}"


@requires_cuda
def test_e2e_rejection_sampler_vocab_sharded_synthetic():
    """End-to-end `RejectionSampler.verify_vocab_sharded` vs unsharded `__call__`
    in synthetic mode (K=5, acceptance_length=3.59) with mixed greedy/top-p and
    hard -inf masked logits."""
    _topk(torch.randn(2, 64, device=DEVICE), 2)
    torch.manual_seed(55)
    org_vocab, tp_size, b, k_spec = 4103, 4, 8, 5
    m = b * (k_spec + 1)
    infos, sw = make_shard_infos(org_vocab, tp_size)

    sampler = _make_minimal_sampler(b, org_vocab)
    specs = [
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.8, top_p=0.95, seed=101),
        SamplingParams(temperature=1.0, top_k=32, top_p=0.95, seed=102),
        SamplingParams(temperature=0.0),
        SamplingParams(temperature=0.6, top_p=0.9, seed=104),
        SamplingParams(temperature=0.9, min_p=0.05, seed=105),
        SamplingParams(temperature=0.7, top_k=16, seed=106),
        SamplingParams(temperature=0.0),
    ]
    for i, sp in enumerate(specs):
        _add_req(sampler, i, sp)

    idx_np = np.arange(b, dtype=np.int32)
    idx_gpu = torch.arange(b, dtype=torch.int32, device=DEVICE)
    rates = SpeculativeConfig._resolve_synthetic_acceptance_rates(k_spec, None, 3.59)
    spec_cfg = SimpleNamespace(
        num_speculative_tokens=k_spec,
        enable_adaptive_verification=False,
        rejection_sample_method="synthetic",
        fly_entropy_threshold=None,
        fly_entropy_top_k=None,
        fly_window_size=None,
        synthetic_acceptance_rates=rates,
    )
    rs = RejectionSampler(sampler, spec_cfg, DEVICE)
    batch_r = InputBatch.__new__(InputBatch)
    batch_r.num_reqs = b
    batch_r.idx_mapping = idx_gpu
    batch_r.idx_mapping_np = idx_np
    batch_r.expanded_idx_mapping = idx_gpu.repeat_interleave(k_spec + 1)
    batch_r.expanded_local_pos = torch.arange(
        k_spec + 1, dtype=torch.int32, device=DEVICE
    ).repeat(b)
    batch_r.cu_num_logits = torch.arange(
        0, m + 1, k_spec + 1, dtype=torch.int32, device=DEVICE
    )
    batch_r.cu_num_logits_np = np.arange(0, m + 1, k_spec + 1, dtype=np.int32)
    batch_r.logits_indices = torch.arange(m, dtype=torch.int32, device=DEVICE)
    batch_r.positions = torch.arange(m, dtype=torch.int64, device=DEVICE) + 30
    batch_r.input_ids = torch.randint(
        0, org_vocab, (m,), dtype=torch.int64, device=DEVICE
    )
    batch_r.seq_lens = torch.full((b,), 40, dtype=torch.int32, device=DEVICE)
    batch_r.seq_lens_cpu_upper_bound = torch.full((b,), 40, dtype=torch.int32)

    logits_r = torch.randn(m, org_vocab, dtype=torch.bfloat16, device=DEVICE) * 2.5
    hard_mask = torch.rand(m, org_vocab, device=DEVICE) < 0.2
    hard_mask[:, 0] = False
    logits_r[hard_mask] = float("-inf")

    ref_r = rs(logits_r.clone(), batch_r, None)

    sh_r = shard_logits(logits_r, infos, sw)
    unsharded_dc = DraftLogitsCache.__new__(DraftLogitsCache)
    unsharded_dc.row_mapping = None
    unsharded_dc.values = torch.empty(0, device=DEVICE)
    unsharded_dc.vocab_sharded = False

    assert rs.can_verify_vocab_sharded(m, batch_r, None, infos[0])
    assert rs.can_verify_vocab_sharded(m, batch_r, unsharded_dc, infos[0])
    got_r = run_tp_sim(
        tp_size,
        lambda r: rs.verify_vocab_sharded(sh_r[r], batch_r, unsharded_dc, infos[r]),
        extra_modules=(vocab_shard_rejection,),
    )
    for r in range(tp_size):
        assert torch.equal(got_r[r].num_sampled, ref_r.num_sampled)
        assert torch.equal(got_r[r].num_rejected, ref_r.num_rejected)
        for req in range(b):
            n = int(ref_r.num_sampled[req].item())
            assert torch.equal(
                got_r[r].sampled_token_ids[req, :n], ref_r.sampled_token_ids[req, :n]
            )
