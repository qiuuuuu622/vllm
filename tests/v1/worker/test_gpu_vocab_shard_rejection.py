# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for vocab-sharded speculative rejection sampling and fallback paths."""

import ast
import inspect
from types import SimpleNamespace
from unittest import mock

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
from vllm.model_executor.layers.logits_processor import _topk
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.sample import vocab_shard
from vllm.v1.worker.gpu.sample.vocab_shard import (
    gather_full_draft_logits,
    gather_full_logits,
)
from vllm.v1.worker.gpu.sample.vocab_shard_topk import apply_sharded_top_k_top_p
from vllm.v1.worker.gpu.spec_decode import vocab_shard_rejection
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.spec_decode.vocab_shard_rejection import (
    sharded_rejection_sample,
)


def _make_sharded_draft_caches(
    full_draft: torch.Tensor, infos, sw: int
) -> list[DraftLogitsCache]:
    sh_vals = shard_logits(full_draft, infos, sw)
    caches = []
    for r, info in enumerate(infos):
        dc = DraftLogitsCache.__new__(DraftLogitsCache)
        dc.row_mapping = None
        dc.values = sh_vals[r]
        dc.vocab_sharded = True
        dc.vocab_start = info.vocab_start
        dc.org_vocab_size = info.org_vocab_size
        caches.append(dc)
    return caches


@requires_cuda
@pytest.mark.parametrize("use_block", [False, True])
@pytest.mark.parametrize("use_draft_logits", [False, True])
@pytest.mark.parametrize("org_vocab", [16384, 4103])
def test_sharded_rejection_sample_bit_exact(
    use_block: bool, use_draft_logits: bool, org_vocab: int
):
    torch.manual_seed(11)
    tp_size, b_size, k_spec = 4, 10, 3
    m_total = b_size * (k_spec + 1)
    infos, sw = make_shard_infos(org_vocab, tp_size)

    target = torch.randn(m_total, org_vocab, dtype=torch.float32, device=DEVICE) * 2.5
    draft_full = (
        target.view(b_size, k_spec + 1, org_vocab)[:, :k_spec, :]
        + 0.35 * torch.randn(b_size, k_spec, org_vocab, device=DEVICE)
    ).to(torch.bfloat16)

    idx_m = torch.arange(b_size, dtype=torch.int32, device=DEVICE)
    cu = torch.arange(0, m_total + 1, k_spec + 1, dtype=torch.int32, device=DEVICE)
    exp_idx = idx_m.repeat_interleave(k_spec + 1)
    exp_pos = torch.arange(k_spec + 1, dtype=torch.int32, device=DEVICE).repeat(b_size)
    pos = torch.arange(m_total, dtype=torch.int64, device=DEVICE) + 15
    temp = torch.tensor(
        [0.0, 0.0, 0.7, 1.0, 1.2, 0.5, 1.0, 0.8, 0.6, 1.0],
        dtype=torch.float32,
        device=DEVICE,
    )
    seeds = torch.arange(1000, 1000 + b_size, dtype=torch.int64, device=DEVICE)
    draft_sampled = torch.randint(
        0, org_vocab, (m_total,), dtype=torch.int32, device=DEVICE
    )
    # Req 0: greedy all-accepted (bonus); req 1: greedy rejected at step 1.
    for s in range(k_spec):
        draft_sampled[1 + s] = target[s].argmax()
    draft_sampled[k_spec + 2] = target[k_spec + 1].argmax()
    draft_sampled[k_spec + 3] = (target[k_spec + 2].argmax() + 1) % org_vocab
    # Req 9: placeholder -1 draft token at step 2.
    draft_sampled[9 * (k_spec + 1) + 3] = -1

    ref_dc = DraftLogitsCache.__new__(DraftLogitsCache)
    ref_dc.row_mapping = None
    ref_dc.values = draft_full

    ref_s, ref_n = rejection_sample(
        target,
        ref_dc if use_draft_logits else None,
        draft_sampled,
        cu,
        pos,
        idx_m,
        exp_idx,
        exp_pos,
        temp,
        seeds,
        k_spec,
        use_block_verification=use_block,
    )

    t_sh = shard_logits(target, infos, sw)
    sh_dcs = _make_sharded_draft_caches(draft_full, infos, sw)
    res = run_tp_sim(
        tp_size,
        lambda r: sharded_rejection_sample(
            t_sh[r],
            sh_dcs[r] if use_draft_logits else None,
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
            use_block_verification=use_block,
        ),
        extra_modules=(vocab_shard_rejection,),
    )
    for r in range(tp_size):
        got_s, got_n = res[r]
        assert torch.equal(got_n, ref_n)
        for req in range(b_size):
            n = int(ref_n[req].item())
            assert torch.equal(got_s[req, :n], ref_s[req, :n])


@requires_cuda
@pytest.mark.parametrize("use_block", [False, True])
def test_sharded_rejection_adaptive_verification(use_block: bool):
    """Adaptive verification trims each request's drafts: requests verify 0 to
    k drafts against a draft logits cache indexed by request-state slot."""
    torch.manual_seed(13)
    org_vocab, tp_size, k_spec, max_reqs = 4103, 4, 5, 8
    num_drafts = [5, 0, 3, 5, 1, 2]
    slots = [6, 1, 4, 0, 7, 3]
    infos, sw = make_shard_infos(org_vocab, tp_size)
    rows = torch.tensor(num_drafts, device=DEVICE) + 1
    m_total = int(rows.sum())
    cu = torch.zeros(len(slots) + 1, dtype=torch.int32, device=DEVICE)
    cu[1:] = rows.cumsum(0)
    idx_m = torch.tensor(slots, dtype=torch.int32, device=DEVICE)
    exp_idx = idx_m.repeat_interleave(rows)
    exp_pos = torch.cat([torch.arange(int(n), device=DEVICE) for n in rows]).int()
    pos = torch.arange(m_total, dtype=torch.int64, device=DEVICE) + 40
    temp = torch.tensor(
        [1.0, 0.0, 0.8, 1.0, 0.6, 1.0, 1.0, 0.0], dtype=torch.float32, device=DEVICE
    )
    seeds = torch.arange(500, 500 + max_reqs, dtype=torch.int64, device=DEVICE)

    target = torch.randn(m_total, org_vocab, device=DEVICE) * 2.5
    draft_full = torch.randn(max_reqs, k_spec, org_vocab, device=DEVICE)
    draft_sampled = torch.zeros(m_total, dtype=torch.int32, device=DEVICE)
    for req, (slot, n) in enumerate(zip(slots, num_drafts)):
        start = int(cu[req])
        draft_full[slot, :n] = target[start : start + n] + 0.35 * draft_full[slot, :n]
        draft_sampled[start + 1 : start + 1 + n] = draft_full[slot, :n].argmax(-1)
    draft_full = draft_full.to(torch.bfloat16)

    ref_dc = DraftLogitsCache.__new__(DraftLogitsCache)
    ref_dc.row_mapping = None
    ref_dc.values = draft_full
    args = (draft_sampled, cu, pos, idx_m, exp_idx, exp_pos, temp, seeds, k_spec)
    ref_s, ref_n = rejection_sample(
        target, ref_dc, *args, use_block_verification=use_block
    )

    t_sh = shard_logits(target, infos, sw)
    sh_dcs = _make_sharded_draft_caches(draft_full, infos, sw)
    res = run_tp_sim(
        tp_size,
        lambda r: sharded_rejection_sample(
            t_sh[r], sh_dcs[r], *args, infos[r], use_block_verification=use_block
        ),
        extra_modules=(vocab_shard_rejection,),
    )
    for got_s, got_n in res:
        assert torch.equal(got_n, ref_n)
        for req in range(len(slots)):
            n = int(ref_n[req])
            assert torch.equal(got_s[req, :n], ref_s[req, :n])


@requires_cuda
def test_sharded_topk_topp_then_block_rejection_pipeline():
    """End-to-end target pipeline: top-k/top-p masking -> block rejection."""
    _topk(torch.randn(2, 64, device=DEVICE), 2)
    torch.manual_seed(21)
    org_vocab, tp_size, b_size, k_spec = 8192, 4, 8, 3
    m_total = b_size * (k_spec + 1)
    infos, sw = make_shard_infos(org_vocab, tp_size)

    raw_target = (
        torch.randn(m_total, org_vocab, dtype=torch.float32, device=DEVICE) * 2.5
    )
    raw_target[:, :8] += torch.linspace(14.0, 9.0, 8, device=DEVICE)
    draft_full = (
        raw_target.view(b_size, k_spec + 1, org_vocab)[:, :k_spec, :]
        + 0.25 * torch.randn(b_size, k_spec, org_vocab, device=DEVICE)
    ).to(torch.bfloat16)

    kt = torch.full((m_total,), 50, dtype=torch.int32, device=DEVICE)
    pt = torch.full((m_total,), 0.95, dtype=torch.float32, device=DEVICE)
    ref_target = apply_top_k_top_p_pytorch(raw_target.clone(), kt, pt)

    idx_m = torch.arange(b_size, dtype=torch.int32, device=DEVICE)
    cu = torch.arange(0, m_total + 1, k_spec + 1, dtype=torch.int32, device=DEVICE)
    exp_idx = idx_m.repeat_interleave(k_spec + 1)
    exp_pos = torch.arange(k_spec + 1, dtype=torch.int32, device=DEVICE).repeat(b_size)
    pos = torch.arange(m_total, dtype=torch.int64, device=DEVICE) + 5
    temp = torch.full((b_size,), 1.0, dtype=torch.float32, device=DEVICE)
    seeds = torch.arange(42, 42 + b_size, dtype=torch.int64, device=DEVICE)
    draft_sampled = torch.randint(0, 8, (m_total,), dtype=torch.int32, device=DEVICE)

    ref_dc = DraftLogitsCache.__new__(DraftLogitsCache)
    ref_dc.row_mapping = None
    ref_dc.values = draft_full
    ref_s, ref_n = rejection_sample(
        ref_target,
        ref_dc,
        draft_sampled,
        cu,
        pos,
        idx_m,
        exp_idx,
        exp_pos,
        temp,
        seeds,
        k_spec,
        use_block_verification=True,
        skip_masked_vocab_blocks=True,
    )

    t_sh = shard_logits(raw_target, infos, sw)
    sh_dcs = _make_sharded_draft_caches(draft_full, infos, sw)

    def run_pipeline(r: int):
        apply_sharded_top_k_top_p(
            t_sh[r], kt, pt, infos[r], max_active_k=50, has_topp_only_rows=False
        )
        return sharded_rejection_sample(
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
            skip_masked_vocab_blocks=True,
        )

    res = run_tp_sim(tp_size, run_pipeline, extra_modules=(vocab_shard_rejection,))
    for r in range(tp_size):
        got_s, got_n = res[r]
        assert torch.equal(got_n, ref_n)
        for req in range(b_size):
            n = int(ref_n[req].item())
            assert torch.equal(got_s[req, :n], ref_s[req, :n])


@requires_cuda
def test_fallback_gather_full_logits_and_draft_cache():
    """Verify fallback gather reconstructs exact full-vocab target and draft tensors."""
    torch.manual_seed(31)
    org_vocab, tp_size = 4103, 4
    infos, sw = make_shard_infos(org_vocab, tp_size)
    full_t = torch.randn(6, org_vocab, dtype=torch.bfloat16, device=DEVICE)
    full_d = torch.randn(16, 3, org_vocab, dtype=torch.bfloat16, device=DEVICE)
    idx_map = torch.tensor([2, 7, 11], dtype=torch.int64, device=DEVICE)

    t_shards = shard_logits(full_t, infos, sw)
    sh_dcs = _make_sharded_draft_caches(full_d, infos, sw)

    def fake_tp_ag(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if x.ndim == 2:
            return torch.cat(t_shards, dim=-1)
        return torch.cat([dc.values[idx_map] for dc in sh_dcs], dim=-1)

    with mock.patch.object(
        vocab_shard, "tensor_model_parallel_all_gather", side_effect=fake_tp_ag
    ):
        recovered_t = gather_full_logits(t_shards[0], infos[0])
        recovered_dc = gather_full_draft_logits(sh_dcs[0], idx_map, max_num_reqs=16)

    assert torch.equal(recovered_t, full_t)
    assert not recovered_dc.vocab_sharded
    assert recovered_dc.row_mapping is not None
    for local_i, slot in enumerate(idx_map.tolist()):
        assert int(recovered_dc.row_mapping[slot].item()) == local_i
        assert torch.equal(recovered_dc.values[local_i], full_d[slot])


def test_sampler_fallback_gating_rules(monkeypatch):
    """Verify CPU fallback gating for logprobs, logit_bias, penalties, bad_words."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s = Sampler.__new__(Sampler)
    s.return_sampling_mask = False
    s.compute_nans = False
    s.has_custom_logits_processors = False
    monkeypatch.setattr(s, "get_logprobs_dims", lambda _idx: None)
    s.logit_bias_state = SimpleNamespace(use_logit_bias=np.zeros(8, dtype=bool))
    s.penalties_state = SimpleNamespace(use_penalty=np.zeros(8, dtype=bool))
    s.bad_words_state = SimpleNamespace(
        num_bad_words=SimpleNamespace(np=np.zeros(8, dtype=np.int32))
    )
    s.thinking_budget_state = SimpleNamespace(
        enabled=False, use_thinking_budget=np.zeros(8, dtype=bool)
    )
    idx = np.array([0, 1, 2], dtype=np.int32)
    assert s.can_sample_vocab_sharded(idx)

    s.logit_bias_state.use_logit_bias[1] = True
    assert not s.can_sample_vocab_sharded(idx)
    s.logit_bias_state.use_logit_bias[1] = False

    s.penalties_state.use_penalty[2] = True
    assert not s.can_sample_vocab_sharded(idx)
    s.penalties_state.use_penalty[2] = False

    s.bad_words_state.num_bad_words.np[0] = 1
    assert not s.can_sample_vocab_sharded(idx)
    s.bad_words_state.num_bad_words.np[0] = 0

    monkeypatch.setattr(s, "get_logprobs_dims", lambda _idx: (5, 0))
    assert not s.can_sample_vocab_sharded(idx)


def test_vocab_shard_rejection_kernels_no_eager_boolop_load():
    """Guard against Triton's non-short-circuiting BoolOp on dynamic scalars.

    In Triton, `a or tl.load(...)` evaluates `tl.load(...)` unconditionally
    when `a` is a dynamic scalar (not `tl.constexpr`). Putting
    `tl.load(draft_sampled_ptr + logit_idx + 1)` inside the same `or` as
    `_is_bonus_logit(...)` caused a 4-byte OOB read past `draft_sampled` at
    `logit_idx == num_logits - 1` (exposing `CUDA_ERROR_ILLEGAL_ADDRESS` when
    `num_logits * 4` is a multiple of PyTorch's 512B allocator block size, e.g.
    `C=32, K=3 -> num_logits=128`).
    """
    from vllm.v1.worker.gpu.spec_decode import (
        vocab_shard_rejection_kernels,
        vocab_shard_resample_kernels,
        vocab_shard_stats_kernels,
    )

    for mod in (
        vocab_shard_rejection_kernels,
        vocab_shard_stats_kernels,
        vocab_shard_resample_kernels,
    ):
        tree = ast.parse(inspect.getsource(mod))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or not any(
                "jit" in ast.unparse(d) for d in node.decorator_list
            ):
                continue
            for sub in ast.walk(node):
                if not isinstance(sub, ast.BoolOp):
                    continue
                for val in sub.values[1:]:
                    expr = ast.unparse(val)
                    assert "tl.load" not in expr and "tl.store" not in expr, (
                        f"{mod.__name__}.{node.name}:{sub.lineno} places "
                        f"memory op inside non-short-circuiting Triton BoolOp: "
                        f"{ast.unparse(sub)}"
                    )

    # Specifically verify _sharded_block_residual_mass_kernel masks its
    # `draft_sampled_ptr + logit_idx + 1` lookahead load.
    kernel = vocab_shard_rejection_kernels._sharded_block_residual_mass_kernel
    src = inspect.getsource(getattr(kernel, "fn", kernel))
    fn_tree = ast.parse(src)
    lookahead_loads = [
        call
        for call in ast.walk(fn_tree)
        if isinstance(call, ast.Call)
        and ast.unparse(call.func) == "tl.load"
        and call.args
        and "draft_sampled_ptr" in ast.unparse(call.args[0])
    ]
    assert len(lookahead_loads) == 1
    kw_names = {kw.arg for kw in lookahead_loads[0].keywords}
    assert "mask" in kw_names


@requires_cuda
@pytest.mark.parametrize("b_size,k_spec,max_k", [(32, 3, 5), (64, 3, 5)])
def test_sharded_block_rejection_512b_aligned_boundary(
    b_size: int, k_spec: int, max_k: int
):
    """Reproduce B300 C=32, K=3, max_k=5 (`num_logits=128`, 512B-aligned
    `draft_sampled`) with block verification + vocab-sharded draft logits."""
    torch.manual_seed(73)
    tp_size, org_vocab = 8, 8192
    m_total = b_size * (k_spec + 1)
    assert (m_total * 4) % 512 == 0
    infos, sw = make_shard_infos(org_vocab, tp_size)

    raw_target = (
        torch.randn(m_total, org_vocab, dtype=torch.float32, device=DEVICE) * 2.5
    )
    raw_target[:, :8] += torch.linspace(12.0, 8.0, 8, device=DEVICE)
    draft_full = torch.randn(
        b_size, max_k, org_vocab, dtype=torch.float32, device=DEVICE
    )
    draft_full[:, :k_spec, :] = (
        raw_target.view(b_size, k_spec + 1, org_vocab)[:, :k_spec, :]
        + 0.25 * draft_full[:, :k_spec, :]
    )
    draft_full = draft_full.to(torch.bfloat16)

    idx_m = torch.arange(b_size, dtype=torch.int32, device=DEVICE)
    cu = torch.arange(0, m_total + 1, k_spec + 1, dtype=torch.int32, device=DEVICE)
    exp_idx = idx_m.repeat_interleave(k_spec + 1)
    exp_pos = torch.arange(k_spec + 1, dtype=torch.int32, device=DEVICE).repeat(b_size)
    pos = torch.arange(m_total, dtype=torch.int64, device=DEVICE) + 1024
    temp = torch.full((b_size,), 1.0, dtype=torch.float32, device=DEVICE)
    seeds = torch.arange(100, 100 + b_size, dtype=torch.int64, device=DEVICE)
    draft_sampled = torch.randint(0, 8, (m_total,), dtype=torch.int32, device=DEVICE)

    ref_dc = DraftLogitsCache.__new__(DraftLogitsCache)
    ref_dc.row_mapping = None
    ref_dc.values = draft_full
    ref_s, ref_n = rejection_sample(
        raw_target,
        ref_dc,
        draft_sampled,
        cu,
        pos,
        idx_m,
        exp_idx,
        exp_pos,
        temp,
        seeds,
        max_k,
        use_block_verification=True,
    )

    t_sh = shard_logits(raw_target, infos, sw)
    sh_dcs = _make_sharded_draft_caches(draft_full, infos, sw)
    res = run_tp_sim(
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
            max_k,
            infos[r],
            use_block_verification=True,
        ),
        extra_modules=(vocab_shard_rejection,),
    )
    torch.accelerator.synchronize()
    for got_s, got_n in res:
        assert torch.equal(got_n, ref_n)
        for req in range(b_size):
            n = int(ref_n[req].item())
            assert torch.equal(got_s[req, :n], ref_s[req, :n])
