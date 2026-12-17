# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU numerical-parity and communication-byte tests for Pure-TP8 DSpark
vocab-sharded verification, 2-launch split-row Top-P, and vocab-sharded Markov
drafting (`VLLM_DSPARK_VOCAB_SHARDED_VERIFY`).

Runs all TP ranks concurrently in-process via barrier-synchronized collectives so
every rank only sees its own `[N, shard_width]` slice of the vocabulary.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm import envs
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.vocab_shard_runner import (
    VocabShardedVerifier,
    resolve_dspark_vocab_shard_layout,
)
from vllm.v1.worker.gpu.spec_decode.vocab_shard_topp import (
    compute_vocab_sharded_top_p,
)
from vllm.v1.worker.gpu.spec_decode.vocab_shard_verify import (
    VocabShardLayout,
    VocabShardVerifyResult,
    deterministic_gumbel_noise,
    deterministic_uniform_coin,
    vocab_sharded_markov_step_sample,
    vocab_sharded_rejection_sample,
    vocab_sharded_sample,
)


class _SharedBarrierHub:
    """Barrier-synchronized in-process TP collective hub with exact byte accounting."""

    def __init__(self, tp_size: int) -> None:
        self.tp_size = tp_size
        self._barrier = Barrier(tp_size)
        self._slots: list[torch.Tensor | None] = [None] * tp_size
        self.bytes_sent_per_rank: list[int] = [0] * tp_size
        self.collective_calls_per_rank: list[int] = [0] * tp_size

    def make_collective(self, tp_rank: int) -> "_InProcessTPCollective":
        return _InProcessTPCollective(self, tp_rank)

    def all_gather(self, rank: int, tensor: torch.Tensor) -> torch.Tensor:
        self.bytes_sent_per_rank[rank] += tensor.numel() * tensor.element_size()
        self.collective_calls_per_rank[rank] += 1
        self._slots[rank] = tensor.detach().clone()
        self._barrier.wait()
        out = torch.stack([s for s in self._slots if s is not None], dim=0)
        self._barrier.wait()
        return out

    def all_reduce_sum(self, rank: int, tensor: torch.Tensor) -> torch.Tensor:
        self.bytes_sent_per_rank[rank] += tensor.numel() * tensor.element_size()
        self.collective_calls_per_rank[rank] += 1
        self._slots[rank] = tensor.detach().clone()
        self._barrier.wait()
        out = torch.stack([s for s in self._slots if s is not None], dim=0).sum(dim=0)
        self._barrier.wait()
        return out


class _InProcessTPCollective:
    def __init__(self, hub: _SharedBarrierHub, tp_rank: int) -> None:
        self._hub = hub
        self.tp_rank = tp_rank
        self.tp_size = hub.tp_size

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._hub.all_gather(self.tp_rank, tensor)

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        return self._hub.all_reduce_sum(self.tp_rank, tensor)


def _make_layouts(vocab_size: int, tp_size: int) -> list[VocabShardLayout]:
    shard_width = (vocab_size + tp_size - 1) // tp_size
    layouts = []
    for r in range(tp_size):
        start = r * shard_width
        valid = max(0, min(shard_width, vocab_size - start))
        layouts.append(
            VocabShardLayout(
                tp_rank=r,
                tp_size=tp_size,
                vocab_size=vocab_size,
                shard_width=shard_width,
                vocab_start=start,
                valid_width=valid,
            )
        )
    return layouts


def _slice_vocab_shards(
    full_tensor: torch.Tensor, layouts: list[VocabShardLayout]
) -> list[torch.Tensor]:
    """Slice `[..., vocab_size]` into per-rank `[..., shard_width]` shards with
    non-trivial padding garbage to verify padding columns are never read."""
    out = []
    for lay in layouts:
        shape = (*full_tensor.shape[:-1], lay.shard_width)
        buf = torch.full(shape, 1234.0, dtype=full_tensor.dtype)
        if lay.valid_width > 0:
            buf[..., : lay.valid_width] = full_tensor[
                ..., lay.vocab_start : lay.vocab_start + lay.valid_width
            ]
        out.append(buf)
    return out


def _run_tp(tp_size: int, fn):
    hub = _SharedBarrierHub(tp_size)
    with ThreadPoolExecutor(max_workers=tp_size) as ex:
        futs = [ex.submit(fn, r, hub.make_collective(r)) for r in range(tp_size)]
        results = [f.result() for f in futs]
    return results, hub


@dataclass
class _FullRefResult:
    sampled: torch.Tensor
    num_sampled: torch.Tensor
    target_lse: torch.Tensor
    draft_lse: torch.Tensor
    target_logprob: torch.Tensor
    draft_logprob: torch.Tensor
    cum_log_p: torch.Tensor | None
    residual_mass: torch.Tensor | None


def _exact_top_p_reference(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Exact full-vocab Top-P matching `topk_topp_triton.py` contract:
    descending by logit, ties broken by lowest token index, smallest prefix
    whose cumulative probability reaches `p` (computed in fp64 to avoid fp32
    cumsum catastrophic rounding on 1e-8 tail elements)."""
    vals, ids = torch.sort(logits, dim=-1, descending=True, stable=True)
    probs64 = torch.softmax(vals.to(torch.float64), dim=-1)
    cum64 = torch.cumsum(probs64, dim=-1)
    prev_cum64 = cum64 - probs64
    keep = prev_cum64 < p.to(torch.float64).unsqueeze(1)
    keep[:, 0] = True
    masked = torch.where(keep, vals, torch.tensor(-float("inf"), dtype=vals.dtype))
    out = torch.full_like(logits, -float("inf"))
    out.scatter_(1, ids, masked)
    return out


def _full_vocab_reference_rejection_sample(
    full_target_logits: torch.Tensor,  # [N, V]
    full_draft_logits: torch.Tensor | None,  # [max_reqs, K, V]
    draft_sampled: torch.Tensor,  # [N]
    cu_num_logits: torch.Tensor,  # [B + 1]
    pos: torch.Tensor,  # [N]
    idx_mapping: torch.Tensor,  # [B]
    expanded_idx_mapping: torch.Tensor,  # [N]
    expanded_local_pos: torch.Tensor,  # [N]
    temperature: torch.Tensor,  # [max_reqs]
    seeds: torch.Tensor,  # [max_reqs]
    num_speculative_steps: int,
    *,
    top_p: torch.Tensor | None = None,
    draft_temperature: torch.Tensor | None = None,
    use_block_verification: bool = False,
    use_fp64: bool = False,
    uniform_coins: torch.Tensor | None = None,
) -> _FullRefResult:
    """Full-vocabulary reference matching `apply_top_k_top_p_pytorch` +
    `rejection_sampler_utils.py`."""
    num_reqs = int(cu_num_logits.shape[0]) - 1
    num_logits, vocab_size = full_target_logits.shape
    if draft_temperature is None:
        draft_temperature = temperature

    x = full_target_logits.to(torch.float32).clone()
    x = torch.where(torch.isnan(x), torch.tensor(-float("inf")), x)
    row_temp = temperature[expanded_idx_mapping.to(torch.int64)].to(torch.float32)
    row_draft_temp = draft_temperature[expanded_idx_mapping.to(torch.int64)].to(
        torch.float32
    )
    needs_scale = (row_temp != 0.0) & (row_temp != 1.0)
    x = torch.where(
        needs_scale.unsqueeze(1),
        x / torch.where(needs_scale, row_temp, torch.ones_like(row_temp)).unsqueeze(1),
        x,
    )
    raw_argmax = x.argmax(dim=-1)

    if top_p is not None:
        row_p = top_p[expanded_idx_mapping.to(torch.int64)].to(torch.float32)
        active = (row_temp != 0.0) & (row_p < 1.0)
        if bool(active.any()):
            act_idx = torch.nonzero(active, as_tuple=False).flatten()
            filtered = _exact_top_p_reference(
                x.index_select(0, act_idx),
                row_p.index_select(0, act_idx),
            )
            x.index_copy_(0, act_idx, filtered)

    target_lse = torch.logsumexp(x, dim=-1)
    target_lse = torch.where(
        row_temp != 0.0, target_lse, torch.full_like(target_lse, -float("inf"))
    )

    is_bonus = torch.zeros(num_logits, dtype=torch.bool)
    is_bonus[-1] = True
    if num_logits > 1:
        is_bonus[:-1] = expanded_local_pos[1:] == 0
    next_draft = torch.full((num_logits,), -1, dtype=torch.int64)
    if num_logits > 1:
        next_draft[:-1] = draft_sampled[1:].to(torch.int64)
    next_draft = torch.where(~is_bonus, next_draft, -1)

    draft_lse = torch.zeros(num_logits, dtype=torch.float32)
    target_lp = torch.full((num_logits,), -float("inf"), dtype=torch.float32)
    draft_lp = torch.zeros(num_logits, dtype=torch.float32)

    for li in range(num_logits):
        if is_bonus[li] or row_temp[li] == 0.0:
            continue
        req_s = int(expanded_idx_mapping[li].item())
        step = int(expanded_local_pos[li].item())
        d_tok = int(next_draft[li].item())
        if full_draft_logits is not None:
            dx = full_draft_logits[req_s, step].to(torch.float32) / float(
                row_draft_temp[li].item()
            )
            draft_lse[li] = torch.logsumexp(dx, dim=-1)
            if d_tok >= 0:
                draft_lp[li] = dx[d_tok] - draft_lse[li]
            else:
                draft_lp[li] = -float("inf")
        if d_tok >= 0 and x[li, d_tok] > -float("inf"):
            target_lp[li] = x[li, d_tok] - target_lse[li]

    cum_log_p = None
    residual_mass = None
    if use_block_verification:
        cum_log_p = torch.zeros(num_logits, dtype=torch.float32)
        for r in range(num_reqs):
            s_i, e_i = int(cu_num_logits[r]), int(cu_num_logits[r + 1])
            if float(temperature[int(idx_mapping[r])]) == 0.0:
                continue
            lp = 0.0
            for step in range(e_i - s_i - 1):
                li = s_i + step
                if int(next_draft[li]) >= 0:
                    lp = min(lp + float(target_lp[li] - draft_lp[li]), 0.0)
                cum_log_p[li] = lp
        residual_mass = torch.zeros(num_logits, dtype=torch.float32)
        for li in range(1, num_logits):
            if expanded_local_pos[li] == 0 or is_bonus[li] or next_draft[li] < 0:
                continue
            if row_temp[li] == 0.0:
                continue
            p_prev = float(torch.exp(cum_log_p[li - 1]))
            if full_draft_logits is not None:
                req_s = int(expanded_idx_mapping[li])
                step = int(expanded_local_pos[li])
                dx = full_draft_logits[req_s, step].to(torch.float32) / float(
                    row_draft_temp[li]
                )
                m_b = torch.where(
                    x[li] > -float("inf"), torch.exp(x[li] - target_lse[li]), 0.0
                )
                m_s = torch.where(
                    dx > -float("inf"), torch.exp(dx - draft_lse[li]), 0.0
                )
                residual_mass[li] = torch.clamp(p_prev * m_b - m_s, min=0.0).sum()
            else:
                m_b_tok = (
                    float(torch.exp(target_lp[li])) if target_lp[li] > -1e30 else 0.0
                )
                residual_mass[li] = p_prev * (1.0 - m_b_tok)

    sampled = torch.zeros((num_reqs, num_speculative_steps + 1), dtype=torch.int64)
    num_sampled = torch.zeros(num_reqs, dtype=torch.int32)
    all_gids = torch.arange(vocab_size, dtype=torch.int64)

    for r in range(num_reqs):
        s_i, e_i = int(cu_num_logits[r]), int(cu_num_logits[r + 1])
        n_draft = e_i - s_i - 1
        req_s = int(idx_mapping[r])
        temp_r = float(temperature[req_s])
        seed_r = int(seeds[req_s])
        is_greedy = temp_r == 0.0
        acc_len = 0
        verifying = True
        for step in range(n_draft):
            li = s_i + step
            d_tok = int(next_draft[li])
            is_valid = d_tok >= 0
            if not is_greedy:
                verifying = verifying and is_valid
            if not verifying:
                continue
            u = (
                float(uniform_coins[li])
                if uniform_coins is not None
                else deterministic_uniform_coin(
                    seed_r, int(pos[li]), step, use_block_verification
                )
            )
            if is_greedy:
                t_arg = int(raw_argmax[li])
                accepted = is_valid and (t_arg == d_tok)
                sampled[r, step] = d_tok if accepted else t_arg
                verifying = accepted
                if accepted:
                    acc_len += 1
            elif use_block_verification:
                assert cum_log_p is not None and residual_mass is not None
                p_joint = float(torch.exp(cum_log_p[li]))
                next_d = int(next_draft[li + 1]) if step < n_draft - 1 else -1
                if next_d >= 0:
                    rm_next = float(residual_mass[li + 1])
                    denom = rm_next + 1.0 - p_joint
                    h = (rm_next / denom) if denom > 0.0 else 1.0
                else:
                    h = p_joint
                if u <= h:
                    acc_len = step + 1
                sampled[r, step] = d_tok
            else:
                accepted = is_valid and (
                    float(target_lp[li]) > float(np.log(u)) + float(draft_lp[li])
                )
                sampled[r, step] = d_tok
                verifying = accepted
                if accepted:
                    acc_len += 1

        num_sampled[r] = acc_len + 1
        r_row = s_i + acc_len
        is_b = r_row == e_i - 1
        if is_greedy and not is_b:
            continue
        rej_tok = int(next_draft[r_row])
        if is_b or rej_tok < 0:
            res_l = x[r_row]
        elif full_draft_logits is not None:
            dx = full_draft_logits[req_s, acc_len].to(torch.float32) / float(
                draft_temperature[req_s]
            )
            tlp = x[r_row] - target_lse[r_row]
            if use_block_verification and acc_len > 0:
                assert cum_log_p is not None
                tlp = tlp + cum_log_p[r_row - 1]
            dlp = dx - draft_lse[r_row]
            t_fin = x[r_row] > -float("inf")
            ratio = torch.where(t_fin, torch.exp(dlp - tlp), torch.ones_like(tlp))
            res_l = torch.where(
                t_fin & (ratio < 1.0),
                tlp + torch.log1p(-ratio.clamp(max=1.0 - 1e-7)),
                -float("inf"),
            )
        else:
            res_l = torch.where(all_gids != rej_tok, x[r_row], -float("inf"))

        if temp_r != 0.0:
            noise = deterministic_gumbel_noise(
                torch.tensor([seed_r], dtype=torch.int64),
                torch.tensor([int(pos[r_row])], dtype=torch.int64),
                all_gids,
                is_drafting=False,
                use_fp64=use_fp64,
            )[0]
            res_cast = res_l.to(noise.dtype)
            scored = torch.where(
                res_cast > -float("inf"), res_cast + noise, -float("inf")
            )
        else:
            scored = res_l
        best_val = float(scored.max().item())
        if not is_b and best_val == -float("inf"):
            sampled[r, acc_len] = int(raw_argmax[r_row])
        else:
            sampled[r, acc_len] = int(scored.argmax().item())

    return _FullRefResult(
        sampled=sampled,
        num_sampled=num_sampled,
        target_lse=target_lse,
        draft_lse=draft_lse,
        target_logprob=target_lp,
        draft_logprob=draft_lp,
        cum_log_p=cum_log_p,
        residual_mass=residual_mass,
    )


@pytest.mark.parametrize("tp_size", [2, 8])
@pytest.mark.parametrize("vocab_size", [2048, 2053])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "regime", ["peaked_tier1", "flat_tier2", "ties_boundary", "open_tail"]
)
def test_tp_vocab_sharded_top_p_parity(
    tp_size: int, vocab_size: int, dtype: torch.dtype, regime: str
) -> None:
    """2-tier / 2-launch split-row distributed Top-P matches full-vocab
    `apply_top_k_top_p_pytorch` across peaked, flat, tie-heavy, and tail regimes."""
    g = torch.Generator().manual_seed(101 + vocab_size + tp_size)
    rows = 8
    logits = torch.randn((rows, vocab_size), generator=g) * 1.5
    top_p = torch.tensor(
        [0.9, 0.95, 0.5, 0.85, 0.99, 0.2, 0.95, 0.7], dtype=torch.float32
    )
    temps = torch.tensor([1.0, 0.8, 1.0, 1.2, 0.7, 0.9, 1.0, 0.6], dtype=torch.float32)

    if regime == "peaked_tier1":
        # Sharp LLM-like peaks: nucleus fits inside top-16 per rank (Tier-1).
        peaks = torch.randint(0, vocab_size, (rows, 4), generator=g)
        logits.scatter_(1, peaks, torch.rand((rows, 4), generator=g) * 3.0 + 12.0)
        top_p = torch.full((rows,), 0.9)
    elif regime == "flat_tier2":
        # High-entropy flat distribution -> nucleus spans hundreds of tokens -> Tier-2.
        logits = torch.randn((rows, vocab_size), generator=g) * 0.4
        top_p = torch.full((rows,), 0.95)
    elif regime == "ties_boundary":
        # Massive identical logits crossing the top-p threshold across TP ranks.
        logits = torch.zeros((rows, vocab_size), dtype=torch.float32)
        logits[0, :50] = 2.0
        logits[1, :] = 1.5  # Every single token in vocab is tied!
        logits[2, ::3] = 3.0
        top_p = torch.tensor([0.5, 0.37, 0.62, 0.9, 0.25, 0.8, 0.5, 0.95])
        temps = torch.ones(rows)
    elif regime == "open_tail":
        # Peak sits >18 nats above a huge flat plateau so top_p=0.999999 hits open tail.
        logits = torch.full((rows, vocab_size), -18.5, dtype=torch.float32)
        logits[:, 7] = 0.0
        # Add 18.5-nat gap with large tail mass (> 1e-4 total mass from 2048 tokens)
        logits[:, 100:] = -17.0
        top_p = torch.full((rows,), 0.99999)
        temps = torch.ones(rows)

    logits = logits.to(dtype)
    layouts = _make_layouts(vocab_size, tp_size)
    shards = _slice_vocab_shards(logits, layouts)

    scaled_full = logits.to(torch.float32) / temps.unsqueeze(1)
    ref_filtered = _exact_top_p_reference(scaled_full, top_p)
    ref_kept = ref_filtered > -float("inf")
    ref_post_lse = torch.logsumexp(ref_filtered, dim=-1)
    # Also cross-check post-top-p LSE against vLLM's `apply_top_k_top_p_pytorch`.
    pt_filtered = apply_top_k_top_p_pytorch(
        scaled_full.clone(), k=None, p=top_p, allow_cpu_sync=True
    )
    pt_post_lse = torch.logsumexp(pt_filtered, dim=-1)
    gmax_full = scaled_full.amax(dim=-1)
    glse_full = torch.logsumexp(scaled_full, dim=-1)
    active = torch.ones(rows, dtype=torch.bool)

    def run_rank(r: int, coll):
        lay = layouts[r]
        cutoff = compute_vocab_sharded_top_p(
            local_logits=shards[r],
            row_temp=temps,
            global_max=gmax_full,
            global_lse=glse_full,
            row_top_p=top_p,
            active_mask=active,
            vocab_start=lay.vocab_start,
            valid_width=lay.valid_width,
            vocab_size=vocab_size,
            collective=coll,
        )
        # Reconstruct this rank's local kept mask using the returned (tau_val, tau_id).
        if lay.valid_width > 0:
            sx = shards[r][:, : lay.valid_width].to(torch.float32) / temps.unsqueeze(1)
            gids = torch.arange(lay.vocab_start, lay.vocab_start + lay.valid_width)
            local_keep = (sx > cutoff.tau_val.unsqueeze(1)) | (
                (sx == cutoff.tau_val.unsqueeze(1))
                & (gids.unsqueeze(0) <= cutoff.tau_id.unsqueeze(1))
            )
        else:
            local_keep = torch.empty((rows, 0), dtype=torch.bool)
        return cutoff, local_keep

    rank_outs, _ = _run_tp(tp_size, run_rank)
    cutoff0 = rank_outs[0][0]
    for r in range(1, tp_size):
        assert torch.equal(rank_outs[r][0].tau_val, cutoff0.tau_val)
        assert torch.equal(rank_outs[r][0].tau_id, cutoff0.tau_id)
        assert torch.equal(rank_outs[r][0].post_lse, cutoff0.post_lse)

    if regime == "peaked_tier1":
        assert not cutoff0.used_fallback
    elif regime == "flat_tier2":
        assert cutoff0.used_fallback

    got_kept = torch.cat([o[1] for o in rank_outs], dim=-1)
    assert got_kept.shape == ref_kept.shape
    # Post-top-p LSE must match FP64 exact ground truth within 1e-5 across all regimes.
    torch.testing.assert_close(cutoff0.post_lse, ref_post_lse, rtol=1e-5, atol=1e-5)
    # Also cross-check against vLLM's FP32 `apply_top_k_top_p_pytorch` where FP32
    # cumsum itself doesn't drift on 1e-8 open-tail elements.
    if regime != "open_tail":
        torch.testing.assert_close(cutoff0.post_lse, pt_post_lse, rtol=1e-5, atol=1e-5)
    mismatched_tokens = int((got_kept != ref_kept).sum().item())
    if regime in ("peaked_tier1", "ties_boundary"):
        assert mismatched_tokens == 0, f"regime={regime} mismatch={mismatched_tokens}"
    elif regime == "flat_tier2":
        assert mismatched_tokens <= rows, (
            f"regime={regime} mismatch={mismatched_tokens}"
        )
    else:
        # open_tail has 1948 identical -17.0 tokens each weighing 4.14e-8 (<1 ULP
        # of fp32 at 1.0 = 5.96e-8), so fp32 LSE rounding shifts the cut by ~14
        # tail tokens (<1% of vocab) while kept mass / post_lse stay within 1e-5.
        assert mismatched_tokens <= rows * 20, (
            f"regime={regime} mismatch={mismatched_tokens}"
        )


@pytest.mark.parametrize("use_block", [False, True])
@pytest.mark.parametrize("has_draft_logits", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vocab_size", [2048, 2053])
def test_tp8_vocab_sharded_rejection_sample_mixed_batch_parity(
    use_block: bool, has_draft_logits: bool, dtype: torch.dtype, vocab_size: int
) -> None:
    """Full TP=8 mixed-batch parity (greedy T=0 + T>0/top_p=1 + T>0/top_p<1
    peaked + T>0/top_p<1 flat + placeholder drafts) against full-vocab baseline."""
    tp_size = 8
    max_num_reqs = 12
    k_spec = 5
    num_reqs = 5
    layouts = _make_layouts(vocab_size, tp_size)

    g = torch.Generator().manual_seed(77 + int(use_block) * 10 + int(has_draft_logits))
    idx_mapping = torch.tensor([2, 7, 0, 11, 5], dtype=torch.int32)
    # Variable draft lengths per request (adaptive verification compatible).
    draft_lens = [5, 5, 4, 5, 3]
    num_logits_per_req = [1 + d for d in draft_lens]
    cu = torch.tensor([0] + np.cumsum(num_logits_per_req).tolist(), dtype=torch.int32)
    num_logits = int(cu[-1])

    expanded_idx = torch.cat(
        [idx_mapping[r].repeat(num_logits_per_req[r]) for r in range(num_reqs)]
    )
    expanded_pos = torch.cat(
        [
            torch.arange(num_logits_per_req[r], dtype=torch.int32)
            for r in range(num_reqs)
        ]
    )
    pos = torch.arange(100, 100 + num_logits, dtype=torch.int64)

    # Mixed sampling parameters:
    # req 0: greedy (T=0.0, top_p=0.9 ignored)
    # req 1: stochastic, top_p=1.0, T=0.8
    # req 2: stochastic, peaked top_p=0.9, T=1.0
    # req 3: stochastic, flat top_p=0.95, T=1.4 (triggers Tier-2 histogram!)
    # req 4: stochastic, top_p=0.85, T=0.7 with placeholder -1 trailing draft
    temperature = torch.ones(max_num_reqs, dtype=torch.float32)
    draft_temperature = torch.ones(max_num_reqs, dtype=torch.float32)
    top_p = torch.ones(max_num_reqs, dtype=torch.float32)
    seeds = torch.arange(1000, 1000 + max_num_reqs, dtype=torch.int64)

    temps_req = [0.0, 0.8, 1.0, 1.4, 0.7]
    dtemps_req = [0.0, 0.8, 0.9, 1.2, 0.7]
    topp_req = [0.9, 1.0, 0.9, 0.95, 0.85]
    for r in range(num_reqs):
        slot = int(idx_mapping[r])
        temperature[slot] = temps_req[r]
        draft_temperature[slot] = dtemps_req[r]
        top_p[slot] = topp_req[r]

    full_target = torch.randn((num_logits, vocab_size), generator=g) * 1.8
    # Give req 0/1/2/4 peaked logits so greedy & stochastic accept several drafts.
    for r in (0, 1, 2, 4):
        s_i, e_i = int(cu[r]), int(cu[r + 1])
        peaks = torch.randint(0, vocab_size, (e_i - s_i, 4), generator=g)
        full_target[s_i:e_i].scatter_add_(1, peaks, torch.full((e_i - s_i, 4), 8.5))
    # Give req 3 a flatter distribution so Tier-2 histogram runs alongside Tier-1.
    full_target[int(cu[3]) : int(cu[4])] = (
        torch.randn((int(cu[4] - cu[3]), vocab_size), generator=g) * 0.35
    )
    full_target = full_target.to(dtype)

    full_draft = None
    if has_draft_logits:
        full_draft = (
            torch.randn((max_num_reqs, k_spec, vocab_size), generator=g) * 1.5
        ).to(dtype)
        # Align draft peaks roughly with target peaks so acceptance rate is nontrivial.
        for r in range(num_reqs):
            s_i, e_i = int(cu[r]), int(cu[r + 1])
            slot = int(idx_mapping[r])
            for step in range(e_i - s_i - 1):
                full_draft[slot, step] = (
                    full_target[s_i + step].float()
                    + torch.randn(vocab_size, generator=g) * 0.4
                ).to(dtype)

    # Draft sampled tokens: pick target argmax for half the steps and random for others.
    draft_sampled = torch.zeros(num_logits, dtype=torch.int32)
    for r in range(num_reqs):
        s_i, e_i = int(cu[r]), int(cu[r + 1])
        for step in range(e_i - s_i - 1):
            if step < 2:
                draft_sampled[s_i + step + 1] = int(full_target[s_i + step].argmax())
            else:
                draft_sampled[s_i + step + 1] = int(
                    torch.randint(0, vocab_size, (1,), generator=g).item()
                )
    # Mark last draft of req 4 as placeholder (-1).
    draft_sampled[int(cu[5]) - 1] = -1

    coins = torch.rand(num_logits, generator=g).clamp(min=1e-6, max=0.999999)

    ref = _full_vocab_reference_rejection_sample(
        full_target,
        full_draft,
        draft_sampled,
        cu,
        pos,
        idx_mapping,
        expanded_idx,
        expanded_pos,
        temperature,
        seeds,
        k_spec,
        top_p=top_p,
        draft_temperature=draft_temperature,
        use_block_verification=use_block,
        uniform_coins=coins,
    )

    target_shards = _slice_vocab_shards(full_target, layouts)
    draft_shards = (
        _slice_vocab_shards(full_draft, layouts) if full_draft is not None else None
    )

    def run_rank(r: int, coll) -> VocabShardVerifyResult:
        lay = layouts[r]
        d_cache = None
        if draft_shards is not None:
            d_cache = DraftLogitsCache(
                max_num_reqs,
                k_spec,
                lay.shard_width,
                dtype=dtype,
                fill=-float("inf"),
                device="cpu",
                vocab_sharded=True,
                vocab_start=lay.vocab_start,
                valid_vocab_width=lay.valid_width,
            )
            d_cache.values.copy_(draft_shards[r])
        return vocab_sharded_rejection_sample(
            local_target_logits=target_shards[r],
            draft_logits_cache=d_cache,
            draft_sampled=draft_sampled,
            cu_num_logits=cu,
            pos=pos,
            idx_mapping=idx_mapping,
            expanded_idx_mapping=expanded_idx,
            expanded_local_pos=expanded_pos,
            temperature=temperature,
            seeds=seeds,
            num_speculative_steps=k_spec,
            layout=lay,
            collective=coll,
            top_p=top_p,
            draft_temperature=draft_temperature,
            use_block_verification=use_block,
            uniform_coins=coins,
        )

    rank_results, _ = _run_tp(tp_size, run_rank)
    got = rank_results[0]
    assert got.topp_used_fallback

    # All 8 ranks must produce bitwise-identical outputs.
    for r in range(1, tp_size):
        assert torch.equal(rank_results[r].sampled, got.sampled)
        assert torch.equal(rank_results[r].num_sampled, got.num_sampled)

    # Greedy request (req 0): strict 0-ULP identity.
    n0 = int(ref.num_sampled[0])
    assert int(got.num_sampled[0]) == n0
    assert torch.equal(got.sampled[0, :n0], ref.sampled[0, :n0])

    # Stochastic requests: exact accepted tokens + resampled token + <1e-5 stats.
    assert torch.equal(got.num_sampled, ref.num_sampled)
    for r in range(num_reqs):
        nr = int(ref.num_sampled[r])
        assert torch.equal(got.sampled[r, :nr], ref.sampled[r, :nr]), (
            f"req {r}: got={got.sampled[r, :nr].tolist()} "
            f"ref={ref.sampled[r, :nr].tolist()}"
        )

    stoch_rows = temperature[expanded_idx.to(torch.int64)] > 0.0
    torch.testing.assert_close(
        got.target_lse[stoch_rows], ref.target_lse[stoch_rows], rtol=1e-5, atol=1e-5
    )
    if has_draft_logits:
        non_bonus_stoch = stoch_rows & (
            torch.tensor(
                [
                    i not in (int(cu[r + 1]) - 1 for r in range(num_reqs))
                    for i in range(num_logits)
                ]
            )
        )
        torch.testing.assert_close(
            got.draft_lse[non_bonus_stoch],
            ref.draft_lse[non_bonus_stoch],
            rtol=1e-5,
            atol=1e-5,
        )
    finite_tlp = ref.target_logprob > -1e30
    assert torch.equal(got.target_logprob > -1e30, finite_tlp)
    if bool(finite_tlp.any()):
        torch.testing.assert_close(
            got.target_logprob[finite_tlp],
            ref.target_logprob[finite_tlp],
            rtol=1e-5,
            atol=1e-5,
        )
    if use_block:
        assert got.cum_log_p is not None and ref.cum_log_p is not None
        assert got.residual_mass is not None and ref.residual_mass is not None
        torch.testing.assert_close(got.cum_log_p, ref.cum_log_p, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            got.residual_mass, ref.residual_mass, rtol=1e-5, atol=1e-5
        )


def test_tp8_vocab_sharded_empty_residual_fallback_never_emits_bos() -> None:
    """When every residual logit becomes -inf on a rejected step (e.g., single-token
    target support matching the rejected draft or FP32 LSE rounding), resample
    falls back to the global target argmax (commit a1ea7d99) instead of BOS=0."""
    tp_size = 8
    vocab_size = 1024
    layouts = _make_layouts(vocab_size, tp_size)
    target_tok = 777  # Lives on rank 6, not rank 0.
    full_target = torch.full((2, vocab_size), -float("inf"))
    full_target[0, target_tok] = 5.0
    full_target[1, target_tok] = 5.0

    draft_sampled = torch.tensor([0, target_tok], dtype=torch.int32)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    pos = torch.tensor([10, 11], dtype=torch.int64)
    idx_map = torch.tensor([0], dtype=torch.int32)
    exp_idx = torch.tensor([0, 0], dtype=torch.int32)
    exp_pos = torch.tensor([0, 1], dtype=torch.int32)
    temp = torch.tensor([1.0], dtype=torch.float32)
    seeds = torch.tensor([12345], dtype=torch.int64)
    # Coin slightly above 1.0 simulates FP32 LSE rounding rejecting the sole
    # target support token so residual_logits is all -inf across every rank.
    coins = torch.tensor([1.0 + 1e-6, 0.5], dtype=torch.float32)
    t_shards = _slice_vocab_shards(full_target, layouts)

    def run_rank(r: int, coll):
        lay = layouts[r]
        return vocab_sharded_rejection_sample(
            local_target_logits=t_shards[r],
            draft_logits_cache=None,
            draft_sampled=draft_sampled,
            cu_num_logits=cu,
            pos=pos,
            idx_mapping=idx_map,
            expanded_idx_mapping=exp_idx,
            expanded_local_pos=exp_pos,
            temperature=temp,
            seeds=seeds,
            num_speculative_steps=1,
            layout=lay,
            collective=coll,
            use_block_verification=True,
            uniform_coins=coins,
        )

    res_all, _ = _run_tp(tp_size, run_rank)
    assert int(res_all[0].num_sampled[0]) == 1
    assert int(res_all[0].sampled[0, 0]) == target_tok


def test_tp8_vocab_sharded_dspark_markov_chain_0ulp_parity() -> None:
    """Vocab-sharded DSpark sequential Markov drafting matches full-vocab
    0-ULP in both drafted token IDs and cached `DraftLogitsCache` values."""
    tp_size = 8
    vocab_size = 2053
    rank_dim = 64
    num_reqs = 6
    max_reqs = 10
    n_spec = 5
    layouts = _make_layouts(vocab_size, tp_size)

    g = torch.Generator().manual_seed(2026)
    base_full = torch.randn(
        (num_reqs, n_spec, vocab_size), generator=g, dtype=torch.bfloat16
    )
    w1 = torch.randn((vocab_size, rank_dim), generator=g, dtype=torch.bfloat16) * 0.2
    w2 = torch.randn((vocab_size, rank_dim), generator=g, dtype=torch.bfloat16) * 0.2
    anchor = torch.randint(0, vocab_size, (num_reqs,), generator=g, dtype=torch.int64)
    # Include a padding slot (-1) to verify inert writes.
    idx_map = torch.tensor([0, 3, 7, 2, 9, -1], dtype=torch.int64)
    sample_pos = torch.arange(50, 50 + num_reqs * n_spec, dtype=torch.int64).view(
        num_reqs, n_spec
    )
    temperature = torch.tensor(
        [0.0, 0.8, 1.0, 0.6, 0.0, 1.2, 0.9, 0.7, 1.0, 1.5], dtype=torch.float32
    )
    seeds = torch.arange(500, 500 + max_reqs, dtype=torch.int64)

    # Full-vocab reference Markov chain.
    ref_cache = torch.full(
        (max_reqs, n_spec, vocab_size), -float("inf"), dtype=torch.bfloat16
    )
    ref_tokens = torch.zeros((num_reqs, n_spec), dtype=torch.int64)
    all_gids = torch.arange(vocab_size, dtype=torch.int64)
    prev_ref = anchor.clone()
    for step in range(n_spec):
        emb = w1[prev_ref]
        bias = F.linear(emb, w2)
        combined = (base_full[:, step].float() + bias.float()).to(torch.bfloat16)
        for r in range(num_reqs):
            slot = int(idx_map[r])
            if slot >= 0:
                ref_cache[slot, step] = combined[r]
        safe_idx = idx_map.clamp(min=0)
        req_t = torch.where(idx_map >= 0, temperature[safe_idx], 0.0)
        scaled = combined.float()
        nz = (req_t != 0.0) & (req_t != 1.0)
        scaled = torch.where(
            nz.unsqueeze(1), scaled / torch.where(nz, req_t, 1.0).unsqueeze(1), scaled
        )
        step_seeds = torch.where(idx_map >= 0, seeds[safe_idx] ^ (step << 32), 0)
        noise = deterministic_gumbel_noise(
            step_seeds, sample_pos[:, step] - 1, all_gids, is_drafting=True
        )
        scored = torch.where((req_t != 0.0).unsqueeze(1), scaled + noise, scaled)
        prev_ref = scored.argmax(dim=-1)
        ref_tokens[:, step] = prev_ref

    base_shards = _slice_vocab_shards(base_full, layouts)

    def run_rank(r: int, coll):
        lay = layouts[r]
        cache = DraftLogitsCache(
            max_reqs,
            n_spec,
            lay.shard_width,
            dtype=torch.bfloat16,
            fill=-float("inf"),
            device="cpu",
            vocab_sharded=True,
            vocab_start=lay.vocab_start,
            valid_vocab_width=lay.valid_width,
        )
        w2_shard = w2[lay.vocab_start : lay.vocab_start + lay.valid_width]
        prev = anchor.clone()
        toks = torch.zeros((num_reqs, n_spec), dtype=torch.int64)
        for step in range(n_spec):
            emb = w1[prev]
            bias_s = (
                F.linear(emb, w2_shard)
                if lay.valid_width > 0
                else emb.new_empty((num_reqs, 0))
            )
            prev = vocab_sharded_markov_step_sample(
                base_logits_shard=base_shards[r][:, step],
                bias_shard=bias_s,
                idx_map=idx_map,
                sample_pos=sample_pos[:, step],
                step=step,
                temperature=temperature,
                seeds=seeds,
                draft_logits_cache=cache,
                layout=lay,
                collective=coll,
            )
            toks[:, step] = prev
        return toks, cache.values[:, :, : lay.valid_width]

    outs, _ = _run_tp(tp_size, run_rank)
    for r in range(tp_size):
        assert torch.equal(outs[r][0], ref_tokens)
    rebuilt_cache = torch.cat([o[1] for o in outs], dim=-1)
    assert torch.equal(rebuilt_cache, ref_cache)


def test_tp8_dsv41_real_vocab_comm_bytes_reduction() -> None:
    """Measure exact per-rank communication bytes at real DeepSeek-V4.1 geometry
    (`vocab_size=129,280`, `TP=8`, `shard_width=16,160`, BF16) vs
    `all_to_all_vocab_shards` (`(7/8) * N * 16,160 * 2 B`)."""
    tp_size = 8
    vocab_size = 129_280
    shard_width = vocab_size // tp_size
    assert shard_width == 16_160
    layouts = _make_layouts(vocab_size, tp_size)

    num_reqs = 4
    k_spec = 5
    num_logits = num_reqs * (k_spec + 1)  # 24 verify rows
    baseline_verify_a2a_bytes = int(
        (tp_size - 1) / tp_size * num_logits * shard_width * 2
    )

    g = torch.Generator().manual_seed(42)
    cu = torch.arange(0, num_logits + 1, k_spec + 1, dtype=torch.int32)
    idx_map = torch.arange(num_reqs, dtype=torch.int32)
    exp_idx = idx_map.repeat_interleave(k_spec + 1)
    exp_pos = torch.arange(k_spec + 1, dtype=torch.int32).repeat(num_reqs)
    pos = torch.arange(num_logits, dtype=torch.int64)
    draft_sampled = torch.randint(
        0, vocab_size, (num_logits,), generator=g, dtype=torch.int32
    )
    temps = torch.ones(num_reqs, dtype=torch.float32)
    seeds = torch.arange(num_reqs, dtype=torch.int64)

    # Peaked shards (realistic LLM decode) and flat shards (worst-case Tier-2).
    peaked_shards = [
        torch.randn((num_logits, shard_width), generator=g, dtype=torch.bfloat16)
        for _ in range(tp_size)
    ]
    peaked_shards[0][:, 0] = 17.0  # Strong peak (~99% mass) -> Tier-1 fast-path hits.
    flat_shards = [
        (torch.randn((num_logits, shard_width), generator=g) * 0.25).to(torch.bfloat16)
        for _ in range(tp_size)
    ]
    draft_shards = [
        torch.randn((num_reqs, k_spec, shard_width), generator=g, dtype=torch.bfloat16)
        for _ in range(tp_size)
    ]

    def measure_verify(shards_list, top_p_val: float):
        tp_vec = torch.full((num_reqs,), top_p_val, dtype=torch.float32)

        def run_rank(r: int, coll):
            lay = layouts[r]
            d_cache = DraftLogitsCache(
                num_reqs,
                k_spec,
                shard_width,
                dtype=torch.bfloat16,
                fill=-float("inf"),
                device="cpu",
                vocab_sharded=True,
                vocab_start=lay.vocab_start,
                valid_vocab_width=lay.valid_width,
            )
            d_cache.values.copy_(draft_shards[r])
            return vocab_sharded_rejection_sample(
                local_target_logits=shards_list[r],
                draft_logits_cache=d_cache,
                draft_sampled=draft_sampled,
                cu_num_logits=cu,
                pos=pos,
                idx_mapping=idx_map,
                expanded_idx_mapping=exp_idx,
                expanded_local_pos=exp_pos,
                temperature=temps,
                seeds=seeds,
                num_speculative_steps=k_spec,
                layout=lay,
                collective=coll,
                top_p=tp_vec,
                use_block_verification=True,
            )

        res_all, hub = _run_tp(tp_size, run_rank)
        return res_all[0], hub.bytes_sent_per_rank[0], hub.collective_calls_per_rank[0]

    res_no_topp, bytes_no_topp, calls_no_topp = measure_verify(peaked_shards, 1.0)
    res_t1_topp, bytes_t1_topp, calls_t1_topp = measure_verify(peaked_shards, 0.95)
    res_t2_topp, bytes_t2_topp, calls_t2_topp = measure_verify(flat_shards, 0.95)

    assert not res_no_topp.topp_used_fallback
    assert not res_t1_topp.topp_used_fallback
    assert res_t2_topp.topp_used_fallback

    # top_p == 1.0: 3 tiny collectives, >500x byte reduction vs all_to_all_vocab_shards.
    assert calls_no_topp == 3
    assert bytes_no_topp * 500 < baseline_verify_a2a_bytes
    # top_p < 1.0 Tier-1 fast-path: still only 3 collectives, >100x byte reduction!
    assert calls_t1_topp == 3
    assert bytes_t1_topp * 100 < baseline_verify_a2a_bytes
    # top_p < 1.0 Tier-2 flat worst-case: still >20x byte reduction!
    assert bytes_t2_topp * 20 < baseline_verify_a2a_bytes

    # Draft Markov (5 steps): compare against Draft all_to_all_vocab_shards.
    num_draft_rows = num_reqs * k_spec
    baseline_draft_a2a_bytes = int(
        (tp_size - 1) / tp_size * num_draft_rows * shard_width * 2
    )

    def run_draft_rank(r: int, coll):
        lay = layouts[r]
        d_cache = DraftLogitsCache(
            num_reqs,
            k_spec,
            shard_width,
            dtype=torch.bfloat16,
            fill=-float("inf"),
            device="cpu",
            vocab_sharded=True,
            vocab_start=lay.vocab_start,
            valid_vocab_width=lay.valid_width,
        )
        base = draft_shards[r]
        bias = torch.zeros((num_reqs, shard_width), dtype=torch.bfloat16)
        for step in range(k_spec):
            vocab_sharded_markov_step_sample(
                base_logits_shard=base[:, step],
                bias_shard=bias,
                idx_map=idx_map.to(torch.int64),
                sample_pos=torch.full((num_reqs,), 10 + step, dtype=torch.int64),
                step=step,
                temperature=temps,
                seeds=seeds,
                draft_logits_cache=d_cache,
                layout=lay,
                collective=coll,
            )

    _, draft_hub = _run_tp(tp_size, run_draft_rank)
    assert draft_hub.collective_calls_per_rank[0] == k_spec
    assert draft_hub.bytes_sent_per_rank[0] * 1000 < baseline_draft_a2a_bytes


def test_vocab_sharded_single_token_sample_and_gating(monkeypatch) -> None:
    """Single-token sampling parity + opt-in env default + fallback gating."""
    assert envs.VLLM_DSPARK_VOCAB_SHARDED_VERIFY is False

    tp_size = 4
    vocab_size = 512
    layouts = _make_layouts(vocab_size, tp_size)
    g = torch.Generator().manual_seed(9)
    logits = torch.randn((3, vocab_size), generator=g)
    temps = torch.tensor([0.0, 1.0, 0.8], dtype=torch.float32)
    top_p = torch.tensor([1.0, 0.9, 1.0], dtype=torch.float32)
    seeds = torch.tensor([11, 22, 33], dtype=torch.int64)
    idx_map = torch.tensor([0, 1, 2], dtype=torch.int32)
    pos = torch.tensor([5, 6, 7], dtype=torch.int64)

    shards = _slice_vocab_shards(logits, layouts)
    ref = _full_vocab_reference_rejection_sample(
        logits,
        None,
        torch.full((3,), -1, dtype=torch.int32),
        torch.arange(4, dtype=torch.int32),
        pos,
        idx_map,
        idx_map,
        torch.zeros(3, dtype=torch.int32),
        temps,
        seeds,
        0,
        top_p=top_p,
    )

    def run_rank(r: int, coll):
        return vocab_sharded_sample(
            shards[r], idx_map, pos, temps, seeds, layouts[r], coll, top_p=top_p
        )[0]

    outs, _ = _run_tp(tp_size, run_rank)
    assert torch.equal(outs[0], ref.sampled[:, 0])

    # Verify opt-in flag gating and can_verify_step fallback checks.
    fake_lm_head = SimpleNamespace(
        tp_size=8,
        num_embeddings_per_partition=16160,
        shard_indices=SimpleNamespace(
            num_added_elements_padded=0,
            org_vocab_start_index=0,
            num_org_elements=16160,
        ),
    )
    fake_model = SimpleNamespace(lm_head=fake_lm_head, compute_logits_local=lambda x: x)
    fake_vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        watermark_config=None,
        model_config=SimpleNamespace(get_vocab_size=lambda: 129280),
    )
    assert (
        resolve_dspark_vocab_shard_layout(
            fake_vllm_cfg, fake_model, None, tp_rank=0, tp_size=8
        )
        is None
    )
    monkeypatch.setenv("VLLM_DSPARK_VOCAB_SHARDED_VERIFY", "1")
    lay = resolve_dspark_vocab_shard_layout(
        fake_vllm_cfg, fake_model, None, tp_rank=0, tp_size=8
    )
    assert lay is not None and lay.shard_width == 16160

    # Multimodal VL wrapper (e.g. DeepseekV41ForConditionalGeneration) stores
    # lm_head on `model.language_model.lm_head` while exposing compute_logits_local.
    fake_vl_model = SimpleNamespace(
        language_model=SimpleNamespace(lm_head=fake_lm_head),
        compute_logits_local=lambda x: x,
    )
    lay_vl = resolve_dspark_vocab_shard_layout(
        fake_vllm_cfg, fake_vl_model, None, tp_rank=0, tp_size=8
    )
    assert lay_vl == lay

    # can_verify_step must reject grammar/logprobs/penalties/min_p/top_k.
    verifier = VocabShardedVerifier(
        lay, collective=SimpleNamespace(tp_rank=0, tp_size=8)
    )  # type: ignore[arg-type]
    batch = SimpleNamespace(idx_mapping_np=np.array([0, 1]), num_draft_tokens=0)

    def _make_sampler(**overrides: Any):
        lb = SimpleNamespace(use_logit_bias=np.zeros(4, dtype=bool))
        pen = SimpleNamespace(use_penalty=np.zeros(4, dtype=bool))
        bw = SimpleNamespace(
            num_bad_words=SimpleNamespace(np=np.zeros(4, dtype=np.int32))
        )
        tb = SimpleNamespace(enabled=True, use_thinking_budget=np.zeros(4, dtype=bool))
        states = SimpleNamespace(
            min_p=SimpleNamespace(np=np.zeros(4, dtype=np.float32)),
            top_k=SimpleNamespace(np=np.full(4, 129280, dtype=np.int32)),
        )
        s = SimpleNamespace(
            compute_nans=False,
            return_sampling_mask=False,
            trace_replay_state=None,
            logits_processors=[lb, pen, bw],
            thinking_budget_state=tb,
            sampling_states=states,
            get_logprobs_dims=lambda idx: None,
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        return s

    s_ok = _make_sampler()
    assert verifier.can_verify_step(batch, None, None, s_ok, None)
    assert not verifier.can_verify_step(batch, object(), None, s_ok, None)
    assert not verifier.can_verify_step(batch, None, torch.tensor([1]), s_ok, None)
    assert not verifier.can_verify_step(
        batch, None, None, _make_sampler(get_logprobs_dims=lambda idx: (5, 0)), None
    )
    s_minp = _make_sampler()
    s_minp.sampling_states.min_p.np[1] = 0.05
    assert not verifier.can_verify_step(batch, None, None, s_minp, None)
    s_topk = _make_sampler()
    s_topk.sampling_states.top_k.np[0] = 50
    assert not verifier.can_verify_step(batch, None, None, s_topk, None)

    # Disabled thinking_budget_state omits `use_thinking_budget` completely.
    s_tb_disabled = _make_sampler(thinking_budget_state=SimpleNamespace(enabled=False))
    assert verifier.can_verify_step(batch, None, None, s_tb_disabled, None)


def test_vocab_sharded_all_nan_logits_never_emit_oob_token() -> None:
    """Regression for #447: all-NaN warmup logits must fall back to valid token 0
    (never sentinel `vocab_size`), preventing OOB in downstream nn.Embedding."""
    tp_size = 8
    vocab_size = 2053
    layouts = _make_layouts(vocab_size, tp_size)
    logits = torch.full((2, vocab_size), float("nan"), dtype=torch.bfloat16)
    shards = _slice_vocab_shards(logits, layouts)
    idx_map = torch.tensor([0, 1], dtype=torch.int32)
    pos = torch.tensor([10, 20], dtype=torch.int64)
    temps = torch.zeros(4, dtype=torch.float32)
    seeds = torch.tensor([1, 2, 3, 4], dtype=torch.int64)

    def run_sample(r: int, coll):
        return vocab_sharded_sample(
            shards[r], idx_map, pos, temps, seeds, layouts[r], coll
        )[0]

    outs, _ = _run_tp(tp_size, run_sample)
    toks = outs[0]
    assert toks.shape == (2,)
    assert torch.all((toks >= 0) & (toks < vocab_size))
    assert torch.equal(toks, torch.zeros(2, dtype=torch.int64))
    emb = torch.nn.Embedding(vocab_size, 16)
    assert emb(toks).shape == (2, 16)

    # Same guarantee on Markov step sampling (all-NaN base + bias -> token 0).
    bias = torch.zeros((2, vocab_size), dtype=torch.bfloat16)
    bias_shards = _slice_vocab_shards(bias, layouts)

    def run_markov(r: int, coll):
        return vocab_sharded_markov_step_sample(
            shards[r],
            bias_shards[r][:, : layouts[r].valid_width],
            idx_map,
            pos,
            step=0,
            temperature=temps,
            seeds=seeds,
            draft_logits_cache=None,
            layout=layouts[r],
            collective=coll,
        )

    m_outs, _ = _run_tp(tp_size, run_markov)
    assert torch.equal(m_outs[0], torch.zeros(2, dtype=torch.int64))


def test_vocab_sharded_resample_handles_zero_draft_temp_and_nan_draft_logits() -> None:
    """Regression for #447: dt_r == 0.0 and NaN draft logits must not divide by zero."""
    tp_size = 4
    vocab_size = 128
    layouts = _make_layouts(vocab_size, tp_size)
    # 1 req with 1 draft token (2 logits rows: step 0 + bonus)
    target = torch.zeros((2, vocab_size), dtype=torch.float32)
    target[0, 5] = 10.0
    target[1, 7] = 10.0
    t_shards = _slice_vocab_shards(target, layouts)

    draft_full = torch.full((4, 1, vocab_size), float("nan"), dtype=torch.float32)
    draft_full[0, 0, 1] = 10.0
    d_shards = [
        DraftLogitsCache(
            4,
            1,
            lay.shard_width,
            dtype=torch.float32,
            fill=-float("inf"),
            device="cpu",
            vocab_sharded=True,
            vocab_start=lay.vocab_start,
            valid_vocab_width=lay.valid_width,
        )
        for lay in layouts
    ]
    for r, lay in enumerate(layouts):
        d_shards[r].values[:, :, : lay.valid_width] = draft_full[
            :, :, lay.vocab_start : lay.vocab_start + lay.valid_width
        ]

    cu = torch.tensor([0, 2], dtype=torch.int32)
    idx_map = torch.tensor([0], dtype=torch.int32)
    exp_idx = torch.tensor([0, 0], dtype=torch.int32)
    exp_pos = torch.tensor([0, 1], dtype=torch.int32)
    pos = torch.tensor([5, 6], dtype=torch.int64)
    draft_sampled = torch.tensor([1, -1], dtype=torch.int64)
    temps = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    draft_temps = torch.zeros(4, dtype=torch.float32)
    seeds = torch.tensor([11, 12, 13, 14], dtype=torch.int64)

    def run_verify(r: int, coll):
        return vocab_sharded_rejection_sample(
            local_target_logits=t_shards[r],
            draft_logits_cache=d_shards[r],
            draft_sampled=draft_sampled,
            cu_num_logits=cu,
            pos=pos,
            idx_mapping=idx_map,
            expanded_idx_mapping=exp_idx,
            expanded_local_pos=exp_pos,
            temperature=temps,
            seeds=seeds,
            num_speculative_steps=1,
            layout=layouts[r],
            collective=coll,
            draft_temperature=draft_temps,
        )

    v_outs, _ = _run_tp(tp_size, run_verify)
    sampled = v_outs[0].sampled
    assert torch.all((sampled >= 0) & (sampled < vocab_size))


def test_sharded_markov_triton_forwards_noncontiguous_strides(monkeypatch) -> None:
    """Regression for #447: strided `idx_map[:, step]` / `sample_pos[:, step]`
    must pass their real stride(0) into `_sharded_markov_step_kernel`."""
    from vllm.v1.worker.gpu.spec_decode import vocab_shard_rejection_kernels as kernels

    num_reqs, n_spec, shard_width = 4, 5, 64
    base = torch.zeros((num_reqs, shard_width), dtype=torch.bfloat16)
    bias = torch.zeros((num_reqs, shard_width), dtype=torch.bfloat16)
    idx_2d = torch.arange(num_reqs * n_spec, dtype=torch.int32).view(num_reqs, n_spec)
    pos_2d = torch.arange(num_reqs * n_spec, dtype=torch.int64).view(num_reqs, n_spec)
    idx_slice = idx_2d[:, 2]
    pos_slice = pos_2d[:, 2]
    assert idx_slice.stride(0) == n_spec and pos_slice.stride(0) == n_spec

    calls: list[tuple[Any, ...]] = []

    class _RecordKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append(args)

            return _launch

    monkeypatch.setattr(kernels, "_sharded_markov_step_kernel", _RecordKernel())
    monkeypatch.setattr(kernels, "_sharded_block_argmax_reduce_kernel", _RecordKernel())
    kernels.launch_sharded_markov_step_triton(
        base_logits_shard=base,
        bias_shard=bias,
        idx_map=idx_slice,
        sample_pos=pos_slice,
        step=2,
        temperature=torch.ones(32, dtype=torch.float32),
        seeds=torch.ones(32, dtype=torch.int64),
        cache_values=None,
        vocab_start=0,
        valid_width=shard_width,
        vocab_size=shard_width * 8,
        use_fp64=False,
    )
    assert len(calls) == 2
    markov_args = calls[0]
    # Signature: base, base_stride, bias, bias_stride, idx_map, idx_map_stride,
    #            sample_pos, sample_pos_stride, ...
    assert markov_args[5] == n_spec
    assert markov_args[7] == n_spec


def _forbid_host_syncs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately on any GPU->CPU sync (.item/.tolist/.cpu/bool/nonzero)."""

    def _boom(name: str):
        def _fn(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(f"Forbidden GPU->CPU sync primitive called: {name}")

        return _fn

    monkeypatch.setattr(torch.Tensor, "item", _boom("Tensor.item"))
    monkeypatch.setattr(torch.Tensor, "tolist", _boom("Tensor.tolist"))
    monkeypatch.setattr(torch.Tensor, "cpu", _boom("Tensor.cpu"))
    monkeypatch.setattr(torch.Tensor, "__bool__", _boom("Tensor.__bool__"))
    monkeypatch.setattr(torch, "nonzero", _boom("torch.nonzero"))


@pytest.mark.parametrize("use_block", [False, True])
@pytest.mark.parametrize("has_draft_logits", [True, False])
@pytest.mark.parametrize("with_top_p", [False, True])
def test_vocab_sharded_verify_zero_host_syncs(
    monkeypatch: pytest.MonkeyPatch,
    use_block: bool,
    has_draft_logits: bool,
    with_top_p: bool,
) -> None:
    """Regression for #49: hot-path vocab_sharded_rejection_sample and
    vocab_sharded_sample must perform ZERO GPU->CPU syncs (.item/.tolist/.cpu/
    bool(tensor)/torch.nonzero) across greedy, stochastic, block, and top_p."""
    tp_size = 4
    vocab_size = 517
    k_spec = 4
    num_reqs = 5
    layouts = _make_layouts(vocab_size, tp_size)

    g = torch.Generator().manual_seed(777)
    n_drafts = [4, 3, 4, 2, 4]
    cu_list = [0]
    for nd in n_drafts:
        cu_list.append(cu_list[-1] + nd + 1)
    num_logits = cu_list[-1]
    cu = torch.tensor(cu_list, dtype=torch.int32)
    idx_map = torch.arange(num_reqs, dtype=torch.int32)
    exp_idx = torch.tensor(
        [r for r, nd in enumerate(n_drafts) for _ in range(nd + 1)], dtype=torch.int32
    )
    exp_pos = torch.tensor(
        [s for nd in n_drafts for s in range(nd + 1)], dtype=torch.int32
    )
    pos = torch.arange(100, 100 + num_logits, dtype=torch.int64)
    temps = torch.tensor([0.0, 0.8, 1.0, 0.7, 0.0], dtype=torch.float32)
    draft_temps = torch.tensor([0.0, 0.8, 0.9, 0.7, 0.0], dtype=torch.float32)
    top_p = (
        torch.tensor([1.0, 0.9, 0.95, 0.85, 0.9], dtype=torch.float32)
        if with_top_p
        else torch.ones(num_reqs, dtype=torch.float32)
    )
    seeds = torch.tensor([11, 22, 33, 44, 55], dtype=torch.int64)

    target_full = torch.randn(
        (num_logits, vocab_size), generator=g, dtype=torch.float32
    )
    # Mix peaked and flat rows when top_p is active to exercise both Tier-1 and Tier-2.
    target_full[0::2, :6] += 6.0
    target_full[1::2] *= 0.2
    target_full = target_full.to(torch.bfloat16)
    t_shards = _slice_vocab_shards(target_full, layouts)

    draft_sampled = torch.randint(
        0, vocab_size, (num_logits,), generator=g, dtype=torch.int64
    )
    # Inject an invalid (-1) draft token mid-request to exercise placeholder rejection.
    draft_sampled[cu_list[2] + 2] = -1

    d_full = (
        torch.randn((num_reqs, k_spec, vocab_size), generator=g, dtype=torch.bfloat16)
        if has_draft_logits
        else None
    )
    d_caches: list[DraftLogitsCache | None] = [None] * tp_size
    if d_full is not None:
        for r, lay in enumerate(layouts):
            cache = DraftLogitsCache(
                num_reqs,
                k_spec,
                lay.shard_width,
                dtype=torch.bfloat16,
                fill=-float("inf"),
                device="cpu",
                vocab_sharded=True,
                vocab_start=lay.vocab_start,
                valid_vocab_width=lay.valid_width,
            )
            if lay.valid_width > 0:
                cache.values[:, :, : lay.valid_width] = d_full[
                    :, :, lay.vocab_start : lay.vocab_start + lay.valid_width
                ]
            d_caches[r] = cache

    # Compute ground-truth full-vocab reference before arming sync guard.
    ref = _full_vocab_reference_rejection_sample(
        full_target_logits=target_full,
        full_draft_logits=d_full,
        draft_sampled=draft_sampled,
        cu_num_logits=cu,
        pos=pos,
        idx_mapping=idx_map,
        expanded_idx_mapping=exp_idx,
        expanded_local_pos=exp_pos,
        temperature=temps,
        seeds=seeds,
        num_speculative_steps=k_spec,
        top_p=top_p if with_top_p else None,
        draft_temperature=draft_temps,
        use_block_verification=use_block,
    )

    # Arm strict zero-sync guard across the entire verification + sampling call.
    with monkeypatch.context() as mp:
        _forbid_host_syncs(mp)

        def run_verify(r: int, coll):
            return vocab_sharded_rejection_sample(
                local_target_logits=t_shards[r],
                draft_logits_cache=d_caches[r],
                draft_sampled=draft_sampled,
                cu_num_logits=cu,
                pos=pos,
                idx_mapping=idx_map,
                expanded_idx_mapping=exp_idx,
                expanded_local_pos=exp_pos,
                temperature=temps,
                seeds=seeds,
                num_speculative_steps=k_spec,
                layout=layouts[r],
                collective=coll,
                top_p=top_p if with_top_p else None,
                draft_temperature=draft_temps,
                use_block_verification=use_block,
                need_top_p=with_top_p,
                sync_free_top_p=True,
            )

        v_outs, _ = _run_tp(tp_size, run_verify)

        def run_single(r: int, coll):
            return vocab_sharded_sample(
                local_logits=t_shards[r][:num_reqs],
                idx_mapping=idx_map,
                pos=pos[:num_reqs],
                temperature=temps,
                seeds=seeds,
                layout=layouts[r],
                collective=coll,
                top_p=top_p if with_top_p else None,
                need_top_p=with_top_p,
                sync_free_top_p=True,
            )

        s_outs, _ = _run_tp(tp_size, run_single)

    got = v_outs[0]
    for r in range(1, tp_size):
        assert torch.equal(v_outs[r].sampled, got.sampled)
        assert torch.equal(v_outs[r].num_sampled, got.num_sampled)
        assert torch.equal(s_outs[r][0], s_outs[0][0])
    assert torch.equal(got.num_sampled, ref.num_sampled)
    for r in range(num_reqs):
        ns = int(ref.num_sampled[r].item())
        assert torch.equal(got.sampled[r, :ns], ref.sampled[r, :ns])


@pytest.mark.parametrize(
    "regime", ["peaked_tier1", "flat_tier2", "ties_boundary", "open_tail"]
)
def test_compute_vocab_sharded_top_p_sync_free_parity(
    monkeypatch: pytest.MonkeyPatch, regime: str
) -> None:
    """`compute_vocab_sharded_top_p(..., sync_free=True)` matches FP64 exact
    post-top-p LSE across all 4 regimes with ZERO GPU->CPU syncs."""
    tp_size = 8
    vocab_size = 2053
    rows = 6
    layouts = _make_layouts(vocab_size, tp_size)
    g = torch.Generator().manual_seed(1234 + hash(regime) % 1000)
    temps = torch.tensor([0.7, 1.0, 0.85, 1.2, 0.6, 1.0], dtype=torch.float32)
    top_p = torch.tensor([0.9, 0.95, 0.85, 0.92, 0.8, 0.99], dtype=torch.float32)

    if regime == "peaked_tier1":
        logits = torch.full((rows, vocab_size), -10.0, dtype=torch.bfloat16)
        for r in range(rows):
            idx = torch.randperm(vocab_size, generator=g)[:8]
            logits[r, idx] = torch.linspace(8.0, 2.0, 8, dtype=torch.bfloat16)
    elif regime == "flat_tier2":
        logits = (torch.randn((rows, vocab_size), generator=g) * 0.25).to(
            torch.bfloat16
        )
    elif regime == "ties_boundary":
        logits = torch.full((rows, vocab_size), -20.0, dtype=torch.bfloat16)
        logits[:, 0:4] = 5.0
        logits[:, 100:600] = 2.0
    else:
        logits = torch.full((rows, vocab_size), -17.0, dtype=torch.bfloat16)
        logits[:, 0:10] = 0.0
        top_p = torch.full((rows,), 0.999999, dtype=torch.float32)

    shards = _slice_vocab_shards(logits, layouts)
    scaled_full = logits.to(torch.float32) / temps.unsqueeze(1)
    ref_filtered = _exact_top_p_reference(scaled_full, top_p)
    ref_post_lse = torch.logsumexp(ref_filtered.to(torch.float64), dim=-1).to(
        torch.float32
    )
    gmax_full = scaled_full.amax(dim=-1)
    glse_full = torch.logsumexp(scaled_full, dim=-1)
    active = torch.ones(rows, dtype=torch.bool)

    with monkeypatch.context() as mp:
        _forbid_host_syncs(mp)

        def run_rank(r: int, coll):
            lay = layouts[r]
            return compute_vocab_sharded_top_p(
                local_logits=shards[r],
                row_temp=temps,
                global_max=gmax_full,
                global_lse=glse_full,
                row_top_p=top_p,
                active_mask=active,
                vocab_start=lay.vocab_start,
                valid_width=lay.valid_width,
                vocab_size=vocab_size,
                collective=coll,
                sync_free=True,
            )

        rank_outs, _ = _run_tp(tp_size, run_rank)

    c0 = rank_outs[0]
    for r in range(1, tp_size):
        assert torch.equal(rank_outs[r].tau_val, c0.tau_val)
        assert torch.equal(rank_outs[r].tau_id, c0.tau_id)
        assert torch.equal(rank_outs[r].post_lse, c0.post_lse)
    torch.testing.assert_close(c0.post_lse, ref_post_lse, rtol=1e-5, atol=1e-5)


def test_vocab_sharded_triton_launchers_zero_sync_and_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all new CUDA Triton launchers perform zero host syncs and emit
    correct grid dimensions and constexpr flags."""
    from vllm.v1.worker.gpu.spec_decode import vocab_shard_rejection_kernels as kernels

    recorded: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []

    def _rec(name: str):
        class _K:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    recorded.append((name, grid, args, kwargs))

                return _launch

        return _K()

    monkeypatch.setattr(kernels, "split_for_rows", lambda *_a: 4)
    monkeypatch.setattr(kernels, "_split_row_stats_part_kernel", _rec("stats_part"))
    monkeypatch.setattr(kernels, "_split_row_stats_finish_kernel", _rec("stats_fin"))
    monkeypatch.setattr(kernels, "_sharded_cum_log_p_kernel", _rec("cum_log_p"))
    monkeypatch.setattr(
        kernels, "_sharded_block_residual_mass_kernel", _rec("block_rm")
    )
    monkeypatch.setattr(kernels, "_sharded_rejection_accept_kernel", _rec("accept"))
    monkeypatch.setattr(kernels, "_sharded_resample_gumbel_kernel", _rec("resample"))
    monkeypatch.setattr(kernels, "_sharded_block_argmax_reduce_kernel", _rec("reduce"))

    num_reqs, k_spec, num_logits, shard_w = 4, 3, 16, 2048
    t_logits = torch.zeros((num_logits, shard_w), dtype=torch.bfloat16)
    d_logits = torch.zeros((8, k_spec, shard_w), dtype=torch.bfloat16)
    draft_s = torch.zeros(num_logits, dtype=torch.int64)
    cu = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    idx = torch.arange(num_reqs, dtype=torch.int32)
    exp_idx = torch.arange(num_logits, dtype=torch.int32) // 4
    exp_pos = torch.arange(num_logits, dtype=torch.int32) % 4
    temps = torch.ones(8, dtype=torch.float32)
    seeds = torch.ones(8, dtype=torch.int64)
    pos = torch.arange(num_logits, dtype=torch.int64)
    f32_n = torch.zeros(num_logits, dtype=torch.float32)
    i64_n = torch.zeros(num_logits, dtype=torch.int64)
    sampled = torch.zeros((num_reqs, k_spec + 1), dtype=torch.int64)

    with monkeypatch.context() as mp:
        _forbid_host_syncs(mp)
        stats = kernels.launch_split_row_stats_triton(
            t_logits,
            d_logits,
            draft_s,
            exp_idx,
            exp_pos,
            temps,
            temps,
            0,
            shard_w,
            8192,
        )
        cum = kernels.launch_sharded_cum_log_p_triton(
            cu, idx, temps, i64_n, f32_n, f32_n, num_logits
        )
        rm = kernels.launch_sharded_block_residual_mass_triton(
            cum,
            t_logits,
            f32_n,
            d_logits,
            f32_n,
            draft_s,
            exp_idx,
            exp_pos,
            temps,
            temps,
            f32_n,
            i64_n,
            0,
            shard_w,
            has_top_p=True,
        )
        acc, r_rows, is_b, needs_r = kernels.launch_sharded_rejection_accept_triton(
            cu,
            idx,
            temps,
            seeds,
            pos,
            i64_n,
            i64_n,
            f32_n,
            f32_n,
            cum,
            rm,
            None,
            sampled,
            use_block_verification=True,
        )
        score, tok_id = kernels.launch_sharded_resample_gumbel_triton(
            t_logits,
            d_logits,
            r_rows,
            idx,
            acc,
            is_b,
            needs_r,
            i64_n,
            pos,
            temps,
            temps,
            seeds,
            f32_n,
            f32_n,
            cum,
            f32_n,
            i64_n,
            0,
            shard_w,
            8192,
            has_top_p=True,
            use_block_verification=True,
            use_fp64=False,
        )

    assert stats.shape == (num_logits, 7)
    assert cum.shape == (num_logits,)
    assert rm.shape == (num_logits,)
    assert score.shape == (num_reqs,) and tok_id.shape == (num_reqs,)
    names = [r[0] for r in recorded]
    assert names == [
        "stats_part",
        "stats_fin",
        "cum_log_p",
        "block_rm",
        "accept",
        "resample",
        "reduce",
    ]
    assert recorded[0][1] == (num_logits, 4)
    assert recorded[0][3]["HAS_DRAFT_LOGITS"] is True
    assert recorded[0][3]["COMPUTE_BONUS_STATS"] is True
    assert recorded[4][1] == (num_reqs,)
    assert recorded[4][3]["USE_BLOCK_VERIFICATION"] is True
    assert recorded[4][3]["HAS_UNIFORM_COINS"] is False
    assert recorded[5][1] == (num_reqs, 2)
    assert recorded[5][3]["HAS_TOP_P"] is True
    assert recorded[5][3]["HAS_DRAFT_LOGITS"] is True


def test_vocab_sharded_runner_passes_cpu_need_top_p(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VocabShardedVerifier.sample computes `need_top_p` purely from CPU numpy
    sampling_states and forwards `sync_free_top_p=True` with zero GPU syncs."""
    from vllm.v1.worker.gpu.spec_decode import vocab_shard_runner as vsr

    lay = VocabShardLayout(0, 8, 1024, 128, 0, 128)
    verifier = VocabShardedVerifier(
        lay,
        collective=SimpleNamespace(tp_rank=0, tp_size=8),  # type: ignore[arg-type]
    )
    captured: list[dict[str, Any]] = []

    def _fake_rej(**kwargs):
        captured.append(kwargs)
        num_reqs = int(kwargs["idx_mapping"].shape[0])
        return SimpleNamespace(
            sampled=torch.zeros((num_reqs, 3), dtype=torch.int64),
            num_sampled=torch.ones(num_reqs, dtype=torch.int32),
        )

    monkeypatch.setattr(vsr, "vocab_sharded_rejection_sample", _fake_rej)
    monkeypatch.setattr(
        vsr,
        "gather_draft_sampled",
        lambda *_a: (
            torch.zeros(4, dtype=torch.int64),
            torch.zeros(4, dtype=torch.int64),
        ),
    )
    monkeypatch.setattr(
        vsr,
        "get_num_sampled_and_rejected",
        lambda ns, *_a: (ns, torch.zeros_like(ns)),
    )
    monkeypatch.setattr(verifier, "can_verify_step", lambda *_a: True)

    def _run(temp_vals: list[float], top_p_vals: list[float]) -> dict[str, Any]:
        captured.clear()
        temp_np = np.array(temp_vals, dtype=np.float32)
        top_p_np = np.array(top_p_vals, dtype=np.float32)
        states = SimpleNamespace(
            temperature=SimpleNamespace(np=temp_np, gpu=torch.from_numpy(temp_np)),
            draft_temperature=SimpleNamespace(
                np=temp_np, gpu=torch.from_numpy(temp_np)
            ),
            top_p=SimpleNamespace(np=top_p_np, gpu=torch.from_numpy(top_p_np)),
            seeds=SimpleNamespace(gpu=torch.zeros(len(temp_vals), dtype=torch.int64)),
        )
        sampler = SimpleNamespace(
            sampling_states=states,
            use_fp64_gumbel=False,
            req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.zeros(2))),
        )
        rej = SimpleNamespace(num_speculative_steps=2, use_block_verification=True)
        batch = SimpleNamespace(
            idx_mapping_np=np.array([0, 1]),
            idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
            expanded_idx_mapping=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
            expanded_local_pos=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
            logits_indices=torch.arange(4, dtype=torch.int64),
            input_ids=torch.zeros(4, dtype=torch.int64),
            positions=torch.zeros(4, dtype=torch.int64),
            cu_num_logits=torch.tensor([0, 2, 4], dtype=torch.int32),
            seq_lens=torch.tensor([10, 10], dtype=torch.int32),
            num_draft_tokens=2,
            num_reqs=2,
        )
        model = SimpleNamespace(
            compute_logits_local=lambda h: torch.zeros(
                (h.shape[0], 128), dtype=torch.bfloat16
            )
        )
        with monkeypatch.context() as mp:
            _forbid_host_syncs(mp)
            verifier.sample(
                model=model,
                hidden_states=torch.zeros((4, 16), dtype=torch.bfloat16),
                input_batch=batch,  # type: ignore[arg-type]
                grammar_output=None,
                masked_token_ids=None,
                structured_outputs_worker=None,
                sampler=sampler,  # type: ignore[arg-type]
                rejection_sampler=rej,  # type: ignore[arg-type]
                draft_logits=None,
            )
        return captured[0]

    # Case 1: top_p == 1.0 -> need_top_p=False, top_p=None, sync_free_top_p=True
    c1 = _run([0.6, 0.8], [1.0, 1.0])
    assert c1["need_top_p"] is False
    assert c1["top_p"] is None
    assert c1["sync_free_top_p"] is True

    # Case 2: greedy with top_p < 1.0 -> need_top_p=False (greedy ignores top_p!)
    c2 = _run([0.0, 0.0], [0.9, 0.95])
    assert c2["need_top_p"] is False
    assert c2["top_p"] is None

    # Case 3: stochastic with top_p < 1.0 -> need_top_p=True, sync_free_top_p=True
    c3 = _run([0.0, 0.6], [0.9, 0.95])
    assert c3["need_top_p"] is True
    assert c3["top_p"] is not None
    assert c3["sync_free_top_p"] is True
