# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.suffix_hybrid import DSparkSuffixHybrid


def _reference_suffix_match(
    tokens: list[int],
    *,
    min_n: int,
    max_n: int,
    num_steps: int,
    max_window: int,
    vocab_size: int,
) -> tuple[bool, list[int]]:
    seq_len = len(tokens)
    if seq_len < min_n + num_steps:
        return False, []
    win_start = max(min_n - 1, seq_len - max_window)
    win_end = seq_len - 1 - num_steps
    best_n = 0
    best_end = -1
    for end_pos in range(win_start, win_end + 1):
        matched = 0
        for d in range(min(max_n, end_pos + 1, seq_len)):
            if tokens[end_pos - d] == tokens[seq_len - 1 - d]:
                matched += 1
            else:
                break
        if matched >= min_n and (
            matched > best_n or (matched == best_n and end_pos > best_end)
        ):
            best_n = matched
            best_end = end_pos
    if best_end < 0:
        return False, []
    drafts = tokens[best_end + 1 : best_end + 1 + num_steps]
    if any(t < 0 or t >= vocab_size for t in drafts):
        return False, []
    return True, drafts


def _make_req_states(
    rows: list[list[int]],
    max_num_reqs: int,
    max_model_len: int,
    device: torch.device,
) -> SimpleNamespace:
    all_toks = torch.zeros(
        (max_num_reqs, max_model_len), dtype=torch.int32, device=device
    )
    total_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
    for i, seq in enumerate(rows):
        all_toks[i, : len(seq)] = torch.tensor(seq, dtype=torch.int32, device=device)
        total_len[i] = len(seq)
    return SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=all_toks),
        total_len=SimpleNamespace(gpu=total_len),
    )


def test_suffix_hybrid_validation() -> None:
    dummy_states = SimpleNamespace()
    dev = torch.device("cpu")
    with pytest.raises(ValueError, match="MIN_N"):
        DSparkSuffixHybrid(
            dummy_states,  # type: ignore[arg-type]
            4,
            128,
            4,
            100,
            dev,
            min_n=1,
            max_n=8,
            max_window=64,
            skip_max_reqs=4,
        )
    with pytest.raises(ValueError, match="MAX_N"):
        DSparkSuffixHybrid(
            dummy_states,  # type: ignore[arg-type]
            4,
            128,
            4,
            100,
            dev,
            min_n=8,
            max_n=4,
            max_window=64,
            skip_max_reqs=4,
        )
    with pytest.raises(ValueError, match="MAX_WINDOW"):
        DSparkSuffixHybrid(
            dummy_states,  # type: ignore[arg-type]
            4,
            128,
            4,
            100,
            dev,
            min_n=8,
            max_n=16,
            max_window=10,
            skip_max_reqs=4,
        )
    # Default skip_max_reqs=0 disables D2H sync even if matched_mask is all 1s.
    hybrid_zero_skip = DSparkSuffixHybrid(
        dummy_states,  # type: ignore[arg-type]
        4,
        128,
        4,
        100,
        dev,
        min_n=8,
        max_n=16,
        max_window=64,
        skip_max_reqs=0,
    )
    hybrid_zero_skip.matched_mask.fill_(1)
    assert hybrid_zero_skip.all_matched(1) is False
    assert hybrid_zero_skip.all_matched(4) is False


def test_dspark_propose_suffix_skip_and_mixed_routing() -> None:
    spec = object.__new__(DSparkSpeculator)
    spec.num_speculative_steps = 4
    spec.draft_block_steps = [4]
    spec.context_kv_only = False
    spec.dp_size = 1
    spec.draft_logits = None
    spec.vocab_shard_info = None
    spec.use_confidence_head = False
    spec.draft_tokens = torch.full((8, 4), -1, dtype=torch.int64)
    spec.draft_token_confidence_probs = torch.zeros((8, 4), dtype=torch.float32)

    mock_suffix = MagicMock(spec=DSparkSuffixHybrid)
    spec._suffix_hybrid = mock_suffix

    batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([0, 1]))
    zero = torch.zeros(2, dtype=torch.int32)
    dummy_t = torch.zeros(2, 4)

    # Case 1: all_matched=True -> super().propose called with num_speculative_tokens=0.
    mock_suffix.all_matched.return_value = True
    with patch(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator.propose",
        return_value=spec.draft_tokens[:2],
    ) as super_propose:
        spec.propose(
            batch,  # type: ignore[arg-type]
            {},
            {},
            dummy_t,
            None,
            zero,
            zero,
            zero,
            zero,
            dummy_t,
            zero,
            num_speculative_tokens=4,
        )
        assert super_propose.call_args.kwargs["num_speculative_tokens"] == 0
        mock_suffix.match.assert_called_once_with(batch, zero, 4)
        mock_suffix.apply.assert_called_once()

    # Case 2: all_matched=False -> super().propose keeps num_speculative_tokens=4.
    mock_suffix.reset_mock()
    mock_suffix.all_matched.return_value = False
    with patch(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator.propose",
        return_value=spec.draft_tokens[:2],
    ) as super_propose:
        spec.propose(
            batch,  # type: ignore[arg-type]
            {},
            {},
            dummy_t,
            None,
            zero,
            zero,
            zero,
            zero,
            dummy_t,
            zero,
            num_speculative_tokens=4,
        )
        assert super_propose.call_args.kwargs["num_speculative_tokens"] == 4
        mock_suffix.apply.assert_called_once()

    # Case 3: dummy_run=True bypasses suffix completely.
    mock_suffix.reset_mock()
    with patch(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator.propose",
        return_value=spec.draft_tokens[:2],
    ):
        spec.propose(
            batch,  # type: ignore[arg-type]
            {},
            {},
            dummy_t,
            None,
            zero,
            zero,
            zero,
            zero,
            dummy_t,
            zero,
            dummy_run=True,
            num_speculative_tokens=4,
        )
        mock_suffix.match.assert_not_called()
        mock_suffix.apply.assert_not_called()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_suffix_matcher_matches_reference_oracle() -> None:
    device = torch.device("cuda")
    min_n, max_n, k, max_window, vocab = 8, 16, 4, 2048, 1024

    # Row 0: two matches of len 8 and len 10 -> must pick len 10.
    base10 = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    row0 = (
        [1, 2]
        + base10
        + [101, 102, 103, 104]
        + [99]
        + base10[2:]
        + [201, 202, 203, 204]
        + [77, 78]
        + base10
    )
    # Row 1: two matches of equal len 8 -> must pick rightmost with >= K follow-ups,
    # skipping a later occurrence that only has 2 follow-up tokens.
    pat8 = [30, 31, 32, 33, 34, 35, 36, 37]
    row1 = (
        pat8
        + [301, 302, 303, 304]
        + [50]
        + pat8
        + [401, 402, 403, 404]
        + [51]
        + pat8
        + [501, 502]
        + pat8
    )
    # Row 2: no match at all.
    row2 = list(range(10, 60))
    # Row 3: match exists only with an out-of-vocab follow-up token -> rejected.
    row3 = pat8 + [601, vocab + 5, 603, 604] + [90] + pat8
    # Row 4: num_sampled == 0 (chunked prefill) -> must not match even with hit.
    row4 = pat8 + [701, 702, 703, 704] + [91] + pat8

    rows = [row0, row1, row2, row3, row4]
    req_states = _make_req_states(
        rows, max_num_reqs=8, max_model_len=4096, device=device
    )
    hybrid = DSparkSuffixHybrid(
        req_states=req_states,  # type: ignore[arg-type]
        max_num_reqs=8,
        max_model_len=4096,
        max_num_steps=k,
        vocab_size=vocab,
        device=device,
        min_n=min_n,
        max_n=max_n,
        max_window=max_window,
        skip_max_reqs=4,
    )

    idx_mapping = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
    num_sampled = torch.tensor([1, 2, 1, 1, 0], dtype=torch.int32, device=device)
    seq_lens_ub = torch.tensor([len(r) for r in rows], dtype=torch.int32)
    batch = SimpleNamespace(
        num_reqs=5, idx_mapping=idx_mapping, seq_lens_cpu_upper_bound=seq_lens_ub
    )
    hybrid.match(batch, num_sampled, k)  # type: ignore[arg-type]

    matched = hybrid.matched_mask[:5].cpu().tolist()
    drafts = hybrid.suffix_drafts[:5, :k].cpu().tolist()

    for i, seq in enumerate(rows):
        exp_drafts: list[int]
        if i == 4:
            exp_hit, exp_drafts = False, []
        else:
            exp_hit, exp_drafts = _reference_suffix_match(
                seq,
                min_n=min_n,
                max_n=max_n,
                num_steps=k,
                max_window=max_window,
                vocab_size=vocab,
            )
        assert bool(matched[i]) == exp_hit, f"row {i}: got {matched[i]}, want {exp_hit}"
        if exp_hit:
            assert drafts[i] == exp_drafts, (
                f"row {i}: got {drafts[i]}, want {exp_drafts}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_suffix_apply_one_hot_logits_and_lossless_rejection() -> None:
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    device = torch.device("cuda")
    k, vocab = 4, 256
    pat8 = [20, 21, 22, 23, 24, 25, 26, 27]
    row0 = pat8 + [41, 42, 43, 44] + [99] + pat8  # matched -> [41, 42, 43, 44]
    row1 = list(range(10, 40))  # unmatched -> keeps DSpark drafts

    req_states = _make_req_states(
        [row0, row1], max_num_reqs=4, max_model_len=512, device=device
    )
    hybrid = DSparkSuffixHybrid(
        req_states=req_states,  # type: ignore[arg-type]
        max_num_reqs=4,
        max_model_len=512,
        max_num_steps=k,
        vocab_size=vocab,
        device=device,
        min_n=8,
        max_n=16,
        max_window=512,
        skip_max_reqs=4,
    )

    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=device)
    batch = SimpleNamespace(num_reqs=2, idx_mapping=idx_mapping)
    hybrid.match(batch, num_sampled, k)  # type: ignore[arg-type]
    assert hybrid.matched_mask[:2].cpu().tolist() == [1, 0]

    # Seed DSpark draft outputs and draft logits cache.
    draft_tokens = torch.tensor(
        [[7, 8, 9, 10], [11, 12, 13, 14], [0, 0, 0, 0], [0, 0, 0, 0]],
        dtype=torch.int64,
        device=device,
    )
    conf = torch.full((4, k), 0.25, dtype=torch.float32, device=device)
    dl_cache = DraftLogitsCache(
        max_num_reqs=4,
        num_steps=k,
        vocab_size=vocab,
        dtype=torch.bfloat16,
        fill=0.0,
        device=device,
        sharded=False,
    )
    dl_cache.values.fill_(1.25)

    hybrid.apply(
        draft_tokens,
        dl_cache,
        idx_mapping,
        num_reqs=2,
        num_steps=k,
        confidence_probs=conf,
    )
    assert draft_tokens[0].cpu().tolist() == [41, 42, 43, 44]
    assert draft_tokens[1].cpu().tolist() == [11, 12, 13, 14]
    assert conf[0].cpu().tolist() == [1.0, 1.0, 1.0, 1.0]
    assert conf[1].cpu().tolist() == [0.25, 0.25, 0.25, 0.25]

    # Row 0 draft_logits must be exact one-hot (0.0 at copied token, -inf elsewhere).
    for step, tok in enumerate([41, 42, 43, 44]):
        logits_row = dl_cache.values[0, step].float()
        assert logits_row[tok].item() == 0.0
        other_mask = torch.arange(vocab, device=device) != tok
        assert torch.isneginf(logits_row[other_mask]).all()
    # Row 1 draft_logits must be untouched.
    assert (dl_cache.values[1] == 1.25).all()

    # Verify rejection_sample with temp=1.0 accepts all 4 tokens when target puts
    # all mass on [41, 42, 43, 44] and bonus=45, and produces zero NaNs.
    num_logits_per_req = k + 1
    target_logits = torch.full(
        (2 * num_logits_per_req, vocab), -100.0, dtype=torch.float32, device=device
    )
    for step, tok in enumerate([41, 42, 43, 44, 45]):
        target_logits[step, tok] = 20.0
    for step, tok in enumerate([11, 12, 13, 14, 15]):
        target_logits[num_logits_per_req + step, tok] = 20.0

    verify_drafts = torch.tensor(
        [0, 41, 42, 43, 44, 0, 11, 12, 13, 14], dtype=torch.int64, device=device
    )
    cu_num_logits = torch.tensor([0, 5, 10], dtype=torch.int32, device=device)
    pos = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=torch.int64, device=device)
    expanded_idx = torch.tensor(
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.int32, device=device
    )
    expanded_local_pos = torch.tensor(
        [0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=torch.int32, device=device
    )
    temp = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)
    seeds = torch.tensor([7, 7, 7, 7], dtype=torch.int64, device=device)

    sampled, out_num = rejection_sample(
        target_logits,
        dl_cache,
        verify_drafts,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx,
        expanded_local_pos,
        temp,
        seeds,
        k,
        synthetic_conditional_rates=None,
    )
    assert out_num.cpu().tolist() == [5, 5]
    assert sampled[0, :5].cpu().tolist() == [41, 42, 43, 44, 45]
    assert sampled[1, :5].cpu().tolist() == [11, 12, 13, 14, 15]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_gpu_suffix_apply_batch_sharded_and_vocab_sharded_logits() -> None:
    device = torch.device("cuda")
    k, vocab = 4, 256
    pat8 = [20, 21, 22, 23, 24, 25, 26, 27]
    row0 = pat8 + [141, 142, 143, 144] + [99] + pat8
    row1 = pat8 + [11, 12, 13, 14] + [88] + pat8

    req_states = _make_req_states(
        [row0, row1], max_num_reqs=4, max_model_len=256, device=device
    )
    hybrid = DSparkSuffixHybrid(
        req_states=req_states,  # type: ignore[arg-type]
        max_num_reqs=4,
        max_model_len=256,
        max_num_steps=k,
        vocab_size=vocab,
        device=device,
        min_n=8,
        max_n=16,
        max_window=256,
        skip_max_reqs=4,
    )
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=device)
    batch = SimpleNamespace(num_reqs=2, idx_mapping=idx_mapping)
    hybrid.match(batch, num_sampled, k)  # type: ignore[arg-type]

    # Case A: batch-sharded (this rank owns req_state 0 at row 0, not req_state 1).
    batch_sharded = object.__new__(DraftLogitsCache)
    batch_sharded.values = torch.full(
        (2, k, vocab), 2.0, dtype=torch.bfloat16, device=device
    )
    batch_sharded.row_mapping = torch.tensor(
        [0, -1, -1, -1], dtype=torch.int32, device=device
    )
    batch_sharded.vocab_sharded = False
    draft_tokens = torch.zeros((4, k), dtype=torch.int64, device=device)
    hybrid.apply(draft_tokens, batch_sharded, idx_mapping, num_reqs=2, num_steps=k)
    assert batch_sharded.values[0, 0, 141].item() == 0.0
    assert torch.isneginf(batch_sharded.values[0, 0, 140]).item()
    # Row 1 in cache was unowned (-1) so it must stay untouched.
    assert (batch_sharded.values[1] == 2.0).all()

    # Case B: vocab-sharded (this rank holds columns [128, 256)).
    vocab_sharded = object.__new__(DraftLogitsCache)
    vocab_sharded.values = torch.full(
        (4, k, 128), 3.0, dtype=torch.bfloat16, device=device
    )
    vocab_sharded.row_mapping = None
    vocab_sharded.vocab_sharded = True
    hybrid.apply(
        draft_tokens,
        vocab_sharded,
        idx_mapping,
        num_reqs=2,
        num_steps=k,
        vocab_start=128,
    )
    # Row 0 tokens [141..144] fall inside [128, 256) at local cols [13..16].
    for step, tok in enumerate([141, 142, 143, 144]):
        row_v = vocab_sharded.values[0, step].float()
        assert row_v[tok - 128].item() == 0.0
        assert torch.isneginf(
            row_v[torch.arange(128, device=device) != (tok - 128)]
        ).all()
    # Row 1 tokens [11..14] fall outside [128, 256), so entire local shard is -inf.
    assert torch.isneginf(vocab_sharded.values[1]).all()
