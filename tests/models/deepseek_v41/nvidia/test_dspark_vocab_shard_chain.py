# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's Markov chain on vocabulary shards against the full-vocabulary
chain: the same drafts, cached proposal logits and confidences on every TP
rank. Runs on CUDA, or on CPU with TRITON_INTERPRET=1."""

from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from tests.v1.worker.test_gpu_vocab_shard import (
    DEVICE,
    make_shard_infos,
    requires_cuda,
    requires_triton,
    run_tp_sim,
    shard_logits,
)
from vllm.models.deepseek_v41.nvidia.ops.fused_markov import FusedMarkovSampler
from vllm.v1.worker.gpu.sample import vocab_shard_ops
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

# A vocabulary that leaves the last of 4 shards padded.
VOCAB, RANK, N_SPEC, REQS, TP = 4103, 16, 5, 8, 4
TEMPS = [0.0, 0.7, 1.0, 1.3, 0.0, 0.9, 1.0, 0.6, 1.0, 0.0, 1.0, 1.0]
SLOTS = len(TEMPS)


def _inputs(seed: int) -> dict[str, torch.Tensor]:
    """Chain inputs whose Markov bias products are exact in BF16, so the
    full-vocabulary and shard-local bias GEMMs agree bit for bit."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)

    def ternary(*shape: int) -> torch.Tensor:
        values = torch.randint(-1, 2, shape, generator=g, device=DEVICE)
        return (values / 8).to(torch.bfloat16)

    base = torch.randn(REQS * N_SPEC, VOCAB, generator=g, device=DEVICE) * 3
    slots = torch.randperm(SLOTS, generator=g, device=DEVICE)[:REQS]
    slots[-1] = -1  # a CUDA-graph padding row
    return {
        "base": base.to(torch.bfloat16),
        "w1": ternary(VOCAB, RANK),
        "w2": ternary(VOCAB, RANK),
        "slots": slots,
        "anchors": torch.randint(0, VOCAB, (REQS,), generator=g, device=DEVICE),
        "seeds": torch.randint(0, 2**62, (SLOTS,), generator=g, device=DEVICE),
    }


def _speculator(
    x: dict[str, torch.Tensor],
    info: VocabShardInfo | None,
    probabilistic: bool = True,
    fuse_bias: bool = True,
) -> DSparkSpeculator:
    """A DSpark speculator drafting on `info`'s vocabulary shard, or on the
    whole vocabulary for None."""
    base = x["base"]
    if info is not None:
        infos, width = make_shard_infos(VOCAB, TP)
        base = shard_logits(base, infos, width)[info.tp_rank]
    s = DSparkSpeculator.__new__(DSparkSpeculator)
    s.vocab_shard_info = info
    s.model = SimpleNamespace(
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=x["w1"]))
        ),
        compute_draft_logits=lambda h: base,
        compute_logits_local=lambda h: base.clone(),
        markov_embed=lambda ids: F.embedding(ids, x["w1"]),
        markov_bias=lambda e: F.linear(e, x["w2"]),
        markov_bias_weight=lambda: x["w2"],
        map_draft_to_target=lambda ids: ids,
        compute_confidence=lambda h, e: e.float().sum(-1).sigmoid(),
    )
    s.num_speculative_steps, s.use_confidence_head = N_SPEC, True
    s.temperature = torch.tensor(TEMPS, device=DEVICE)
    s.seeds = x["seeds"]
    s._draft_topk = s.acceptance_estimator = s.draft_watermarker = None
    s._d2t_scatter_index, s.use_fp64_gumbel = None, False
    s._fuse_markov_bias = probabilistic and fuse_bias
    s.draft_logits = None
    if probabilistic:
        cache = torch.zeros(
            SLOTS, N_SPEC, base.shape[-1], dtype=torch.bfloat16, device=DEVICE
        )
        s.draft_logits = SimpleNamespace(values=cache, row_mapping=None)
    s.draft_token_confidence_probs = torch.zeros(REQS, N_SPEC, device=DEVICE)
    s._step_cols = torch.arange(N_SPEC, dtype=torch.int32, device=DEVICE)
    s.sample_indices = torch.arange(REQS * N_SPEC, device=DEVICE)
    s.sample_idx_mapping = x["slots"].repeat_interleave(N_SPEC)
    s.sample_pos = torch.arange(REQS * N_SPEC, device=DEVICE) + 1000
    s._anchor_idx = torch.arange(REQS, device=DEVICE) * N_SPEC
    input_ids = torch.zeros(REQS * N_SPEC, dtype=torch.int64, device=DEVICE)
    input_ids[s._anchor_idx] = x["anchors"]
    s.input_buffers = SimpleNamespace(input_ids=input_ids)
    s.draft_tokens = torch.zeros(REQS, N_SPEC, dtype=torch.int64, device=DEVICE)
    return s


def _draft(
    s: DSparkSpeculator,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    hidden = torch.zeros(REQS * N_SPEC, 1, device=DEVICE)
    DSparkSpeculator._sample_sequential(s, REQS, hidden)
    cache = s.draft_logits.values if s.draft_logits is not None else None
    return s.draft_tokens.clone(), cache, s.draft_token_confidence_probs.clone()


def _draft_on_shards(x: dict[str, torch.Tensor], **kwargs) -> list[tuple]:
    infos, _ = make_shard_infos(VOCAB, TP)
    return run_tp_sim(TP, lambda r: _draft(_speculator(x, infos[r], **kwargs)))


def _merge(caches: list[torch.Tensor]) -> torch.Tensor:
    infos, _ = make_shard_infos(VOCAB, TP)
    return torch.cat([c[..., : i.valid_width] for c, i in zip(caches, infos)], -1)


@requires_triton
@pytest.mark.parametrize(
    "probabilistic,fuse_bias", [(True, True), (True, False), (False, False)]
)
def test_sharded_chain_matches_full_vocabulary(probabilistic: bool, fuse_bias: bool):
    x = _inputs(0)
    ref_tokens, ref_cache, ref_conf = _draft(
        _speculator(x, None, probabilistic, fuse_bias)
    )
    results = _draft_on_shards(x, probabilistic=probabilistic, fuse_bias=fuse_bias)
    for tokens, _, conf in results:
        assert torch.equal(tokens, ref_tokens)
        assert torch.equal(conf, ref_conf)
    if probabilistic:
        assert torch.equal(_merge([c for _, c, _ in results]), ref_cache)


@requires_triton
def test_sharded_chain_matches_fused_markov_sampler():
    """The fused sampler (`dspark_fused_markov`) draws by inverse CDF, not
    Gumbel-max: greedy rows, and the first step's proposal, which no draw has
    changed yet, still agree."""
    x = _inputs(1)
    s = _speculator(x, None)
    with torch.device(DEVICE):
        sampler = FusedMarkovSampler(SLOTS, VOCAB, RANK, torch.bfloat16, N_SPEC)
    assert sampler(s, REQS, torch.zeros(REQS * N_SPEC, 1, device=DEVICE))
    assert s.draft_logits is not None
    ref_cache = s.draft_logits.values
    results = _draft_on_shards(x)
    tokens, _, conf = results[0]
    cache = _merge([c for _, c, _ in results])
    slots = x["slots"]
    greedy = (torch.tensor(TEMPS, device=DEVICE)[slots] == 0) & (slots >= 0)
    assert greedy.any()
    assert torch.equal(tokens[greedy], s.draft_tokens[greedy])
    assert torch.equal(conf[greedy], s.draft_token_confidence_probs[greedy])
    assert torch.equal(cache[slots[greedy]], ref_cache[slots[greedy]])
    valid = slots[slots >= 0]
    assert torch.equal(cache[valid, 0], ref_cache[valid, 0])


@requires_cuda
def test_sharded_chain_cuda_graph_replay():
    x = _inputs(2)
    s = _speculator(x, make_shard_infos(VOCAB, TP)[0][1])
    model: Any = s.model
    base = model.compute_logits_local(None)
    model.compute_logits_local = lambda h: base
    assert s.draft_logits is not None
    out = (s.draft_tokens, s.draft_logits.values, s.draft_token_confidence_probs)

    def repeat(t: torch.Tensor) -> torch.Tensor:
        return t.contiguous().unsqueeze(0).expand(TP, *t.shape).contiguous()

    hidden = torch.zeros(REQS * N_SPEC, 1, device=DEVICE)
    with mock.patch.object(vocab_shard_ops, "all_gather_rank_major", repeat):
        DSparkSpeculator._sample_sequential(s, REQS, hidden)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            DSparkSpeculator._sample_sequential(s, REQS, hidden)
        for _ in range(2):
            base.copy_(torch.randn(base.shape, device=DEVICE) * 3)
            s.sample_pos.add_(N_SPEC)
            graph.replay()
            replayed = [t.clone() for t in out]
            DSparkSpeculator._sample_sequential(s, REQS, hidden)
            for got, expected in zip(replayed, out):
                assert torch.equal(got, expected)
