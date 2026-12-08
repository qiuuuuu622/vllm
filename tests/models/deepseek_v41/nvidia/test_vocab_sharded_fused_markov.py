# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical equivalence tests for vocab-sharded fused DSpark Markov sampling.

Verifies that `FusedMarkovSampler` under `--enable-vocab-sharded-sampling`
matches unfused `DSparkSpeculator` (and full-vocabulary drafting) across
small-batch GEMV and Tensor-Core GEMM regimes, greedy and probabilistic
sampling, multiple TP sizes and shard alignments, FP32/BF16 logits, FP64
Gumbel, adaptive verification (confidence head), NaN/tie-breaking, and
`ShardedMarkovSampling` confidence-head parity. Runs on CUDA or on CPU with
`TRITON_INTERPRET=1`.
"""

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
from vllm.models.deepseek_v41.nvidia.dspark import DSparkDeepseekV4ForCausalLM
from vllm.models.deepseek_v41.nvidia.ops.fused_markov import FusedMarkovSampler
from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling.sharded_markov import (
    ShardedMarkovSampling,
)
from vllm.v1.worker.gpu.sample import vocab_shard
from vllm.v1.worker.gpu.sample.vocab_shard import VocabShardInfo
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

N_SPEC = 5


def _make_inputs(
    seed: int,
    vocab: int,
    rank: int,
    reqs: int,
    *,
    exact_bf16: bool = True,
    base_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    slots_cap = max(reqs + 4, 12)
    temps_pattern = [0.0, 0.7, 1.0, 1.3, 0.0, 0.9, 1.0, 0.6]
    temps = torch.tensor(
        [temps_pattern[i % len(temps_pattern)] for i in range(slots_cap)],
        dtype=torch.float32,
        device=DEVICE,
    )
    if exact_bf16:
        # Small exact binary fractions so both bias dot products and base + bias
        # sums are representable in BF16 without rounding ambiguity (even under
        # TRITON_INTERPRET=1's RTZ bf16 cast on CPU).
        w1 = (torch.randint(-1, 2, (vocab, rank), generator=g, device=DEVICE) / 4).to(
            torch.bfloat16
        )
        w2 = (torch.randint(-1, 2, (vocab, rank), generator=g, device=DEVICE) / 4).to(
            torch.bfloat16
        )
        base = (
            torch.randint(-16, 17, (reqs * N_SPEC, vocab), generator=g, device=DEVICE)
            / 4
        ).to(base_dtype)
    else:
        w1 = (torch.randn(vocab, rank, generator=g, device=DEVICE) * 0.25).to(
            torch.bfloat16
        )
        w2 = (torch.randn(vocab, rank, generator=g, device=DEVICE) * 0.05).to(
            torch.bfloat16
        )
        base = (torch.randn(reqs * N_SPEC, vocab, generator=g, device=DEVICE) * 3).to(
            base_dtype
        )
    slots = torch.randperm(slots_cap, generator=g, device=DEVICE)[:reqs]
    if reqs >= 2:
        slots[-1] = -1  # CUDA-graph padding row
    return {
        "base": base,
        "w1": w1,
        "w2": w2,
        "slots": slots,
        "slots_cap": torch.tensor(slots_cap),
        "temps": temps,
        "anchors": torch.randint(0, vocab, (reqs,), generator=g, device=DEVICE),
        "seeds": torch.randint(0, 2**62, (slots_cap,), generator=g, device=DEVICE),
        "hidden": torch.randn(reqs * N_SPEC, 8, generator=g, device=DEVICE).to(
            torch.bfloat16
        ),
    }


def _build_speculator(
    x: dict[str, torch.Tensor],
    info: VocabShardInfo | None,
    *,
    vocab: int,
    tp_size: int,
    reqs: int,
    probabilistic: bool = True,
    use_confidence_head: bool = True,
    use_fp64: bool = False,
    fused: bool = False,
) -> DSparkSpeculator:
    base = x["base"]
    if info is not None:
        infos, width = make_shard_infos(vocab, tp_size)
        base = shard_logits(base, infos, width)[info.tp_rank]
    slots_cap = int(x["slots_cap"].item())
    rank = x["w1"].shape[1]

    def _forbid_full_logits(_h):
        raise AssertionError("full-vocab compute_draft_logits must not be called")

    def _forbid_markov_bias(_e):
        raise AssertionError("unfused markov_bias must not be called")

    s = DSparkSpeculator.__new__(DSparkSpeculator)
    s.vocab_shard_info = info
    model = SimpleNamespace(
        model=SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=x["w1"]))
        ),
        compute_draft_logits=_forbid_full_logits
        if (info is not None and fused)
        else (lambda h: base),
        compute_logits_local=lambda h: base.clone(),
        markov_embed=lambda ids: F.embedding(ids, x["w1"]),
        markov_bias=_forbid_markov_bias
        if (info is not None and fused)
        else (lambda e: F.linear(e, x["w2"])),
        markov_bias_weight=lambda: x["w2"],
        map_draft_to_target=lambda ids: ids,
        compute_confidence=lambda h, e: (
            h.float().mean(-1) + e.float().sum(-1)
        ).sigmoid(),
    )
    if fused:
        with torch.device(DEVICE):
            model.sample_sequential = FusedMarkovSampler(
                slots_cap,
                vocab,
                rank,
                torch.bfloat16,
                N_SPEC,
                use_fp64=use_fp64,
            )
    s.model = model
    s.num_speculative_steps = N_SPEC
    s.use_confidence_head = use_confidence_head
    s.temperature = x["temps"]
    s.seeds = x["seeds"]
    s._draft_topk = s.acceptance_estimator = s.draft_watermarker = None
    s._d2t_scatter_index = None
    s.use_fp64_gumbel = use_fp64
    s._fuse_markov_bias = probabilistic
    s.draft_logits = None
    if probabilistic:
        cache = torch.zeros(
            slots_cap, N_SPEC, base.shape[-1], dtype=base.dtype, device=DEVICE
        )
        s.draft_logits = SimpleNamespace(
            values=cache,
            row_mapping=None,
            vocab_sharded=info is not None,
        )
    s.draft_token_confidence_probs = torch.zeros(reqs, N_SPEC, device=DEVICE)
    s._step_cols = torch.arange(N_SPEC, dtype=torch.int32, device=DEVICE)
    s.sample_indices = torch.arange(reqs * N_SPEC, device=DEVICE)
    s.sample_idx_mapping = x["slots"].repeat_interleave(N_SPEC)
    s.sample_pos = torch.arange(reqs * N_SPEC, device=DEVICE) + 1000
    s._anchor_idx = torch.arange(reqs, device=DEVICE) * N_SPEC
    input_ids = torch.zeros(reqs * N_SPEC, dtype=torch.int32, device=DEVICE)
    input_ids[s._anchor_idx] = x["anchors"].to(torch.int32)
    s.input_buffers = SimpleNamespace(input_ids=input_ids)
    s.draft_tokens = torch.zeros(reqs, N_SPEC, dtype=torch.int64, device=DEVICE)
    return s


def _run_draft(
    s: DSparkSpeculator, x: dict[str, torch.Tensor], reqs: int
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    DSparkSpeculator._sample_sequential(s, reqs, x["hidden"])
    cache = s.draft_logits.values.clone() if s.draft_logits is not None else None
    return s.draft_tokens.clone(), cache, s.draft_token_confidence_probs.clone()


def _merge_caches(
    caches: list[torch.Tensor], infos: list[VocabShardInfo]
) -> torch.Tensor:
    parts = [c[..., : i.valid_width] for c, i in zip(caches, infos) if i.valid_width]
    return torch.cat(parts, dim=-1)


@requires_triton
@pytest.mark.parametrize("reqs", [1, 4, 8, 9, 17])
@pytest.mark.parametrize("probabilistic", [True, False])
@pytest.mark.parametrize("use_confidence_head", [True, False])
def test_vocab_sharded_fused_bit_exact_vs_unfused(
    reqs: int, probabilistic: bool, use_confidence_head: bool
):
    """Exact-BF16 inputs: fused vocab-sharded path matches unfused sharded and
    full-vocab paths bit-for-bit across GEMV (<=8) and Tensor-Core GEMM (>8)."""
    # 519 on CPU (shard_width=144, valid_width=87 on rank 3 -> full, partial,
    # and pure-padding 64-col blocks); 4103 on CUDA.
    vocab = 4103 if DEVICE.type == "cuda" else 519
    rank, tp_size = 16, 4
    x = _make_inputs(
        seed=reqs * 17 + int(probabilistic), vocab=vocab, rank=rank, reqs=reqs
    )
    infos, _ = make_shard_infos(vocab, tp_size)

    ref_full = _run_draft(
        _build_speculator(
            x,
            None,
            vocab=vocab,
            tp_size=tp_size,
            reqs=reqs,
            probabilistic=probabilistic,
            use_confidence_head=use_confidence_head,
            fused=False,
        ),
        x,
        reqs,
    )
    unfused_shards = run_tp_sim(
        tp_size,
        lambda r: _run_draft(
            _build_speculator(
                x,
                infos[r],
                vocab=vocab,
                tp_size=tp_size,
                reqs=reqs,
                probabilistic=probabilistic,
                use_confidence_head=use_confidence_head,
                fused=False,
            ),
            x,
            reqs,
        ),
    )
    fused_shards = run_tp_sim(
        tp_size,
        lambda r: _run_draft(
            _build_speculator(
                x,
                infos[r],
                vocab=vocab,
                tp_size=tp_size,
                reqs=reqs,
                probabilistic=probabilistic,
                use_confidence_head=use_confidence_head,
                fused=True,
            ),
            x,
            reqs,
        ),
    )

    ref_tok, ref_cache, ref_conf = ref_full
    for r in range(tp_size):
        u_tok, u_cache, u_conf = unfused_shards[r]
        f_tok, f_cache, f_conf = fused_shards[r]
        assert torch.equal(f_tok, ref_tok)
        assert torch.equal(f_tok, u_tok)
        assert torch.equal(f_conf, ref_conf)
        assert torch.equal(f_conf, u_conf)
        if probabilistic:
            assert f_cache is not None and u_cache is not None
            assert torch.equal(f_cache, u_cache)
    if probabilistic:
        assert ref_cache is not None
        merged = _merge_caches([c for _, c, _ in fused_shards], infos)
        assert torch.equal(merged, ref_cache)


@requires_triton
@pytest.mark.parametrize(
    "vocab,tp_size,reqs,base_dtype,use_fp64",
    [
        (512, 1, 4, torch.bfloat16, False),
        (512, 2, 10, torch.bfloat16, False),
        (1024, 8, 4, torch.bfloat16, False),
        (17, 4, 4, torch.bfloat16, False),  # empty tail shards (ranks 2, 3)
        (519, 4, 4, torch.float32, False),  # FP32 base logits & cache
        (519, 4, 10, torch.bfloat16, True),  # FP64 Gumbel on GEMM path
        (519, 4, 4, torch.bfloat16, True),  # FP64 Gumbel on GEMV path
    ],
)
def test_vocab_sharded_fused_topologies_and_dtypes(
    vocab: int,
    tp_size: int,
    reqs: int,
    base_dtype: torch.dtype,
    use_fp64: bool,
):
    """Covers TP=1/2/4/8, empty tail shards, FP32 base/cache, and FP64 Gumbel."""
    rank = 16
    x = _make_inputs(
        seed=vocab + tp_size + reqs,
        vocab=vocab,
        rank=rank,
        reqs=reqs,
        exact_bf16=True,
        base_dtype=base_dtype,
    )
    infos, _ = make_shard_infos(vocab, tp_size)

    def _run_mode(fused: bool):
        return run_tp_sim(
            tp_size,
            lambda r: _run_draft(
                _build_speculator(
                    x,
                    infos[r],
                    vocab=vocab,
                    tp_size=tp_size,
                    reqs=reqs,
                    probabilistic=True,
                    use_confidence_head=True,
                    use_fp64=use_fp64,
                    fused=fused,
                ),
                x,
                reqs,
            ),
        )

    unfused = _run_mode(False)
    fused = _run_mode(True)
    for r in range(tp_size):
        assert torch.equal(fused[r][0], unfused[r][0])
        assert torch.equal(fused[r][1], unfused[r][1])
        assert torch.equal(fused[r][2], unfused[r][2])


@requires_triton
@pytest.mark.parametrize("reqs", [1, 16])
def test_vocab_sharded_fused_realistic_rank256_numerics(reqs: int):
    """Realistic DeepSeek-V4.1 rank=256 Gaussian BF16 weights: cached step-0
    logits match unfused within 1 BF16 ULP, and zero full-vocab AllGather
    occurs (only O(reqs) packed pairs are gathered)."""
    vocab = 2048 if DEVICE.type == "cuda" else 512
    rank, tp_size = 256, 4
    x = _make_inputs(
        seed=77 + reqs, vocab=vocab, rank=rank, reqs=reqs, exact_bf16=False
    )
    infos, _ = make_shard_infos(vocab, tp_size)
    gathered_shapes: list[tuple[int, ...]] = []

    def _spy_run(fused: bool):
        installed = False

        def _rank_fn(r: int):
            nonlocal installed
            if fused and not installed:
                installed = True
                real_ag = vocab_shard.all_gather_rank_major

                def _recording_ag(t: torch.Tensor) -> torch.Tensor:
                    gathered_shapes.append(tuple(t.shape))
                    return real_ag(t)

                vocab_shard.all_gather_rank_major = _recording_ag
            spec = _build_speculator(
                x,
                infos[r],
                vocab=vocab,
                tp_size=tp_size,
                reqs=reqs,
                probabilistic=True,
                use_confidence_head=True,
                fused=fused,
            )
            return _run_draft(spec, x, reqs)

        return run_tp_sim(tp_size, _rank_fn)

    unfused = _spy_run(False)
    fused = _spy_run(True)
    # Exactly N_SPEC compact O(reqs) all-gathers per rank (never full-vocab).
    assert gathered_shapes == [(reqs, 2)] * (tp_size * N_SPEC)
    for r in range(tp_size):
        assert torch.equal(fused[r][0], fused[0][0])
        assert torch.equal(fused[r][2], fused[0][2])
    valid_slots = x["slots"][x["slots"] >= 0]
    ref_step0 = _merge_caches([c for _, c, _ in unfused], infos)[valid_slots, 0]
    got_step0 = _merge_caches([c for _, c, _ in fused], infos)[valid_slots, 0]
    # Different FP32 accumulation order across rank=256 can differ by <= 1 BF16 ULP
    # (up to 2 ULP under TRITON_INTERPRET=1's RTZ bf16 cast on CPU).
    atol = 2e-2 if DEVICE.type == "cuda" else 0.1
    torch.testing.assert_close(got_step0, ref_step0, rtol=2e-2, atol=atol)


@requires_triton
@pytest.mark.parametrize("probabilistic", [True, False])
def test_vocab_sharded_fused_ties_and_nans(probabilistic: bool):
    """Cross-rank exact ties pick lowest global token ID; NaN handling matches
    `sharded_gumbel_sample` (NaN wins) and `sharded_greedy_argmax` (NaN -> -inf)."""
    vocab, rank, tp_size, reqs = 512, 16, 4, 4
    infos, sw = make_shard_infos(vocab, tp_size)
    x = _make_inputs(seed=99, vocab=vocab, rank=rank, reqs=reqs, exact_bf16=True)
    x["temps"].zero_()  # deterministic greedy rows to inspect exact ties/NaNs
    x["w2"].zero_()  # isolate base logit ties and NaNs cleanly
    # Row 0: exact cross-rank tie between shard 0 col 5 and shard 2 col 5.
    x["base"][0, 5] = 25.0
    x["base"][0, 2 * sw + 5] = 25.0
    # Row 1: NaN on shard 1.
    x["base"][N_SPEC, sw + 3] = float("nan")
    # Row 2: all -inf.
    x["base"][2 * N_SPEC].fill_(float("-inf"))

    unfused = run_tp_sim(
        tp_size,
        lambda r: _run_draft(
            _build_speculator(
                x,
                infos[r],
                vocab=vocab,
                tp_size=tp_size,
                reqs=reqs,
                probabilistic=probabilistic,
                use_confidence_head=False,
                fused=False,
            ),
            x,
            reqs,
        ),
    )
    fused = run_tp_sim(
        tp_size,
        lambda r: _run_draft(
            _build_speculator(
                x,
                infos[r],
                vocab=vocab,
                tp_size=tp_size,
                reqs=reqs,
                probabilistic=probabilistic,
                use_confidence_head=False,
                fused=True,
            ),
            x,
            reqs,
        ),
    )
    for r in range(tp_size):
        assert torch.equal(fused[r][0], unfused[r][0])


def test_meta_init_materialize():
    """`FusedMarkovSampler.materialize` allocates both full-vocab and
    vocab-sharded scratch tensors from meta init."""
    with torch.device("meta"):
        sampler = FusedMarkovSampler(16, 4096, 32, torch.bfloat16, N_SPEC)
    assert sampler.markov_embed.is_meta
    assert sampler._sharded.block_max.is_meta
    assert sampler._sharded.block_arg.is_meta
    assert sampler._sharded.packed.is_meta
    sampler.materialize(torch.device("cpu"))
    assert not sampler.markov_embed.is_meta
    assert not sampler._sharded.block_max.is_meta
    assert not sampler._sharded.block_arg.is_meta
    assert not sampler._sharded.packed.is_meta


def test_sharded_markov_sampling_feeds_confidence_head():
    """`ShardedMarkovSampling` computes identical confidence probabilities to
    the stock loop under adaptive verification, and delegates vocab-sharded
    calls to its fallback."""
    vocab, rank, reqs = 256, 16, 4
    x = _make_inputs(seed=11, vocab=vocab, rank=rank, reqs=reqs, exact_bf16=True)
    expected_tokens = torch.randint(
        0, vocab, (reqs, N_SPEC), dtype=torch.int64, device=DEVICE
    )

    class _FakeSharded:
        def supports_batch(self, n: int) -> bool:
            return n <= 4

        def supports(self, n: int, base: torch.Tensor) -> bool:
            return True

        def fork_noise(self, *args) -> None:
            pass

        def join_noise(self) -> None:
            pass

        def sample(self, base, input_ids, qpr, idx_map, temp, cache, draft_tokens):
            draft_tokens[:reqs].copy_(expected_tokens)

    fallback_called = False

    def _fallback(spec, n, h):
        nonlocal fallback_called
        fallback_called = True
        return True

    wrapper = ShardedMarkovSampling(_FakeSharded(), _fallback, local_logits=False)
    spec = _build_speculator(
        x,
        None,
        vocab=vocab,
        tp_size=1,
        reqs=reqs,
        probabilistic=True,
        use_confidence_head=True,
        fused=False,
    )
    spec.num_query_per_req = N_SPEC
    assert wrapper(spec, reqs, x["hidden"])
    assert not fallback_called
    anchors = x["anchors"].to(torch.int64).unsqueeze(1)
    prev_tokens = torch.cat([anchors, expected_tokens[:, :-1]], dim=1)
    expected_embeds = F.embedding(prev_tokens, x["w1"])
    expected_conf = spec._confidence(x["hidden"], expected_embeds, (reqs, N_SPEC))
    assert expected_conf is not None
    assert torch.equal(spec.draft_token_confidence_probs[:reqs], expected_conf)

    # Vocab-sharded calls must delegate to fallback instead of writing full cache.
    spec.vocab_shard_info = make_shard_infos(vocab, 4)[0][0]
    assert wrapper(spec, reqs, x["hidden"])
    assert fallback_called


@pytest.mark.parametrize("vocab_sharded", [False, True])
def test_build_specialized_decode_adaptive_verification(
    monkeypatch, vocab_sharded: bool
):
    """`build_specialized_decode` installs `ShardedMarkovSampling` under
    adaptive verification when full-vocab, and preserves vocab-sharded
    `FusedMarkovSampler` when `--enable-vocab-sharded-sampling` is enabled."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.logits import (
        logits as logits_mod,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling import (
        sharded_markov as sm_mod,
    )

    cls: Any = DSparkDeepseekV4ForCausalLM
    model: Any = object.__new__(cls)
    model.model = SimpleNamespace()
    model.config = SimpleNamespace(vocab_size=256)
    model.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_vocab_sharded_sampling=vocab_sharded)
    )
    with torch.device("cpu"):
        fused = FusedMarkovSampler(8, 256, 16, torch.bfloat16, N_SPEC)
    model.sample_sequential = fused
    sentinel = object()
    monkeypatch.setattr(
        logits_mod, "SpecializedDecodeLogitsProcessor", lambda v: SimpleNamespace(v=v)
    )
    monkeypatch.setattr(sm_mod, "build_sharded_markov_sampling", lambda m, f: sentinel)
    target = SimpleNamespace(for_draft=lambda m: "draft_decode")
    assert model.build_specialized_decode(target) == "draft_decode"
    if vocab_sharded:
        assert model.sample_sequential is fused
    else:
        assert model.sample_sequential is sentinel


@requires_cuda
def test_vocab_sharded_fused_cuda_graph_replay():
    vocab, rank, tp_size, reqs = 4103, 16, 4, 8
    x = _make_inputs(seed=3, vocab=vocab, rank=rank, reqs=reqs, exact_bf16=True)
    info = make_shard_infos(vocab, tp_size)[0][1]
    spec = _build_speculator(
        x,
        info,
        vocab=vocab,
        tp_size=tp_size,
        reqs=reqs,
        probabilistic=True,
        use_confidence_head=True,
        fused=True,
    )
    model: Any = spec.model
    base = model.compute_logits_local(None)
    model.compute_logits_local = lambda h: base
    assert spec.draft_logits is not None
    outputs = (
        spec.draft_tokens,
        spec.draft_logits.values,
        spec.draft_token_confidence_probs,
    )

    def _repeat(t: torch.Tensor) -> torch.Tensor:
        return t.contiguous().unsqueeze(0).expand(tp_size, *t.shape).contiguous()

    with mock.patch.object(vocab_shard, "all_gather_rank_major", _repeat):
        DSparkSpeculator._sample_sequential(spec, reqs, x["hidden"])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            DSparkSpeculator._sample_sequential(spec, reqs, x["hidden"])
        for _ in range(2):
            base.copy_(torch.randn(base.shape, device=DEVICE) * 3)
            spec.sample_pos.add_(N_SPEC)
            graph.replay()
            replayed = [t.clone() for t in outputs]
            DSparkSpeculator._sample_sequential(spec, reqs, x["hidden"])
            for got, expected in zip(replayed, outputs):
                assert torch.equal(got, expected)
