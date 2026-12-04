# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import MethodType, SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.config.vllm import VllmConfig
from vllm.models.deepseek_v41.nvidia.ops import fused_markov
from vllm.models.deepseek_v41.nvidia.ops.fused_markov import FusedMarkovSampler
from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling.sharded_markov import (
    ShardedMarkovSampling,
)
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


def _schedule_config(narrow: bool, schedule: list[tuple[int, int, int]] | None):
    return SimpleNamespace(
        narrow_dflash_draft_block=narrow,
        num_speculative_tokens_per_batch_size=schedule,
        uses_dynamic_speculative_decoding=lambda: schedule is not None,
    )


@pytest.mark.parametrize(
    ("spec_cls", "narrow", "schedule", "expected"),
    [
        (DSparkSpeculator, False, [(1, 16, 5), (17, 32, 3), (33, 96, 2)], [5]),
        (DSparkSpeculator, True, None, [5]),
        (DSparkSpeculator, True, [(1, 16, 5), (17, 32, 3), (33, 96, 2)], [2, 3, 5]),
        (DFlashSpeculator, False, [(1, 16, 5), (17, 32, 3), (33, 96, 2)], [5]),
        (DFlashSpeculator, True, [(1, 16, 5), (17, 32, 3), (33, 96, 2)], [2, 3, 5]),
        (
            Inkling2DSparkSpeculator,
            False,
            [(1, 16, 5), (17, 32, 3), (33, 96, 2)],
            [5],
        ),
    ],
)
def test_dspark_draft_block_steps_opt_in(
    spec_cls: type[DFlashSpeculator],
    narrow: bool,
    schedule: list[tuple[int, int, int]] | None,
    expected: list[int],
) -> None:
    spec = object.__new__(spec_cls)
    spec.num_speculative_steps = 5
    spec.max_num_reqs = 96
    assert spec._get_draft_block_steps(_schedule_config(narrow, schedule)) == expected


def test_inkling2_rejects_explicit_narrow_draft_block() -> None:
    spec = object.__new__(Inkling2DSparkSpeculator)
    spec.num_speculative_steps = 5
    spec.max_num_reqs = 16
    with pytest.raises(ValueError, match="not supported for Inkling2 DSpark"):
        spec._get_draft_block_steps(_schedule_config(True, [(1, 16, 2)]))


def test_dspark_dynspec96_query_lens_stay_within_pcie_ipc_ar_envelope() -> None:
    schedule = [(1, 16, 5), (17, 32, 3), (33, 96, 2)]
    fake_vllm_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=96),
        speculative_config=_schedule_config(True, schedule),
        num_speculative_tokens=5,
    )
    fake_vllm_cfg.get_decode_cudagraph_query_lens = MethodType(
        VllmConfig.get_decode_cudagraph_query_lens, fake_vllm_cfg
    )
    spec = object.__new__(DSparkSpeculator)
    spec.num_speculative_steps = 5
    spec.num_query_per_req = 5  # anchor-first DSpark
    spec.max_num_reqs = 96
    spec.vllm_config = fake_vllm_cfg  # type: ignore[assignment]
    spec.draft_block_steps = spec._get_draft_block_steps(
        fake_vllm_cfg.speculative_config
    )

    query_lens = spec._draft_decode_query_lens()
    assert query_lens == {5: 16, 3: 32, 2: 96}
    # Every tier's max draft token count stays <= ar_max_rows=192 on SM120 TP8.
    assert max(q * max_reqs for q, max_reqs in query_lens.items()) == 192


def test_dspark_set_num_draft_steps_updates_anchor_and_context_tokens() -> None:
    spec = object.__new__(DSparkSpeculator)
    spec.num_speculative_steps = 5
    spec.num_query_per_req = 5
    spec.max_num_reqs = 96
    spec.max_num_tokens = 2048
    spec.draft_block_steps = [2, 3, 5]
    spec._sample_cols = {
        k: torch.arange(k, dtype=torch.int32).repeat(spec.max_num_reqs)
        for k in spec.draft_block_steps
    }
    req_range = torch.arange(spec.max_num_reqs, dtype=torch.int64)
    spec._anchor_indices = {k: req_range * k for k in spec.draft_block_steps}
    spec._set_num_draft_steps(5)

    assert spec._num_graph_context_tokens(64) == 384
    assert spec._anchor_idx[:4].tolist() == [0, 5, 10, 15]

    spec._set_num_draft_steps(2)
    assert spec.num_draft_steps == 2
    assert spec._anchor_idx[:4].tolist() == [0, 2, 4, 6]
    assert spec.sample_col[:6].tolist() == [0, 1, 0, 1, 0, 1]
    assert spec._num_graph_context_tokens(64) == 192
    assert spec._num_graph_context_tokens(96) == 288
    assert spec._num_graph_context_tokens(64, num_steps=5) == 384


def _build_minimal_dspark_spec(
    *,
    num_reqs: int = 3,
    max_k: int = 5,
    draft_k: int = 2,
    vocab: int = 8,
    hidden_size: int = 4,
    use_confidence_head: bool = True,
) -> tuple[DSparkSpeculator, list[int]]:
    recorded_prev: list[int] = []

    class _FakeModel:
        logits_processor = SimpleNamespace(org_vocab_size=vocab)

        def compute_draft_logits(self, h: torch.Tensor) -> torch.Tensor:
            return torch.zeros((h.shape[0], vocab), dtype=torch.float32)

        def markov_embed(self, prev: torch.Tensor) -> torch.Tensor:
            recorded_prev.extend(prev.tolist())
            return prev.float().unsqueeze(-1)

        def markov_bias(self, embed: torch.Tensor) -> torch.Tensor:
            # Make argmax deterministic: next token = (prev + 1) % vocab.
            next_tok = (embed.squeeze(-1).long() + 1) % vocab
            bias = torch.full((embed.shape[0], vocab), -10.0)
            bias.scatter_(1, next_tok.unsqueeze(-1), 10.0)
            return bias

        def map_draft_to_target(self, ids: torch.Tensor) -> torch.Tensor:
            return ids

        def compute_confidence(
            self, hidden: torch.Tensor, embeds: torch.Tensor
        ) -> torch.Tensor:
            return torch.full((hidden.shape[0],), 0.75, dtype=torch.float32)

    spec = object.__new__(DSparkSpeculator)
    spec.device = torch.device("cpu")
    spec.model = _FakeModel()  # type: ignore[assignment]
    spec.num_speculative_steps = max_k
    spec.num_query_per_req = max_k
    spec.max_num_reqs = num_reqs
    spec.draft_block_steps = [draft_k, max_k]
    spec._draft_topk = None
    spec.vocab_shard_info = None
    spec.draft_logits = None
    spec._d2t_scatter_index = None
    spec._draft_scatter_buf = None
    spec.draft_watermarker = None
    spec.acceptance_estimator = None
    spec.use_confidence_head = use_confidence_head
    spec._fuse_markov_bias = False
    spec._step_cols = torch.arange(max_k, dtype=torch.int32)
    spec._sample_cols = {
        k: torch.arange(k, dtype=torch.int32).repeat(num_reqs)
        for k in spec.draft_block_steps
    }
    req_range = torch.arange(num_reqs, dtype=torch.int64)
    spec._anchor_indices = {k: req_range * k for k in spec.draft_block_steps}
    spec._set_num_draft_steps(draft_k)

    # Anchor tokens sit at r * draft_k (anchor-first layout).
    input_ids = torch.zeros(num_reqs * max_k, dtype=torch.int64)
    for r in range(num_reqs):
        input_ids[r * draft_k] = r + 1
    spec.input_buffers = SimpleNamespace(input_ids=input_ids)  # type: ignore[assignment]
    spec.sample_indices = torch.arange(num_reqs * max_k, dtype=torch.int64)
    spec.sample_idx_mapping = torch.zeros(num_reqs * max_k, dtype=torch.int64)
    spec.sample_pos = torch.ones(num_reqs * max_k, dtype=torch.int64)
    spec.draft_tokens = torch.full((num_reqs, max_k), -9, dtype=torch.int64)
    spec.draft_token_confidence_probs = torch.full(
        (num_reqs, max_k), -1.0, dtype=torch.float32
    )
    return spec, recorded_prev


def test_dspark_sample_sequential_narrowed_uses_anchor_stride_and_slices_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, recorded_prev = _build_minimal_dspark_spec(num_reqs=3, max_k=5, draft_k=2)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.greedy_argmax",
        lambda logits: logits.argmax(dim=-1),
    )
    head_hidden = torch.zeros((6, 4), dtype=torch.float32)

    spec._sample_sequential(3, head_hidden)

    # Anchors [1, 2, 3] at stride 2 -> step 0: [2, 3, 4], step 1: [3, 4, 5].
    assert recorded_prev == [1, 2, 3, 2, 3, 4]
    assert spec.draft_tokens[:, :2].tolist() == [[2, 3], [3, 4], [4, 5]]
    # Trailing columns past num_draft_steps remain untouched.
    assert (spec.draft_tokens[:, 2:] == -9).all()
    assert torch.allclose(spec.draft_token_confidence_probs[:, :2], torch.tensor(0.75))
    assert (spec.draft_token_confidence_probs[:, 2:] == -1.0).all()


def test_dspark_sample_sequential_skips_unmarked_hook_when_narrowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, _ = _build_minimal_dspark_spec(num_reqs=2, max_k=5, draft_k=2)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.greedy_argmax",
        lambda logits: logits.argmax(dim=-1),
    )
    calls: list[int] = []

    class _UnmarkedHook:
        def __call__(
            self, _spec: DSparkSpeculator, num_reqs: int, _hidden: torch.Tensor
        ) -> bool:
            calls.append(num_reqs)
            return True

    class _MarkedHook(_UnmarkedHook):
        supports_narrow_draft_block = True

    spec.model.sample_sequential = _UnmarkedHook()  # type: ignore[attr-defined]
    spec._sample_sequential(2, torch.zeros((4, 4), dtype=torch.float32))
    assert calls == []

    spec.model.sample_sequential = _MarkedHook()  # type: ignore[attr-defined]
    spec._sample_sequential(2, torch.zeros((4, 4), dtype=torch.float32))
    assert calls == [2]


def test_dspark_sample_sequential_sharded_narrowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec, _ = _build_minimal_dspark_spec(num_reqs=3, max_k=5, draft_k=2, vocab=8)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.greedy_argmax",
        lambda logits: logits.argmax(dim=-1),
    )
    fake_tp = SimpleNamespace(world_size=2, rank_in_group=0)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.get_tp_group",
        lambda: fake_tp,
    )
    spec.compute_draft_logits_local = (  # type: ignore[method-assign]
        lambda hidden, _: torch.zeros((hidden.shape[0], 4), dtype=torch.float32)
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.all_to_all_vocab_shards",
        lambda local, send_splits, num_local: torch.zeros(
            (num_local, 8), dtype=torch.float32
        ),
    )
    fake_comm = SimpleNamespace(
        all_gather=lambda packed, dim=0: torch.cat([packed, packed], dim=0)
    )
    spec._sharded_sequential_comm = fake_comm  # type: ignore[assignment]

    spec._sample_sequential_sharded(3, torch.zeros((6, 4), dtype=torch.float32))

    # Rank 0 owns reqs 0 and 2 (anchors 1 and 3); capacity=2, n_spec=2.
    assert spec.draft_tokens[0, :2].tolist() == [2, 3]
    assert spec.draft_tokens[2, :2].tolist() == [4, 5]
    assert (spec.draft_tokens[:, 2:] == -9).all()
    assert torch.allclose(spec.draft_token_confidence_probs[:, :2], torch.tensor(0.75))
    assert (spec.draft_token_confidence_probs[:, 2:] == -1.0).all()


def test_fused_markov_sampler_separates_num_steps_and_cache_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    max_reqs, max_k, draft_k, vocab, rank = 4, 5, 2, 16, 4
    sampler = FusedMarkovSampler(max_reqs, vocab, rank, torch.bfloat16, max_k)
    assert sampler.supports_narrow_draft_block is True

    sample_calls: list[dict[str, object]] = []
    select_calls: list[dict[str, object]] = []

    class _FakeKernel:
        def __init__(self, log: list[dict[str, object]]) -> None:
            self.log = log

        def __getitem__(self, grid: object):
            def _launch(*args: object, **kwargs: object) -> None:
                self.log.append({"grid": grid, "args": args, "kwargs": kwargs})

            return _launch

    monkeypatch.setattr(
        fused_markov, "_markov_sample_kernel", _FakeKernel(sample_calls)
    )
    monkeypatch.setattr(
        fused_markov, "_markov_select_kernel", _FakeKernel(select_calls)
    )

    spec = SimpleNamespace(
        model=SimpleNamespace(
            compute_draft_logits=lambda h: torch.zeros(
                (h.shape[0], vocab), dtype=torch.bfloat16
            ),
            markov_embed=lambda ids: torch.ones(
                (ids.shape[0], rank), dtype=torch.bfloat16
            ),
            markov_bias=lambda e: torch.zeros(
                (e.shape[0], vocab), dtype=torch.bfloat16
            ),
            model=SimpleNamespace(
                markov_head=SimpleNamespace(
                    markov_w1=SimpleNamespace(
                        weight=torch.zeros((vocab, rank), dtype=torch.bfloat16)
                    )
                )
            ),
        ),
        num_speculative_steps=max_k,
        num_draft_steps=draft_k,
        sample_indices=torch.arange(max_reqs * max_k, dtype=torch.int64),
        sample_idx_mapping=torch.zeros(max_reqs * max_k, dtype=torch.int64),
        sample_pos=torch.ones(max_reqs * max_k, dtype=torch.int64),
        temperature=torch.zeros(max_reqs, dtype=torch.float32),
        seeds=torch.zeros(max_reqs, dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros(max_reqs * max_k, dtype=torch.int64)
        ),
        _anchor_idx=torch.arange(max_reqs, dtype=torch.int64) * draft_k,
        draft_logits=SimpleNamespace(
            values=torch.zeros((max_reqs, max_k, vocab), dtype=torch.bfloat16),
            row_mapping=None,
        ),
        acceptance_estimator=None,
        draft_watermarker=None,
        _d2t_scatter_index=None,
        draft_tokens=torch.zeros((max_reqs, max_k), dtype=torch.int64),
        draft_token_confidence_probs=torch.full(
            (max_reqs, max_k), -1.0, dtype=torch.float32
        ),
        use_confidence_head=True,
        _confidence=lambda hidden, embeds, shape: torch.full(
            shape, 0.5, dtype=torch.float32
        ),
    )

    assert sampler(spec, 3, torch.zeros((6, 8), dtype=torch.bfloat16)) is True
    assert len(sample_calls) == draft_k
    assert len(select_calls) == draft_k
    for call in sample_calls:
        kwargs = call["kwargs"]
        assert isinstance(kwargs, dict)
        assert kwargs["NUM_STEPS"] == draft_k
        assert kwargs["CACHE_STEPS"] == max_k
    for call in select_calls:
        kwargs = call["kwargs"]
        args = call["args"]
        assert isinstance(kwargs, dict) and isinstance(args, tuple)
        assert kwargs["NUM_STEPS"] == draft_k
        assert kwargs["CACHE_STEPS"] == max_k
        step_embeds_arg = args[10]
        assert isinstance(step_embeds_arg, torch.Tensor)
        assert step_embeds_arg.shape == (3, draft_k, rank)
        assert step_embeds_arg.is_contiguous()
    assert torch.allclose(
        spec.draft_token_confidence_probs[:3, :draft_k], torch.tensor(0.5)
    )
    assert (spec.draft_token_confidence_probs[:3, draft_k:] == -1.0).all()


def test_sharded_markov_sampling_falls_back_when_narrowed() -> None:
    sharded = mock.MagicMock()
    sharded.supports_batch.return_value = True
    fallback = mock.MagicMock(return_value=True)
    wrapper = ShardedMarkovSampling(sharded, fallback, local_logits=True)
    assert wrapper.supports_narrow_draft_block is True

    spec = SimpleNamespace(num_draft_steps=2, num_speculative_steps=5)
    head_hidden = torch.zeros((4, 8))
    assert wrapper(spec, 2, head_hidden) is True  # type: ignore[arg-type]
    fallback.assert_called_once_with(spec, 2, head_hidden)
    sharded.supports_batch.assert_not_called()


def test_speculative_config_allows_narrow_draft_block_for_dspark() -> None:
    from vllm.config.speculative import SpeculativeConfig

    default_cfg = SpeculativeConfig(
        method="ngram", num_speculative_tokens=3, prompt_lookup_max=4
    )
    assert default_cfg.narrow_dflash_draft_block is False

    with pytest.raises(
        ValueError,
        match="narrow_dflash_draft_block requires method='dflash' or method='dspark'",
    ):
        SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=3,
            prompt_lookup_max=4,
            narrow_dflash_draft_block=True,
        )
