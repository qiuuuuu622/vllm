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


def test_dspark_sample_sequential_sharded_routes_int64_via_pcie_ipc_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_sample_sequential_sharded` routes `int64` packed tokens+confidences
    through `vocab_shard.all_gather_rank_major` BF16 PCIe IPC when eligible and
    falls back cleanly to NCCL with identical output when disabled or
    out-of-envelope."""
    from vllm.distributed.device_communicators import cuda_communicator
    from vllm.distributed.device_communicators.pcie_ipc_envelope import (
        EnvelopeDecision,
    )
    from vllm.distributed.device_communicators.pcie_transport import (
        PcieCollectiveRouter,
    )
    from vllm.v1.worker.gpu.sample import vocab_shard

    tp_size, num_reqs, max_k, draft_k = 2, 3, 5, 2

    # Build rank 1's peer packed payload (tokens + bit-cast float32 confidences)
    # so the test verifies multi-rank reordering across both ranks.
    rank1_tokens = torch.tensor([[6, 7], [0, 0]], dtype=torch.int64)
    rank1_conf = torch.tensor([[0.25, 0.5], [0.0, 0.0]], dtype=torch.float32)
    rank1_packed = torch.cat([rank1_tokens, rank1_conf.view(torch.int32).long()], dim=1)

    def _run_case(
        *,
        ipc_enabled: bool,
        in_envelope: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], int]:
        spec, _ = _build_minimal_dspark_spec(
            num_reqs=num_reqs, max_k=max_k, draft_k=draft_k, vocab=8
        )
        monkeypatch.setattr(
            "vllm.v1.worker.gpu.spec_decode.dspark.speculator.greedy_argmax",
            lambda logits: logits.argmax(dim=-1),
        )
        monkeypatch.setattr(
            "vllm.v1.worker.gpu.spec_decode.dspark.speculator.get_tp_group",
            lambda: SimpleNamespace(world_size=tp_size, rank_in_group=0),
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

        # Allow CPU tensors through `_try_pcie_ipc_all_gather`'s `is_cuda` check
        # by wrapping the packed input only for the CUDA predicate check.
        orig_try = vocab_shard._try_pcie_ipc_all_gather
        monkeypatch.setattr(vocab_shard, "dbo_enabled", lambda *_a, **_k: False)

        ipc_shapes: list[tuple[int, int]] = []
        width = 656
        ag_env = EnvelopeDecision.from_points([(1, in_envelope), (4, in_envelope)])

        def _ag_should_use(buf: torch.Tensor) -> bool:
            return ag_env.allows(buf.shape[0]) and buf.shape[1] == width

        def _ag_call(buf: torch.Tensor) -> torch.Tensor:
            ipc_shapes.append(tuple(buf.shape))
            # Pack rank 1 into an identical BF16 row layout.
            peer_buf = torch.zeros_like(buf)
            r1_bytes = rank1_packed.contiguous().reshape(-1).view(torch.uint8)
            peer_buf.view(torch.uint8).view(-1)[: r1_bytes.numel()].copy_(r1_bytes)
            return torch.cat([buf, peer_buf], dim=0)

        ag_comm = SimpleNamespace(
            disabled=not ipc_enabled,
            workspace=object(),
            dtype=torch.bfloat16,
            widths=frozenset({width}),
            max_rows={width: 4 if in_envelope else 0},
            world_size=tp_size,
            should_use=_ag_should_use,
            all_gather=_ag_call,
        )

        nccl_calls = 0

        def _nccl_ag(out: torch.Tensor, inp: torch.Tensor) -> None:
            nonlocal nccl_calls
            nccl_calls += 1
            out.copy_(torch.cat([inp, rank1_packed.unsqueeze(0)], dim=0))

        pynccl = SimpleNamespace(disabled=False, all_gather=_nccl_ag)
        comm = cuda_communicator.CudaCommunicator.__new__(
            cuda_communicator.CudaCommunicator
        )
        comm.world_size = tp_size
        comm.pcie_dma_ring = None
        comm.pynccl_comm = pynccl  # type: ignore[assignment]
        comm.fi_pcie_ipc_ar_comm = None
        comm.fi_pcie_ipc_ag_comm = ag_comm  # type: ignore[assignment]
        comm.pcie = PcieCollectiveRouter(tp_size, None, None, None)

        # Exercise `_try_pcie_ipc_all_gather` on CPU tensors by simulating `is_cuda`.
        class _CudaShimTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:  # type: ignore[override]
                return True

        def _shim_try(t: torch.Tensor, *, dev_comm=None):
            return orig_try(t.as_subclass(_CudaShimTensor), dev_comm=dev_comm)

        monkeypatch.setattr(vocab_shard, "_try_pcie_ipc_all_gather", _shim_try)
        spec._sharded_sequential_comm = comm  # type: ignore[assignment]
        spec._sample_sequential_sharded(
            num_reqs, torch.zeros((num_reqs * draft_k, 4), dtype=torch.float32)
        )
        return (
            spec.draft_tokens[:num_reqs, :draft_k].clone(),
            spec.draft_token_confidence_probs[:num_reqs, :draft_k].clone(),
            ipc_shapes,
            nccl_calls,
        )

    toks_ipc, conf_ipc, ipc_shapes, nccl_ipc = _run_case(
        ipc_enabled=True, in_envelope=True
    )
    assert ipc_shapes == [(1, 656)]
    assert nccl_ipc == 0
    # Reqs 0, 2 from rank 0 (anchors 1, 3 -> [2,3], [4,5], conf 0.75);
    # Req 1 from rank 1 ([6,7], conf [0.25, 0.5]).
    assert toks_ipc.tolist() == [[2, 3], [6, 7], [4, 5]]
    assert torch.allclose(
        conf_ipc, torch.tensor([[0.75, 0.75], [0.25, 0.5], [0.75, 0.75]])
    )

    # Out-of-envelope -> clean NCCL fallback, bit-identical outputs.
    toks_ooe, conf_ooe, ipc_ooe, nccl_ooe = _run_case(
        ipc_enabled=True, in_envelope=False
    )
    assert ipc_ooe == []
    assert nccl_ooe == 1
    assert torch.equal(toks_ooe, toks_ipc)
    assert torch.equal(conf_ooe, conf_ipc)

    # Disabled PCIe IPC -> clean NCCL fallback, bit-identical outputs.
    toks_dis, conf_dis, ipc_dis, nccl_dis = _run_case(
        ipc_enabled=False, in_envelope=True
    )
    assert ipc_dis == []
    assert nccl_dis == 1
    assert torch.equal(toks_dis, toks_ipc)
    assert torch.equal(conf_dis, conf_ipc)


def test_all_gather_rank_major_tp1_exact_fit_and_deterministic_width_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`all_gather_rank_major` handles `world_size=1` without collectives,
    supports exact-fit `int64` views, checks `should_use` before copying, and
    breaks candidate ties deterministically by width."""
    from vllm.v1.worker.gpu.sample import vocab_shard

    x = torch.arange(16, dtype=torch.int64).view(4, 4)  # 128 bytes
    tp1_comm = SimpleNamespace(
        world_size=1,
        all_gather=mock.Mock(side_effect=AssertionError("TP1 must not all_gather")),
    )
    out_tp1 = vocab_shard.all_gather_rank_major(x, dev_comm=tp1_comm)
    assert out_tp1.shape == (1, 4, 4)
    assert torch.equal(out_tp1[0], x)

    # Tie-break between widths giving identical padded_bytes (2*32*2 == 1*64*2 == 128B):
    # width=32 (smaller width) must be tried deterministically before width=64.
    monkeypatch.setattr(vocab_shard, "dbo_enabled", lambda *_a, **_k: False)
    tried_widths: list[int] = []

    def _reject_32_accept_64(buf: torch.Tensor) -> bool:
        tried_widths.append(buf.shape[1])
        return buf.shape[1] == 64

    peer = x + 100
    ag_comm = SimpleNamespace(
        disabled=False,
        workspace=object(),
        dtype=torch.bfloat16,
        widths=frozenset({64, 32}),
        max_rows={32: 4, 64: 4},
        world_size=2,
        should_use=_reject_32_accept_64,
        all_gather=lambda buf: torch.cat(
            [buf, peer.reshape(-1).view(torch.uint8).view(torch.bfloat16).view(1, 64)],
            dim=0,
        ),
    )

    class _CudaShimTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    dev_comm = SimpleNamespace(
        world_size=2,
        fi_pcie_ipc_ag_comm=ag_comm,
        fi_pcie_ipc_ar_comm=None,
    )
    gathered = vocab_shard._try_pcie_ipc_all_gather(
        x.as_subclass(_CudaShimTensor), dev_comm=dev_comm
    )
    assert tried_widths == [32, 64]
    assert gathered is not None
    assert gathered.dtype == torch.int64 and gathered.shape == (2, 4, 4)
    assert torch.equal(gathered[0], x)
    assert torch.equal(gathered[1], peer)

    # Rejected padded candidate must return before launching a copy kernel.
    orig_empty = torch.empty

    def _tracking_empty(*args, **kwargs):
        buf = orig_empty(*args, **kwargs)
        buf.view(torch.uint8).fill_(0x5A)
        return buf

    monkeypatch.setattr(torch, "empty", _tracking_empty)
    observed_bufs: list[torch.Tensor] = []

    def _reject_padded(buf: torch.Tensor) -> bool:
        observed_bufs.append(buf)
        return False

    small = torch.arange(6, dtype=torch.int64).view(2, 3)  # 48 bytes != 128B row
    out_rej = vocab_shard._pack_and_pcie_all_gather(
        small,
        width=64,
        dtype=torch.bfloat16,
        world_size=2,
        should_use=_reject_padded,
        all_gather_fn=lambda _b: (_ for _ in ()).throw(AssertionError("unreachable")),
    )
    assert out_rej is None
    assert len(observed_bufs) == 1
    # Buffer remained untouched (still 0x5A sentinel, never overwritten by `small`).
    assert (observed_bufs[0].view(torch.uint8) == 0x5A).all()
