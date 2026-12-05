# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Kimi-K3.1 DSpark narrow-block ShardedMarkov support and
opt-in `--enable-vocab-sharded-sampling` wiring."""

from types import MethodType, SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers import logits_processor as lp_mod
from vllm.model_executor.layers import vocab_parallel_embedding as vpe_mod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_dspark import (
    DSparkMarkovHead,
    Qwen3DSparkForCausalLM,
)
from vllm.models.kimi_k3.nvidia.dspark_mla import K3DSparkForCausalLM
from vllm.models.kimi_k3.nvidia.model import (
    KimiK3ForConditionalGeneration,
    KimiLinearForCausalLM,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (
    linears as drafter_linears,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (
    markov as drafter_markov,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.gqa import (
    SpecializedQwen3DSparkForCausalLM,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.model import (
    SpecializedK3DSparkForCausalLM,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import (
    logits_gather as logits_gather_mod,
)
from vllm.v1.worker.gpu.sample.vocab_shard import (
    VocabShardInfo,
    get_vocab_shard_info,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


def _make_tp_head(
    monkeypatch: pytest.MonkeyPatch,
    vocab_size: int,
    hidden_size: int,
    tp_rank: int,
    tp_size: int,
    full_weight: torch.Tensor,
    *,
    padding_size: int = 16,
) -> ParallelLMHead:
    monkeypatch.setattr(vpe_mod, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(
        vpe_mod, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    head = ParallelLMHead(
        vocab_size,
        hidden_size,
        params_dtype=full_weight.dtype,
        padding_size=padding_size,
    )
    with torch.no_grad():
        head.weight_loader(head.weight, full_weight)
    return head


def _make_processor(
    vocab_size: int,
    *,
    scale: float = 1.0,
    soft_cap: float | None = None,
    logits_as_input: bool = False,
    head_dtype: torch.dtype | None = None,
    use_all_gather: bool = True,
) -> LogitsProcessor:
    proc = LogitsProcessor.__new__(LogitsProcessor)
    nn.Module.__init__(proc)
    proc.vocab_size = vocab_size
    proc.org_vocab_size = vocab_size
    proc.scale = scale
    proc.soft_cap = soft_cap
    proc.logits_as_input = logits_as_input
    proc.use_all_gather = use_all_gather
    proc.head_dtype = head_dtype
    return proc


def _make_kimi_lm(
    head: ParallelLMHead,
    proc: LogitsProcessor,
    *,
    needs_norm_in_logits: bool,
    norm_scale: float = 2.0,
) -> KimiLinearForCausalLM:
    lm: Any = object.__new__(KimiLinearForCausalLM)  # type: ignore[type-abstract]
    nn.Module.__init__(lm)
    lm.lm_head = head
    lm.logits_processor = proc
    lm.needs_norm_in_logits = needs_norm_in_logits
    lm.model = SimpleNamespace(norm=lambda h, r: h * norm_scale)
    return lm


def _make_kimi_vlm(lm: KimiLinearForCausalLM) -> KimiK3ForConditionalGeneration:
    vlm: Any = object.__new__(KimiK3ForConditionalGeneration)  # type: ignore[type-abstract]
    nn.Module.__init__(vlm)
    vlm.language_model = lm
    return vlm


def _make_markov_head(
    w1: torch.Tensor, w2: torch.Tensor, *, quantized: bool = False
) -> DSparkMarkovHead:
    head: Any = object.__new__(DSparkMarkovHead)
    nn.Module.__init__(head)
    emb = VocabParallelEmbedding(
        w1.shape[0], w1.shape[1], params_dtype=w1.dtype, disable_tp=True
    )
    emb.weight_loader(emb.weight, w1)
    proj = ParallelLMHead(
        w2.shape[0], w2.shape[1], params_dtype=w2.dtype, disable_tp=True
    )
    proj.weight_loader(proj.weight, w2)
    if quantized:
        proj.quant_method = object()  # type: ignore[assignment]
    head.markov_w1 = emb
    head.markov_w2 = proj
    return head


def _make_draft_model(
    cls: type[nn.Module],
    head: ParallelLMHead,
    proc: LogitsProcessor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    quantized_w2: bool = False,
) -> Any:
    model: Any = object.__new__(cls)
    nn.Module.__init__(model)
    model.lm_head = head
    model.logits_processor = proc
    model.model = SimpleNamespace(
        markov_head=_make_markov_head(w1, w2, quantized=quantized_w2)
    )
    model.draft_id_to_target_id = None
    return model


class _FakeKernel:
    def __init__(self, log: list[dict[str, Any]]) -> None:
        self.log = log

    def __getitem__(self, grid: Any):
        def _launch(*args: Any, **kwargs: Any) -> None:
            self.log.append({"grid": grid, "args": args, "kwargs": kwargs})

        return _launch


@pytest.mark.parametrize("needs_norm_in_logits", [False, True])
@pytest.mark.parametrize("vocab_size", [70, 128])
def test_kimi_k3_target_compute_logits_local_matches_shard(
    monkeypatch: pytest.MonkeyPatch,
    needs_norm_in_logits: bool,
    vocab_size: int,
) -> None:
    torch.manual_seed(0)
    hidden_size, tp_size = 16, 4
    full_weight = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
    hidden = torch.randn(3, hidden_size, dtype=torch.bfloat16)

    lms = [
        _make_kimi_lm(
            _make_tp_head(
                monkeypatch, vocab_size, hidden_size, r, tp_size, full_weight
            ),
            _make_processor(vocab_size),
            needs_norm_in_logits=needs_norm_in_logits,
            norm_scale=1.5,
        )
        for r in range(tp_size)
    ]
    vlms = [_make_kimi_vlm(lm) for lm in lms]

    local_shards = [vlm.compute_logits_local(hidden) for vlm in vlms]
    monkeypatch.setattr(
        lp_mod,
        "tensor_model_parallel_all_gather",
        lambda _local: torch.cat(local_shards, dim=-1),
    )
    full_logits = vlms[0].compute_logits(hidden)
    assert full_logits.shape == (3, vocab_size)

    expected_hidden = hidden * 1.5 if needs_norm_in_logits else hidden
    expected = F.linear(expected_hidden, full_weight)
    torch.testing.assert_close(full_logits, expected)

    for vlm, lm, local in zip(vlms, lms, local_shards):
        info = get_vocab_shard_info(vlm)
        assert info is not None and info == get_vocab_shard_info(lm)
        assert local.shape == (3, info.shard_width)
        torch.testing.assert_close(
            local[:, : info.valid_width],
            full_logits[:, info.vocab_start : info.vocab_start + info.valid_width],
        )


@pytest.mark.parametrize("enable_vocab_sharded", [False, True])
def test_install_logits_gather_skips_when_vocab_sharded_enabled(
    monkeypatch: pytest.MonkeyPatch,
    enable_vocab_sharded: bool,
) -> None:
    install_inner = mock.MagicMock(return_value=(1, 2, 4))
    monkeypatch.setattr(logits_gather_mod, "_install_gather", install_inner)
    monkeypatch.setattr(
        logits_gather_mod, "head_gather_rows", lambda _tp, _dcp: "1-2:1,4:1"
    )
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_vocab_sharded_sampling=enable_vocab_sharded,
                prefill_context_parallel_size=1,
            )
        ),
    )

    vocab_size, hidden_size = 64, 16
    w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
    lm = _make_kimi_lm(
        _make_tp_head(monkeypatch, vocab_size, hidden_size, 0, 2, w),
        _make_processor(vocab_size),
        needs_norm_in_logits=True,
    )

    served = logits_gather_mod.install_logits_gather(
        lm, object(), 2, 0, torch.device("cpu"), 1
    )
    if enable_vocab_sharded:
        assert served == ()
        install_inner.assert_not_called()
    else:
        assert served == (1, 2, 4)
        install_inner.assert_called_once()


@pytest.mark.parametrize(
    "draft_cls",
    [
        Qwen3DSparkForCausalLM,
        K3DSparkForCausalLM,
        SpecializedQwen3DSparkForCausalLM,
        SpecializedK3DSparkForCausalLM,
    ],
)
@pytest.mark.parametrize(
    "scale,soft_cap",
    [(1.0, None), (0.5, 30.0)],
)
def test_dspark_draft_models_compute_logits_local_matches_shard(
    monkeypatch: pytest.MonkeyPatch,
    draft_cls: type[nn.Module],
    scale: float,
    soft_cap: float | None,
) -> None:
    torch.manual_seed(1)
    vocab_size, hidden_size, rank, tp_size = 70, 16, 16, 4
    full_weight = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
    w1 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)
    w2 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)
    hidden = torch.randn(3, hidden_size, dtype=torch.bfloat16)

    models = [
        _make_draft_model(
            draft_cls,
            _make_tp_head(
                monkeypatch, vocab_size, hidden_size, r, tp_size, full_weight
            ),
            _make_processor(vocab_size, scale=scale, soft_cap=soft_cap),
            w1,
            w2,
        )
        for r in range(tp_size)
    ]
    local_shards = [m.compute_logits_local(hidden) for m in models]
    raw_shards = [
        m.logits_processor._apply_head(m.lm_head, hidden, None) for m in models
    ]
    monkeypatch.setattr(
        lp_mod,
        "tensor_model_parallel_all_gather",
        lambda _local: torch.cat(raw_shards, dim=-1),
    )
    full_logits = models[0].compute_draft_logits(hidden)
    assert full_logits.shape == (3, vocab_size)

    for m, local in zip(models, local_shards):
        info = get_vocab_shard_info(m)
        assert info is not None
        assert local.shape == (3, info.shard_width)
        torch.testing.assert_close(
            local[:, : info.valid_width],
            full_logits[:, info.vocab_start : info.vocab_start + info.valid_width],
        )


def test_draft_logits_local_uses_cached_gemm_and_applies_soft_cap_and_scale() -> None:
    torch.manual_seed(2)
    vocab_shard, hidden_size = 32, 16
    w = torch.randn(vocab_shard, hidden_size, dtype=torch.bfloat16)
    hidden = torch.randn(4, hidden_size, dtype=torch.bfloat16)

    class _StubGemm:
        n = vocab_shard

        def __init__(self, weight: torch.Tensor) -> None:
            self.weight = weight
            self.calls = 0

        def run(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return torch.mm(x, self.weight.t(), out=out)

    gemm = _StubGemm(w)
    head = SimpleNamespace(weight=w, quant_method=UnquantizedEmbeddingMethod())
    lp = _make_processor(vocab_shard, scale=0.75, soft_cap=20.0)
    model = SimpleNamespace(
        lm_head=head, logits_processor=lp, _draft_lm_head_gemm=(w, gemm)
    )

    out = drafter_linears.draft_logits_local(model, hidden)
    assert gemm.calls == 1
    ref = torch.mm(hidden, w.t())
    ref = torch.tanh(ref / 20.0) * 20.0 * 0.75
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize(
    "kwargs,quantized,expect_weight",
    [
        ({}, False, True),
        ({"head_dtype": torch.bfloat16}, False, True),
        ({"head_dtype": torch.float32}, False, False),
        ({"scale": 0.5}, False, False),
        ({"soft_cap": 30.0}, False, False),
        ({"logits_as_input": True}, False, False),
        ({}, True, False),
    ],
)
def test_markov_bias_weight_eligibility(
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    quantized: bool,
    expect_weight: bool,
) -> None:
    vocab_size, hidden_size, rank = 64, 16, 16
    w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
    w1 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)
    w2 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)
    for cls in (
        Qwen3DSparkForCausalLM,
        K3DSparkForCausalLM,
        SpecializedQwen3DSparkForCausalLM,
        SpecializedK3DSparkForCausalLM,
    ):
        model = _make_draft_model(
            cls,
            _make_tp_head(monkeypatch, vocab_size, hidden_size, 0, 2, w),
            _make_processor(vocab_size, **kwargs),
            w1,
            w2,
            quantized_w2=quantized,
        )
        bw = model.markov_bias_weight()
        if expect_weight:
            assert bw is model.model.markov_head.markov_w2.weight
        else:
            assert bw is None


@pytest.mark.parametrize(
    "draft_cls",
    [SpecializedQwen3DSparkForCausalLM, SpecializedK3DSparkForCausalLM],
)
@pytest.mark.parametrize("enable_vocab_sharded", [False, True])
def test_specialized_drafters_markers_and_resolve_vocab_shard_info(
    monkeypatch: pytest.MonkeyPatch,
    draft_cls: type[nn.Module],
    enable_vocab_sharded: bool,
) -> None:
    vocab_size, hidden_size, rank, tp_size = 128, 16, 16, 4
    w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
    w1 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)
    w2 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)

    target = _make_kimi_vlm(
        _make_kimi_lm(
            _make_tp_head(monkeypatch, vocab_size, hidden_size, 1, tp_size, w),
            _make_processor(vocab_size),
            needs_norm_in_logits=True,
        )
    )
    draft = _make_draft_model(
        draft_cls,
        _make_tp_head(monkeypatch, vocab_size, hidden_size, 1, tp_size, w),
        _make_processor(vocab_size),
        w1,
        w2,
    )

    # Capability markers must be visible both on class/instance and bound method.
    assert getattr(draft, "supports_narrow_draft_block", False) is True
    assert getattr(draft.sample_sequential, "supports_narrow_draft_block", False)
    assert getattr(draft.sample_sequential, "supports_vocab_sharded", False)

    spec = object.__new__(DSparkSpeculator)
    spec.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        parallel_config=SimpleNamespace(
            enable_vocab_sharded_sampling=enable_vocab_sharded,
            prefill_context_parallel_size=1,
        )
    )
    spec.draft_watermarker = None
    spec.draft_confidence_threshold = None
    spec.use_acceptance_estimator = False
    spec._draft_topk = None
    spec.model = draft

    info = spec._resolve_vocab_shard_info(target)
    if enable_vocab_sharded:
        assert info == get_vocab_shard_info(target)
    else:
        assert info is None


@pytest.mark.parametrize(
    "draft_cls",
    [SpecializedQwen3DSparkForCausalLM, SpecializedK3DSparkForCausalLM],
)
def test_dspark_speculator_dispatches_specialized_drafter_when_narrowed(
    monkeypatch: pytest.MonkeyPatch,
    draft_cls: type[nn.Module],
) -> None:
    vocab_size, hidden_size, rank = 64, 16, 16
    w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
    w1 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)
    w2 = torch.randn(vocab_size, rank, dtype=torch.bfloat16)
    draft = _make_draft_model(
        draft_cls,
        _make_tp_head(monkeypatch, vocab_size, hidden_size, 0, 2, w),
        _make_processor(vocab_size),
        w1,
        w2,
    )

    called: list[tuple[int, int]] = []

    def _spy_sample(sp: Any, _m: Any, num_reqs: int, _hh: torch.Tensor) -> bool:
        called.append((num_reqs, sp.num_draft_steps))
        return True

    monkeypatch.setattr(drafter_markov, "sample_sequential", _spy_sample)

    spec = object.__new__(DSparkSpeculator)
    spec._draft_topk = None
    spec.model = draft
    spec.num_speculative_steps = 6
    spec.num_draft_steps = 2

    spec._sample_sequential(4, torch.zeros((8, hidden_size), dtype=torch.bfloat16))
    assert called == [(4, 2)]


def _make_stub_sharded_markov(
    *,
    tp: int = 4,
    rank: int = 1,
    vocab: int = 128,
    max_rows: int = 64,
    rows_cap: int = 64,
    gather_returns_none: bool = False,
) -> tuple[Any, mock.MagicMock]:
    vs = vocab // tp
    sm: Any = object.__new__(drafter_markov.ShardedMarkov)
    sm.tp = tp
    sm.rank = rank
    sm.vocab = vocab
    sm.vs = vs
    sm.voff = rank * vs
    sm.vb = 64
    sm.nb = (vs + 63) // 64
    sm.nb_pow2 = max(1, 1 << (sm.nb - 1).bit_length())
    sm.tp_pow2 = max(1, 1 << (tp - 1).bit_length())
    sm.max_rows = max_rows
    sm.rows_cap = rows_cap
    sm.calls = 0
    sm.off = False
    sm.device = torch.device("cpu")
    sm.out_max = torch.empty(max_rows, sm.nb, dtype=torch.float32)
    sm.out_arg = torch.empty(max_rows, sm.nb, dtype=torch.int64)
    sm.prev = torch.zeros(max_rows, dtype=torch.int64)
    sm.packed = torch.zeros(max_rows, 4, dtype=torch.int32)
    sm.gathered = torch.empty(max_rows, 4 * tp, dtype=torch.int32)
    sm.boxes = [SimpleNamespace(view=lambda: (None, None)) for _ in range(2)]
    sm.exchange = mock.MagicMock()
    sm.noise = None
    sm.stream = None
    gather_mock = mock.MagicMock(
        side_effect=lambda t: (
            None
            if gather_returns_none
            else torch.zeros((t.shape[0], vocab), dtype=t.dtype)
        )
    )
    sm.comm = SimpleNamespace(tp=tp, rank=rank, gather_logits=gather_mock)
    return sm, gather_mock


def test_sharded_markov_serves_narrow_wide_and_vocab_sharded() -> None:
    sm, _ = _make_stub_sharded_markov(tp=4, rank=1, vocab=128, max_rows=64, rows_cap=64)
    model_ag = SimpleNamespace(logits_processor=SimpleNamespace(use_all_gather=True))
    model_no_ag = SimpleNamespace(
        logits_processor=SimpleNamespace(use_all_gather=False)
    )

    # Replicated cache: rows <= 64 always served; rows > 64 (e.g. C=12, K=6 -> 72)
    # served when model.logits_processor.use_all_gather is True, while C > 64 is not.
    rep_spec = SimpleNamespace(
        draft_logits=SimpleNamespace(
            values=torch.empty(64, 6, 128, dtype=torch.bfloat16),
            vocab_sharded=False,
        )
    )
    assert sm.serves(rep_spec, 8, 4, model_no_ag) is True
    assert sm.serves(rep_spec, 12, 6, model_ag) is True
    assert sm.serves(rep_spec, 12, 6, model_no_ag) is False
    assert sm.serves(rep_spec, 65, 2, model_ag) is False

    # Vocab-sharded cache: no rows <= 64 cap; served up to num_reqs <= 64 for any K.
    info = VocabShardInfo(
        tp_rank=1,
        tp_size=4,
        vocab_start=32,
        shard_width=32,
        valid_width=32,
        org_vocab_size=128,
    )
    vs_spec = SimpleNamespace(
        draft_logits=SimpleNamespace(
            values=torch.empty(64, 7, 32, dtype=torch.bfloat16),
            vocab_sharded=True,
        ),
        vocab_shard_info=info,
    )
    assert sm.serves(vs_spec, 64, 7, model_no_ag) is True
    assert sm.serves(vs_spec, 65, 2, model_ag) is False

    # Mismatched shard geometry (e.g. padded shard valid_width < vs) rejected.
    padded_info = VocabShardInfo(
        tp_rank=1,
        tp_size=4,
        vocab_start=32,
        shard_width=32,
        valid_width=30,
        org_vocab_size=126,
    )
    vs_spec.vocab_shard_info = padded_info
    assert sm.serves(vs_spec, 4, 2, model_ag) is False

    # Greedy (draft_logits is None) rejected cleanly.
    assert sm.serves(SimpleNamespace(draft_logits=None), 4, 2, model_ag) is False

    # Out-of-range n_spec (0 or exceeding cache columns) rejected cleanly.
    assert sm.serves(rep_spec, 4, 0, model_ag) is False
    assert sm.serves(rep_spec, 4, 7, model_ag) is False


@pytest.mark.parametrize(
    "vocab_sharded,num_reqs,n_spec,max_k,gather_returns_none",
    [
        (True, 4, 2, 6, True),
        (True, 32, 3, 5, True),
        (True, 32, 5, 5, True),
        (False, 4, 2, 6, False),
        (False, 12, 6, 6, True),
        (False, 32, 2, 4, False),
        (False, 32, 3, 5, True),
        (False, 48, 2, 4, True),
    ],
)
def test_sharded_markov_run_direct_cache_and_gather_fallback(
    monkeypatch: pytest.MonkeyPatch,
    vocab_sharded: bool,
    num_reqs: int,
    n_spec: int,
    max_k: int,
    gather_returns_none: bool,
) -> None:
    tp, rank, vocab, rank_dim = 4, 1, 128, 16
    vs = vocab // tp
    sm, comm_gather = _make_stub_sharded_markov(
        tp=tp,
        rank=rank,
        vocab=vocab,
        max_rows=64,
        rows_cap=64,
        gather_returns_none=gather_returns_none,
    )

    step_log: list[dict[str, Any]] = []
    local_sel_log: list[dict[str, Any]] = []
    global_sel_log: list[dict[str, Any]] = []
    scatter_log: list[dict[str, Any]] = []
    monkeypatch.setattr(
        drafter_markov, "_markov_shard_step_kernel", _FakeKernel(step_log)
    )
    monkeypatch.setattr(
        drafter_markov, "_markov_local_select_kernel", _FakeKernel(local_sel_log)
    )
    monkeypatch.setattr(
        drafter_markov, "_markov_global_select_kernel", _FakeKernel(global_sel_log)
    )
    monkeypatch.setattr(
        drafter_markov, "_markov_cache_scatter_kernel", _FakeKernel(scatter_log)
    )

    lp_gather = mock.MagicMock(
        side_effect=lambda t: torch.zeros((t.shape[0], vocab), dtype=t.dtype)
    )
    model = SimpleNamespace(logits_processor=SimpleNamespace(_gather_logits=lp_gather))

    cache_width = vs if vocab_sharded else vocab
    cache_vals = torch.zeros((64, max_k, cache_width), dtype=torch.bfloat16)
    spec = SimpleNamespace(
        draft_logits=SimpleNamespace(
            values=cache_vals,
            row_mapping=None,
            vocab_sharded=vocab_sharded,
        ),
        sample_idx_mapping=torch.zeros(num_reqs * max_k, dtype=torch.int64),
        sample_pos=torch.ones(num_reqs * max_k, dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.zeros(num_reqs * max_k, dtype=torch.int64)
        ),
        _anchor_idx=torch.arange(64, dtype=torch.int64) * n_spec,
        temperature=torch.ones(64, dtype=torch.float32),
        seeds=torch.zeros(64, dtype=torch.int64),
        draft_tokens=torch.zeros((64, max_k), dtype=torch.int64),
    )

    local = torch.zeros((num_reqs * n_spec, vs), dtype=torch.bfloat16)
    w1 = torch.zeros((vocab, rank_dim), dtype=torch.bfloat16)
    w2 = torch.zeros((vocab, rank_dim), dtype=torch.bfloat16)

    sm.run(spec, num_reqs, local, w1, w2, None, model)

    assert len(step_log) == n_spec
    assert len(local_sel_log) == n_spec
    assert len(global_sel_log) == n_spec
    assert sm.exchange.call_count == n_spec
    for step_idx, call in enumerate(step_log):
        assert call["kwargs"]["STEP"] == step_idx
        assert call["kwargs"]["DIRECT_CACHE"] is vocab_sharded
        if vocab_sharded:
            assert call["args"][7] is cache_vals

    if vocab_sharded:
        comm_gather.assert_not_called()
        lp_gather.assert_not_called()
        assert scatter_log == []
    else:
        comm_gather.assert_called_once()
        if gather_returns_none:
            lp_gather.assert_called_once()
        else:
            lp_gather.assert_not_called()
        assert len(scatter_log) == 1
        assert scatter_log[0]["kwargs"]["K"] == n_spec


def test_sample_sequential_vocab_sharded_routes_narrow_and_wide_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab, hidden_size, rank, tp = 128, 16, 16, 4
    vs = vocab // tp
    w1 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    w2 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=w1),
        markov_w2=SimpleNamespace(weight=w2, quant_method=UnquantizedEmbeddingMethod()),
    )
    full_logits_called = mock.MagicMock(
        side_effect=AssertionError("full-vocab draft logits must not run")
    )
    model = SimpleNamespace(
        model=SimpleNamespace(markov_head=head),
        logits_processor=_make_processor(vocab),
        compute_draft_logits=full_logits_called,
    )

    sm, _ = _make_stub_sharded_markov(tp=tp, rank=0, vocab=vocab, max_rows=64)
    sharded_calls: list[tuple[int, int]] = []
    sm.fork_noise = lambda _sp, _r, _k: None
    sm.local_logits = lambda _m, h: torch.zeros((h.shape[0], vs), dtype=torch.bfloat16)
    sm.run = lambda _sp, num_reqs, local, *_a: sharded_calls.append(
        (num_reqs, local.shape[0] // num_reqs)
    )

    ws_calls: list[int] = []

    def _fake_ws_run(_sp: Any, num_reqs: int, *_a: Any) -> bool:
        ws_calls.append(num_reqs)
        return True

    fake_ws = SimpleNamespace(run=_fake_ws_run)
    monkeypatch.setattr(drafter_markov, "_sharded", lambda *_a, **_kw: sm)
    monkeypatch.setattr(
        drafter_markov,
        "_vocab_sharded_workspace",
        lambda *_a: (fake_ws, torch.empty(1), torch.empty(1)),
    )

    info = VocabShardInfo(
        tp_rank=0,
        tp_size=tp,
        vocab_start=0,
        shard_width=vs,
        valid_width=vs,
        org_vocab_size=vocab,
    )
    max_reqs, max_k = 80, 6
    spec = SimpleNamespace(
        max_num_reqs=max_reqs,
        num_speculative_steps=max_k,
        num_draft_steps=2,
        vocab_shard_info=info,
        draft_logits=SimpleNamespace(
            values=torch.empty(max_reqs, max_k, vs, dtype=torch.bfloat16),
            row_mapping=None,
            vocab_sharded=True,
        ),
        draft_watermarker=None,
        _d2t_scatter_index=None,
        use_confidence_head=False,
        acceptance_estimator=None,
        sample_indices=torch.arange(max_reqs * max_k, dtype=torch.int64),
    )

    hh = torch.zeros((max_reqs * max_k, hidden_size), dtype=torch.bfloat16)
    # 0 requests -> immediate no-op True.
    assert drafter_markov.sample_sequential(spec, model, 0, hh) is True
    assert sharded_calls == [] and ws_calls == []

    # Narrow block (K=2 of max_k=6) within <= 64 reqs -> ShardedMarkov with n_spec=2.
    assert drafter_markov.sample_sequential(spec, model, 12, hh) is True
    assert sharded_calls == [(12, 2)] and ws_calls == []

    # Wide batch (> 64 reqs) -> VocabShardedMarkovWorkspace, never full-vocab.
    assert drafter_markov.sample_sequential(spec, model, 80, hh) is True
    assert sharded_calls == [(12, 2)] and ws_calls == [80]

    # Greedy (draft_logits is None) -> VocabShardedMarkovWorkspace.
    spec.draft_logits = None
    assert drafter_markov.sample_sequential(spec, model, 8, hh) is True
    assert ws_calls == [80, 8]
    full_logits_called.assert_not_called()


def test_loop_rest_honors_narrow_num_draft_steps() -> None:
    vocab, max_k, draft_k, num_reqs = 16, 5, 2, 3
    prev_seen: list[int] = []

    def _record_embed(prev: torch.Tensor) -> torch.Tensor:
        prev_seen.extend(prev.tolist())
        return prev.float().unsqueeze(-1)

    model = SimpleNamespace(
        markov_embed=_record_embed,
        markov_bias=lambda emb: torch.zeros((emb.shape[0], vocab), dtype=torch.float32),
    )

    spec = SimpleNamespace(
        num_speculative_steps=max_k,
        num_draft_steps=draft_k,
        sample_idx_mapping=torch.zeros(num_reqs * max_k, dtype=torch.int64),
        sample_pos=torch.ones(num_reqs * max_k, dtype=torch.int64),
        input_buffers=SimpleNamespace(
            input_ids=torch.tensor([1, 99, 2, 99, 3, 99], dtype=torch.int64)
        ),
        _anchor_idx=torch.arange(num_reqs, dtype=torch.int64) * draft_k,
        draft_tokens=torch.full((num_reqs, max_k), -9, dtype=torch.int64),
        _sample_logits=lambda _l, _idx, _pos, step: torch.full(
            (num_reqs,), 10 + step, dtype=torch.int64
        ),
    )
    base_logits = torch.zeros((num_reqs * draft_k, vocab), dtype=torch.float32)

    assert drafter_markov._loop_rest(spec, model, num_reqs, base_logits) is True
    assert prev_seen == [1, 2, 3, 10, 10, 10]
    assert spec.draft_tokens[:, :draft_k].tolist() == [[10, 11]] * num_reqs
    assert (spec.draft_tokens[:, draft_k:] == -9).all()


def test_sharded_factory_allows_no_logits_mailbox_in_vocab_sharded_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab, hidden_size, rank, tp = 128, 16, 16, 4
    w = torch.randn(vocab, hidden_size, dtype=torch.bfloat16)
    w2 = torch.randn(vocab, rank, dtype=torch.bfloat16)
    head = _make_tp_head(monkeypatch, vocab, hidden_size, 0, tp, w)
    comm = SimpleNamespace(tp=tp, rank=0, logits=None, vocab_shard=vocab // tp)
    model = SimpleNamespace(
        _drafter_comm=comm,
        logits_processor=_make_processor(vocab),
        lm_head=head,
    )
    spec = SimpleNamespace(use_fp64_gumbel=False, max_num_reqs=32)

    monkeypatch.setattr(drafter_markov, "_SHARDED", {})
    # Replicated mode requires comm.logits mailbox -> rejected.
    assert drafter_markov._sharded(spec, model, w2, torch.device("cpu")) is None

    # Vocab-sharded mode does not need comm.logits mailbox -> constructs ShardedMarkov.
    stub_sm, _ = _make_stub_sharded_markov(tp=tp, rank=0, vocab=vocab)
    monkeypatch.setattr(drafter_markov, "ShardedMarkov", lambda *_a: stub_sm)
    assert (
        drafter_markov._sharded(
            spec, model, w2, torch.device("cpu"), vocab_sharded=True
        )
        is stub_sm
    )


@pytest.mark.parametrize(
    "draft_cls",
    [SpecializedQwen3DSparkForCausalLM, SpecializedK3DSparkForCausalLM],
)
@pytest.mark.parametrize("draft_k", [2, 5])
def test_kimi_k3_dspark_vocab_sharded_vs_full_vocab_parity(
    monkeypatch: pytest.MonkeyPatch,
    draft_cls: type[nn.Module],
    draft_k: int,
) -> None:
    """Multi-rank simulated TP=4 parity between full-vocab and vocab-sharded
    DSpark drafting for both full (K=5) and narrowed (K=2) draft blocks."""
    torch.manual_seed(7)
    vocab_size, hidden_size, rank, tp_size = 128, 16, 16, 4
    max_k, num_reqs = 5, 3
    full_lm_w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16) * 0.2
    w1 = torch.randn(vocab_size, rank, dtype=torch.bfloat16) * 0.2
    w2 = torch.randn(vocab_size, rank, dtype=torch.bfloat16) * 0.2
    head_hidden = torch.randn(num_reqs * max_k, hidden_size, dtype=torch.bfloat16)

    # Build one full-vocab reference speculator and TP=4 vocab-sharded speculators.
    def _build_spec(tp_rank: int, vocab_sharded: bool) -> DSparkSpeculator:
        head = _make_tp_head(
            monkeypatch, vocab_size, hidden_size, tp_rank, tp_size, full_lm_w
        )
        draft = _make_draft_model(draft_cls, head, _make_processor(vocab_size), w1, w2)
        # Bypass the CUDA Triton drafter/markov.py hooks on CPU so both paths
        # run DSparkSpeculator's exact reference Markov loop over real draft
        # model compute_logits_local / compute_draft_logits / markov_bias_weight.
        draft.sample_sequential = None
        spec = object.__new__(DSparkSpeculator)
        spec.device = torch.device("cpu")
        spec.model = draft
        spec.num_speculative_steps = max_k
        spec.num_draft_steps = draft_k
        spec.max_num_reqs = num_reqs
        spec._draft_topk = None
        spec.draft_logits = None
        spec._d2t_scatter_index = None
        spec._draft_scatter_buf = None
        spec.draft_watermarker = None
        spec.acceptance_estimator = None
        spec.use_confidence_head = False
        spec._fuse_markov_bias = False
        spec._step_cols = torch.arange(max_k, dtype=torch.int32)
        spec._anchor_idx = torch.arange(num_reqs, dtype=torch.int64) * draft_k
        input_ids = torch.zeros(num_reqs * max_k, dtype=torch.int64)
        for r in range(num_reqs):
            input_ids[r * draft_k] = (r + 1) * 7
        spec.input_buffers = SimpleNamespace(input_ids=input_ids)  # type: ignore[assignment]
        spec.sample_indices = torch.arange(num_reqs * max_k, dtype=torch.int64)
        spec.sample_idx_mapping = torch.arange(
            num_reqs, dtype=torch.int64
        ).repeat_interleave(max_k)
        spec.sample_pos = torch.ones(num_reqs * max_k, dtype=torch.int64)
        spec.draft_tokens = torch.full((num_reqs, max_k), -9, dtype=torch.int64)
        spec.vocab_shard_info = get_vocab_shard_info(draft) if vocab_sharded else None
        spec.compute_draft_logits_local = MethodType(  # type: ignore[method-assign]
            lambda self, h, _step: self.model.compute_logits_local(h), spec
        )
        return spec

    shard_specs = [_build_spec(r, True) for r in range(tp_size)]
    ref_spec = _build_spec(0, False)

    # Simulate TP all-gather for ref_spec.compute_draft_logits using the 4 shards.
    def _ref_draft_logits(h: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [s.model.compute_logits_local(h) for s in shard_specs],  # type: ignore[operator]
            dim=-1,
        )

    ref_spec.model.compute_draft_logits = _ref_draft_logits  # type: ignore[method-assign]
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.greedy_argmax",
        lambda logits: logits.argmax(dim=-1),
    )

    ref_spec._sample_sequential(num_reqs, head_hidden)

    # Simulate TP-sharded greedy argmax across all 4 ranks step by step.
    per_rank_bases = [
        s._base_logits(head_hidden[s.sample_indices[: num_reqs * draft_k]]).view(
            num_reqs, draft_k, -1
        )
        for s in shard_specs
    ]
    prev = shard_specs[0].input_buffers.input_ids[shard_specs[0]._anchor_idx[:num_reqs]]
    sharded_tokens = torch.full((num_reqs, max_k), -9, dtype=torch.int64)
    for step in range(draft_k):
        local_best_vals = []
        local_best_ids = []
        for s, base in zip(shard_specs, per_rank_bases):
            info = s.vocab_shard_info
            assert info is not None
            emb = s.model.markov_embed(prev)  # type: ignore[operator]
            logits_i = base[:, step] + s._markov_bias(emb)
            vals, ids = logits_i.max(dim=-1)
            local_best_vals.append(vals.float())
            local_best_ids.append(ids + info.vocab_start)
        stacked_vals = torch.stack(local_best_vals, dim=-1)
        stacked_ids = torch.stack(local_best_ids, dim=-1)
        win = stacked_vals.argmax(dim=-1, keepdim=True)
        tok = stacked_ids.gather(-1, win).squeeze(-1)
        sharded_tokens[:, step] = tok
        prev = tok

    assert torch.equal(sharded_tokens[:, :draft_k], ref_spec.draft_tokens[:, :draft_k])
    assert (sharded_tokens[:, draft_k:] == -9).all()
    assert (ref_spec.draft_tokens[:, draft_k:] == -9).all()
