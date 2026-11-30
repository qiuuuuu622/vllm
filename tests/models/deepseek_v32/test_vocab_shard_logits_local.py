# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for DeepSeek V2/V3.2 & MTP compute_logits_local and vocab sharding."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from vllm.model_executor.layers import logits_processor as lp_mod
from vllm.model_executor.layers import vocab_parallel_embedding as vpe_mod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.deepseek_mtp import (
    DeepSeekMTP,
    DeepSeekMultiTokenPredictor,
)
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV3ForCausalLM,
    GlmMoeDsaForCausalLM,
)
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.models.deepseek_v32.amd.model import (
    DeepseekV32ForCausalLM as AmdDeepseekV32ForCausalLM,
)
from vllm.models.deepseek_v32.amd.mtp import DeepseekV32MTP as AmdDeepseekV32MTP
from vllm.models.deepseek_v32.amd.mtp import (
    DeepseekV32MultiTokenPredictor as AmdDeepseekV32MultiTokenPredictor,
)
from vllm.models.deepseek_v32.nvidia.model import (
    DeepseekV32ForCausalLM as NvidiaDeepseekV32ForCausalLM,
)
from vllm.models.deepseek_v32.nvidia.mtp import (
    DeepseekV32MTP as NvidiaDeepseekV32MTP,
)
from vllm.models.deepseek_v32.nvidia.mtp import (
    DeepseekV32MultiTokenPredictor as NvidiaDeepseekV32MultiTokenPredictor,
)
from vllm.v1.worker.gpu.sample.vocab_shard import (
    VocabShardInfo,
    _find_lm_head_and_processor,
    get_vocab_shard_info,
)
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    MultiModuleMTPSpeculator,
)


def _make_tp_head(
    monkeypatch: pytest.MonkeyPatch,
    vocab_size: int,
    hidden_size: int,
    tp_rank: int,
    tp_size: int,
    full_weight: torch.Tensor | None = None,
    padding_size: int = 16,
) -> ParallelLMHead:
    monkeypatch.setattr(vpe_mod, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(
        vpe_mod, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    head = ParallelLMHead(
        vocab_size,
        hidden_size,
        params_dtype=torch.float32,
        padding_size=padding_size,
    )
    if full_weight is not None:
        with torch.no_grad():
            head.weight_loader(head.weight, full_weight)
    return head


def _make_processor(vocab_size: int) -> LogitsProcessor:
    proc = LogitsProcessor.__new__(LogitsProcessor)
    nn.Module.__init__(proc)
    proc.scale = 1.0
    proc.vocab_size = vocab_size
    proc.logits_as_input = False
    proc.org_vocab_size = vocab_size
    proc.soft_cap = None
    proc.use_all_gather = True
    proc.head_dtype = None
    return proc


class _StubSharedHead(nn.Module):
    def __init__(self, head: ParallelLMHead, scale: float = 1.0) -> None:
        super().__init__()
        self.head = head
        self.scale = scale

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states * self.scale


class _StubMTPLayer(nn.Module):
    def __init__(self, head: ParallelLMHead, norm_scale: float = 1.0) -> None:
        super().__init__()
        self.shared_head = _StubSharedHead(head, scale=norm_scale)


def _build_causal_lm(
    cls: type[DeepseekV2ForCausalLM], head: nn.Module, processor: object
) -> DeepseekV2ForCausalLM:
    model = object.__new__(cls)
    nn.Module.__init__(model)
    model.lm_head = head  # type: ignore[assignment]
    model.logits_processor = processor  # type: ignore[assignment]
    return model


def _make_spy_proc(calls: list[tuple[nn.Module, torch.Tensor, bool]]) -> Any:
    def _spy(
        lm_head: nn.Module, hidden: torch.Tensor, *, skip_gather: bool = False
    ) -> torch.Tensor:
        calls.append((lm_head, hidden, skip_gather))
        return hidden

    return _spy


def _build_mtp_model(
    wrapper_cls: type[nn.Module],
    predictor_cls: type[nn.Module],
    heads: list[ParallelLMHead],
    processor: object,
    *,
    start_layer_idx: int = 61,
    norm_scales: list[float] | None = None,
    attach_top_lm_head: ParallelLMHead | None = None,
) -> Any:
    predictor = object.__new__(predictor_cls)
    nn.Module.__init__(predictor)
    predictor.mtp_start_layer_idx = start_layer_idx
    predictor.num_mtp_layers = len(heads)
    scales = norm_scales or [1.0] * len(heads)
    predictor.layers = nn.ModuleDict(
        {
            str(start_layer_idx + i): _StubMTPLayer(h, norm_scale=s)
            for i, (h, s) in enumerate(zip(heads, scales))
        }
    )
    predictor.logits_processor = processor

    wrapper = object.__new__(wrapper_cls)
    nn.Module.__init__(wrapper)
    wrapper.model = predictor
    if attach_top_lm_head is not None:
        wrapper.lm_head = attach_top_lm_head
    return wrapper


@pytest.mark.parametrize(
    "model_cls",
    [
        DeepseekV2ForCausalLM,
        DeepseekV3ForCausalLM,
        GlmMoeDsaForCausalLM,
        NvidiaDeepseekV32ForCausalLM,
        AmdDeepseekV32ForCausalLM,
    ],
)
def test_causal_lm_compute_logits_local_matches_shard(
    monkeypatch: pytest.MonkeyPatch, model_cls: type[DeepseekV2ForCausalLM]
) -> None:
    torch.manual_seed(0)
    vocab_size, hidden_size, tp_size = 70, 8, 4
    full_weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32)
    hidden = torch.randn(3, hidden_size, dtype=torch.float32)

    calls: list[tuple[nn.Module, torch.Tensor, bool]] = []
    stub_head = _make_tp_head(
        monkeypatch, vocab_size, hidden_size, 0, tp_size, full_weight
    )
    spy_model = _build_causal_lm(model_cls, stub_head, _make_spy_proc(calls))
    spy_model.compute_logits_local(hidden)
    assert calls == [(stub_head, hidden, True)]

    models = [
        _build_causal_lm(
            model_cls,
            _make_tp_head(
                monkeypatch, vocab_size, hidden_size, r, tp_size, full_weight
            ),
            _make_processor(vocab_size),
        )
        for r in range(tp_size)
    ]
    local_shards = [m.compute_logits_local(hidden) for m in models]
    monkeypatch.setattr(
        lp_mod,
        "tensor_model_parallel_all_gather",
        lambda _local: torch.cat(local_shards, dim=-1),
    )
    full_logits = models[0].compute_logits(hidden)
    assert full_logits is not None and full_logits.shape == (3, vocab_size)
    for m, local in zip(models, local_shards):
        info = get_vocab_shard_info(m)
        assert info is not None and local.shape == (3, info.shard_width)
        torch.testing.assert_close(
            local[:, : info.valid_width],
            full_logits[:, info.vocab_start : info.vocab_start + info.valid_width],
        )


@pytest.mark.parametrize(
    "wrapper_cls,predictor_cls,applies_shared_head_norm",
    [
        (NvidiaDeepseekV32MTP, NvidiaDeepseekV32MultiTokenPredictor, False),
        (AmdDeepseekV32MTP, AmdDeepseekV32MultiTokenPredictor, False),
        (DeepSeekMTP, DeepSeekMultiTokenPredictor, True),
    ],
)
def test_mtp_compute_logits_local_matches_shard(
    monkeypatch: pytest.MonkeyPatch,
    wrapper_cls: type[nn.Module],
    predictor_cls: type[nn.Module],
    applies_shared_head_norm: bool,
) -> None:
    torch.manual_seed(1)
    vocab_size, hidden_size, tp_size = 70, 8, 4
    w0 = torch.randn(vocab_size, hidden_size, dtype=torch.float32)
    w1 = torch.randn(vocab_size, hidden_size, dtype=torch.float32)
    hidden = torch.randn(2, hidden_size, dtype=torch.float32)
    norm_scales = [2.0, 3.0]

    calls: list[tuple[nn.Module, torch.Tensor, bool]] = []
    spy_heads = [
        _make_tp_head(monkeypatch, vocab_size, hidden_size, 0, tp_size, w0),
        _make_tp_head(monkeypatch, vocab_size, hidden_size, 0, tp_size, w1),
    ]
    spy_mtp = _build_mtp_model(
        wrapper_cls,
        predictor_cls,
        spy_heads,
        _make_spy_proc(calls),
        norm_scales=norm_scales,
    )
    for step, idx in [(0, 0), (1, 1), (2, 0)]:
        spy_mtp.compute_logits_local(hidden, spec_step_idx=step)
        called_head, called_h, skip_gather = calls[-1]
        assert called_head is spy_heads[idx] and skip_gather is True
        expected_h = hidden * norm_scales[idx] if applies_shared_head_norm else hidden
        torch.testing.assert_close(called_h, expected_h)

    models = [
        _build_mtp_model(
            wrapper_cls,
            predictor_cls,
            [
                _make_tp_head(monkeypatch, vocab_size, hidden_size, r, tp_size, w0),
                _make_tp_head(monkeypatch, vocab_size, hidden_size, r, tp_size, w1),
            ],
            _make_processor(vocab_size),
            norm_scales=norm_scales,
        )
        for r in range(tp_size)
    ]
    for step in (0, 1):
        local_shards = [
            m.compute_logits_local(hidden, spec_step_idx=step) for m in models
        ]
        monkeypatch.setattr(
            lp_mod,
            "tensor_model_parallel_all_gather",
            lambda _local, shards=local_shards: torch.cat(shards, dim=-1),
        )
        full_logits = models[0].compute_logits(hidden, spec_step_idx=step)
        assert full_logits is not None
        for m, local in zip(models, local_shards):
            info = get_vocab_shard_info(m)
            assert info is not None
            torch.testing.assert_close(
                local[:, : info.valid_width],
                full_logits[:, info.vocab_start : info.vocab_start + info.valid_width],
            )


@pytest.mark.parametrize(
    "wrapper_cls,predictor_cls",
    [
        (NvidiaDeepseekV32MTP, NvidiaDeepseekV32MultiTokenPredictor),
        (AmdDeepseekV32MTP, AmdDeepseekV32MultiTokenPredictor),
        (DeepSeekMTP, DeepSeekMultiTokenPredictor),
    ],
)
def test_vocab_shard_info_target_and_mtp(
    monkeypatch: pytest.MonkeyPatch,
    wrapper_cls: type[nn.Module],
    predictor_cls: type[nn.Module],
) -> None:
    vocab_size, hidden_size, tp_size, tp_rank = 154880, 16, 8, 3
    mk = lambda v=vocab_size, r=tp_rank, s=tp_size: _make_tp_head(  # noqa: E731
        monkeypatch, v, hidden_size, r, s, padding_size=64
    )
    target = _build_causal_lm(
        NvidiaDeepseekV32ForCausalLM, mk(), _make_processor(vocab_size)
    )
    target_info = get_vocab_shard_info(target)
    assert target_info == VocabShardInfo(3, 8, 3 * 19360, 19360, 19360, 154880)

    mtp_standalone = _build_mtp_model(
        wrapper_cls, predictor_cls, [mk()], _make_processor(vocab_size)
    )
    assert get_vocab_shard_info(mtp_standalone) == target_info
    assert get_vocab_shard_info(mtp_standalone.model) == target_info

    quant_copy_head = mk()
    mtp_shared = _build_mtp_model(
        wrapper_cls,
        predictor_cls,
        [quant_copy_head],
        _make_processor(vocab_size),
        attach_top_lm_head=quant_copy_head,
    )
    assert _find_lm_head_and_processor(mtp_shared) == (
        quant_copy_head,
        mtp_shared.model.logits_processor,
    )
    assert get_vocab_shard_info(mtp_shared) == target_info

    for draft_model in (mtp_standalone, mtp_shared):
        spec = MTPSpeculator.__new__(MTPSpeculator)
        spec.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                enable_vocab_sharded_sampling=True,
                prefill_context_parallel_size=1,
            )
        )
        spec.draft_watermarker = None
        spec.use_acceptance_estimator = False
        spec.draft_confidence_threshold = None
        spec.model = draft_model
        assert spec._resolve_vocab_shard_info(target) == target_info

    assert (
        get_vocab_shard_info(
            _build_causal_lm(
                NvidiaDeepseekV32ForCausalLM,
                PPMissingLayer(),
                _make_processor(vocab_size),
            )
        )
        is None
    )
    assert (
        get_vocab_shard_info(
            _build_causal_lm(
                NvidiaDeepseekV32ForCausalLM,
                mk(r=0, s=1),
                _make_processor(vocab_size),
            )
        )
        is None
    )
    assert (
        get_vocab_shard_info(
            _build_mtp_model(
                wrapper_cls,
                predictor_cls,
                [mk(), mk(v=vocab_size - 64)],
                _make_processor(vocab_size),
            )
        )
        is None
    )


def test_multi_module_mtp_speculator_forwards_spec_step_idx() -> None:
    seen: list[tuple[torch.Tensor, int]] = []

    class _StubModel:
        def compute_logits_local(
            self, hidden_states: torch.Tensor, spec_step_idx: int = 0
        ) -> torch.Tensor:
            seen.append((hidden_states, spec_step_idx))
            return hidden_states + spec_step_idx

    spec = MultiModuleMTPSpeculator.__new__(MultiModuleMTPSpeculator)
    spec.model = _StubModel()  # type: ignore[assignment]
    hidden = torch.zeros(2, 4)

    out = spec.compute_draft_logits_local(hidden, spec_step_idx=2)
    assert seen == [(hidden, 2)]
    torch.testing.assert_close(out, hidden + 2)
