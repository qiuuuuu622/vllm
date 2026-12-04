# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 DSpark under --enable-vocab-sharded-sampling: the drafter's
shard-local logits, with the shared or the NVFP4 lm_head, follow the target's
vocabulary partition, so the speculator keeps drafting vocab-sharded."""

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.v1.worker.test_gpu_vocab_shard import DEVICE
from vllm.config import set_current_vllm_config
from vllm.model_executor import parameter as param_mod
from vllm.model_executor.layers import logits_processor as lp_mod
from vllm.model_executor.layers import vocab_parallel_embedding as vpe_mod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online import nvfp4 as nvfp4_mod
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.deepseek_v41.nvidia.dspark import (
    DSparkDeepseekV4ForCausalLM,
    _uses_fused_markov,
)
from vllm.models.deepseek_v41.nvidia.model import DeepseekV41LLMForCausalLM
from vllm.models.deepseek_v41.nvidia.ops.fused_markov import FusedMarkovSampler
from vllm.v1.worker.gpu.sample.vocab_shard import get_vocab_shard_info
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

# A vocabulary that leaves the last of 4 shards padded.
VOCAB, HIDDEN, RANK, TP = 4103, 32, 16, 4


class _DequantW4A16:
    """The W4A16 GEMM as dequantize, then multiply."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        pass

    def apply_weights(self, layer, x, bias=None):
        w = dequantize_to_dtype(
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale,
            x.dtype,
            swizzle=False,
        )
        return F.linear(x, w, bias)


def _lm_head(rank: int, weight: torch.Tensor, nvfp4: bool) -> ParallelLMHead:
    """Rank `rank`'s lm_head, or the NVFP4 copy that
    draft_lm_head_quantization="nvfp4" gives the drafter."""
    with ExitStack() as stack:
        stack.enter_context(torch.device(weight.device))
        for module in (vpe_mod, param_mod):
            for name, value in (("rank", rank), ("world_size", TP)):
                stack.enter_context(
                    mock.patch.object(
                        module, f"get_tensor_model_parallel_{name}", lambda v=value: v
                    )
                )
        head = ParallelLMHead(VOCAB, HIDDEN, params_dtype=weight.dtype, padding_size=16)
        head.weight_loader(head.weight, weight)
        if not nvfp4:
            return head
        config = SimpleNamespace(model_config=SimpleNamespace(dtype=weight.dtype))
        stack.enter_context(set_current_vllm_config(config))
        stack.enter_context(
            mock.patch.object(
                nvfp4_mod, "init_nvfp4_linear_kernel", lambda **_: _DequantW4A16()
            )
        )
        # The TP all-reduce of the amax: one global scale on every rank.
        amax = weight.abs().amax().float().reshape(1)
        stack.enter_context(
            mock.patch.object(
                nvfp4_mod, "amax_for_tp_weight_quant", lambda *_: amax.clone()
            )
        )
        return quantized_lm_head_copy(head, "nvfp4")


def _processor() -> LogitsProcessor:
    processor = LogitsProcessor.__new__(LogitsProcessor)
    nn.Module.__init__(processor)
    processor.vocab_size = processor.org_vocab_size = VOCAB
    processor.scale, processor.soft_cap, processor.head_dtype = 1.0, None, None
    processor.logits_as_input, processor.use_all_gather = False, True
    return processor


def _causal_lm(
    cls: type, head: nn.Module, markov_w2: torch.Tensor | None = None
) -> Any:
    model: Any = object.__new__(cls)
    nn.Module.__init__(model)
    model.lm_head = head
    model.logits_processor = _processor()
    if markov_w2 is not None:
        with torch.device(markov_w2.device):
            w2 = ParallelLMHead(
                VOCAB, RANK, params_dtype=markov_w2.dtype, disable_tp=True
            )
        w2.weight_loader(w2.weight, markov_w2)
        model.model = SimpleNamespace(
            norm=lambda h: h * 2, markov_head=SimpleNamespace(markov_w2=w2)
        )
    return model


def _resolve(draft: nn.Module, target: nn.Module, draft_topk: int | None = None):
    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            enable_vocab_sharded_sampling=True, prefill_context_parallel_size=1
        )
    )
    spec.draft_watermarker = spec.draft_confidence_threshold = None
    spec.use_acceptance_estimator = False
    spec._draft_topk = draft_topk
    spec.model = draft
    return spec._resolve_vocab_shard_info(target)


@pytest.mark.parametrize("nvfp4", [False, True])
def test_draft_logits_local_follow_target_partition(monkeypatch, nvfp4: bool):
    torch.manual_seed(0)
    weight = torch.randn(VOCAB, HIDDEN, device=DEVICE).to(torch.bfloat16)
    w2 = torch.randn(VOCAB, RANK, device=DEVICE).to(torch.bfloat16)
    hidden = torch.randn(3, HIDDEN, device=DEVICE).to(torch.bfloat16)
    # Each rank's local logits are what it computes before the TP gather.
    monkeypatch.setattr(lp_mod, "tensor_model_parallel_all_gather", lambda t: t)
    shards = []
    for rank in range(TP):
        draft = _causal_lm(
            DSparkDeepseekV4ForCausalLM, _lm_head(rank, weight, nvfp4), w2
        )
        target = _causal_lm(DeepseekV41LLMForCausalLM, _lm_head(rank, weight, False))
        info = get_vocab_shard_info(target)
        assert info is not None and get_vocab_shard_info(draft) == info
        assert _resolve(draft, target) == info
        local = draft.compute_logits_local(hidden)
        assert torch.equal(local, draft.compute_logits(hidden))
        shards.append(local[:, : info.valid_width])
    if not nvfp4:
        expected = F.linear(hidden * 2, weight)
        torch.testing.assert_close(torch.cat(shards, -1), expected)


def test_vocab_sharded_drafting_needs_the_plain_markov_chain():
    weight = torch.randn(VOCAB, HIDDEN).to(torch.bfloat16)
    target = _causal_lm(DeepseekV41LLMForCausalLM, _lm_head(1, weight, False))

    def draft(w2_dtype: torch.dtype = torch.bfloat16):
        w2 = torch.zeros(VOCAB, RANK, dtype=w2_dtype)
        return _causal_lm(DSparkDeepseekV4ForCausalLM, _lm_head(1, weight, False), w2)

    assert _resolve(draft(), target) is not None
    assert _resolve(draft(), target, draft_topk=8) is None
    # A Markov head that is not a plain BF16 product with the replicated head.
    assert _resolve(draft(torch.float32), target) is None
    fused = draft()
    fused.sample_sequential = FusedMarkovSampler(8, VOCAB, RANK, torch.bfloat16, 5)
    assert _resolve(fused, target) is not None
    # A full-vocab custom sampler without supports_vocab_sharded stays full-vocab.
    custom = draft()
    custom.sample_sequential = lambda spec, n, h: True
    assert _resolve(custom, target) is None


@pytest.mark.parametrize(
    "vocab_sharded,batch_sharded,confidence_head,sample_method,use_fp64,fused",
    [
        (False, False, True, "probabilistic", False, True),
        (True, False, True, "probabilistic", False, True),
        (True, False, True, "greedy", False, True),
        (True, False, True, "probabilistic", True, True),
        (False, False, True, "greedy", False, False),
        (False, False, True, "probabilistic", True, False),
        (False, True, True, "probabilistic", False, False),
        (False, False, False, "probabilistic", False, False),
        (True, False, False, "probabilistic", False, False),
    ],
)
def test_fused_markov_sampler_config_selection(
    vocab_sharded: bool,
    batch_sharded: bool,
    confidence_head: bool,
    sample_method: str,
    use_fp64: bool,
    fused: bool,
):
    """The Pro 6000 decode config (`dspark_fused_markov`, adaptive
    verification) runs `FusedMarkovSampler` in both full-vocab and
    vocab-sharded modes, while yielding to batch-sharded sampling or
    missing confidence head."""
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_sample_method=sample_method, enable_adaptive_verification=True
        ),
        parallel_config=SimpleNamespace(
            enable_vocab_sharded_sampling=vocab_sharded,
            enable_batch_sharded_sampling=batch_sharded,
        ),
        model_config=SimpleNamespace(use_fp64_gumbel=use_fp64),
        additional_config={"dspark_fused_markov": True},
    )
    assert _uses_fused_markov(config, confidence_head) == fused


@pytest.mark.parametrize(
    "sm120,extra,expected",
    [
        (True, {}, True),
        (True, {"dspark_fused_markov": False}, False),
        (False, {}, False),
        (False, {"dspark_fused_markov": True}, True),
    ],
)
def test_fused_markov_sm120_default(
    monkeypatch, sm120: bool, extra: dict[str, Any], expected: bool
):
    from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod

    monkeypatch.setattr(dspark_mod, "is_ampere", lambda: False)
    monkeypatch.setattr(dspark_mod, "is_hopper", lambda: False)
    monkeypatch.setattr(dspark_mod, "_is_sm120", lambda: sm120)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_sample_method="probabilistic", enable_adaptive_verification=True
        ),
        parallel_config=SimpleNamespace(
            enable_vocab_sharded_sampling=True,
            enable_batch_sharded_sampling=False,
        ),
        model_config=SimpleNamespace(use_fp64_gumbel=False),
        additional_config=extra,
    )
    assert _uses_fused_markov(config, has_confidence_head=True) == expected
