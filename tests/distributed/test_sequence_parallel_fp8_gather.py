# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sequence-parallel input gather of an FP8 per-token consumer quantizes
each shard before the gather; the consumer must receive exactly the FP8 rows
and scales it would have computed from the gathered BF16 rows."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)
from vllm.models.common.ops import sequence_parallel as sp
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA FP8 quant kernel")
def test_gathered_fp8_rows_match_quantizing_the_gathered_input(monkeypatch):
    world, rows, hidden = 4, 6, 4096
    torch.manual_seed(0)
    shards = [
        torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * (r + 1)
        for r in range(world)
    ]
    shards[1][2] = 0  # an all-zero row takes the minimum scale
    monkeypatch.setattr(sp, "takes_fp8_token_rows", lambda consumer: True)
    # Every rank packs its own shard: pack ranks 1..3, then gather them behind
    # rank 0's shard as the all-gather would.
    others: list[torch.Tensor] = []

    def record(t: torch.Tensor) -> torch.Tensor:
        others.append(t)
        return t.repeat(world, 1)

    monkeypatch.setattr(sp, "tp_all_gather", record)
    for shard in shards[1:]:
        sp.sp_all_gather_input(shard, torch.nn.Identity(), rows, True)
    monkeypatch.setattr(sp, "tp_all_gather", lambda t: torch.cat([t, *others]))
    num_tokens = world * rows - 3
    out = sp.sp_all_gather_input(shards[0], torch.nn.Identity(), num_tokens, True)

    ref_data, ref_scale = ops.scaled_fp8_quant(
        torch.cat(shards)[:num_tokens], use_per_token_if_dynamic=True
    )
    assert isinstance(out, QuantizedActivation)
    assert out.quant_key == kFp8DynamicTokenSym
    assert out.orig_shape == (num_tokens, hidden) and out.orig_dtype == torch.bfloat16
    assert out.data.is_contiguous() and out.scale.is_contiguous()
    assert torch.equal(out.data.view(torch.uint8), ref_data.view(torch.uint8))
    assert torch.equal(out.scale, ref_scale)


def test_other_consumers_gather_the_activation(monkeypatch):
    x = torch.randn(3, 8)
    monkeypatch.setattr(sp, "tp_all_gather", lambda t: torch.cat([t, t]))
    out = sp.sp_all_gather_input(x, torch.nn.Linear(8, 8), 5, True)
    assert torch.equal(out, torch.cat([x, x])[:5])
