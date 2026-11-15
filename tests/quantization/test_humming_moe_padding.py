# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight padding of the Humming MoE kernels under VLLM_HUMMING_MOE_MIN_PADDING."""

from types import SimpleNamespace

import pytest

from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    mxfp4_round_up_hidden_size_and_intermediate_size,
)
from vllm.model_executor.layers.quantization.utils.humming import moe
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "family,min_padding,a_bits,pads,intermediate",
    [
        (12, False, 8, (256, 128), 320),
        (12, True, 8, (64, 64), 288),
        (12, True, None, (64, 32), 288),
        (12, True, 4, (64, 128), 288),
        (9, True, 8, (256, 128), 288),
    ],
)
def test_min_padding(monkeypatch, family, min_padding, a_bits, pads, intermediate):
    monkeypatch.setenv("VLLM_HUMMING_MOE_MIN_PADDING", str(int(min_padding)))
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda capability, device_id=0: capability // 10 == family,
    )
    a_dtype = None if a_bits is None else SimpleNamespace(num_bits=a_bits)
    assert moe._pad_multiples(SimpleNamespace(a_dtype=a_dtype)) == pads
    # DeepSeek-V4.1-Flash at TP8: 2304 / 8 = 288 rows per rank.
    assert mxfp4_round_up_hidden_size_and_intermediate_size(
        Mxfp4MoeBackend.HUMMING, 5120, 288
    ) == (5120, intermediate)
