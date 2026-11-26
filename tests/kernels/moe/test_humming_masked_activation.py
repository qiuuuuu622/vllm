# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The valid-rows gated activation reproduces Humming's grouped-mask
`process_input` bit for bit and leaves padded rows untouched."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.quantization.utils.humming.activation import (
    get_humming_activation,
)
from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (  # noqa: E501
    masked_activation_params,
    masked_gated_activation,
)
from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("Humming kernels require CUDA", allow_module_level=True)
humming_ops = pytest.importorskip("humming.ops")

_SPECIAL = [0.0, -0.0, 1e-30, -1e-30, 1e-5, -1e-5, 9.99, 10.0, 10.01, -10.0]
_SPECIAL += [-10.01, 6.9, 7.0, 7.1, -7.1, 88.0, -88.0, 60000.0, -60000.0]


@pytest.mark.parametrize(
    "activation, config",
    [
        (MoEActivation.SILU, ApplyMoEActivationConfig(clamp_limit=10.0)),
        (MoEActivation.SILU, ApplyMoEActivationConfig()),
        (
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            ApplyMoEActivationConfig(clamp_limit=7.0, alpha=1.702, beta=1.0),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n", [512, 2048])
def test_masked_gated_activation_matches_humming(activation, config, dtype, n):
    num_experts, capacity = 6, 64
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(num_experts * capacity, 2 * n, device="cuda", generator=generator)
    # Values far past the clamp, both signs, zeros and tiny magnitudes.
    x *= torch.rand(x.shape, device="cuda", generator=generator) * 24
    special = torch.tensor(_SPECIAL, device="cuda")
    for row in range(0, num_experts * capacity, 7):
        x[row, : len(special)] = special
        x[row, n : n + len(special)] = special.flip(0)
    x = x.to(dtype)
    expert_num_tokens = torch.tensor(
        [0, 1, 17, capacity, 5, capacity - 1], dtype=torch.int32, device="cuda"
    )
    sentinel = torch.full((num_experts * capacity, n), 3.0, dtype=dtype, device="cuda")
    expected = sentinel.clone()
    humming_ops.process_input(
        x,
        outputs=expected,
        layout="grouped_mask",
        expert_tokens=expert_num_tokens,
        **get_humming_activation(activation, config),
    )

    params = masked_activation_params(activation, config)
    assert params is not None
    actual = masked_gated_activation(x, sentinel.clone(), expert_num_tokens, params)

    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    rows = torch.arange(capacity, device="cuda")
    padded = (rows[None, :] >= expert_num_tokens[:, None]).flatten()
    assert torch.equal(actual[padded], sentinel[padded])


def test_masked_activation_params_fall_back():
    assert masked_activation_params(MoEActivation.GELU, None) is None
    assert (
        masked_activation_params(
            MoEActivation.SWIGLUOAI_UNINTERLEAVE, ApplyMoEActivationConfig()
        )
        is None
    )
