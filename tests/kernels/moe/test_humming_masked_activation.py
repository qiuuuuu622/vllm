# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The valid-rows gated activation (+ MXFP8) reproduces Humming's grouped-mask
`process_input` bit for bit and leaves padded rows untouched."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.quantization.utils.humming import masked_activation
from vllm.model_executor.layers.quantization.utils.humming.activation import (
    get_humming_activation,
)
from vllm.model_executor.layers.quantization.utils.humming.masked_activation import (  # noqa: E501
    masked_activation_params,
    masked_gated_activation,
    masked_gated_activation_mxfp8,
)
from vllm.platforms import current_platform


@pytest.fixture
def humming_ops():
    if not current_platform.is_cuda():
        pytest.skip("Humming kernels require CUDA")
    return pytest.importorskip("humming.ops")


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
def test_masked_gated_activation_matches_humming(
    humming_ops, activation, config, dtype, n
):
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


@pytest.mark.skipif(
    not current_platform.has_device_capability(89),
    reason="MXFP8 requires SM89+",
)
@pytest.mark.parametrize(
    "activation, config",
    [
        (MoEActivation.SILU, ApplyMoEActivationConfig(clamp_limit=10.0)),
        (MoEActivation.SILU, ApplyMoEActivationConfig()),
    ],
)
@pytest.mark.parametrize("n", [288, 2304])
def test_masked_gated_activation_mxfp8_matches_humming(
    humming_ops, activation, config, n
):
    num_experts, capacity = 6, 64
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(num_experts * capacity, 2 * n, device="cuda", generator=generator)
    x *= torch.rand(x.shape, device="cuda", generator=generator) * 24
    special = torch.tensor(_SPECIAL, device="cuda")
    for row in range(0, num_experts * capacity, 7):
        x[row, : len(special)] = special
        x[row, n : n + len(special)] = special.flip(0)
    x = x.to(torch.bfloat16)
    expert_num_tokens = torch.tensor(
        [0, 1, 17, capacity, 5, capacity - 1], dtype=torch.int32, device="cuda"
    )
    packed_groups = math.ceil((n // 32) / 4)
    sentinel_out = torch.full(
        (num_experts * capacity, n), 7, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e4m3fn)
    sentinel_scales = torch.full(
        (num_experts * capacity, packed_groups),
        0x12345678,
        dtype=torch.int32,
        device="cuda",
    )
    expected_out = sentinel_out.clone()
    expected_scales = sentinel_scales.clone()
    humming_ops.process_input(
        x,
        outputs=expected_out,
        group_scales=expected_scales,
        quant_mode="dynamic_group",
        quant_dtype="float8e4m3",
        quant_group_size=32,
        group_scale_dtype="float8e8m0",
        layout="grouped_mask",
        expert_tokens=expert_num_tokens,
        **get_humming_activation(activation, config),
    )

    params = masked_activation_params(activation, config)
    assert params is not None
    actual_out, actual_scales = masked_gated_activation_mxfp8(
        x, sentinel_out.clone(), sentinel_scales.clone(), expert_num_tokens, params
    )
    rows = torch.arange(capacity, device="cuda")
    valid = (rows[None, :] < expert_num_tokens[:, None]).flatten()
    padded = ~valid
    assert torch.equal(
        actual_out[valid].view(torch.uint8), expected_out[valid].view(torch.uint8)
    )
    assert torch.equal(actual_scales[valid], expected_scales[valid])
    assert torch.equal(
        actual_out[padded].view(torch.uint8), sentinel_out[padded].view(torch.uint8)
    )
    assert torch.equal(actual_scales[padded], sentinel_scales[padded])


def test_masked_gated_activation_mxfp8_launch_addresses_packed_scales(
    monkeypatch: pytest.MonkeyPatch,
):
    """The launch strides each expert's valid rows only and addresses group `g`
    of row `r` at byte `r * 4P + g` of the `[rows, P]` int32 scales, i.e. four
    UE8M0 bytes per int32, low byte first, the layout Humming's GEMM2 reads."""
    launches = []

    class _Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((grid, args, kwargs))

    monkeypatch.setattr(
        masked_activation, "_masked_gated_activation_mxfp8_kernel", _Kernel()
    )
    monkeypatch.setattr(
        masked_activation,
        "triton",
        SimpleNamespace(
            next_power_of_2=lambda v: 1 << (v - 1).bit_length(),
            cdiv=lambda a, b: -(-a // b),
        ),
    )
    num_experts, capacity, n = 3, 5, 288  # 9 groups -> 3 int32 (12 bytes) per row
    rows = num_experts * capacity
    x = torch.zeros(rows, 2 * n, dtype=torch.bfloat16)
    out = torch.zeros(rows, n, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(rows, 3, dtype=torch.int32)
    tokens = torch.tensor([0, capacity, 2], dtype=torch.int32)
    params = (True, 10.0, 1.0, 0.0)

    assert masked_gated_activation_mxfp8(x, out, scales, tokens, params) == (
        out,
        scales,
    )
    ((grid, args, kwargs),) = launches
    assert grid == (num_experts, 32, 1)
    x_arg, out_arg, scales_arg, tokens_arg, *strides = args
    assert x_arg is x and tokens_arg is tokens
    assert out_arg.dtype == torch.uint8 and out_arg.data_ptr() == out.data_ptr()
    assert scales_arg.dtype == torch.uint8 and scales_arg.shape == (rows, 12)
    assert strides == [capacity * 2 * n, 2 * n, capacity * n, n, capacity * 12, 12]
    assert kwargs == dict(
        N=n,
        NUM_GROUPS=9,
        PADDED_GROUPS=12,
        GROUPS_PER_TILE=16,
        CLAMPED=True,
        LIMIT=10.0,
        ALPHA=1.0,
        BETA=0.0,
        ROW_PROGRAMS=32,
        num_warps=4,
    )
    # Expert 2, row 1, group 5: byte 5 of the row is byte 1 of its int32 #1.
    expert, row, group = 2, 1, 5
    scales_arg.view(-1)[expert * strides[4] + row * strides[5] + group] = 0x7F
    assert scales[expert * capacity + row].tolist() == [0, 0x7F << 8, 0]

    # Empty batches launch nothing; unpacked 1-byte scales are rejected.
    empty = torch.zeros(0, 2 * n, dtype=torch.bfloat16)
    masked_gated_activation_mxfp8(
        empty,
        out[:0],
        scales[:0],
        torch.zeros(num_experts, dtype=torch.int32),
        params,
    )
    assert len(launches) == 1
    with pytest.raises(AssertionError):
        masked_gated_activation_mxfp8(
            x, out, torch.zeros(rows, 9, dtype=torch.uint8), tokens, params
        )
