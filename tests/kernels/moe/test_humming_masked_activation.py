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
    MaskedActivationParams,
    contiguous_gated_activation_mxfp8,
    contiguous_paired_gated_activation_mxfp8,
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
        (
            MoEActivation.SITU,
            ApplyMoEActivationConfig(
                activation_situ_beta=4.0, activation_situ_linear_beta=25.0
            ),
        ),
        (
            MoEActivation.SITU,
            ApplyMoEActivationConfig(
                activation_situ_beta=4.0, activation_situ_linear_beta=None
            ),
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
    assert masked_activation_params(MoEActivation.SITU, None) is None
    assert (
        masked_activation_params(
            MoEActivation.SITU, ApplyMoEActivationConfig(activation_situ_beta=0.0)
        )
        is None
    )


def test_masked_activation_params_situ():
    clamped = masked_activation_params(
        MoEActivation.SITU,
        ApplyMoEActivationConfig(
            activation_situ_beta=4.0, activation_situ_linear_beta=25.0
        ),
    )
    assert clamped == MaskedActivationParams(
        clamped=True, limit=25.0, alpha=0.0, beta=4.0, is_situ=True
    )

    unclamped = masked_activation_params(
        MoEActivation.SITU,
        ApplyMoEActivationConfig(
            activation_situ_beta=4.0, activation_situ_linear_beta=None
        ),
    )
    assert unclamped == MaskedActivationParams(
        clamped=False, limit=0.0, alpha=0.0, beta=4.0, is_situ=True
    )

    zero_linear = masked_activation_params(
        MoEActivation.SITU,
        ApplyMoEActivationConfig(
            activation_situ_beta=4.0, activation_situ_linear_beta=0.0
        ),
    )
    assert zero_linear == unclamped

    silu = masked_activation_params(MoEActivation.SILU, None)
    assert silu == MaskedActivationParams(False, 0.0, 1.0, 0.0, False)


@pytest.mark.parametrize("linear_beta", [25.0, None])
def test_situ_formula_numerical_equivalence_and_overflow_safety(linear_beta):
    """Humming/Triton `beta * tanh(a / beta) / (1 + exp(-a)) * up` matches
    `csrc/activation_kernels.cu`'s `(0.5 * beta) * tanh(a / beta) *
    (1 + tanh(a / 2)) * up` with zero NaN/Inf across extreme magnitudes
    including +/-50, +/-100, +/-60000."""
    beta = 4.0
    extremes = [
        0.0,
        -0.0,
        1e-6,
        -1e-6,
        0.5,
        -0.5,
        4.0,
        -4.0,
        25.0,
        -25.0,
        50.0,
        -50.0,
        88.0,
        -88.0,
        100.0,
        -100.0,
        60000.0,
        -60000.0,
    ]
    a = torch.tensor(extremes, dtype=torch.float32)
    b = torch.tensor(list(reversed(extremes)), dtype=torch.float32)

    # Humming/masked_activation formula (IEEE exp2 saturation like ex2.approx.ftz).
    gate_triton = beta * torch.tanh(a / beta)
    exp_neg_a = torch.exp2((-a) * 1.4426950408889634)
    activated_gate_triton = gate_triton / (1.0 + exp_neg_a)
    up_triton = linear_beta * torch.tanh(b / linear_beta) if linear_beta else b
    out_triton = activated_gate_triton * up_triton

    # csrc/activation_kernels.cu formula.
    gate_cu = (0.5 * beta) * torch.tanh(a / beta) * (1.0 + torch.tanh(a * 0.5))
    up_cu = linear_beta * torch.tanh(b / linear_beta) if linear_beta else b
    out_cu = gate_cu * up_cu

    assert torch.isfinite(out_triton).all()
    assert torch.isfinite(out_cu).all()
    assert torch.allclose(out_triton, out_cu, rtol=1e-5, atol=1e-6)
    # BF16 outputs must agree closely even at extreme values.
    assert torch.allclose(
        out_triton.to(torch.bfloat16), out_cu.to(torch.bfloat16), rtol=1e-2, atol=1e-3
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
        (
            MoEActivation.SITU,
            ApplyMoEActivationConfig(
                activation_situ_beta=4.0, activation_situ_linear_beta=25.0
            ),
        ),
        (
            MoEActivation.SITU,
            ApplyMoEActivationConfig(
                activation_situ_beta=4.0, activation_situ_linear_beta=None
            ),
        ),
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
        PAIRED_GATE_UP=False,
        IS_SITU=False,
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


def test_masked_and_contiguous_situ_launch_grids(monkeypatch: pytest.MonkeyPatch):
    """K3.1 SITU masked W4A16/W4A8 cuts CTAs by 64x vs padded capacity, and
    contiguous compact MXFP8 launches a bounded persistent grid."""
    masked_launches = []
    contig_launches = []

    class _Recorder:
        def __init__(self, sink):
            self._sink = sink

        def __getitem__(self, grid):
            return lambda *args, **kwargs: self._sink.append((grid, args, kwargs))

    monkeypatch.setattr(
        masked_activation,
        "_masked_gated_activation_kernel",
        _Recorder(masked_launches),
    )
    monkeypatch.setattr(
        masked_activation,
        "_contiguous_gated_activation_mxfp8_kernel",
        _Recorder(contig_launches),
    )
    monkeypatch.setattr(
        masked_activation,
        "triton",
        SimpleNamespace(
            next_power_of_2=lambda v: 1 << (v - 1).bit_length(),
            cdiv=lambda a, b: -(-a // b),
        ),
    )

    params = masked_activation_params(
        MoEActivation.SITU,
        ApplyMoEActivationConfig(
            activation_situ_beta=4.0, activation_situ_linear_beta=25.0
        ),
    )
    assert params is not None

    # Masked W4A16: K3.1 E_local=19, N=3072 (block_n=1024 -> 3 col tiles),
    # 32 row programs -> 19 * 32 * 3 = 1824 CTAs regardless of capacity.
    num_experts, capacity, n = 19, 64, 3072
    rows = num_experts * capacity
    x = torch.empty((rows, 2 * n), dtype=torch.bfloat16)
    out_bf16 = torch.empty((rows, n), dtype=torch.bfloat16)
    tokens = torch.zeros(num_experts, dtype=torch.int32)
    masked_gated_activation(x, out_bf16, tokens, params)
    ((m_grid, _, m_kwargs),) = masked_launches
    assert m_grid == (19, 32, 3)
    assert m_kwargs["IS_SITU"] is True
    assert m_kwargs["CLAMPED"] is True
    assert m_kwargs["LIMIT"] == 25.0
    assert m_kwargs["BETA"] == 4.0
    assert m_kwargs["PAIRED_GATE_UP"] is False

    # Contiguous compact W4A8: N=3072 -> 96 groups, 6 tiles -> persistent
    # row grid capped at ceil(1024 / 6) = 171 rows instead of full 2048 rows.
    compact_rows = 2048
    xc = torch.empty((compact_rows, 2 * n), dtype=torch.bfloat16)
    out_fp8 = torch.empty((compact_rows, n), dtype=torch.float8_e4m3fn)
    scales = torch.empty((compact_rows, 24), dtype=torch.int32)
    num_valid = torch.tensor([128], dtype=torch.int32)
    contiguous_gated_activation_mxfp8(
        xc, out_fp8, scales, params, num_valid_tokens=num_valid
    )
    ((c_grid, c_args, c_kwargs),) = contig_launches
    assert c_grid == (171, 6)
    assert c_args[3] is num_valid
    assert c_args[4] == compact_rows
    assert c_kwargs["N"] == 3072
    assert c_kwargs["HAS_NUM_VALID"] is True
    assert c_kwargs["PAIRED_GATE_UP"] is False
    assert c_kwargs["IS_SITU"] is True
    assert c_kwargs["CLAMPED"] is True
    assert c_kwargs["LIMIT"] == 25.0
    assert c_kwargs["BETA"] == 4.0

    # Paired wrapper preserves PAIRED_GATE_UP=True for D18 SiLU fallback.
    silu_params = masked_activation_params(MoEActivation.SILU, None)
    assert silu_params is not None
    contiguous_paired_gated_activation_mxfp8(
        xc[:64], out_fp8[:64], scales[:64], silu_params
    )
    c2_grid, _, c2_kwargs = contig_launches[1]
    assert c2_grid == (64, 6)
    assert c2_kwargs["PAIRED_GATE_UP"] is True
    assert c2_kwargs["IS_SITU"] is False
    assert c2_kwargs["HAS_NUM_VALID"] is False
