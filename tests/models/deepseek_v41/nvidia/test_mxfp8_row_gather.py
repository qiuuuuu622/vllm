# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed MXFP8 rows of the token-parallel MoE all-gather."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="needs an FP8-capable CUDA GPU",
)

HIDDEN, EXPERTS = 5120, 384


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The Humming experts' MXFP8 activation rule: E4M3 codes and UE8M0 bytes
    of `2^ceil(log2(max(max|x| / 448, 1e-30)))` per 32 columns."""
    groups = x.float().view(x.shape[0], -1, 32)
    raw = torch.clamp_min(groups.abs().amax(-1) / 448.0, 1e-30)
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    codes = (groups / bits.view(torch.float32)[..., None]).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8).view(x.shape[0], -1), (bits >> 23).to(torch.uint8)


def _rows(n: int) -> torch.Tensor:
    g = torch.Generator("cuda").manual_seed(n)
    scale = torch.exp(torch.randn(n, 1, generator=g, device="cuda") * 2)
    x = (torch.randn(n, HIDDEN, generator=g, device="cuda") * scale).bfloat16()
    x[0] = 0
    x[1 % n, :32] = 0
    x[1 % n, 7] = 1.75 * 2**3  # a group maximum of exactly 448 * 2^k
    return x


def _routing(n: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    weights = torch.rand(n, top_k, device="cuda")
    ids = torch.randint(0, EXPERTS, (n, top_k), dtype=torch.int32, device="cuda")
    return weights, ids


@pytest.mark.parametrize("rows", [1, 3, 1027])
@pytest.mark.parametrize("top_k", [6, 7])
def test_pack_rows_matches_quantizer(rows: int, top_k: int):
    from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
        pack_rows,
        row_bytes,
    )

    x = _rows(rows)
    weights, ids = _routing(rows, top_k)
    packed = pack_rows(x, weights, ids).view(torch.uint8)
    assert packed.shape == (rows, row_bytes(HIDDEN, top_k))
    assert packed.shape[1] % 16 == 0
    codes, exponents = _quantize(x)
    assert torch.equal(packed[:, :HIDDEN], codes)
    assert torch.equal(packed[:, HIDDEN : HIDDEN + HIDDEN // 32], exponents)
    routing = packed[:, HIDDEN + HIDDEN // 32 :][:, : 8 * top_k].contiguous()
    assert torch.equal(
        routing.view(torch.int32)[:, :top_k].view(torch.float32), weights
    )
    assert torch.equal(routing.view(torch.int32)[:, top_k:], ids)


@pytest.mark.parametrize("rows", [1, 1027])
def test_unpack_rows_returns_the_packed_mxfp8_rows(rows: int):
    """Unpacking hands back each row's codes and scale bytes as they were
    packed, contiguous, with its routing."""
    from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
        pack_rows,
        unpack_rows,
    )

    x = _rows(rows)
    weights, ids = _routing(rows, 6)
    codes, scales, weights_back, ids_back = unpack_rows(
        pack_rows(x, weights, ids), HIDDEN, 6
    )
    assert codes.dtype == torch.float8_e4m3fn and codes.is_contiguous()
    assert scales.dtype == torch.uint8 and scales.shape == (rows, HIDDEN // 32)
    assert torch.equal(weights_back, weights) and torch.equal(ids_back, ids)
    expected_codes, expected_scales = _quantize(x)
    assert torch.equal(codes.view(torch.uint8), expected_codes)
    assert torch.equal(scales, expected_scales)
    # Humming reads the bytes as its group scales, four groups to an int32.
    packed_groups = scales.view(torch.int32)
    assert packed_groups.shape == (rows, HIDDEN // 128)
    assert torch.equal(
        (packed_groups[:, :1] >> 8) & 0xFF, expected_scales[:, 1:2].to(torch.int32)
    )


def _mxfp8_rows(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rows of mixed magnitudes as the gather hands them over (codes, scale
    bytes) and as the BF16 values they stand for."""
    from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
        pack_rows,
        unpack_rows,
    )

    weights, ids = _routing(rows, 6)
    codes, scales, _, _ = unpack_rows(pack_rows(_rows(rows), weights, ids), HIDDEN, 6)
    values = (
        codes.float().view(rows, -1, 32) * torch.exp2(scales.float() - 127)[..., None]
    )
    return codes, scales, values.flatten(1).bfloat16()


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120), reason="b12x runs on SM12x"
)
@pytest.mark.parametrize("rows", [3200, 4748])
def test_b12x_gemm_of_mxfp8_rows_matches_their_bf16_values(rows: int):
    """The shared expert's b12x MXFP8 GEMM gives the same bits for the rows as
    the gather hands them over as for their BF16 values, which it quantizes
    itself (to the same codes, or doubled codes at half the scale)."""
    from vllm.utils.b12x import get_b12x_mxfp8_linear

    mxfp8 = get_b12x_mxfp8_linear()
    if mxfp8 is None or not mxfp8.is_supported():
        pytest.skip("b12x MXFP8 linear is unavailable")
    assert mxfp8 is not None
    g = torch.Generator("cuda").manual_seed(0)
    out_features = 512
    weight = (torch.randn(out_features, HIDDEN, generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    weight_scale = torch.randint(
        118,
        124,
        (out_features, HIDDEN // 32),
        generator=g,
        device="cuda",
        dtype=torch.uint8,
    )
    packed = mxfp8.pack_weight(weight, weight_scale)
    codes, scales, values = _mxfp8_rows(rows)

    ref = mxfp8.mm(values, packed, expected_m=rows)
    out = mxfp8.mm((codes, scales), packed, expected_m=rows, out_dtype=torch.bfloat16)
    assert torch.equal(out, ref)


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="Humming takes MXFP8 inputs with MX weights on SM12x",
)
def test_humming_gemm1_of_mxfp8_rows_matches_their_bf16_values(monkeypatch):
    """Humming's indexed experts with MXFP4 weights and MXFP8 inputs declare
    `kMxfp8Dynamic`, and give the same bits for the rows as the gather hands
    them over (codes and scale bytes) as for their BF16 values, which GEMM1
    quantizes itself: about one group in twenty comes back as doubled codes at
    half the scale. Batch-invariant kernels, as Humming's default ones differ
    from run to run."""
    pytest.importorskip("humming")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    from torch.nn import Parameter

    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.quantization.utils import humming as humming_utils
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.utils import humming

    rows, top_k, num_experts, intermediate = 512, 6, 16, 512
    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=HIDDEN,
        intermediate_size=intermediate,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cuda"),
        routing_method=RoutingMethodType.DeepSeekV3,
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            pcp_size=1,
            dp_size=1,
            ep_size=1,
            tp_rank=0,
            pcp_rank=0,
            dp_rank=0,
            ep_rank=0,
            sp_size=1,
            use_ep=False,
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        ),
        in_dtype=torch.bfloat16,
        max_num_tokens=rows,
        swiglu_limit=None,
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_config
    layer.params_dtype = torch.bfloat16
    g = torch.Generator("cuda").manual_seed(1)
    schema = humming.Mxfp4WeightSchema()
    for name, n, k, stack in (
        ("w13", 2 * intermediate, HIDDEN, 2),
        ("w2", HIDDEN, intermediate, 1),
    ):
        attrs = schema.get_tensors_attrs(
            shape_n=n,
            shape_k=k,
            param_dtype=layer.params_dtype,
            num_experts=num_experts,
            stack_size=stack,
        )
        for tensor, attr in attrs.items():
            if attr["dtype"] != torch.uint8:
                data = torch.randn(attr["shape"], generator=g, device="cuda")
            elif "scale" in tensor:
                data = torch.randint(
                    120, 126, attr["shape"], generator=g, device="cuda"
                )
            else:
                data = torch.randint(0, 256, attr["shape"], generator=g, device="cuda")
            layer.register_parameter(
                f"{name}_{tensor}",
                Parameter(data.to(attr["dtype"]), requires_grad=False),
            )
    humming_utils.convert_to_humming_moe_kernel_format(
        layer,
        weight_schema=schema,
        input_schema=humming.HummingInputSchema(
            a_dtype=humming.dtypes.float8e4m3,
            input_scale_group_size=32,
            input_scale_dtype=humming.dtypes.float8e8m0,
            input_quant_mode="dynamic_group",
        ),
    )
    layer.local_num_experts = layer.global_num_experts = num_experts
    layer.hidden_size = HIDDEN
    layer.intermediate_size_per_partition = intermediate
    experts = HummingIndexedExperts(
        moe_config=moe_config,
        quant_config=humming_utils.get_humming_moe_quant_config(layer),
    )
    assert experts.input_quant_key() == kMxfp8Dynamic

    codes, scales, values = _mxfp8_rows(rows)
    topk_weights = torch.rand(rows, top_k, generator=g, device="cuda")
    topk_ids = torch.stack(
        [
            torch.randperm(num_experts, generator=g, device="cuda")[:top_k]
            for _ in range(rows)
        ]
    ).to(torch.int32)
    ws13, ws2, _ = experts.workspace_shapes(
        M=rows,
        N=intermediate,
        K=HIDDEN,
        topk=top_k,
        global_num_experts=num_experts,
        local_num_experts=num_experts,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU,
    )

    def run(
        hidden_states: torch.Tensor, a1q_scale: torch.Tensor | None
    ) -> torch.Tensor:
        output = torch.full(
            (rows, HIDDEN), torch.nan, device="cuda", dtype=torch.bfloat16
        )
        with set_forward_context(None, VllmConfig(), num_tokens=rows):
            experts.apply(
                output=output,
                hidden_states=hidden_states,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=num_experts,
                expert_map=None,
                a1q_scale=a1q_scale,
                a2_scale=None,
                workspace13=torch.empty(ws13, device="cuda", dtype=torch.bfloat16),
                workspace2=torch.empty(ws2, device="cuda", dtype=torch.bfloat16),
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )
        return output

    ref = run(values, None)
    out = run(codes, scales)
    assert torch.isfinite(ref).all()
    assert torch.equal(out, ref)
