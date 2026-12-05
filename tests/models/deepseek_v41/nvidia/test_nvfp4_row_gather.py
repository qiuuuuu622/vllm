# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for NVFP4 packed row gather & DeepseekV4MoE wiring."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEExpertsModular,
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
    kNvfp4Static,
)
from vllm.models.deepseek_v41.nvidia.ops import nvfp4_row_gather
from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
    row_bytes as mxfp8_row_bytes,
)

pytestmark = pytest.mark.cpu_test

HIDDEN = 5120
EXPERTS = 384


def _mxfp8_quantize_cpu(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    groups = x_f32.reshape(x_f32.shape[0], -1, 32)
    raw = torch.clamp_min(groups.abs().amax(-1) / 448.0, 1e-30)
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    codes = (groups / bits.view(torch.float32)[..., None]).to(torch.float8_e4m3fn)
    return codes.reshape(x_f32.shape[0], -1), (bits >> 23).to(torch.uint8)


def test_row_bytes_alignment_and_compression_ratio() -> None:
    # At H=5120, k=6: 2560 + 320 + 48 = 2928 B (3.50x < BF16 10240 B,
    # 1.83x < MXFP8 5344 B).
    assert nvfp4_row_gather.row_bytes(5120, 6) == 2928
    assert nvfp4_row_gather.row_bytes(5120, 6) < mxfp8_row_bytes(5120, 6)
    for hidden in (128, 256, 5120):
        for top_k in (1, 6, 7, 8):
            rb = nvfp4_row_gather.row_bytes(hidden, top_k)
            assert rb % 16 == 0
            assert rb >= hidden // 2 + hidden // 16 + 8 * top_k


@pytest.mark.parametrize("rows", [0, 1, 3, 65])
@pytest.mark.parametrize("top_k", [6, 7])
def test_pack_unpack_roundtrip_and_shared_reconstruction(rows: int, top_k: int) -> None:
    g = torch.Generator().manual_seed(100 + rows * 10 + top_k)
    hidden = 512
    x = (torch.randn(rows, hidden, generator=g) * 1.5).bfloat16()
    if rows > 0:
        x[0] = 0
    a1_gscale = torch.tensor([64.0], dtype=torch.float32)
    weights = torch.rand(rows, top_k, generator=g, dtype=torch.float32)
    ids = torch.randint(0, EXPERTS, (rows, top_k), generator=g, dtype=torch.int32)

    packed = nvfp4_row_gather.pack_rows(x, a1_gscale, weights, ids)
    assert packed.dtype == torch.bfloat16
    assert packed.shape == (rows, nvfp4_row_gather.row_bytes(hidden, top_k) // 2)

    codes, scales, w_out, ids_out, shared_mxfp8 = nvfp4_row_gather.unpack_rows(
        packed, hidden, top_k, a1_gscale, shared_format="mxfp8"
    )
    assert codes.dtype == torch.uint8 and codes.shape == (rows, hidden // 2)
    assert scales.dtype == torch.float8_e4m3fn and scales.shape == (rows, hidden // 16)
    assert torch.equal(w_out, weights)
    assert torch.equal(ids_out, ids)

    if rows > 0:
        exp_codes, exp_scales = nvfp4_row_gather._quantize_nvfp4_cpu(x, a1_gscale)
        assert torch.equal(codes, exp_codes)
        assert torch.equal(scales.view(torch.uint8), exp_scales.view(torch.uint8))

        assert isinstance(shared_mxfp8, tuple)
        sh_codes, sh_scales = shared_mxfp8
        deq = nvfp4_row_gather._dequantize_nvfp4_cpu(codes, scales, a1_gscale)
        exp_sh_codes, exp_sh_scales = _mxfp8_quantize_cpu(deq)
        assert torch.equal(sh_codes.view(torch.uint8), exp_sh_codes.view(torch.uint8))
        assert torch.equal(sh_scales, exp_sh_scales)

        # Reconstructed MXFP8 rows retain high cosine similarity to original BF16.
        if rows > 1:
            recon = (
                sh_codes.float().reshape(rows, -1, 32)
                * torch.exp2(sh_scales.float() - 127)[..., None]
            ).reshape(rows, hidden)
            cos = torch.nn.functional.cosine_similarity(
                recon[1:].flatten(), x[1:].float().flatten(), dim=0
            )
            assert cos > 0.98

    # BF16 shared reconstruction matches dequantized NVFP4 bit-for-bit.
    _, _, _, _, shared_bf16 = nvfp4_row_gather.unpack_rows(
        packed, hidden, top_k, a1_gscale, shared_format="bf16"
    )
    assert isinstance(shared_bf16, torch.Tensor)
    assert shared_bf16.dtype == torch.bfloat16 and shared_bf16.shape == (rows, hidden)
    if rows > 0:
        expected_bf16 = nvfp4_row_gather._dequantize_nvfp4_cpu(
            codes, scales, a1_gscale
        ).bfloat16()
        assert torch.equal(shared_bf16, expected_bf16)

    # `shared_format="none"` needs no a1_gscale and returns None.
    codes_n, scales_n, w_n, ids_n, sh_n = nvfp4_row_gather.unpack_rows(
        packed, hidden, top_k, shared_format="none"
    )
    assert sh_n is None
    assert torch.equal(codes_n, codes)
    assert torch.equal(scales_n.view(torch.uint8), scales.view(torch.uint8))
    assert torch.equal(w_n, weights) and torch.equal(ids_n, ids)


@pytest.mark.parametrize("num_tokens", [0, 4])
def test_modular_kernel_allocates_full_hidden_dim_for_packed_nvfp4(
    num_tokens: int,
) -> None:
    """`FusedMoEKernelModularImpl.apply` allocates `[M, hidden_dim]` (not
    `[M, hidden_dim // 2]`) when fed a packed `kNvfp4Dynamic`
    `QuantizedActivation`."""
    hidden_dim, inter_dim, num_experts, top_k = 256, 128, 4, 2
    seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _DummyNvfp4Experts(FusedMoEExpertsModular):
        @staticmethod
        def activation_format():
            from vllm.model_executor.layers.fused_moe.modular_kernel import (
                FusedMoEActivationFormat,
            )

            return FusedMoEActivationFormat.Standard

        @staticmethod
        def _supports_current_device() -> bool:
            return True

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            return True

        @staticmethod
        def _supports_quant_scheme(weight_key, activation_key) -> bool:
            return (weight_key, activation_key) == (kNvfp4Static, kNvfp4Dynamic)

        @staticmethod
        def _supports_activation(activation) -> bool:
            return True

        @staticmethod
        def _supports_parallel_config(cfg) -> bool:
            return True

        def input_quant_key(self) -> QuantKey | None:
            return kNvfp4Dynamic

        def output_hidden_dim(self, hidden_dim_in: int) -> int:
            del hidden_dim_in
            return self.moe_config.hidden_dim

        def finalize_weight_and_reduce_impl(self):
            return TopKWeightAndReduceNoOP()

        def workspace_shapes(self, M, N, K, topk, global_e, local_e, meta, activation):
            return (0,), (1,), (M, K * 2)

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            seen_shapes.append((tuple(output.shape), tuple(hidden_states.shape)))
            output.fill_(1.0)

    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_dim,
        intermediate_size=inter_dim,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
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
        max_num_tokens=16,
        swiglu_limit=None,
    )
    qcfg = FusedMoEQuantConfig.make(
        quant_dtype="nvfp4",
        w1_scale=torch.ones((num_experts, 2 * inter_dim, hidden_dim // 16)),
        w2_scale=torch.ones((num_experts, hidden_dim, inter_dim // 16)),
        a1_gscale=torch.ones((num_experts,), dtype=torch.float32),
        a2_gscale=torch.ones((num_experts,), dtype=torch.float32),
        g1_alphas=torch.ones((num_experts,), dtype=torch.float32),
        g2_alphas=torch.ones((num_experts,), dtype=torch.float32),
    )
    mk_impl = FusedMoEKernelModularImpl(
        MoEPrepareAndFinalizeNoDPEPModular(),
        _DummyNvfp4Experts(moe_config, qcfg),
    )
    assert mk_impl.input_quant_key() == kNvfp4Dynamic

    packed_q = QuantizedActivation(
        data=torch.zeros((num_tokens, hidden_dim // 2), dtype=torch.uint8),
        scale=torch.zeros((num_tokens, hidden_dim // 16), dtype=torch.float8_e4m3fn),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, hidden_dim)),
        quant_key=kNvfp4Dynamic,
    )
    out = mk_impl.apply(
        hidden_states=packed_q,
        w1=torch.zeros(
            (num_experts, 2 * inter_dim, hidden_dim // 2), dtype=torch.uint8
        ),
        w2=torch.zeros((num_experts, hidden_dim, inter_dim // 2), dtype=torch.uint8),
        topk_weights=torch.ones((num_tokens, top_k), dtype=torch.float32),
        topk_ids=torch.zeros((num_tokens, top_k), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert out.shape == (num_tokens, hidden_dim)
    assert out.dtype == torch.bfloat16
    if num_tokens > 0:
        assert seen_shapes == [
            ((num_tokens, hidden_dim), (num_tokens, hidden_dim // 2))
        ]


def test_deepseek_v4_moe_forward_token_parallel_nvfp4_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeepseekV4MoE.take_mxfp8_rows()` + `forward_token_parallel()` routes
    locally, gathers packed NVFP4 rows (3.5x smaller than BF16), and hands
    `kNvfp4Dynamic` to routed experts and `kMxfp8Dynamic` to b12x MXFP8 shared
    experts."""
    from contextlib import contextmanager

    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    hidden, top_k, num_tokens = 256, 6, 8
    a1_gscale = torch.tensor([32.0, 32.0], dtype=torch.float32)

    gate_up = SimpleNamespace(
        quant_method=SimpleNamespace(
            kernel=object.__new__(B12xMxfp8LinearKernel),
        ),
        prequantized_input=False,
    )

    recorded: dict[str, object] = {}

    class _FakeFront:
        def takes_given(self, experts) -> bool:
            del experts
            return True

        @contextmanager
        def given(self, topk_weights, topk_ids):
            recorded["given_weights"] = topk_weights
            recorded["given_ids"] = topk_ids
            yield

    def fake_select_experts(
        *, hidden_states, router_logits, topk_indices_dtype, input_ids
    ):
        del router_logits, input_ids
        n = hidden_states.shape[0]
        return (
            torch.full((n, top_k), 1.0 / top_k, dtype=torch.float32),
            torch.arange(top_k, dtype=topk_indices_dtype)
            .unsqueeze(0)
            .expand(n, -1)
            .contiguous(),
        )

    def fake_experts_call(
        *, hidden_states, router_logits, input_ids, shared_experts_input=None
    ):
        recorded["routed_input"] = hidden_states
        recorded["shared_input"] = shared_experts_input
        recorded["router_logits"] = router_logits
        recorded["input_ids"] = input_ids
        return torch.zeros((num_tokens, hidden), dtype=torch.bfloat16)

    fake_experts = SimpleNamespace(
        routed_input_quant_key=kNvfp4Dynamic,
        router=SimpleNamespace(top_k=top_k, select_experts=fake_select_experts),
        routed_experts=SimpleNamespace(
            quant_method=SimpleNamespace(
                moe_quant_config=SimpleNamespace(a1_gscale=a1_gscale)
            )
        ),
    )

    class _CallableExperts:
        routed_input_quant_key = kNvfp4Dynamic
        router = fake_experts.router
        routed_experts = fake_experts.routed_experts

        def __call__(self, **kwargs):
            return fake_experts_call(**kwargs)

    moe = object.__new__(dsv41_model.DeepseekV4MoE)
    moe.gate_outside_runner = True
    moe.routing_front = _FakeFront()
    moe.shared_experts = SimpleNamespace(gate_up_proj=gate_up)
    moe.experts = _CallableExperts()
    moe.gate = lambda x: (torch.zeros((x.shape[0], EXPERTS)), None)
    moe.use_native_mega_moe = False
    moe.takes_mxfp8_rows = False
    moe.takes_nvfp4_rows = False
    moe._nvfp4_shared_mxfp8 = False
    moe.defers_finalize = lambda _n: False  # type: ignore[method-assign]

    moe.take_mxfp8_rows()
    assert moe.takes_mxfp8_rows is False
    assert moe.takes_nvfp4_rows is True
    assert moe._nvfp4_shared_mxfp8 is True
    assert gate_up.prequantized_input is True

    gathered_payload_bytes: list[int] = []

    def fake_sp_all_gather(t: torch.Tensor) -> torch.Tensor:
        gathered_payload_bytes.append(t.numel() * t.element_size())
        return t

    monkeypatch.setattr(dsv41_model, "nvfp4_gathers_on_ring", lambda x, k: True)
    monkeypatch.setattr(dsv41_model, "sp_all_gather", fake_sp_all_gather)

    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    out = moe.forward_token_parallel(x, num_tokens, input_ids=None)
    assert out.shape == (num_tokens, hidden)
    assert gathered_payload_bytes == [
        num_tokens * nvfp4_row_gather.row_bytes(hidden, top_k)
    ]
    assert gathered_payload_bytes[0] < num_tokens * hidden * 2

    routed_in = recorded["routed_input"]
    shared_in = recorded["shared_input"]
    assert isinstance(routed_in, QuantizedActivation)
    assert routed_in.quant_key == kNvfp4Dynamic
    assert routed_in.data.shape == (num_tokens, hidden // 2)
    assert routed_in.scale.shape == (num_tokens, hidden // 16)
    assert routed_in.orig_shape == torch.Size((num_tokens, hidden))

    assert isinstance(shared_in, QuantizedActivation)
    assert shared_in.quant_key == kMxfp8Dynamic
    assert shared_in.data.shape == (num_tokens, hidden)
    assert shared_in.scale.shape == (num_tokens, hidden // 32)
