# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for NVFP4 packed row gather & DeepseekV4MoE wiring."""

import itertools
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
from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
    mxfp8_quantize_reference,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.models.deepseek_v41.nvidia.ops import nvfp4_row_gather, token_rows
from vllm.models.deepseek_v41.nvidia.ops.mxfp8_row_gather import (
    row_bytes as mxfp8_row_bytes,
)

pytestmark = pytest.mark.cpu_test

HIDDEN = 5120
EXPERTS = 384


def _mxfp8_quantize_cpu(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    codes, exponents = mxfp8_quantize_reference(x_f32.reshape(x_f32.shape[0], -1, 32))
    return codes.reshape(x_f32.shape[0], -1), exponents


def test_row_bytes_alignment_and_compression_ratio() -> None:
    # At H=5120, k=6:
    # - static gscale: 2560 + 320 + 48 = 2928 B (3.50x < BF16 10240 B)
    # - per-token scale: 2560 + 320 + 4 + 48 = 2932 -> 2944 B (3.48x < BF16)
    assert nvfp4_row_gather.row_bytes(5120, 6) == 2928
    assert nvfp4_row_gather.row_bytes(5120, 6, per_token_scale=True) == 2944
    assert nvfp4_row_gather.row_bytes(5120, 6, per_token_scale=True) < mxfp8_row_bytes(
        5120, 6
    )
    for hidden in (128, 256, 5120):
        for top_k in (1, 6, 7, 8):
            for per_token in (False, True):
                rb = nvfp4_row_gather.row_bytes(
                    hidden, top_k, per_token_scale=per_token
                )
                assert rb % 16 == 0
                extra = 4 if per_token else 0
                assert rb >= hidden // 2 + hidden // 16 + extra + 8 * top_k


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
        deq = nvfp4_row_gather._dequantize_nvfp4_cpu(codes, scales, a1_gscale=a1_gscale)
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
            codes, scales, a1_gscale=a1_gscale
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


@pytest.mark.parametrize("rows", [0, 1, 3, 65])
@pytest.mark.parametrize("top_k", [6, 7])
def test_pack_unpack_token_rows_roundtrip_and_shared_reconstruction(
    rows: int, top_k: int
) -> None:
    """DynamicGroupToken (`kNvfp4DynamicToken`) pack/unpack round-trips codes,
    E4M3 group scales, float32 per-token scales (with 4-row backing alignment),
    routing, and MXFP8/BF16 shared-expert reconstructions."""
    g = torch.Generator().manual_seed(200 + rows * 10 + top_k)
    hidden = 512
    x = (torch.randn(rows, hidden, generator=g) * 1.5).bfloat16()
    if rows > 0:
        x[0] = 0
    if rows > 2:
        # Exercise distinct per-token scales across rows (including large outliers).
        x[2] = (torch.randn(hidden, generator=g) * 80.0).bfloat16()
    weights = torch.rand(rows, top_k, generator=g, dtype=torch.float32)
    ids = torch.randint(0, EXPERTS, (rows, top_k), generator=g, dtype=torch.int32)

    packed = nvfp4_row_gather.pack_token_rows(x, weights, ids)
    assert packed.dtype == torch.bfloat16
    assert packed.shape == (
        rows,
        nvfp4_row_gather.row_bytes(hidden, top_k, per_token_scale=True) // 2,
    )

    codes, scales, tok_scales, w_out, ids_out, shared_mxfp8 = (
        nvfp4_row_gather.unpack_token_rows(packed, hidden, top_k, shared_format="mxfp8")
    )
    assert codes.dtype == torch.uint8 and codes.shape == (rows, hidden // 2)
    assert scales.dtype == torch.float8_e4m3fn and scales.shape == (rows, hidden // 16)
    assert tok_scales.dtype == torch.float32 and tok_scales.shape == (rows, 1)
    assert tok_scales.is_contiguous()
    assert tok_scales.untyped_storage().nbytes() >= ((rows + 3) // 4) * 4 * 4
    assert torch.equal(w_out, weights)
    assert torch.equal(ids_out, ids)

    if rows > 0:
        exp_codes, exp_scales, exp_tok = nvfp4_row_gather._quantize_nvfp4_token_cpu(x)
        assert torch.equal(codes, exp_codes)
        assert torch.equal(scales.view(torch.uint8), exp_scales.view(torch.uint8))
        assert torch.equal(tok_scales, exp_tok)

        assert isinstance(shared_mxfp8, tuple)
        sh_codes, sh_scales = shared_mxfp8
        deq = nvfp4_row_gather._dequantize_nvfp4_cpu(
            codes, scales, token_scales=tok_scales
        )
        exp_sh_codes, exp_sh_scales = _mxfp8_quantize_cpu(deq)
        assert torch.equal(sh_codes.view(torch.uint8), exp_sh_codes.view(torch.uint8))
        assert torch.equal(sh_scales, exp_sh_scales)

        if rows > 1:
            recon = (
                sh_codes.float().reshape(rows, -1, 32)
                * torch.exp2(sh_scales.float() - 127)[..., None]
            ).reshape(rows, hidden)
            cos = torch.nn.functional.cosine_similarity(
                recon[1:].flatten(), x[1:].float().flatten(), dim=0
            )
            assert cos > 0.98

    _, _, tok_bf16, _, _, shared_bf16 = nvfp4_row_gather.unpack_token_rows(
        packed, hidden, top_k, shared_format="bf16"
    )
    assert torch.equal(tok_bf16, tok_scales)
    assert isinstance(shared_bf16, torch.Tensor)
    assert shared_bf16.dtype == torch.bfloat16 and shared_bf16.shape == (rows, hidden)
    if rows > 0:
        expected_bf16 = nvfp4_row_gather._dequantize_nvfp4_cpu(
            codes, scales, token_scales=tok_scales
        ).bfloat16()
        assert torch.equal(shared_bf16, expected_bf16)

    codes_n, scales_n, tok_n, w_n, ids_n, sh_n = nvfp4_row_gather.unpack_token_rows(
        packed, hidden, top_k, shared_format="none"
    )
    assert sh_n is None
    assert torch.equal(codes_n, codes)
    assert torch.equal(scales_n.view(torch.uint8), scales.view(torch.uint8))
    assert torch.equal(tok_n, tok_scales)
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
    assert isinstance(out, torch.Tensor)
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
    moe.takes_nvfp4_token_rows = False
    moe._nvfp4_shared_mxfp8 = False
    moe.token_parallel_row_codec = "nvfp4"
    moe.defers_finalize = lambda _n: False  # type: ignore[method-assign]

    moe.take_mxfp8_rows()
    assert moe.takes_mxfp8_rows is False
    assert moe.takes_nvfp4_rows is True
    assert moe.takes_nvfp4_token_rows is False
    assert moe._nvfp4_shared_mxfp8 is True
    assert gate_up.prequantized_input is True

    gathered_payload_bytes: list[int] = []

    def fake_sp_all_gather(t: torch.Tensor) -> torch.Tensor:
        gathered_payload_bytes.append(t.numel() * t.element_size())
        return t

    monkeypatch.setattr(dsv41_model, "sp_all_gather", fake_sp_all_gather)

    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    out = moe.forward_token_parallel(x, num_tokens, input_ids=None)
    assert isinstance(out, torch.Tensor)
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


def test_deepseek_v4_moe_forward_token_parallel_nvfp4_token_deferred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeepseekV4MoE` detects `kNvfp4DynamicToken` (SM120 Humming NVFP4 W4A4),
    packs DynamicGroupToken rows + routing for the gather, and passes
    `QuantizedActivation(..., kNvfp4DynamicToken, scale2=token_scales)` +
    MXFP8 shared input into `forward_unfinalized`."""
    from contextlib import contextmanager

    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    hidden, top_k, num_tokens = 256, 6, 8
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

    def fake_forward_unfinalized(
        hidden_states, input_ids, router_logits=None, shared_experts_input=None
    ):
        recorded["routed_input"] = hidden_states
        recorded["shared_input"] = shared_experts_input
        recorded["router_logits"] = router_logits
        recorded["input_ids"] = input_ids
        return "deferred_output"

    moe = object.__new__(dsv41_model.DeepseekV4MoE)
    moe.gate_outside_runner = True
    moe.routing_front = _FakeFront()
    moe.shared_experts = SimpleNamespace(gate_up_proj=gate_up)
    moe.experts = SimpleNamespace(
        routed_input_quant_key=kNvfp4DynamicToken,
        router=SimpleNamespace(top_k=top_k, select_experts=fake_select_experts),
        routed_experts=SimpleNamespace(
            quant_method=SimpleNamespace(
                moe_quant_config=SimpleNamespace(a1_gscale=None)
            )
        ),
    )
    moe.gate = lambda x: (torch.zeros((x.shape[0], EXPERTS)), None)
    moe.use_native_mega_moe = False
    moe.takes_mxfp8_rows = False
    moe.takes_nvfp4_rows = False
    moe.takes_nvfp4_token_rows = False
    moe._nvfp4_shared_mxfp8 = False
    moe.token_parallel_row_codec = "nvfp4"
    moe.defers_finalize = lambda _n: True  # type: ignore[method-assign]
    moe.forward_unfinalized = fake_forward_unfinalized  # type: ignore[method-assign]

    moe.take_mxfp8_rows()
    assert moe.takes_mxfp8_rows is False
    assert moe.takes_nvfp4_rows is False
    assert moe.takes_nvfp4_token_rows is True
    assert moe._nvfp4_shared_mxfp8 is True
    assert gate_up.prequantized_input is True

    gathered_payload_bytes: list[int] = []

    def fake_sp_all_gather(t: torch.Tensor) -> torch.Tensor:
        gathered_payload_bytes.append(t.numel() * t.element_size())
        return t

    monkeypatch.setattr(dsv41_model, "sp_all_gather", fake_sp_all_gather)

    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    out = moe.forward_token_parallel(x, num_tokens, input_ids=None)
    assert out == "deferred_output"
    assert gathered_payload_bytes == [
        num_tokens * nvfp4_row_gather.row_bytes(hidden, top_k, per_token_scale=True)
    ]

    routed_in = recorded["routed_input"]
    shared_in = recorded["shared_input"]
    assert isinstance(routed_in, QuantizedActivation)
    assert routed_in.quant_key == kNvfp4DynamicToken
    assert routed_in.data.shape == (num_tokens, hidden // 2)
    assert routed_in.scale.shape == (num_tokens, hidden // 16)
    assert routed_in.scale2 is not None
    assert routed_in.scale2.dtype == torch.float32
    assert routed_in.scale2.shape == (num_tokens, 1)
    assert routed_in.orig_shape == torch.Size((num_tokens, hidden))

    assert isinstance(shared_in, QuantizedActivation)
    assert shared_in.quant_key == kMxfp8Dynamic
    assert shared_in.data.shape == (num_tokens, hidden)
    assert shared_in.scale.shape == (num_tokens, hidden // 32)


def test_deferring_humming_experts_prequantized_nvfp4_token_plumbing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeferringHummingExperts` + `FusedMoEKernelModularImpl` accept
    pre-quantized `kNvfp4DynamicToken` (`codes [T, H/2]`, `scales [T, H/16]`
    float8_e4m3fn -> int32, `scale2 [T, 1]` fp32) without re-quantizing w13,
    and reshape GEMM2 output to `[T * top_k, hidden_dim]` (not `hidden_dim/2`)."""
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig,
    )
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
    from vllm.models.deepseek_v41.nvidia.quantization import DeferringHummingExperts
    from vllm.utils import humming as _hm

    hidden_dim, inter_dim, num_experts, top_k, num_tokens = 256, 128, 4, 2, 5
    w13_cfg = SimpleNamespace(
        shape_n=2 * inter_dim,
        pad_shape_n=0,
        shape_k=hidden_dim,
        pad_shape_k=0,
        num_experts=num_experts,
        a_dtype=_hm.dtypes.float4e2m1,
        as_dtype=_hm.dtypes.float8e4m3,
        c_dtype=_hm.dtypes.bfloat16,
        input_quant_mode=_hm.InputQuantizationMode.DynamicGroupToken,
        input_scale_group_size=16,
    )
    w2_cfg = SimpleNamespace(
        shape_n=hidden_dim,
        pad_shape_n=0,
        shape_k=inter_dim,
        pad_shape_k=0,
        num_experts=num_experts,
        a_dtype=_hm.dtypes.float4e2m1,
        as_dtype=_hm.dtypes.float8e4m3,
        c_dtype=_hm.dtypes.bfloat16,
        input_quant_mode=_hm.InputQuantizationMode.DynamicGroupToken,
        input_scale_group_size=16,
    )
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
            tp_size=2,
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
    moe_config.defer_moe_finalize(16)
    assert moe_config.use_deferred_moe_finalize is True

    experts = object.__new__(DeferringHummingExperts)
    experts.moe_config = moe_config
    experts.quant_config = SimpleNamespace(
        w1_scale=None,
        w2_scale=None,
        a2_scale=None,
        is_block_quantized=False,
        quant_dtype="float4e2m1",
        w1_hadamard_block_size=1,
        w2_hadamard_block_size=1,
    )
    experts.humming_configs = {"w13": w13_cfg, "w2": w2_cfg}
    experts.num_experts = num_experts
    experts.global_num_experts = num_experts
    experts.compute_config = {"gemm_type": "indexed"}
    experts.activation_config = ApplyMoEActivationConfig()
    experts.route_index = torch.arange(16 * top_k, dtype=torch.int32)
    experts._init_buffer_layout()

    assert experts.input_quant_key() == kNvfp4DynamicToken
    assert experts.output_hidden_dim(hidden_dim // 2) == hidden_dim

    mk_impl = FusedMoEKernelModularImpl(MoEPrepareAndFinalizeNoDPEPModular(), experts)
    assert mk_impl.input_quant_key() == kNvfp4DynamicToken

    humming_calls: list[dict[str, object]] = []
    w2_process_calls: list[str] = []

    def fake_prepare_kwargs(topk_ids, expert_map, expert_tokens_meta):
        del topk_ids, expert_map, expert_tokens_meta
        return {}, {}, None

    def fake_humming_forward(
        sublayer_name,
        inputs,
        weight,
        input_scale,
        outputs,
        input_scale_2=None,
        **kwargs,
    ):
        del weight, kwargs
        humming_calls.append(
            {
                "sublayer": sublayer_name,
                "inputs": inputs,
                "input_scale": input_scale,
                "input_scale_2": input_scale_2,
                "outputs_shape": tuple(outputs.shape),
            }
        )
        outputs.zero_()
        return outputs

    orig_process_input = experts.process_input

    def wrapped_process_input(sublayer_name, *args, **kwargs):
        if sublayer_name == "w2":
            w2_process_calls.append(sublayer_name)
            return (
                torch.zeros((num_tokens * top_k, inter_dim // 2), dtype=torch.uint8),
                torch.zeros((num_tokens * top_k, inter_dim // 64), dtype=torch.int32),
                torch.ones((num_tokens * top_k, 1), dtype=torch.float32),
            )
        return orig_process_input(sublayer_name, *args, **kwargs)

    monkeypatch.setattr(experts, "prepare_humming_moe_kwargs", fake_prepare_kwargs)
    monkeypatch.setattr(experts, "humming_forward", fake_humming_forward)
    monkeypatch.setattr(experts, "process_input", wrapped_process_input)

    codes = torch.randint(0, 256, (num_tokens, hidden_dim // 2), dtype=torch.uint8)
    scales = torch.ones((num_tokens, hidden_dim // 16), dtype=torch.float8_e4m3fn)
    tok_scales = torch.full((num_tokens, 1), 0.25, dtype=torch.float32)
    packed_q = QuantizedActivation(
        data=codes,
        scale=scales,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, hidden_dim)),
        quant_key=kNvfp4DynamicToken,
        scale2=tok_scales,
    )
    out = mk_impl.apply(
        hidden_states=packed_q,
        w1=torch.zeros((num_experts, 1), dtype=torch.int32),
        w2=torch.zeros((num_experts, 1), dtype=torch.int32),
        topk_weights=torch.full((num_tokens, top_k), 0.5, dtype=torch.float32),
        topk_ids=torch.zeros((num_tokens, top_k), dtype=torch.int32),
        activation=MoEActivation.SILU,
        global_num_experts=num_experts,
        expert_map=None,
        apply_router_weight_on_input=False,
    )
    assert isinstance(out, UnfinalizedMoEOutput)
    assert out.gemm2_permuted.shape == (num_tokens * top_k, hidden_dim)
    assert len(humming_calls) == 2
    w13_call, w2_call = humming_calls
    assert w13_call["sublayer"] == "w13"
    assert isinstance(w13_call["inputs"], torch.Tensor)
    assert w13_call["inputs"].data_ptr() == codes.data_ptr()
    assert torch.equal(w13_call["inputs"], codes)
    assert isinstance(w13_call["input_scale"], torch.Tensor)
    assert w13_call["input_scale"].dtype == torch.int32
    assert w13_call["input_scale"].shape == (num_tokens, hidden_dim // 64)
    assert w13_call["input_scale_2"] is tok_scales
    assert w2_call["sublayer"] == "w2"
    assert w2_call["outputs_shape"] == (num_tokens * top_k, hidden_dim)
    assert w2_process_calls == ["w2"]


@pytest.mark.parametrize("rows", [0, 1, 3, 65])
@pytest.mark.parametrize("top_k", [6, 7])
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("shared_format", ["none", "mxfp8", "bf16"])
def test_unpack_zero_copy_routed_views_and_equivalence(
    rows: int,
    top_k: int,
    per_token: bool,
    shared_format: str,
) -> None:
    """`zero_copy_routed=True` returns 16-byte-stride-aligned views directly
    into `packed` for `codes`/`scales` while producing bit-identical routing,
    per-token scales, and shared-expert reconstructions."""
    g = torch.Generator().manual_seed(400 + rows * 13 + top_k * 5 + int(per_token))
    hidden = 512
    x = (torch.randn(rows, hidden, generator=g) * 1.5).bfloat16()
    a1_gscale = torch.tensor([64.0], dtype=torch.float32)
    weights = torch.rand(rows, top_k, generator=g, dtype=torch.float32)
    ids = torch.randint(0, EXPERTS, (rows, top_k), generator=g, dtype=torch.int32)
    rb = nvfp4_row_gather.row_bytes(hidden, top_k, per_token_scale=per_token)

    if per_token:
        packed = nvfp4_row_gather.pack_token_rows(x, weights, ids)
        c_cp, s_cp, t_cp, w_cp, i_cp, sh_cp = nvfp4_row_gather.unpack_token_rows(
            packed,
            hidden,
            top_k,
            shared_format=shared_format,  # type: ignore[arg-type]
            zero_copy_routed=False,
        )
        c_zc, s_zc, t_zc, w_zc, i_zc, sh_zc = nvfp4_row_gather.unpack_token_rows(
            packed,
            hidden,
            top_k,
            shared_format=shared_format,  # type: ignore[arg-type]
            zero_copy_routed=True,
        )
        assert torch.equal(t_zc, t_cp)
    else:
        packed = nvfp4_row_gather.pack_rows(x, a1_gscale, weights, ids)
        c_cp, s_cp, w_cp, i_cp, sh_cp = nvfp4_row_gather.unpack_rows(
            packed,
            hidden,
            top_k,
            a1_gscale,
            shared_format=shared_format,  # type: ignore[arg-type]
            zero_copy_routed=False,
        )
        c_zc, s_zc, w_zc, i_zc, sh_zc = nvfp4_row_gather.unpack_rows(
            packed,
            hidden,
            top_k,
            a1_gscale,
            shared_format=shared_format,  # type: ignore[arg-type]
            zero_copy_routed=True,
        )

    assert c_cp.is_contiguous() and s_cp.is_contiguous()
    assert c_zc.stride() == (rb, 1) and s_zc.stride() == (rb, 1)
    assert rb % 16 == 0
    if rows > 0:
        assert c_zc.data_ptr() == packed.data_ptr()
        assert s_zc.data_ptr() == packed.data_ptr() + hidden // 2
    if rows > 1:
        assert not c_zc.is_contiguous() and not s_zc.is_contiguous()

    assert torch.equal(c_zc, c_cp)
    assert torch.equal(s_zc.view(torch.uint8), s_cp.view(torch.uint8))
    assert torch.equal(w_zc, w_cp) and torch.equal(i_zc, i_cp)
    if shared_format == "none":
        assert sh_zc is None and sh_cp is None
    elif shared_format == "mxfp8":
        assert isinstance(sh_zc, tuple) and isinstance(sh_cp, tuple)
        assert torch.equal(sh_zc[0].view(torch.uint8), sh_cp[0].view(torch.uint8))
        assert torch.equal(sh_zc[1], sh_cp[1])
    else:
        assert isinstance(sh_zc, torch.Tensor) and isinstance(sh_cp, torch.Tensor)
        assert torch.equal(sh_zc, sh_cp)


@pytest.mark.parametrize("shared_format", ["none", "mxfp8", "bf16"])
@pytest.mark.parametrize("zero_copy_routed", [False, True])
def test_unpack_rows_cuda_launch_contract_and_triton_equivalence(
    shared_format: str,
    zero_copy_routed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_unpack_rows_kernel` launch grid/`WRITE_ROUTED`/`num_warps`
    selection and execute the real Triton kernel via Triton's CPU interpreter
    when available."""
    rows, hidden, top_k = 4, 256, 6
    g = torch.Generator().manual_seed(500 + int(zero_copy_routed))
    x = (torch.randn(rows, hidden, generator=g) * 1.5).bfloat16()
    a1_gscale = torch.tensor([64.0], dtype=torch.float32)
    weights = torch.rand(rows, top_k, generator=g, dtype=torch.float32)
    ids = torch.randint(0, EXPERTS, (rows, top_k), generator=g, dtype=torch.int32)
    packed = nvfp4_row_gather.pack_rows(x, a1_gscale, weights, ids)
    ref_c, ref_s, ref_w, ref_i, ref_sh = nvfp4_row_gather.unpack_rows(
        packed,
        hidden,
        top_k,
        a1_gscale,
        shared_format=shared_format,  # type: ignore[arg-type]
        zero_copy_routed=False,
    )

    # Inspect CUDA dispatch contract by simulating `packed.is_cuda=True`.
    import importlib
    from typing import Any

    launches: list[tuple[tuple[int, ...], dict[str, object]]] = []
    triton_interp: Any = None
    triton_lang: Any = None
    try:
        triton_lang = importlib.import_module("triton.language")
        triton_interp = importlib.import_module("triton.runtime.interpreter")
    except ImportError:
        pass

    raw_fn = getattr(
        nvfp4_row_gather._unpack_rows_kernel,
        "fn",
        nvfp4_row_gather._unpack_rows_kernel,
    )
    # The Triton helpers the kernel calls, by the namespace it calls them in.
    helpers = (
        (nvfp4_row_gather, ("_e2m1_inline", "mxfp8_scale", "mxfp8_encode")),
        (token_rows, ("load_routing",)),
    )
    # `SHARED_MODE=1` (mxfp8) calls `tl.max`, which only executes in CPU
    # interpreter mode when `TRITON_INTERPRET=1` was set before importing triton.
    can_interpret = (
        triton_interp is not None
        and triton_lang is not None
        and (
            shared_format != "mxfp8"
            or isinstance(triton_lang.max, triton_interp.InterpretedFunction)
        )
    )
    interp_kernel = triton_interp.InterpretedFunction(raw_fn) if can_interpret else None
    if can_interpret:
        monkeypatch.setattr(nvfp4_row_gather, "tl", triton_lang)
        for namespace, names in helpers:
            for name in names:
                helper = getattr(namespace, name)
                raw_helper = getattr(helper, "fn", helper)
                monkeypatch.setattr(
                    namespace, name, triton_interp.InterpretedFunction(raw_helper)
                )

    class _ProxyUnpackKernel:
        def __getitem__(self, grid: tuple[int, ...]):
            def _call(*args: object, **kwargs: object) -> None:
                launches.append((grid, dict(kwargs)))
                if interp_kernel is not None:
                    interp_kwargs = {
                        k: v for k, v in kwargs.items() if k != "num_warps"
                    }
                    interp_kernel[grid](*args, **interp_kwargs)

            return _call

    monkeypatch.setattr(nvfp4_row_gather, "_unpack_rows_kernel", _ProxyUnpackKernel())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    c, s, w, i, sh = nvfp4_row_gather.unpack_rows(
        packed,
        hidden,
        top_k,
        a1_gscale,
        shared_format=shared_format,  # type: ignore[arg-type]
        zero_copy_routed=zero_copy_routed,
    )

    assert len(launches) == 1
    grid, kw = launches[0]
    routing_only = zero_copy_routed and shared_format == "none"
    expected_blocks = 1 if routing_only else 1  # hidden=256 -> 8 groups <= 32
    assert grid == (rows, expected_blocks)
    assert kw["WRITE_ROUTED"] is (not zero_copy_routed)
    assert kw["num_warps"] == (1 if routing_only else 4)
    assert kw["SHARED_MODE"] == {"none": 0, "mxfp8": 1, "bf16": 2}[shared_format]
    if zero_copy_routed:
        assert c.data_ptr() == packed.data_ptr()
        assert s.data_ptr() == packed.data_ptr() + hidden // 2

    if interp_kernel is not None:
        assert torch.equal(c, ref_c)
        assert torch.equal(s.view(torch.uint8), ref_s.view(torch.uint8))
        assert torch.equal(w, ref_w)
        assert torch.equal(i, ref_i)
        if shared_format == "bf16":
            assert isinstance(sh, torch.Tensor) and isinstance(ref_sh, torch.Tensor)
            assert torch.equal(sh, ref_sh)
        elif shared_format == "mxfp8":
            assert isinstance(sh, tuple) and isinstance(ref_sh, tuple)
            assert torch.equal(sh[1], ref_sh[1])


@pytest.mark.parametrize(
    ("uses_scatter", "expect_zero_copy"),
    [(True, True), (False, False)],
)
def test_deepseek_v4_moe_forward_token_parallel_nvfp4_zero_copy_toggle(
    uses_scatter: bool,
    expect_zero_copy: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`DeepseekV4MoE.forward_token_parallel` requests zero-copy strided
    `codes`/`scales` when the routed SM12x experts scatter inputs (`gather=False`)
    and contiguous tensors in the decode gather regime (`gather=True`)."""
    from contextlib import contextmanager

    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    hidden, top_k, num_tokens = 256, 6, 8
    a1_gscale = torch.tensor([32.0], dtype=torch.float32)
    rb = nvfp4_row_gather.row_bytes(hidden, top_k)

    gate_up = SimpleNamespace(
        quant_method=SimpleNamespace(kernel=object.__new__(B12xMxfp8LinearKernel)),
        prequantized_input=False,
    )
    recorded: dict[str, object] = {}

    class _FakeFront:
        def takes_given(self, experts) -> bool:
            del experts
            return True

        @contextmanager
        def given(self, topk_weights, topk_ids):
            del topk_weights, topk_ids
            yield

    def fake_select_experts(*, hidden_states, **_kw):
        n = hidden_states.shape[0]
        return (
            torch.full((n, top_k), 1.0 / top_k, dtype=torch.float32),
            torch.zeros((n, top_k), dtype=torch.int32),
        )

    class _CallableExperts:
        routed_input_quant_key = kNvfp4Dynamic
        router = SimpleNamespace(top_k=top_k, select_experts=fake_select_experts)
        routed_experts = SimpleNamespace(
            quant_method=SimpleNamespace(
                moe_quant_config=SimpleNamespace(a1_gscale=a1_gscale),
                moe_kernel=SimpleNamespace(
                    fused_experts=SimpleNamespace(
                        uses_scatter_input=lambda _m: uses_scatter
                    )
                ),
            )
        )

        def __call__(self, *, hidden_states, **_kw):
            recorded["routed_input"] = hidden_states
            return torch.zeros((num_tokens, hidden), dtype=torch.bfloat16)

    moe = object.__new__(dsv41_model.DeepseekV4MoE)
    moe.gate_outside_runner = True
    moe.routing_front = _FakeFront()
    moe.shared_experts = SimpleNamespace(gate_up_proj=gate_up)
    moe.experts = _CallableExperts()
    moe.gate = lambda x: (torch.zeros((x.shape[0], EXPERTS)), None)
    moe.use_native_mega_moe = False
    moe.takes_mxfp8_rows = False
    moe.takes_nvfp4_rows = False
    moe.takes_nvfp4_token_rows = False
    moe._nvfp4_shared_mxfp8 = False
    moe.token_parallel_row_codec = "nvfp4"
    moe.defers_finalize = lambda _n: False  # type: ignore[method-assign]
    moe.take_mxfp8_rows()

    gathered_holder: list[torch.Tensor] = []

    def fake_sp_all_gather(t: torch.Tensor) -> torch.Tensor:
        gathered_holder.append(t)
        return t

    monkeypatch.setattr(dsv41_model, "sp_all_gather", fake_sp_all_gather)

    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
    moe.forward_token_parallel(x, num_tokens, input_ids=None)

    routed_in = recorded["routed_input"]
    assert isinstance(routed_in, QuantizedActivation)
    gathered = gathered_holder[0]
    if expect_zero_copy:
        assert routed_in.data.data_ptr() == gathered.data_ptr()
        assert routed_in.scale.data_ptr() == gathered.data_ptr() + hidden // 2
        assert routed_in.data.stride() == (rb, 1)
        assert routed_in.scale.stride() == (rb, 1)
    else:
        assert routed_in.data.is_contiguous()
        assert routed_in.scale.is_contiguous()
        assert routed_in.data.data_ptr() != gathered.data_ptr()


@pytest.mark.parametrize("codec", ["nvfp4", "bf16"])
def test_token_parallel_row_codec_ignores_batch_and_transport(
    codec: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The experts' inputs follow `token_parallel_row_codec` alone. Batch size,
    DBO, the DMA-ring floor and its calibrated curve choose only the transport,
    so a token reaches the routed and shared experts with the same values in
    every batch."""
    from contextlib import contextmanager

    from vllm.config.kernel import KernelConfig
    from vllm.distributed import parallel_state
    from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
    from vllm.distributed.device_communicators.pcie_ipc_envelope import StrategyCurve
    from vllm.distributed.device_communicators.pcie_transport import (
        PcieCollectiveRouter,
        TransportContext,
    )
    from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model
    from vllm.v1.worker import ubatching

    # The default is the codec that carried most production prefill tokens.
    assert KernelConfig().token_parallel_row_codec == "nvfp4"
    world, hidden, top_k = 4, 256, 6
    a1_gscale = torch.tensor([32.0], dtype=torch.float32)
    recorded: dict[str, object] = {}

    class _FakeFront:
        def takes_given(self, experts) -> bool:
            return True

        @contextmanager
        def given(self, topk_weights, topk_ids):
            yield

    def fake_select_experts(*, hidden_states, **_kw):
        n = hidden_states.shape[0]
        return (
            torch.full((n, top_k), 1.0 / top_k, dtype=torch.float32),
            torch.arange(top_k, dtype=torch.int32).repeat(n, 1),
        )

    class _CallableExperts:
        routed_input_quant_key = kNvfp4Dynamic
        router = SimpleNamespace(top_k=top_k, select_experts=fake_select_experts)
        routed_experts = SimpleNamespace(
            quant_method=SimpleNamespace(
                moe_quant_config=SimpleNamespace(a1_gscale=a1_gscale)
            )
        )

        def __call__(self, *, hidden_states, shared_experts_input, **_kw):
            recorded["routed"] = hidden_states
            recorded["shared"] = shared_experts_input

    gate_up = SimpleNamespace(
        quant_method=SimpleNamespace(kernel=object.__new__(B12xMxfp8LinearKernel)),
        prequantized_input=False,
    )
    moe = object.__new__(dsv41_model.DeepseekV4MoE)
    torch.nn.Module.__init__(moe)
    moe.gate_outside_runner = True
    moe.routing_front = _FakeFront()
    moe.shared_experts = SimpleNamespace(gate_up_proj=gate_up)
    moe.experts = _CallableExperts()
    moe.gate = lambda x: (torch.zeros((x.shape[0], EXPERTS)), None)
    moe.use_native_mega_moe = False
    moe.token_parallel_row_codec = codec
    moe.defers_finalize = lambda _n: False  # type: ignore[method-assign]

    def forward(x, ids, meta=None):
        # The BF16 gather hands every row to the layer itself.
        recorded.update(routed=x, shared=None)

    moe.forward = forward  # type: ignore[method-assign]
    moe.take_mxfp8_rows()
    assert moe.takes_nvfp4_rows is (codec == "nvfp4")
    assert gate_up.prequantized_input is (codec == "nvfp4")

    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = False
    ring.world_size = world
    ring.device = torch.device("cpu")
    ring.all_reduce_min_bytes = 0
    ring.max_numel = (256 << 20) // 2
    router = PcieCollectiveRouter(world, ring)
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(
            world_size=world, device_communicator=SimpleNamespace(pcie=router)
        ),
    )
    monkeypatch.setattr(dsv41_model.envs, "VLLM_MOE_SKIP_PADDING", False)
    row_bytes: set[int] = set()
    on_ring: set[bool] = set()

    def fake_sp_all_gather(t: torch.Tensor) -> torch.Tensor:
        row_bytes.add(t.shape[1] * t.element_size())
        on_ring.add(router.can_dma_gather(t, TransportContext.current()))
        return t.repeat(world, 1)

    monkeypatch.setattr(dsv41_model, "sp_all_gather", fake_sp_all_gather)

    # Ring floors and curves around the 6-384 KiB NVFP4 and 16 KiB-1 MiB BF16
    # gathers below, including an NCCL dip like the calibrated Pro 6000 curve.
    rings = [
        (16 << 10, None),
        (16 << 10, [(16 << 10, "dma_ring"), (40 << 10, "nccl"), (64 << 10, "nccl")]),
        (4 << 20, None),
    ]
    x = torch.randn((512, hidden), dtype=torch.bfloat16)
    first_token: list[tuple[torch.Tensor, ...]] = []
    for (min_bytes, curve), dbo, rows in itertools.product(
        rings, (False, True), (8, 64, 512)
    ):
        ring.sharded_min_bytes = min_bytes
        ring.curves = (
            {} if curve is None else {"all_gather": StrategyCurve.from_items(curve)}
        )
        monkeypatch.setattr(ubatching, "dbo_enabled", lambda _s=None, d=dbo: d)
        moe.forward_token_parallel(x[:rows], world * rows, input_ids=None)

        routed, shared = recorded["routed"], recorded["shared"]
        if codec == "nvfp4":
            assert isinstance(routed, QuantizedActivation)
            assert routed.quant_key == kNvfp4Dynamic
            assert isinstance(shared, QuantizedActivation)
            assert shared.quant_key == kMxfp8Dynamic
            first_token.append(
                (routed.data[0], routed.scale[0], shared.data[0], shared.scale[0])
            )
        else:
            assert isinstance(routed, torch.Tensor)
            assert routed.dtype == torch.bfloat16 and shared is None
            first_token.append((routed[0],))

    expected_row_bytes = (
        nvfp4_row_gather.row_bytes(hidden, top_k) if codec == "nvfp4" else 2 * hidden
    )
    assert row_bytes == {expected_row_bytes}
    # Both transports carried the gather, and the token's inputs never changed.
    assert on_ring == {False, True}
    for values in first_token[1:]:
        for got, want in zip(values, first_token[0], strict=True):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
