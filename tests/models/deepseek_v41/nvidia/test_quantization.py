# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 quantization choices per NVIDIA GPU: the activation and the
padding of the MXFP4 routed experts and the kernel of the MXFP8 linear
layers."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v41.nvidia import quantization


def _platform(capability):
    return SimpleNamespace(
        is_device_capability=lambda c: c == capability,
        is_device_capability_family=lambda f: f == capability // 10 * 10,
    )


@pytest.mark.parametrize(
    ("capability", "backend", "per_quant", "expected", "tp_size"),
    [
        (80, "auto", None, True, 8),
        (90, "auto", None, True, 8),
        (89, "auto", None, False, 8),
        (100, "auto", None, False, 8),
        # An explicit MXFP8 backend keeps vLLM's choice on SM90 ...
        (90, "marlin", None, False, 8),
        (90, "auto", {"mxfp8": "humming"}, False, 8),
        (90, "auto", {"nvfp4_w4a16": "humming"}, True, 8),
        # ... but not on SM80, whose attention reads the BF16 wo_a weight.
        (80, "marlin", None, True, 8),
        # At TP1 on SM90 every rank holds whole dense layers, and the two extra
        # copies cost 12.4 GiB per GPU; TP2 and up keep BF16 and the GEMV.
        (90, "auto", None, False, 1),
        (90, "auto", None, True, 2),
        (90, "auto", None, True, 16),
        (80, "auto", None, True, 1),
        (100, "auto", None, False, 1),
    ],
)
def test_mxfp8_linear_as_bf16(
    monkeypatch, capability, backend, per_quant, expected, tp_size
):
    monkeypatch.setattr(quantization, "current_platform", _platform(capability))
    monkeypatch.setattr(
        quantization, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    kernel_config = SimpleNamespace(
        linear_backend=backend, linear_backend_per_quant=per_quant
    )
    monkeypatch.setattr(
        quantization,
        "get_current_vllm_config",
        lambda: SimpleNamespace(kernel_config=kernel_config),
    )
    assert quantization.mxfp8_linear_as_bf16() == expected


def test_mxfp8_linear_method_is_stock_at_sm90_tp1(monkeypatch):
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

    monkeypatch.setattr(quantization, "current_platform", _platform(90))
    monkeypatch.setattr(quantization, "get_tensor_model_parallel_world_size", lambda: 1)
    kernel_config = SimpleNamespace(
        linear_backend="auto", linear_backend_per_quant=None
    )
    monkeypatch.setattr(
        quantization,
        "get_current_vllm_config",
        lambda: SimpleNamespace(kernel_config=kernel_config),
    )
    assert quantization.mxfp8_linear_method_cls() is ModelOptLinearMethod


def test_bf16_mxfp8_linear_method_takes_emulation(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.layers.quantization import modelopt

    def create_weights(self, layer, *args, **kwargs):
        layer.weight = SimpleNamespace(shape=(1024, 4096))
        self.kernel = "platform kernel"

    monkeypatch.setattr(modelopt.ModelOptLinearMethod, "create_weights", create_weights)
    method_cls = quantization.bf16_mxfp8_linear_method_cls()
    assert issubclass(method_cls, modelopt.ModelOptLinearMethod)
    method = method_cls.__new__(method_cls)
    method.fmt = modelopt.FormatScheme()
    method.create_weights(SimpleNamespace())  # type: ignore[call-arg]
    assert isinstance(method.kernel, EmulationMxfp8LinearKernel)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        (80, quantization.MarlinMxfp4MoEMethod),
        (90, quantization.MarlinMxfp4MoEMethod),
        (100, Mxfp4MoEMethod),
        (120, quantization.HummingMxfp4MoEMethod),
    ],
)
def test_mxfp4_moe_method(monkeypatch, capability, expected):
    monkeypatch.setattr(quantization, "current_platform", _platform(capability))
    created = {}

    def init(self, moe, activation_key=None):
        created["activation_key"] = activation_key
        self.mxfp4_backend = Mxfp4MoeBackend.MARLIN
        self.experts_cls = None

    monkeypatch.setattr(Mxfp4MoEMethod, "__init__", init)
    moe = SimpleNamespace(
        hidden_dim=4096, intermediate_size_per_partition=288, moe_backend="auto"
    )
    method = quantization.mxfp4_moe_method(moe)
    assert type(method) is expected
    assert created["activation_key"] == kMxfp8Dynamic


@pytest.mark.parametrize(
    ("backend", "intermediate", "stock", "sm80"),
    [
        # Marlin, TP8: the 288 columns per rank pad to 320, not 384.
        (Mxfp4MoeBackend.MARLIN, 288, 384, 320),
        # Marlin, TP2: 1152 is a multiple of both.
        (Mxfp4MoeBackend.MARLIN, 1152, 1152, 1152),
        # Other backends keep their padding.
        (Mxfp4MoeBackend.BATCHED_MARLIN, 288, 384, 384),
        (Mxfp4MoeBackend.TRITON, 288, None, None),
    ],
)
def test_marlin_intermediate_padding(backend, intermediate, stock, sm80):
    def sizes(cls: type[Mxfp4MoEMethod]) -> tuple[int, int]:
        method = object.__new__(cls)
        method.mxfp4_backend = backend
        method.moe = SimpleNamespace(activation=None)
        parallel = FusedMoEParallelConfig.make_no_parallel()
        return method.maybe_roundup_sizes(5120, intermediate, torch.bfloat16, parallel)

    want = sizes(Mxfp4MoEMethod)
    got = sizes(quantization.MarlinMxfp4MoEMethod)
    assert got[0] == want[0]  # the hidden size keeps the stock padding
    if stock is not None:
        assert want[1] == stock
    assert got[1] == (want[1] if sm80 is None else sm80)


needs_sm80 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="needs an SM80-or-newer CUDA GPU",
)


def _mxfp8_layer(n: int, k: int, seed: int) -> torch.nn.Module:
    """A linear layer as the MXFP8 loader leaves it: E4M3 weights and UE8M0
    scales of 32 x 32 blocks, expanded to one row of scales per weight row."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 256, (n, k), dtype=torch.uint8, device="cuda", generator=g)
    codes[(codes & 0x7F) == 0x7F] -= 1  # no NaN codes
    blocks = torch.randint(
        112, 131, (n // 32, k // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        codes.view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        blocks.repeat_interleave(32, 0), requires_grad=False
    )
    return layer


def _linear_kernel(monkeypatch, layer: torch.nn.Module, bmm_batch_size=None):
    """The kernel the BF16 MXFP8 linear method gives a layer."""
    from vllm.model_executor.layers.quantization import modelopt

    def create_weights(self, layer, *args, **kwargs):
        self.kernel = "platform kernel"

    monkeypatch.setattr(modelopt.ModelOptLinearMethod, "create_weights", create_weights)
    method_cls = quantization.bf16_mxfp8_linear_method_cls()
    method = method_cls.__new__(method_cls)
    method.fmt = modelopt.FormatScheme()
    layer.bmm_batch_size = bmm_batch_size
    method.create_weights(layer)  # type: ignore[call-arg]
    return method.kernel


@needs_sm80
# cuBLAS reduces split-K partial sums in FP32, as the bound below assumes.
@pytest.mark.usefixtures("fp32_cublas_reduction")
@pytest.mark.parametrize("rows", [6, 24, 25, 64])
def test_gemv_linear_dispatch(monkeypatch, rows):
    """Decode steps of up to GEMV_MAX_ROWS rows take the GEMV on the packed
    FP8 copy, larger ones cuBLAS on the BF16 copy; both compute the product
    of the load-time dequantized weights."""
    from vllm.model_executor.kernels.linear.cute_dsl import fp8_gemv

    n, k = 576, 1024
    layer = _mxfp8_layer(n, k, seed=rows)
    kernel = _linear_kernel(monkeypatch, layer)
    kernel.process_weights_after_loading(layer)
    assert layer.weight.dtype == torch.bfloat16
    x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
    got = kernel.apply_weights(layer, x)
    if rows <= quantization.GEMV_MAX_ROWS:
        copy = layer.decode_gemv
        assert torch.equal(got, fp8_gemv.fp8_gemv(x, copy.blocks, copy.scales))
    else:
        assert torch.equal(got, torch.nn.functional.linear(x, layer.weight))
    want = x.double() @ layer.weight.double().t()
    magnitude = x.double().abs() @ layer.weight.double().abs().t()
    bound = want.abs() * 2.0**-7 + magnitude * 2.0**-12
    assert ((got.double() - want).abs() <= bound).all()


@needs_sm80
def test_gemv_linear_skips_bmm(monkeypatch):
    """A batched layer (wo_a) gets no packed copy and stays on cuBLAS; its
    2-D weight here only stands in for the real [B, N, K] one."""
    n, k = 576, 1024
    layer = _mxfp8_layer(n, k, seed=1)
    kernel = _linear_kernel(monkeypatch, layer, bmm_batch_size=2)
    kernel.process_weights_after_loading(layer)
    assert not hasattr(layer, "decode_gemv")
    x = torch.randn(6, k, dtype=torch.bfloat16, device="cuda")
    got = kernel.apply_weights(layer, x)
    assert torch.equal(got, torch.nn.functional.linear(x, layer.weight))


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        (90, quantization.DeferringMarlinExperts),
        (80, quantization.DeferringMarlinExperts),
        (100, None),
    ],
)
def test_marlin_experts_can_defer(monkeypatch, capability, expected):
    """On SM80 and SM90 the Marlin experts are the ones that can leave the
    top-k reduction to the boundaries' all-reduce; elsewhere vLLM's stay."""
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        MarlinExperts,
    )

    monkeypatch.setattr(quantization, "current_platform", _platform(capability))

    def init(self, moe, activation_key=None):
        self.mxfp4_backend = Mxfp4MoeBackend.MARLIN
        self.experts_cls = MarlinExperts

    monkeypatch.setattr(Mxfp4MoEMethod, "__init__", init)
    method = quantization.MarlinMxfp4MoEMethod(SimpleNamespace(moe_backend="auto"))
    assert method.experts_cls is (expected or MarlinExperts)


@needs_sm80
@pytest.mark.parametrize("rows", [6, 49])
def test_deferring_marlin_experts(rows):
    """On Marlin itself: a call the layer defers hands over GEMM2's rows
    unweighted, one per route, bitwise the rows Marlin's post-GEMM2 hook
    gets, with the identity row index; their weighted sum is Marlin's
    finalized output within BF16 rounding. A larger call finalizes as Marlin
    does."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
        MarlinExperts,
    )
    from vllm.model_executor.layers.fused_moe.moe_output import (
        UnfinalizedMoEOutput,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        rand_marlin_weight_mxfp4_like,
    )

    torch.manual_seed(0)
    num_experts, top_k, hidden, intermediate = 16, 6, 512, 256

    def mxfp4_experts(n, k):
        packed = [
            rand_marlin_weight_mxfp4_like(
                torch.randn(n, k, device="cuda", dtype=torch.bfloat16), 32
            )
            for _ in range(num_experts)
        ]
        return (
            torch.stack([qweight for _, qweight, _ in packed]).contiguous(),
            torch.stack([scales for _, _, scales in packed]),
        )

    w1, w1_scale = mxfp4_experts(2 * intermediate, hidden)
    w2, w2_scale = mxfp4_experts(hidden, intermediate)
    moe_config = SimpleNamespace(
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        qat_activation_key=None,
        use_deferred_moe_finalize=True,
        defer_moe_finalize_max_num_tokens=48,
        experts_per_token=top_k,
        should_defer_moe_finalize=lambda n: 0 < n <= 48,
    )
    quant_config = mxfp4_w4a16_moe_quant_config(w1_scale, w2_scale)
    experts = quantization.DeferringMarlinExperts(moe_config, quant_config)
    experts.process_weights_after_loading(torch.nn.Module())
    # A weight reload builds new experts; graphs keep reading the same index.
    rebuilt = quantization.DeferringMarlinExperts(moe_config, quant_config)
    rebuilt.process_weights_after_loading(torch.nn.Module())
    assert rebuilt.route_index is experts.route_index
    marlin = MarlinExperts(moe_config, quant_config)

    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) / 4
    topk_weights = torch.rand(rows, top_k, device="cuda")
    topk_ids = torch.stack(
        [torch.randperm(num_experts, device="cuda")[:top_k] for _ in range(rows)]
    ).to(torch.int32)

    def run(kernel):
        output = torch.zeros(rows, hidden, device="cuda", dtype=torch.bfloat16)
        args = (topk_weights, topk_ids, MoEActivation.SILU, num_experts, None)
        got = kernel.apply(output, x, w1, w2, *args, *[None] * 5, False)
        return got, output

    finalized = run(marlin)[1]
    got, output = run(experts)
    if rows > 48:
        assert got is None
        torch.testing.assert_close(output, finalized, atol=0, rtol=0)
        return
    hooked: list[UnfinalizedMoEOutput] = []
    marlin.post_gemm2_hook = lambda unfinalized, _: hooked.append(unfinalized)
    run(marlin)
    assert isinstance(got, UnfinalizedMoEOutput) and got.route_major
    assert torch.equal(got.gemm2_permuted, hooked[0].gemm2_permuted)
    assert torch.equal(
        got.expanded_idx_to_permuted_idx, hooked[0].expanded_idx_to_permuted_idx
    )
    assert got.expert_weights is topk_weights
    summed = (
        got.gemm2_permuted.view(rows, top_k, hidden).float()
        * topk_weights.unsqueeze(-1)
    ).sum(1)
    torch.testing.assert_close(summed.bfloat16(), finalized, atol=2e-2, rtol=2e-2)


def test_deferring_marlin_experts_refuse_unsupported():
    """A call the layer defers fails loudly where the deferred path does not
    apply, instead of finalizing behind the layer's back."""
    experts = object.__new__(quantization.DeferringMarlinExperts)
    experts.moe_config = SimpleNamespace(should_defer_moe_finalize=lambda n: True)
    experts._lora_context = object()
    with pytest.raises(NotImplementedError):
        experts.apply(None, torch.empty(1, 8), *[None] * 12, False)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("capability", "selected_cls", "expected_method_cls", "expected_experts_cls"),
    [
        (
            120,
            quantization.HummingIndexedExperts,
            quantization.HummingModelOptNvFp4MoEMethod,
            quantization.DeferringHummingExperts,
        ),
        (
            120,
            object,
            quantization.HummingModelOptNvFp4MoEMethod,
            object,
        ),
        (
            100,
            quantization.HummingIndexedExperts,
            quantization.ModelOptNvFp4FusedMoE,
            quantization.HummingIndexedExperts,
        ),
    ],
)
def test_nvfp4_moe_method_upgrades_humming_to_deferring_on_sm120(
    monkeypatch,
    capability,
    selected_cls,
    expected_method_cls,
    expected_experts_cls,
):
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
    )

    monkeypatch.setattr(quantization, "current_platform", _platform(capability))

    def fake_init(self, quant_config, moe_config, scale_encoding=None):
        del quant_config, moe_config, scale_encoding
        self.nvfp4_backend = NvFp4MoeBackend.HUMMING
        self.experts_cls = selected_cls

    monkeypatch.setattr(ModelOptNvFp4FusedMoE, "__init__", fake_init)
    method = quantization.nvfp4_moe_method(
        quant_config=SimpleNamespace(),  # type: ignore[arg-type]
        moe=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert type(method) is expected_method_cls
    assert "ModelOpt" in type(method).__name__
    assert method.experts_cls is expected_experts_cls


def test_modelopt_nvfp4_moe_allows_per_token_humming_on_sm120(monkeypatch):
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4DynamicToken,
    )

    cfg = modelopt.ModelOptNvFp4Config(
        quant_method="NVFP4",
        quantization_args=QuantizationConfigArgs(
            moe={"activation": kNvfp4DynamicToken}
        ),
    )
    monkeypatch.setattr(
        modelopt,
        "select_nvfp4_moe_backend",
        lambda **kwargs: (NvFp4MoeBackend.HUMMING, object),
    )
    monkeypatch.setattr(modelopt, "current_platform", _platform(120))
    method = modelopt.ModelOptNvFp4FusedMoE(cfg, SimpleNamespace())  # type: ignore[arg-type]
    assert method.per_token_activation is True
    assert method.nvfp4_backend == NvFp4MoeBackend.HUMMING

    monkeypatch.setattr(modelopt, "current_platform", _platform(100))
    with pytest.raises(ValueError, match="requires the FlashInfer TRTLLM"):
        modelopt.ModelOptNvFp4FusedMoE(cfg, SimpleNamespace())  # type: ignore[arg-type]


def test_is_mxfp4_backend_supported_and_strict_map():
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        is_mxfp4_backend_supported,
        map_mxfp4_backend,
    )

    assert is_mxfp4_backend_supported("humming") is True
    assert is_mxfp4_backend_supported("b12x") is True
    assert is_mxfp4_backend_supported("flashinfer_cutedsl") is False
    with pytest.raises(ValueError, match="is not supported for MXFP4 MoE"):
        map_mxfp4_backend("flashinfer_cutedsl")


def test_deepseek_v4_mixed_nvfp4_mxfp4_fallback_preserves_moe_config_identity(
    monkeypatch,
):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.models.deepseek_v41 import quant_config as qcfg_mod

    nvfp4_calls: list[tuple[object, str]] = []
    mxfp4_calls: list[tuple[object, str]] = []

    def fake_nvfp4(_cfg, moe):
        nvfp4_calls.append((moe, moe.moe_backend))
        return SimpleNamespace(moe=moe)

    def fake_mxfp4(moe):
        mxfp4_calls.append((moe, moe.moe_backend))
        return SimpleNamespace(moe=moe)

    monkeypatch.setattr(qcfg_mod, "_nvfp4_moe_method", fake_nvfp4)
    monkeypatch.setattr(qcfg_mod, "_mxfp4_moe_method", fake_mxfp4)

    class _FakeRoutedExperts(RoutedExperts):
        def __init__(self, moe_backend: str):
            torch.nn.Module.__init__(self)
            self.moe_config = SimpleNamespace(moe_backend=moe_backend)

    # Mixed NVFP4 backbone + MXFP4 MTP draft checkpoint.
    mixed = object.__new__(qcfg_mod.DeepseekV4FP8Config)
    mixed.ignored_layers = []
    mixed.packed_modules_mapping = {}
    mixed.ignored_layers_match_mode = "exact"
    mixed.weight_block_size = [32, 32]
    mixed._resolved_expert_dtype = "fp4"
    mixed._resolved_moe_quant_algo = "NVFP4"
    mixed._modelopt_ignore = ("mtp.*",)
    mixed._nvfp4_config = SimpleNamespace()

    # `_is_nvfp4_expert_layer` reads `num_hidden_layers` to map
    # `layers.{N+k}` -> `mtp.{k}`.
    monkeypatch.setattr(
        qcfg_mod,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_hidden_layers=40)
            )
        ),
    )

    main_layer = _FakeRoutedExperts("flashinfer_cutedsl")
    mixed.get_quant_method(main_layer, "model.layers.0.ffn.experts")
    assert nvfp4_calls == [(main_layer.moe_config, "flashinfer_cutedsl")]

    draft_layer = _FakeRoutedExperts("flashinfer_cutedsl")
    draft_moe_before = draft_layer.moe_config
    res = mixed.get_quant_method(draft_layer, "model.layers.40.ffn.experts")
    assert mxfp4_calls == [(draft_moe_before, "auto")]
    assert res.moe is draft_moe_before
    assert draft_layer.moe_config.moe_backend == "auto"

    # Pure MXFP4 checkpoint must NOT rewrite unsupported backends.
    pure_mxfp4 = object.__new__(qcfg_mod.DeepseekV4FP8Config)
    pure_mxfp4.ignored_layers = []
    pure_mxfp4.packed_modules_mapping = {}
    pure_mxfp4.ignored_layers_match_mode = "exact"
    pure_mxfp4.weight_block_size = [32, 32]
    pure_mxfp4._resolved_expert_dtype = "fp4"
    pure_mxfp4._resolved_moe_quant_algo = ""
    pure_mxfp4._modelopt_ignore = ()

    mxfp4_calls.clear()
    pure_layer = _FakeRoutedExperts("flashinfer_cutedsl")
    pure_mxfp4.get_quant_method(pure_layer, "model.layers.0.ffn.experts")
    assert mxfp4_calls == [(pure_layer.moe_config, "flashinfer_cutedsl")]


def test_humming_mxfp4_moe_method_prefers_humming_under_auto_on_sm120(monkeypatch):
    from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as mxfp4_oracle
    from vllm.model_executor.layers.quantization import mxfp4 as mxfp4_mod
    from vllm.utils import import_utils

    seen_backends: list[tuple[str, object]] = []

    def fake_select(moe, activation_key=None):
        seen_backends.append((moe.moe_backend, activation_key))
        if moe.moe_backend == "humming":
            return Mxfp4MoeBackend.HUMMING, quantization.HummingIndexedExperts
        return Mxfp4MoeBackend.DEEPGEMM_MXFP4, object

    monkeypatch.setattr(
        mxfp4_oracle, "select_deepseek_v4_mxfp4_moe_backend", fake_select
    )
    monkeypatch.setattr(mxfp4_mod, "select_deepseek_v4_mxfp4_moe_backend", fake_select)
    monkeypatch.setattr(mxfp4_mod, "_use_k3_situ_aiter", lambda _moe: False)
    monkeypatch.setattr(mxfp4_mod, "is_requantization_source", lambda: False)
    monkeypatch.setattr(import_utils, "has_humming", lambda: True)

    # Under moe_backend="auto", Humming is probed first with activation_key and
    # upgraded to DeferringHummingExperts when HummingIndexedExperts is picked.
    auto_moe = SimpleNamespace(moe_backend="auto", max_capture_size=None)
    method = quantization.HummingMxfp4MoEMethod(auto_moe, activation_key=kMxfp8Dynamic)  # type: ignore[arg-type]
    assert seen_backends == [("humming", kMxfp8Dynamic)]
    assert auto_moe.moe_backend == "auto"
    assert method.moe is auto_moe
    assert method.mxfp4_backend == Mxfp4MoeBackend.HUMMING
    assert method.experts_cls is quantization.DeferringHummingExperts

    # Explicit non-auto backend skips the Humming probe.
    seen_backends.clear()
    explicit_moe = SimpleNamespace(moe_backend="deep_gemm", max_capture_size=None)
    method2 = quantization.HummingMxfp4MoEMethod(
        explicit_moe,  # type: ignore[arg-type]
        activation_key=kMxfp8Dynamic,
    )
    assert seen_backends == [("deep_gemm", kMxfp8Dynamic)]
    assert method2.mxfp4_backend == Mxfp4MoeBackend.DEEPGEMM_MXFP4

    # When Humming probe rejects the config, fall through cleanly to auto selection.
    seen_backends.clear()

    def rejecting_select(moe, activation_key=None):
        seen_backends.append((moe.moe_backend, activation_key))
        if moe.moe_backend == "humming":
            raise ValueError("humming unsupported")
        return Mxfp4MoeBackend.MARLIN, object

    monkeypatch.setattr(
        mxfp4_oracle, "select_deepseek_v4_mxfp4_moe_backend", rejecting_select
    )
    monkeypatch.setattr(
        mxfp4_mod, "select_deepseek_v4_mxfp4_moe_backend", rejecting_select
    )
    fallback_moe = SimpleNamespace(moe_backend="auto", max_capture_size=None)
    method3 = quantization.HummingMxfp4MoEMethod(
        fallback_moe,  # type: ignore[arg-type]
        activation_key=kMxfp8Dynamic,
    )
    assert seen_backends == [("humming", kMxfp8Dynamic), ("auto", kMxfp8Dynamic)]
    assert method3.mxfp4_backend == Mxfp4MoeBackend.MARLIN


@pytest.mark.parametrize(
    ("spec_moe_backend", "draft_moe_quant_algo", "expected_draft_backend"),
    [
        (None, "", "auto"),
        ("flashinfer_cutedsl", "", "flashinfer_cutedsl"),
        (None, "NVFP4", "flashinfer_cutedsl"),
    ],
)
def test_dspark_mxfp4_draft_falls_back_from_nvfp4_only_target_moe_backend(
    monkeypatch,
    spec_moe_backend,
    draft_moe_quant_algo,
    expected_draft_backend,
):
    from dataclasses import dataclass

    from vllm.model_executor.models import utils as model_utils
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils

    @dataclass
    class _KernelCfg:
        moe_backend: str = "flashinfer_cutedsl"

    @dataclass
    class _AttnCfg:
        use_non_causal: bool = False
        backend: object = None

    @dataclass
    class _CacheCfg:
        cache_dtype: str = "auto"

    @dataclass
    class _FakeVllmConfig:
        speculative_config: object
        parallel_config: object
        attention_config: _AttnCfg
        cache_config: _CacheCfg
        load_config: object
        kernel_config: _KernelCfg
        quant_config: object = None

    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="deepseek_v41",
            num_hidden_layers=3,
            expert_dtype="fp4",
            quantization_config=(
                {"moe_quant_algo": draft_moe_quant_algo} if draft_moe_quant_algo else {}
            ),
        )
    )

    class _FakeSpecCfg:
        def __init__(self):
            self.draft_model_config = draft_model_config
            self.attention_backend = None
            self.draft_parallel_config = SimpleNamespace(tensor_parallel_size=8)
            self.draft_enable_eplb = False
            self.kv_cache_dtype = None
            self.moe_backend = spec_moe_backend

        def apply_draft_overrides(self, cfg):
            if self.moe_backend is not None:
                cfg.kernel_config = _KernelCfg(moe_backend=self.moe_backend)
            return cfg

    fake_vllm_cfg = _FakeVllmConfig(
        speculative_config=_FakeSpecCfg(),
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
        attention_config=_AttnCfg(),
        cache_config=_CacheCfg(),
        load_config=SimpleNamespace(load_format="auto"),
        kernel_config=_KernelCfg(moe_backend="flashinfer_cutedsl"),
    )

    draft_qcfg = SimpleNamespace(
        expert_dtype="fp4",
        moe_quant_algo=draft_moe_quant_algo,
    )
    monkeypatch.setattr(dspark_utils, "replace", lambda obj, **kw: _replace_dc(obj, kw))
    monkeypatch.setattr(dspark_utils, "_get_dspark_parallel_config", lambda p, *_: p)
    monkeypatch.setattr(dspark_utils, "get_draft_load_config", lambda c: c.load_config)
    monkeypatch.setattr(model_utils, "get_draft_quant_config", lambda _c: draft_qcfg)

    def _replace_dc(obj, kw):
        import dataclasses

        return dataclasses.replace(obj, **kw)

    draft_cfg = dspark_utils.build_dspark_draft_vllm_config(fake_vllm_cfg)  # type: ignore[arg-type]
    assert draft_cfg.kernel_config.moe_backend == expected_draft_backend


def test_humming_mxfp4_nosync_layer_takes_every_call(monkeypatch):
    """A layer on the nosync kernel takes every call there, has no modular
    kernel quant config, and keeps the runner from gathering the DP ranks'
    rows around it; other layers keep Humming."""
    monkeypatch.setattr(Mxfp4MoEMethod, "apply", lambda self, *args: "humming")
    monkeypatch.setattr(
        Mxfp4MoEMethod, "get_fused_moe_quant_config", lambda self, layer: "humming"
    )
    method = object.__new__(quantization.HummingMxfp4MoEMethod)
    method.moe_kernel = None
    args = (torch.zeros(4, 8), "weights", "ids", "shared", "shared input")
    assert method.apply("layer", *args) == "humming"
    assert method.get_fused_moe_quant_config("layer") == "humming"
    assert not method.supports_internal_mk
    method._nosync = SimpleNamespace(apply=lambda *call: ("nosync", call))
    assert method.apply("layer", *args) == ("nosync", args[:3])
    assert method.get_fused_moe_quant_config("layer") is None
    assert method.supports_internal_mk


def _expert_layer(layer_index: int) -> torch.nn.Module:
    """A routed-experts layer with MXFP4 parameters in the checkpoint layout."""
    layer = torch.nn.Module()
    layer.layer_name = f"model.layers.{layer_index}.ffn.experts"
    for name, shape in (
        ("w13_weight", (2, 512, 256)),
        ("w2_weight", (2, 512, 128)),
        ("w13_weight_scale", (2, 512, 16)),
        ("w2_weight_scale", (2, 512, 8)),
    ):
        data = torch.randint(0, 255, shape, dtype=torch.uint8)
        layer.register_parameter(name, torch.nn.Parameter(data, requires_grad=False))
    return layer


_EXPERT_PARAMS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def _patch_nosync_loading(monkeypatch, case: str, seen: list, logs: list):
    """Stand-ins for the checks, FlashInfer and Humming's conversion."""

    def humming(self, layer):
        seen.append("humming")
        self.moe_kernel = "Humming modular kernel"

    def rearrange(layer):
        seen.append("copy")
        return SimpleNamespace(
            w13=layer.w13_weight.data.flip(1).contiguous(),
            w2=layer.w2_weight.data,
            w13_scale=layer.w13_weight_scale.data.reshape(2, -1).clone(),
            w2_scale=layer.w2_weight_scale.data.reshape(2, -1).clone(),
        )

    class FakeNosync:
        capacity = 224

        def __init__(self, moe, settings, weights):
            if case == "rejected":
                raise ValueError("FlashInfer geometry check")
            self.weights = weights
            seen.append("build")

        def warmup(self):
            seen.append("warmup")

    monkeypatch.setattr(Mxfp4MoEMethod, "process_weights_after_loading", humming)
    monkeypatch.setattr(
        quantization,
        "unsupported_reasons",
        lambda layer, settings: ("EPLB",) if case == "unsupported" else (),
    )
    monkeypatch.setattr(
        quantization, "warn_if_gin_traffic_class_unset", lambda s: seen.append("tc")
    )
    monkeypatch.setattr(quantization, "nosync_expert_weights", rearrange)
    monkeypatch.setattr(
        quantization,
        "log_nosync_off",
        lambda subject, reasons, info=False: logs.append((subject, info)),
    )
    monkeypatch.setattr(quantization, "FlashInferNosyncMoE", FakeNosync)
    return FakeNosync


def _nosync_method(case: str) -> quantization.HummingMxfp4MoEMethod:
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_nosync import (
        NosyncSettings,
    )

    method = object.__new__(quantization.HummingMxfp4MoEMethod)
    method.moe_kernel = None
    if case != "off":
        method._nosync_settings = NosyncSettings("auto", 224)
    method._num_target_layers = 43
    method.moe = SimpleNamespace(ep_size=16)
    return method


@pytest.mark.parametrize(
    ("case", "events", "logged"),
    [
        ("target", ["copy", "build", "tc", "warmup"], []),
        ("off", ["humming"], []),
        ("draft", ["humming"], [("the DSpark/MTP draft layers", True)]),
        ("unsupported", ["humming"], [("the routed experts", False)]),
        ("rejected", ["copy", "humming"], [("the routed experts", False)]),
    ],
)
def test_humming_mxfp4_layers_hold_one_expert_layout(monkeypatch, case, events, logged):
    """A target layer the kernel serves gets its experts in the kernel's
    layout, which releases the checkpoint's, and no Humming conversion or
    modular kernel. Every other layer, the draft layers among them, gets
    Humming alone, with one log line."""
    from torch.multiprocessing.reductions import StorageWeakRef

    seen: list[str] = []
    logs: list[tuple[str, bool]] = []
    fake = _patch_nosync_loading(monkeypatch, case, seen, logs)
    method = _nosync_method(case)
    layer = _expert_layer(43 if case == "draft" else 42)
    checkpoint = [getattr(layer, n).data_ptr() for n in _EXPERT_PARAMS]
    storages = [
        StorageWeakRef(getattr(layer, n).untyped_storage()) for n in _EXPERT_PARAMS
    ]
    method.process_weights_after_loading(layer)
    assert seen == events
    assert logs == logged
    params = [getattr(layer, n).data for n in _EXPERT_PARAMS]
    if case != "target":
        assert method._nosync is None
        assert [p.data_ptr() for p in params] == checkpoint
        return
    assert isinstance(method._nosync, fake) and method.moe_kernel is None
    kernel = method._nosync.weights
    held = (kernel.w13, kernel.w2, kernel.w13_scale, kernel.w2_scale)
    assert [p.data_ptr() for p in params] == [t.data_ptr() for t in held]
    del params, kernel, held
    # Only w2 keeps the checkpoint's storage, whose layout the kernel shares.
    assert [s.expired() for s in storages] == [True, False, True, True]
    with pytest.raises(NotImplementedError, match="reloading weights"):
        method.process_weights_after_loading(layer)


def test_humming_mxfp4_nosync_rejects_pre_processed_weights(monkeypatch):
    """Weights processed elsewhere (the IPC weight cache, a kernel-format
    reload) hold Humming's layout or another process's: a layer bound for the
    nosync kernel refuses them at load, while Humming layers take them."""
    from vllm.model_executor.utils import weights_already_processed

    seen: list[str] = []
    _patch_nosync_loading(monkeypatch, "target", seen, [])
    method = _nosync_method("target")
    with (
        weights_already_processed(),
        pytest.raises(ValueError, match="cannot take weights processed elsewhere"),
    ):
        method.process_weights_after_loading(_expert_layer(42))
    assert seen == []
    with weights_already_processed():
        method.process_weights_after_loading(_expert_layer(43))
        _nosync_method("off").process_weights_after_loading(_expert_layer(42))
    assert seen == ["humming", "humming"]


@pytest.mark.parametrize("capability", [90, 100])
def test_nosync_off_outside_sm12x_and_for_nvfp4(monkeypatch, capability):
    """Other GPUs and NVFP4 experts keep their methods and say why once."""
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_nosync import (
        NosyncSettings,
    )

    monkeypatch.setattr(quantization, "current_platform", _platform(capability))
    monkeypatch.setattr(
        quantization, "nosync_settings", lambda: NosyncSettings("auto", 224)
    )
    monkeypatch.setattr(
        quantization, "device_capability", lambda: divmod(capability, 10)
    )
    logs: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(
        quantization,
        "log_nosync_off",
        lambda subject, reasons, info=False: logs.append((subject, tuple(reasons))),
    )
    monkeypatch.setattr(
        Mxfp4MoEMethod,
        "__init__",
        lambda self, moe, activation_key=None: setattr(self, "experts_cls", None),
    )
    quantization.mxfp4_moe_method(SimpleNamespace(moe_backend="auto"))
    major, minor = divmod(capability, 10)
    assert logs == [
        ("the routed experts", (f"compute capability {major}.{minor}, needs 12.0",))
    ]
    monkeypatch.setattr(
        quantization, "ModelOptNvFp4FusedMoE", lambda quant_config, moe_config: None
    )
    quantization.nvfp4_moe_method(None, SimpleNamespace())  # type: ignore[arg-type]
    assert logs[-1][0] == "the NVFP4 routed experts"


def test_humming_mxfp4_unified_hybrid_target_vs_draft_loading(monkeypatch):
    """In unified hybrid mode, target layers pass raw `PrequantizedMoEWeights`
    to `FlashInferNosyncMoE`, rebind `TransformedCakeMegaWeights` releasing
    checkpoint storage, and skip Humming; DSpark draft layers keep Humming."""
    from torch.multiprocessing.reductions import StorageWeakRef

    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_nosync import (
        NosyncSettings,
    )

    seen: list[str] = []
    logs: list[tuple[str, bool]] = []

    def humming(self, layer):
        seen.append("humming")

    def raw_pack(layer):
        seen.append("raw_pack")
        return SimpleNamespace(
            w13=layer.w13_weight.data,
            w2=layer.w2_weight.data,
            w13_scale=layer.w13_weight_scale.data,
            w2_scale=layer.w2_weight_scale.data,
        )

    class FakeHybridNosync:
        capacity = 512
        nosync_capacity = 64

        def __init__(self, moe, settings, weights):
            assert settings.unified_hybrid
            seen.append("build")
            self._transformed = SimpleNamespace(
                w1_fp4=weights.w13.clone(),
                w2_fp4=weights.w2.clone(),
                w1_sfb=weights.w13_scale.clone(),
                w2_sfb=weights.w2_scale.clone(),
            )

        def transformed_weights(self):
            return self._transformed

        def warmup(self):
            seen.append("warmup")

    monkeypatch.setattr(Mxfp4MoEMethod, "process_weights_after_loading", humming)
    monkeypatch.setattr(quantization, "unsupported_reasons", lambda layer, settings: ())
    monkeypatch.setattr(
        quantization, "warn_if_gin_traffic_class_unset", lambda s: seen.append("tc")
    )
    monkeypatch.setattr(quantization, "prequantized_expert_weights", raw_pack)
    monkeypatch.setattr(
        quantization,
        "nosync_expert_weights",
        lambda layer: (_ for _ in ()).throw(
            AssertionError("hybrid mode must not call nosync_expert_weights")
        ),
    )
    monkeypatch.setattr(
        quantization,
        "log_nosync_off",
        lambda subject, reasons, info=False: logs.append((subject, info)),
    )
    monkeypatch.setattr(quantization, "FlashInferNosyncMoE", FakeHybridNosync)

    hybrid_settings = NosyncSettings(
        transport="auto",
        max_tokens_per_rank=64,
        unified_hybrid=True,
        cake_max_rows=512,
        cake_return_codec="bf16",
    )

    # Target layer (42 < 43) -> unified hybrid cake+nosync, checkpoint released.
    target_method = object.__new__(quantization.HummingMxfp4MoEMethod)
    target_method.moe_kernel = None
    target_method._nosync_settings = hybrid_settings
    target_method._num_target_layers = 43
    target_method.moe = SimpleNamespace(ep_size=8)
    target_layer = _expert_layer(42)
    storages = [
        StorageWeakRef(getattr(target_layer, n).untyped_storage())
        for n in _EXPERT_PARAMS
    ]
    target_method.process_weights_after_loading(target_layer)
    assert seen == ["raw_pack", "build", "tc", "warmup"]
    assert logs == []
    assert isinstance(target_method._nosync, FakeHybridNosync)
    assert target_method.moe_kernel is None
    assert target_method.supports_internal_mk
    assert target_method.get_fused_moe_quant_config(target_layer) is None
    tw = target_method._nosync.transformed_weights()
    assert [getattr(target_layer, n).data_ptr() for n in _EXPERT_PARAMS] == [
        t.data_ptr() for t in (tw.w1_fp4, tw.w2_fp4, tw.w1_sfb, tw.w2_sfb)
    ]
    del tw
    assert [s.expired() for s in storages] == [True, True, True, True]

    # DSpark draft layer (43 >= 43) -> keeps Humming.
    seen.clear()
    draft_method = object.__new__(quantization.HummingMxfp4MoEMethod)
    draft_method.moe_kernel = None
    draft_method._nosync_settings = hybrid_settings
    draft_method._num_target_layers = 43
    draft_method.moe = SimpleNamespace(ep_size=8)
    draft_method.process_weights_after_loading(_expert_layer(43))
    assert seen == ["humming"]
    assert draft_method._nosync is None
    assert logs == [("the DSpark/MTP draft layers", True)]
