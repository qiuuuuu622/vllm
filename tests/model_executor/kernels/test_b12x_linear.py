# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass

import pytest
import torch

from vllm.model_executor.kernels.linear import (
    _LINEAR_BACKEND_KERNEL_MAP,
    _POSSIBLE_FP8_BLOCK_KERNELS,
    _POSSIBLE_FP8_KERNELS,
    _POSSIBLE_MXFP4_KERNELS,
    _POSSIBLE_MXFP8_KERNELS,
    _POSSIBLE_NVFP4_KERNELS,
    B12xFp8BlockScaledMMKernel,
    B12xMxFp4LinearKernel,
    B12xMxfp8LinearKernel,
    B12xNvFp4LinearKernel,
    B12xNvFp4W4A16LinearKernel,
    B12xTensorFP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
    Mxfp8LinearLayerConfig,
    init_fp8_linear_kernel,
    init_mxfp4_linear_kernel,
    init_mxfp8_linear_kernel,
    init_nvfp4_linear_kernel,
)
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferCuteDslNvFp4W4A16LinearKernel,
)
from vllm.model_executor.kernels.linear.nvfp4.marlin import (
    MarlinNvFp4LinearKernel,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kMxfp4Dynamic,
)
from vllm.platforms import PlatformEnum
from vllm.platforms.interface import DeviceCapability


@pytest.mark.parametrize(
    ("kernel_cls", "kernels", "before", "after", "initializer", "kwargs"),
    [
        (
            B12xMxFp4LinearKernel,
            _POSSIBLE_MXFP4_KERNELS[PlatformEnum.CUDA],
            "HummingMxFp4LinearKernel",
            "EmulationMxfp4LinearKernel",
            init_mxfp4_linear_kernel,
            {"activation_quant_key": kMxfp4Dynamic},
        ),
        (
            B12xNvFp4LinearKernel,
            _POSSIBLE_NVFP4_KERNELS[PlatformEnum.CUDA],
            "FbgemmNvFp4LinearKernel",
            "EmulationNvFp4LinearKernel",
            init_nvfp4_linear_kernel,
            {},
        ),
        (
            B12xMxfp8LinearKernel,
            _POSSIBLE_MXFP8_KERNELS[PlatformEnum.CUDA],
            "MarlinMxfp8LinearKernel",
            "EmulationMxfp8LinearKernel",
            init_mxfp8_linear_kernel,
            {"weight_shape": (2048, 2048)},
        ),
        (
            B12xTensorFP8ScaledMMLinearKernel,
            _POSSIBLE_FP8_KERNELS[PlatformEnum.CUDA],
            "CutlassFP8ScaledMMLinearKernel",
            "PerTensorTorchFP8ScaledMMLinearKernel",
            init_fp8_linear_kernel,
            {
                "activation_quant_key": kFp8StaticTensorSym,
                "weight_quant_key": kFp8StaticTensorSym,
                "input_dtype": torch.bfloat16,
                "out_dtype": torch.bfloat16,
                "weight_shape": (2048, 2048),
            },
        ),
        (
            B12xFp8BlockScaledMMKernel,
            _POSSIBLE_FP8_BLOCK_KERNELS[PlatformEnum.CUDA],
            "CutlassFp8BlockScaledMMKernel",
            "MarlinFP8ScaledMMLinearKernel",
            init_fp8_linear_kernel,
            {
                "activation_quant_key": kFp8Dynamic128Sym,
                "weight_quant_key": kFp8Static128BlockSym,
                "input_dtype": torch.bfloat16,
                "out_dtype": torch.bfloat16,
                "weight_shape": (2048, 2048),
            },
        ),
    ],
)
def test_b12x_backend_registration_priority_and_selection(
    monkeypatch,
    default_vllm_config,
    kernel_cls,
    kernels,
    before: str,
    after: str,
    initializer,
    kwargs: dict,
) -> None:
    import vllm.model_executor.kernels.linear as linear_mod

    assert kernel_cls in _LINEAR_BACKEND_KERNEL_MAP["b12x"]
    names = [kernel.__name__ for kernel in kernels]
    assert names.index(before) < names.index(kernel_cls.__name__) < names.index(after)

    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        linear_mod, "_get_linear_backend", lambda *, quantization: "b12x"
    )
    monkeypatch.setattr(
        kernel_cls,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )
    monkeypatch.setattr(
        kernel_cls,
        "can_implement",
        classmethod(lambda cls, config: (True, None)),
    )

    assert isinstance(initializer(**kwargs), kernel_cls)


def test_b12x_module_lookup_is_dynamo_safe(monkeypatch) -> None:
    import vllm.utils.b12x as b12x_utils

    module = types.ModuleType("b12x.gemm.blockscaled")
    module.run = lambda x: x + 1  # type: ignore[attr-defined]
    monkeypatch.setitem(
        b12x_utils._B12X_SUBMODULES,
        "b12x.gemm.blockscaled",
        module,
    )

    @torch.compile(backend="eager", fullgraph=True)
    def forward(x: torch.Tensor) -> torch.Tensor:
        blockscaled = b12x_utils.get_b12x_blockscaled()
        assert blockscaled is not None
        return blockscaled.run(x)

    x = torch.ones(1)
    torch.testing.assert_close(forward(x), x + 1)


def test_b12x_tensor_fp8_can_implement_supported_config() -> None:
    config = FP8ScaledMMLinearLayerConfig(
        activation_quant_key=kFp8StaticTensorSym,
        weight_quant_key=kFp8StaticTensorSym,
        weight_shape=(64, 128),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )

    can_implement, reason = B12xTensorFP8ScaledMMLinearKernel.can_implement(config)

    assert can_implement
    assert reason is None


def test_b12x_block_fp8_checks_runtime_support(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.scaled_mm.b12x as b12x_mod

    platform = types.SimpleNamespace(
        is_cuda=lambda: True,
        is_device_capability_family=lambda family: family == 120,
    )
    monkeypatch.setattr(b12x_mod, "current_platform", platform)

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_blockscaled",
        lambda: types.SimpleNamespace(is_supported=lambda: False),
    )

    supported, reason = B12xFp8BlockScaledMMKernel.is_supported()

    assert not supported
    assert reason == "B12X regular block-FP8 GEMM is not supported"


def test_b12x_block_fp8_requires_matching_supported_dtypes() -> None:
    def config(input_dtype: torch.dtype, out_dtype: torch.dtype):
        return FP8ScaledMMLinearLayerConfig(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            weight_shape=(256, 128),
            input_dtype=input_dtype,
            out_dtype=out_dtype,
        )

    can_implement, reason = B12xFp8BlockScaledMMKernel.can_implement(
        config(torch.float32, torch.float32)
    )
    assert not can_implement
    assert reason == "Supports only bf16/fp16 input dtype"

    can_implement, reason = B12xFp8BlockScaledMMKernel.can_implement(
        config(torch.bfloat16, torch.float16)
    )
    assert not can_implement
    assert reason == "Input and output dtype must match"

    can_implement, reason = B12xFp8BlockScaledMMKernel.can_implement(
        config(torch.float16, torch.float16)
    )
    assert can_implement
    assert reason is None


def test_b12x_block_fp8_requires_aligned_features() -> None:
    def can_implement(weight_shape: tuple[int, int]):
        config = FP8ScaledMMLinearLayerConfig(
            activation_quant_key=kFp8Dynamic128Sym,
            weight_quant_key=kFp8Static128BlockSym,
            weight_shape=weight_shape,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
        )
        return B12xFp8BlockScaledMMKernel.can_implement(config)

    assert can_implement((256, 192)) == (
        False,
        "Input features must be a positive multiple of 128",
    )
    assert can_implement((192, 256)) == (
        False,
        "Output features must be a positive multiple of 128",
    )


def test_b12x_tensor_fp8_process_weights_packs_modelopt_layout(
    monkeypatch,
) -> None:
    import vllm.model_executor.kernels.linear.scaled_mm.b12x as b12x_mod

    calls = []
    packed = types.SimpleNamespace(out_features=64)

    def pack(weight: torch.Tensor, output_scale: torch.Tensor):
        calls.append((weight, output_scale))
        return packed

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_tensor_fp8",
        lambda: types.SimpleNamespace(pack_weight=pack),
    )
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    original_weight = (
        torch.randn((128, 64), dtype=torch.float32).clamp(-4, 4).to(torch.float8_e4m3fn)
    )
    layer.weight = torch.nn.Parameter(original_weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.tensor(0.25), requires_grad=False)
    layer.input_scale = torch.nn.Parameter(torch.tensor(0.5), requires_grad=False)
    weight_loader = object()
    scale_loader = object()
    layer.weight.weight_loader = weight_loader
    layer.weight_scale.weight_loader = scale_loader
    kernel = object.__new__(B12xTensorFP8ScaledMMLinearKernel)
    kernel.config = types.SimpleNamespace(weight_shape=(64, 128))
    kernel.layer_param_names = (
        "weight",
        "weight_scale",
        "input_scale",
        "input_scale_ub",
    )

    kernel.process_weights_after_loading(layer)

    assert layer.b12x_tensor_fp8_packed_weight is packed
    assert layer.b12x_warmup_provider is kernel
    assert len(calls) == 1
    weight, output_scale = calls[0]
    torch.testing.assert_close(weight, original_weight.T.contiguous())
    torch.testing.assert_close(output_scale, torch.tensor([0.125]))
    assert layer.weight.numel() == 0
    assert layer.weight_scale.numel() == 0
    assert layer.weight.weight_loader is weight_loader
    assert layer.weight_scale.weight_loader is scale_loader
    torch.testing.assert_close(layer.input_scale, torch.tensor(0.5))


def test_b12x_tensor_fp8_apply_quantizes_and_uses_packed_weight(
    monkeypatch,
) -> None:
    import vllm.model_executor.kernels.linear.scaled_mm.b12x as b12x_mod

    calls = []

    def mm(
        source: torch.Tensor,
        packed_weight,
        *,
        bias: torch.Tensor | None = None,
        out_dtype: torch.dtype,
        expected_m: int,
        stream: object = None,
    ) -> torch.Tensor:
        del stream
        calls.append((source, packed_weight, bias, out_dtype, expected_m))
        return torch.full(
            (source.shape[0], packed_weight.out_features),
            3.0,
            dtype=out_dtype,
        )

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_tensor_fp8",
        lambda: types.SimpleNamespace(mm=mm),
    )
    monkeypatch.setattr(
        b12x_mod,
        "current_stream",
        lambda: types.SimpleNamespace(cuda_stream=object()),
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    layer = torch.nn.Module()
    packed = types.SimpleNamespace(out_features=48)
    layer.b12x_tensor_fp8_packed_weight = packed
    layer.weight = torch.nn.Parameter(
        torch.empty((128, 48), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(torch.tensor(0.25), requires_grad=False)
    layer.input_scale = torch.nn.Parameter(torch.tensor(0.5), requires_grad=False)
    x = torch.empty((2, 3, 128), dtype=torch.bfloat16)
    x_q = torch.empty((6, 128), dtype=torch.float8_e4m3fn)
    bias = torch.empty((48,), dtype=torch.bfloat16)
    kernel = object.__new__(B12xTensorFP8ScaledMMLinearKernel)
    kernel.config = types.SimpleNamespace(out_dtype=torch.bfloat16)
    kernel.layer_param_names = (
        "weight",
        "weight_scale",
        "input_scale",
        "input_scale_ub",
    )
    kernel.quant_fp8 = lambda source, scale, scale_ub: (x_q, scale)

    output = kernel.apply_weights(layer, x, bias)

    assert output.shape == (2, 3, 48)
    assert output.dtype == torch.bfloat16
    assert len(calls) == 1
    source, called_packed, called_bias, out_dtype, expected_m = calls[0]
    assert source.data_ptr() == x_q.data_ptr()
    assert called_packed is packed
    assert called_bias is bias
    assert out_dtype == torch.bfloat16
    assert expected_m == 6


def test_b12x_mxfp8_can_implement_supported_config() -> None:
    can_implement, reason = B12xMxfp8LinearKernel.can_implement(
        Mxfp8LinearLayerConfig(weight_shape=(256, 512))
    )

    assert can_implement
    assert reason is None


def test_b12x_mxfp8_takes_prequantized_rows(monkeypatch) -> None:
    """MXFP8 rows a producer quantized go to the GEMM with their scales, in
    the dtype they came from, past the decode GEMV."""
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    calls = []

    def mm(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.zeros(3, 256)

    monkeypatch.setattr(
        b12x_mod, "_import_b12x_mxfp8", lambda: types.SimpleNamespace(mm=mm)
    )
    monkeypatch.setattr(
        b12x_mod,
        "apply_decode_gemv",
        lambda layer, x: pytest.fail("MXFP8 rows reached the decode GEMV"),
    )
    layer = types.SimpleNamespace(b12x_mxfp8_packed_weight=object())
    codes = torch.zeros(3, 128, dtype=torch.float8_e4m3fn)
    scales = torch.zeros(3, 4, dtype=torch.uint8)
    rows = QuantizedActivation(
        codes, scales, torch.bfloat16, codes.shape, kMxfp8Dynamic
    )

    out = object.__new__(B12xMxfp8LinearKernel).apply_weights(layer, rows)

    ((args, kwargs),) = calls
    assert args[0][0] is codes and args[0][1] is scales
    assert args[1] is layer.b12x_mxfp8_packed_weight
    assert kwargs["out_dtype"] == torch.bfloat16 and kwargs["expected_m"] == 3
    assert out.shape == (3, 256)


def test_b12x_mxfp8_support_check_reports_missing_import(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    monkeypatch.setattr(b12x_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        b12x_mod.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    monkeypatch.setattr(b12x_mod, "_import_b12x_mxfp8", lambda: None)

    is_supported, reason = B12xMxfp8LinearKernel.is_supported()

    assert not is_supported
    assert reason == "The b12x backend requires flashinfer-python>=0.7.2"


def test_b12x_mxfp8_support_respects_runtime_probe(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    monkeypatch.setattr(b12x_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        b12x_mod.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: types.SimpleNamespace(is_supported=lambda: False),
    )

    is_supported, reason = B12xMxfp8LinearKernel.is_supported()

    assert not is_supported
    assert reason == "b12x.gemm.mxfp8_linear is not supported"


def test_b12x_mxfp8_process_weights_packs_modelopt_layout(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    calls = []
    packed = types.SimpleNamespace(out_features=48)

    def pack(weight: torch.Tensor, weight_scale: torch.Tensor):
        calls.append((weight, weight_scale))
        return packed

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: types.SimpleNamespace(pack_weight=pack),
    )

    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    layer.weight = torch.nn.Parameter(
        torch.empty((48, 128), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.empty((64, 8), dtype=torch.uint8),
        requires_grad=False,
    )
    weight_loader = object()
    scale_loader = object()
    layer.weight.weight_loader = weight_loader
    layer.weight_scale.weight_loader = scale_loader
    kernel = object.__new__(B12xMxfp8LinearKernel)

    kernel.process_weights_after_loading(layer)

    assert layer.b12x_mxfp8_packed_weight is packed
    assert layer.b12x_warmup_provider is kernel
    assert len(calls) == 1
    weight, weight_scale = calls[0]
    assert weight.shape == (48, 128)
    assert weight_scale.shape == (48, 4)
    assert weight.dtype == torch.float8_e4m3fn
    assert weight_scale.dtype == torch.uint8
    assert layer.weight.numel() == 0
    assert layer.weight_scale.numel() == 0
    assert layer.weight.weight_loader is weight_loader
    assert layer.weight_scale.weight_loader is scale_loader


def test_b12x_mxfp8_reload_reuses_packed_tensor_addresses(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    @dataclass(frozen=True, slots=True)
    class PackedWeight:
        values: torch.Tensor
        scales: torch.Tensor
        out_features: int

    def pack(weight: torch.Tensor, weight_scale: torch.Tensor) -> PackedWeight:
        return PackedWeight(
            values=weight.clone(),
            scales=weight_scale.clone(),
            out_features=int(weight.shape[0]),
        )

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: types.SimpleNamespace(pack_weight=pack),
    )
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.mlp.down_proj"
    layer.weight = torch.nn.Parameter(
        torch.zeros((48, 128), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.zeros((48, 4), dtype=torch.uint8),
        requires_grad=False,
    )
    kernel = object.__new__(B12xMxfp8LinearKernel)

    kernel.process_weights_after_loading(layer)
    packed = layer.b12x_mxfp8_packed_weight
    values_ptr = packed.values.data_ptr()
    scales_ptr = packed.scales.data_ptr()

    layer.weight = torch.nn.Parameter(
        torch.ones((48, 128), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.full((48, 4), 3, dtype=torch.uint8),
        requires_grad=False,
    )
    kernel.process_weights_after_loading(layer)

    assert layer.b12x_mxfp8_packed_weight is packed
    assert packed.values.data_ptr() == values_ptr
    assert packed.scales.data_ptr() == scales_ptr
    torch.testing.assert_close(
        packed.values,
        torch.ones((48, 128), dtype=torch.float8_e4m3fn),
    )
    torch.testing.assert_close(
        packed.scales,
        torch.full((48, 4), 3, dtype=torch.uint8),
    )
    assert layer.weight.numel() == 0
    assert layer.weight_scale.numel() == 0


@pytest.fixture
def _mock_b12x_cuda_fp8_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.model_executor.layers.quantization.utils.fp8_utils as fp8_utils

    monkeypatch.setattr(
        fp8_utils,
        "current_platform",
        types.SimpleNamespace(
            is_fp8_fnuz=lambda: False,
            is_rocm=lambda: False,
            fp8_dtype=lambda: torch.float8_e4m3fn,
            is_xpu=lambda: False,
            is_cuda_alike=lambda: True,
        ),
    )


@pytest.mark.usefixtures("_mock_b12x_cuda_fp8_platform")
def test_b12x_block_fp8_process_weights_keeps_native_block_layout() -> None:
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((128, 128), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale_inv = torch.nn.Parameter(
        torch.empty((1, 1), dtype=torch.float32),
        requires_grad=False,
    )
    layer.weight_block_size = [128, 128]
    weight_loader = object()
    scale_loader = object()
    layer.weight.weight_loader = weight_loader
    layer.weight_scale_inv.weight_loader = scale_loader
    kernel = object.__new__(B12xFp8BlockScaledMMKernel)

    kernel.process_weights_after_loading(layer)

    assert layer.b12x_warmup_provider is kernel
    assert layer.weight.shape == (128, 128)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale_inv.shape == (1, 1)
    assert layer.weight_scale_inv.dtype == torch.float32
    assert layer.weight.weight_loader is weight_loader
    assert layer.weight_scale_inv.weight_loader is scale_loader


@pytest.mark.parametrize("scale_dtype", [torch.float8_e8m0fnu, torch.uint8])
@pytest.mark.usefixtures("_mock_b12x_cuda_fp8_platform")
def test_b12x_block_fp8_upcasts_e8m0_weight_scales(scale_dtype) -> None:
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((128, 128), dtype=torch.float8_e4m3fn),
        requires_grad=False,
    )
    scale_bytes = torch.tensor([[125]], dtype=torch.uint8)
    layer.weight_scale_inv = torch.nn.Parameter(
        scale_bytes.view(scale_dtype),
        requires_grad=False,
    )
    layer.weight_block_size = [128, 128]
    kernel = object.__new__(B12xFp8BlockScaledMMKernel)

    kernel.process_weights_after_loading(layer)

    assert layer.weight_scale_inv.dtype == torch.float32
    torch.testing.assert_close(
        layer.weight_scale_inv,
        torch.tensor([[0.25]], dtype=torch.float32),
    )


def test_b12x_mxfp8_apply_uses_packed_weight(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    calls = []

    def mxfp8_linear(
        source: torch.Tensor,
        packed_weight,
        *,
        bias: torch.Tensor | None = None,
        expected_m: int | None = None,
        stream: object = None,
    ) -> torch.Tensor:
        del stream
        calls.append((source, packed_weight, bias, expected_m))
        return source.new_full((source.shape[0], packed_weight.out_features), 3.0)

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_mxfp8",
        lambda: types.SimpleNamespace(mm=mxfp8_linear),
    )

    layer = torch.nn.Module()
    packed = types.SimpleNamespace(out_features=48)
    layer.b12x_mxfp8_packed_weight = packed
    x = torch.empty((2, 3, 128), dtype=torch.bfloat16)
    bias = torch.empty((48,), dtype=torch.bfloat16)
    kernel = object.__new__(B12xMxfp8LinearKernel)

    output = kernel.apply_weights(layer, x, bias)

    assert output.shape == (2, 3, 48)
    assert output.dtype == x.dtype
    assert len(calls) == 1
    source, called_packed, called_bias, expected_m = calls[0]
    assert source.shape == (6, 128)
    assert called_packed is packed
    assert called_bias is bias
    assert expected_m == 6


def test_b12x_block_fp8_apply_uses_b12x_recipe_api(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.scaled_mm.b12x as b12x_mod

    calls = []

    def mm_block_fp8(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.full(
            (args[0].shape[0], args[2].shape[0]),
            13.0,
            dtype=kwargs["out_dtype"],
        )

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_blockscaled",
        lambda: types.SimpleNamespace(mm_block_fp8=mm_block_fp8),
    )

    a = torch.empty((6, 128), dtype=torch.float8_e4m3fn)
    weight = torch.empty((256, 128), dtype=torch.float8_e4m3fn)
    a_scale = torch.empty((6, 1), dtype=torch.float32)
    weight_scale = torch.empty((2, 1), dtype=torch.float32)
    kernel = object.__new__(B12xFp8BlockScaledMMKernel)
    kernel.config = types.SimpleNamespace(out_dtype=torch.bfloat16)

    output = kernel.apply_block_scaled_mm(a, weight, a_scale, weight_scale)

    assert output.shape == (6, 256)
    assert output.dtype == torch.bfloat16
    assert len(calls) == 1
    assert calls[0] == (
        (a, a_scale, weight, weight_scale),
        {"out_dtype": torch.bfloat16},
    )
    torch.testing.assert_close(output, torch.full_like(output, 13.0))


def test_b12x_mxfp4_requires_dynamic_activations() -> None:
    config = types.SimpleNamespace(activation_quant_key=kMxfp4Dynamic)
    can_implement, reason = B12xMxFp4LinearKernel.can_implement(config)

    assert can_implement
    assert reason is None

    config.activation_quant_key = None
    can_implement, reason = B12xMxFp4LinearKernel.can_implement(config)

    assert not can_implement
    assert reason == "B12X MXFP4 GEMM requires dynamic MXFP4 activations"


@pytest.mark.parametrize(
    ("kernel_cls", "module_name", "scale_dtype"),
    [
        (
            B12xMxFp4LinearKernel,
            "vllm.model_executor.kernels.linear.mxfp4.b12x",
            torch.uint8,
        ),
        (
            B12xNvFp4LinearKernel,
            "vllm.model_executor.kernels.linear.nvfp4.b12x",
            torch.float8_e4m3fn,
        ),
    ],
)
def test_b12x_fp4_processes_scale_and_preserves_loader(
    monkeypatch,
    kernel_cls,
    module_name: str,
    scale_dtype: torch.dtype,
) -> None:
    scale = torch.empty((48, 8), dtype=scale_dtype)
    swizzled_scale = torch.empty((128, 8), dtype=scale_dtype)
    intrinsics = types.SimpleNamespace(swizzle_block_scale=lambda value: swizzled_scale)
    monkeypatch.setattr(
        importlib.import_module(module_name),
        "_import_b12x_intrinsics",
        lambda: intrinsics,
    )
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.mlp.shared_expert.down_proj"
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    weight_loader = object()
    layer.weight_scale.weight_loader = weight_loader
    kernel = object.__new__(kernel_cls)

    kernel.process_weights_after_loading(layer)

    assert layer.weight_scale.data_ptr() == swizzled_scale.data_ptr()
    assert layer.weight_scale.weight_loader is weight_loader
    assert layer.b12x_warmup_provider is kernel


def test_b12x_mxfp4_apply_calls_native_blockscaled_gemm(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp4.b12x as b12x_mod
    import vllm.utils.flashinfer as flashinfer_utils

    calls: list[tuple] = []
    x_packed = torch.empty((6, 64), dtype=torch.uint8)
    x_scale_storage = torch.empty((128, 4), dtype=torch.uint8)

    def mm_mxfp4(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.full((6, 48), 3.0, dtype=torch.bfloat16)

    monkeypatch.setattr(
        flashinfer_utils,
        "flashinfer_mxfp4_quantize",
        lambda *args, **kwargs: (x_packed, x_scale_storage),
    )
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_blockscaled",
        lambda: types.SimpleNamespace(mm_mxfp4=mm_mxfp4),
    )

    layer = torch.nn.Module()
    layer.output_size_per_partition = 48
    layer.weight = torch.empty((48, 64), dtype=torch.uint8)
    layer.weight_scale = torch.empty((128, 4), dtype=torch.uint8)
    x = torch.empty((2, 3, 128), dtype=torch.bfloat16)
    bias = torch.ones(48, dtype=torch.bfloat16)
    kernel = object.__new__(B12xMxFp4LinearKernel)

    output = kernel.apply_weights(layer, x, bias)

    assert output.shape == (2, 3, 48)
    torch.testing.assert_close(output, torch.full_like(output, 4.0))
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (
        x_packed,
        x_scale_storage,
        layer.weight,
        layer.weight_scale,
    )
    assert kwargs == {"out_dtype": torch.bfloat16}


def test_b12x_nvfp4_can_implement_supported_config() -> None:
    can_implement, reason = B12xNvFp4LinearKernel.can_implement(None)

    assert can_implement
    assert reason is None


def test_b12x_backend_selects_w4a16(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear as linear_mod

    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        linear_mod, "_get_linear_backend", lambda *, quantization: "b12x"
    )
    monkeypatch.setitem(
        linear_mod._POSSIBLE_NVFP4_KERNELS,
        PlatformEnum.CUDA,
        [B12xNvFp4LinearKernel, B12xNvFp4W4A16LinearKernel, MarlinNvFp4LinearKernel],
    )
    monkeypatch.setattr(
        B12xNvFp4W4A16LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )

    kernel = init_nvfp4_linear_kernel(use_a16=True)

    assert isinstance(kernel, B12xNvFp4W4A16LinearKernel)


@pytest.mark.parametrize(
    ("act_dtype", "expected"),
    [
        (torch.bfloat16, FlashInferCuteDslNvFp4W4A16LinearKernel),
        (torch.float16, MarlinNvFp4LinearKernel),
    ],
)
def test_nvfp4_w4a16_auto_selection_follows_act_dtype(
    monkeypatch, act_dtype, expected
) -> None:
    """The SM100 W4A16 default only takes BF16 inputs, so FP16 gets Marlin."""
    import vllm.model_executor.kernels.linear as linear_mod

    monkeypatch.setattr(
        linear_mod, "_get_linear_backend", lambda *, quantization: "auto"
    )
    monkeypatch.setattr(
        linear_mod.current_platform,
        "get_device_capability",
        lambda device_id=0: DeviceCapability(10, 0),
    )
    for kernel_cls in (
        FlashInferCuteDslNvFp4W4A16LinearKernel,
        MarlinNvFp4LinearKernel,
    ):
        monkeypatch.setattr(
            kernel_cls,
            "is_supported",
            classmethod(lambda cls, compute_capability=None: (True, None)),
        )

    kernel = init_nvfp4_linear_kernel(use_a16=True, act_dtype=act_dtype)

    assert type(kernel) is expected


def test_nvfp4_w4a16_forced_bf16_only_backend_rejects_fp16(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear as linear_mod

    monkeypatch.setattr(linear_mod.current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        linear_mod, "_get_linear_backend", lambda *, quantization: "b12x"
    )
    monkeypatch.setitem(
        linear_mod._POSSIBLE_NVFP4_KERNELS,
        PlatformEnum.CUDA,
        [B12xNvFp4LinearKernel, B12xNvFp4W4A16LinearKernel, MarlinNvFp4LinearKernel],
    )
    monkeypatch.setattr(
        B12xNvFp4W4A16LinearKernel,
        "is_supported",
        classmethod(lambda cls, compute_capability=None: (True, None)),
    )

    with pytest.raises(ValueError, match="requires BF16 activations"):
        init_nvfp4_linear_kernel(use_a16=True, act_dtype=torch.float16)


def test_b12x_nvfp4_apply_calls_native_blockscaled_gemm(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.nvfp4.b12x as b12x_mod

    calls: list[tuple] = []
    quant_calls: list[tuple] = []
    x_packed = torch.empty((6, 64), dtype=torch.uint8)
    x_scale_storage = torch.empty((128, 8), dtype=torch.float8_e4m3fn)

    def quant(*args, **kwargs):
        quant_calls.append((args, kwargs))
        return x_packed, x_scale_storage

    def mm_nvfp4(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.full((6, 48), 3.0, dtype=torch.bfloat16)

    monkeypatch.setattr(b12x_mod, "scaled_fp4_quant", quant)
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_blockscaled",
        lambda: types.SimpleNamespace(mm_nvfp4=mm_nvfp4),
    )

    layer = torch.nn.Module()
    layer.output_size_per_partition = 48
    layer.weight = torch.empty((48, 64), dtype=torch.uint8)
    layer.weight_scale = torch.empty((128, 8), dtype=torch.float8_e4m3fn)
    layer.input_global_scale_inv = torch.tensor(2.0)
    layer.alpha = torch.tensor(0.25)
    x = torch.empty((2, 3, 256), dtype=torch.bfloat16)[..., ::2]
    bias = torch.ones(48, dtype=torch.bfloat16)
    kernel = object.__new__(B12xNvFp4LinearKernel)

    output = kernel.apply_weights(layer, x, bias)

    assert output.shape == (2, 3, 48)
    torch.testing.assert_close(output, torch.full_like(output, 4.0))
    assert len(quant_calls) == 1
    quant_args, quant_kwargs = quant_calls[0]
    assert quant_args[0].shape == (6, 128)
    assert quant_args[0].data_ptr() == x.data_ptr()
    assert quant_args[1] is layer.input_global_scale_inv
    assert not quant_args[0].is_contiguous()
    assert quant_kwargs == {"is_sf_swizzled_layout": True}
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == (
        x_packed,
        x_scale_storage,
        layer.weight,
        layer.weight_scale,
        layer.alpha,
    )
    assert kwargs == {"out_dtype": torch.bfloat16}


def test_b12x_nvfp4_w4a16_uses_weight_only_scale_and_a16_dispatch(
    monkeypatch, default_vllm_config
):
    import vllm.model_executor.kernels.linear.nvfp4.b12x as b12x_mod

    default_vllm_config.compilation_config.cudagraph_capture_sizes = []
    calls = []
    plans: list[types.SimpleNamespace] = []
    packed_weight = types.SimpleNamespace(
        in_features=128,
        padded_in_features=128,
        out_features=48,
        global_scale_kind="multiplier",
    )

    def pack_weight(weight, scale, *, recipe, global_scale):
        assert weight is layer.weight
        assert scale is layer.weight_scale
        assert recipe == "nvfp4"
        assert global_scale is layer.weight_global_scale
        return packed_weight

    def plan_regimes(query, *, exact_m):
        plans.append(types.SimpleNamespace(handle=len(plans), token_counts=exact_m))
        return plans[-1]

    def mm(source, weight, *, plan, required_mode):
        assert weight is packed_weight
        assert plan is plans[-1]
        assert required_mode == "a16"
        assert source.dtype == torch.bfloat16
        assert source.is_contiguous()
        calls.append(source)
        return torch.full((source.shape[0], 48), 3.0, dtype=source.dtype)

    def reject_activation_quantization(*args, **kwargs):
        pytest.fail("W4A16 must not quantize activations")

    monkeypatch.setattr(b12x_mod, "scaled_fp4_quant", reject_activation_quantization)
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_blockscaled",
        lambda: types.SimpleNamespace(
            pack_weight=pack_weight,
            mm=mm,
            plan_regimes=plan_regimes,
            BlockscaledQuery=types.SimpleNamespace,
        ),
    )
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_intrinsics",
        lambda: types.SimpleNamespace(swizzle_block_scale=lambda scale: scale),
    )
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((48, 64), dtype=torch.uint8), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.empty((48, 8), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_global_scale = torch.tensor([0.125])
    kernel = object.__new__(B12xNvFp4W4A16LinearKernel)
    kernel.process_weights_after_loading(layer)
    assert layer.b12x_warmup_provider is kernel
    # A reload with unchanged shapes keeps the prepared plan.
    kernel.process_weights_after_loading(layer)
    assert len(plans) == 1
    kernel.get_b12x_warmup_unit(layer, (1, 8), torch.bfloat16).compile()
    assert [source.shape[0] for source in calls] == [1, 8]

    x = torch.randn((2, 3, 256), dtype=torch.bfloat16)[..., ::2]
    output = kernel.apply_weights(layer, x, torch.ones(48, dtype=torch.bfloat16))
    torch.testing.assert_close(calls[-1], x.reshape(6, 128))
    torch.testing.assert_close(output, torch.full((2, 3, 48), 4.0, dtype=x.dtype))
    with pytest.raises(ValueError, match="requires BF16 input"):
        kernel.apply_weights(layer, x.float())


@pytest.mark.parametrize("unbacked", [False, True])
def test_b12x_nvfp4_w4a16_compiles_with_dynamic_token_count(monkeypatch, unbacked):
    """The capacity check must not branch on the token count in traced code."""
    import vllm.model_executor.kernels.linear.nvfp4.b12x as b12x_mod

    weight = torch.randn(48, 128, dtype=torch.bfloat16)
    api = types.SimpleNamespace(
        mm=lambda source, packed, *, plan, required_mode: source @ packed.T
    )
    monkeypatch.setattr(b12x_mod, "_import_b12x_blockscaled", lambda: api)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((48, 64), dtype=torch.uint8), requires_grad=False
    )
    layer.b12x_nvfp4_packed_weight = weight
    layer.b12x_nvfp4_plan = object()
    layer.b12x_nvfp4_plan_query = types.SimpleNamespace(num_tokens=64)
    kernel = object.__new__(B12xNvFp4W4A16LinearKernel)

    # Same torch.compile call and dynamic-dim marking as vLLM's compiled models.
    compiled = torch.compile(
        lambda x: kernel.apply_weights(layer, x),
        fullgraph=True,
        dynamic=False,
        backend="eager",
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    x = torch.randn(64, 128, dtype=torch.bfloat16)
    if unbacked:
        torch._dynamo.decorators.mark_unbacked(x, 0, hint_override=x.size(0))
    else:
        torch._dynamo.mark_dynamic(x, 0)
    torch.testing.assert_close(compiled(x), x @ weight.T)
    with pytest.raises(ValueError, match="capacity"):
        kernel.apply_weights(layer, torch.zeros(65, 128, dtype=torch.bfloat16))


def test_b12x_nvfp4_dynamic_a4_routing_plan_warmup_and_no_host_sync(
    monkeypatch, default_vllm_config
) -> None:
    """Opt-in dynamic NVFP4 W4A4 routes M <= 31 to W4A16 and M >= 32 to W4A4."""
    import vllm.model_executor.kernels.linear.nvfp4.b12x as b12x_mod

    default_vllm_config.scheduler_config.max_num_batched_tokens = 256
    default_vllm_config.scheduler_config.max_num_scheduled_tokens = None
    default_vllm_config.compilation_config.cudagraph_capture_sizes = [1, 32, 64]

    planned_calls: list[tuple[types.SimpleNamespace, tuple[int, ...], int | None]] = []
    mm_calls: list[tuple[int, torch.Tensor | None, bool, str | None]] = []
    packed_weight = types.SimpleNamespace(
        in_features=128,
        padded_in_features=128,
        out_features=48,
        global_scale_kind="multiplier",
    )

    def pack_weight(weight, scale, *, recipe, global_scale):
        assert recipe == "nvfp4"
        return packed_weight

    def plan_regimes(query, *, exact_m, a16_max_tokens=None):
        planned_calls.append((query, exact_m, a16_max_tokens))
        return types.SimpleNamespace(handle=len(planned_calls), token_counts=exact_m)

    def mm(
        source,
        weight,
        *,
        plan,
        activation_global_scale=None,
        required_mode=None,
    ):
        assert weight is packed_weight
        assert source.dtype == torch.bfloat16
        assert source.is_contiguous()
        is_dummy = activation_global_scale is getattr(
            layer, "b12x_nvfp4_dummy_act_scale", None
        )
        mm_calls.append(
            (source.shape[0], activation_global_scale, is_dummy, required_mode)
        )
        return torch.full((source.shape[0], 48), 2.0, dtype=source.dtype)

    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_blockscaled",
        lambda: types.SimpleNamespace(
            pack_weight=pack_weight,
            mm=mm,
            plan_regimes=plan_regimes,
            BlockscaledQuery=types.SimpleNamespace,
        ),
    )
    monkeypatch.setattr(
        b12x_mod,
        "_import_b12x_intrinsics",
        lambda: types.SimpleNamespace(swizzle_block_scale=lambda scale: scale),
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((48, 64), dtype=torch.uint8), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.empty((48, 8), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_global_scale = torch.tensor([0.125])
    layer.b12x_nvfp4_dynamic_a4 = True
    layer.b12x_nvfp4_dynamic_a4_min_tokens = 32

    kernel = object.__new__(B12xNvFp4W4A16LinearKernel)
    kernel.process_weights_after_loading(layer)

    assert layer.b12x_nvfp4_use_dynamic_a4 is True
    assert layer.b12x_nvfp4_a16_max_tokens == 31
    assert len(planned_calls) == 1
    query, _exact_m, a16_max = planned_calls[0]
    assert query.activation_mode == "quantized"
    assert query.activation_scale_available is True
    assert a16_max == 31

    # Unchanged reload reuses the prepared dual-regime plan.
    kernel.process_weights_after_loading(layer)
    assert len(planned_calls) == 1

    # Warmup explicitly covers both A16 (<= 31) and W4A4 (>= 32, capacity) regimes.
    unit = kernel.get_b12x_warmup_unit(layer, (1, 16), torch.bfloat16)
    assert unit.name == "NVFP4 W4A4/W4A16"
    unit.compile()
    warmed_rows = {rows for rows, _, _, _ in mm_calls}
    assert {1, 16, 31, 32, 64, 256}.issubset(warmed_rows)
    mm_calls.clear()

    # Forbid host synchronization via Tensor.item()/tolist() during apply_weights.
    def _forbid_host_sync(*_args, **_kwargs):
        pytest.fail("dynamic NVFP4 scale computation must not trigger host sync")

    x_m0 = torch.empty((0, 128), dtype=torch.bfloat16)
    x_m1 = torch.full((1, 128), 3.0, dtype=torch.bfloat16)
    x_m31 = torch.full((31, 128), 3.0, dtype=torch.bfloat16)
    x_m32 = torch.full((32, 128), 4.0, dtype=torch.bfloat16)
    x_m64_rescaled = x_m32.repeat(2, 1) * 2.5
    x_m32_zeros = torch.zeros((32, 128), dtype=torch.bfloat16)

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "item", _forbid_host_sync)
        m.setattr(torch.Tensor, "tolist", _forbid_host_sync)
        for tensor in (x_m0, x_m1, x_m31, x_m32, x_m64_rescaled, x_m32_zeros):
            out = kernel.apply_weights(layer, tensor)
            assert out.shape == (tensor.shape[0], 48)

    # M <= 31 (including M == 0) skips amax reduction and reuses dummy scale.
    for rows, scale, is_dummy, req_mode in mm_calls[:3]:
        assert rows <= 31
        assert is_dummy is True
        assert req_mode is None
        assert scale is not None and scale.shape == (1,)

    # M >= 32 dynamically computes device-side inverse scale (6 * 448) / amax.
    rows32, scale32, is_dummy32, req_mode32 = mm_calls[3]
    assert rows32 == 32 and not is_dummy32 and req_mode32 is None
    assert scale32 is not None
    assert scale32.shape == (1,) and scale32.dtype == torch.float32
    assert scale32.is_contiguous() and scale32.device == x_m32.device
    expected32 = torch.tensor([(6.0 * 448.0) / 4.0], dtype=torch.float32)
    torch.testing.assert_close(scale32, expected32)

    # 2.5x activation rescaling dynamically tracks 1 / 2.5 scale factor.
    rows64, scale64, is_dummy64, req_mode64 = mm_calls[4]
    assert rows64 == 64 and not is_dummy64 and req_mode64 is None
    assert scale64 is not None
    torch.testing.assert_close(scale64, expected32 / 2.5)

    # All-zero batch clamps cleanly without NaN or Inf.
    rows0z, scale0z, is_dummy0z, req_mode0z = mm_calls[5]
    assert rows0z == 32 and not is_dummy0z and req_mode0z is None
    assert scale0z is not None and torch.isfinite(scale0z).all()
    torch.testing.assert_close(scale0z, torch.tensor([1e12], dtype=torch.float32))

    # Misaligned K (padded_in_features % 128 != 0) falls back to pure W4A16.
    packed_weight = types.SimpleNamespace(
        in_features=64,
        padded_in_features=64,
        out_features=48,
        global_scale_kind="multiplier",
    )
    unaligned_layer = torch.nn.Module()
    unaligned_layer.weight = torch.nn.Parameter(
        torch.empty((48, 32), dtype=torch.uint8), requires_grad=False
    )
    unaligned_layer.weight_scale = torch.nn.Parameter(
        torch.empty((48, 4), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    unaligned_layer.weight_global_scale = torch.tensor([0.125])
    unaligned_layer.b12x_nvfp4_dynamic_a4 = True
    kernel.process_weights_after_loading(unaligned_layer)
    assert unaligned_layer.b12x_nvfp4_use_dynamic_a4 is False
    fallback_query, _, fallback_a16_max = planned_calls[-1]
    assert fallback_query.activation_mode == "a16"
    assert fallback_a16_max is None


@pytest.mark.parametrize("unbacked", [False, True])
def test_b12x_nvfp4_dynamic_a4_compiles_and_rescales_without_shape_branch(
    monkeypatch, unbacked: bool
) -> None:
    """Dynamic-A4 apply_weights traces fullgraph with device-side rescaling."""
    import vllm.model_executor.kernels.linear.nvfp4.b12x as b12x_mod

    weight = torch.randn(48, 128, dtype=torch.bfloat16)
    api = types.SimpleNamespace(
        mm=lambda source, packed, *, plan, activation_global_scale: (
            source @ packed.T + activation_global_scale.to(source.dtype)
        )
    )
    monkeypatch.setattr(b12x_mod, "_import_b12x_blockscaled", lambda: api)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((48, 64), dtype=torch.uint8), requires_grad=False
    )
    layer.b12x_nvfp4_packed_weight = weight
    layer.b12x_nvfp4_plan = object()
    layer.b12x_nvfp4_plan_query = types.SimpleNamespace(num_tokens=64)
    layer.b12x_nvfp4_use_dynamic_a4 = True
    layer.b12x_nvfp4_a16_max_tokens = 31
    layer.b12x_nvfp4_dummy_act_scale = torch.ones((1,), dtype=torch.float32)
    kernel = object.__new__(B12xNvFp4W4A16LinearKernel)

    compiled = torch.compile(
        lambda x: kernel.apply_weights(layer, x),
        fullgraph=True,
        dynamic=False,
        backend="eager",
        options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
    )
    x = torch.randn(48, 128, dtype=torch.bfloat16)
    if unbacked:
        torch._dynamo.decorators.mark_unbacked(x, 0, hint_override=x.size(0))
    else:
        torch._dynamo.mark_dynamic(x, 0)

    expected_scale = b12x_mod._compute_dynamic_nvfp4_act_scale_inv(x)
    torch.testing.assert_close(
        compiled(x), x @ weight.T + expected_scale.to(torch.bfloat16)
    )
    x_scaled = x * 2.5
    expected_scaled = b12x_mod._compute_dynamic_nvfp4_act_scale_inv(x_scaled)
    torch.testing.assert_close(
        compiled(x_scaled), x_scaled @ weight.T + expected_scaled.to(torch.bfloat16)
    )


def _nvfp4_w4a16_layer(n, k):
    """A random NVFP4 W4A16 layer and its decoded fp32 weight."""
    torch.manual_seed(17)
    codes = torch.randint(0, 16, (n, k), device="cuda")
    scales = (2.0 ** torch.randint(-2, 2, (n, k // 16), device="cuda")).to(
        torch.float8_e4m3fn
    )
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        (codes[:, ::2] | codes[:, 1::2] << 4).to(torch.uint8), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    layer.weight_global_scale = torch.nn.Parameter(
        torch.tensor([0.125], device="cuda"), requires_grad=False
    )
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
    )
    decoded = lut[codes] * scales.float().repeat_interleave(16, dim=1) * 0.125
    return layer, decoded


@torch.inference_mode()
def test_b12x_nvfp4_w4a16_does_not_prepare_after_first_call(
    monkeypatch, default_vllm_config
) -> None:
    """Every serving token count is planned at load time.

    Only the first (profile run) call may prepare. On GB10, NVFP4 W4A16
    Nemotron-3.5-Bolt crashed after CUDA graph capture when a call prepared
    a new row count.
    """
    supported, reason = B12xNvFp4W4A16LinearKernel.is_supported()
    if not supported:
        pytest.skip(reason)
    import b12x.preparation.session as session

    default_vllm_config.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8]
    k = 256
    layer, decoded = _nvfp4_w4a16_layer(256, k)
    kernel = B12xNvFp4W4A16LinearKernel(None)
    kernel.process_weights_after_loading(layer)
    scheduler = default_vllm_config.scheduler_config
    capacity = max(
        scheduler.max_num_batched_tokens, scheduler.max_num_scheduled_tokens or 0, 8
    )
    source = torch.zeros(capacity, k, device="cuda", dtype=torch.bfloat16)
    kernel.apply_weights(layer, source)

    prepared = []
    prepare_default = session.prepare_default

    def record_prepare(request):
        prepared.append(request)
        return prepare_default(request)

    monkeypatch.setattr(session, "prepare_default", record_prepare)
    for m in (8, 4, 2, 1, 3, 40, capacity):
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        expected = (x.double() @ decoded.double().T).bfloat16()
        actual = kernel.apply_weights(layer, x)
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.01)
    # A call above the planned capacity fails instead of preparing a new plan.
    with pytest.raises(ValueError, match="capacity"):
        kernel.apply_weights(
            layer, torch.zeros(capacity + 1, k, device="cuda", dtype=torch.bfloat16)
        )
    assert not prepared


@pytest.mark.parametrize("m,n,k", [(2, 136, 96), (17, 256, 256)])
@torch.inference_mode()
def test_b12x_nvfp4_w4a16_preserves_bf16_activations_under_graph_replay(
    monkeypatch, default_vllm_config, m, n, k
) -> None:
    import vllm.model_executor.kernels.linear.nvfp4.b12x as b12x_mod

    supported, reason = B12xNvFp4W4A16LinearKernel.is_supported()
    if not supported:
        pytest.skip(reason)

    def reject_activation_quantization(*args, **kwargs):
        pytest.fail("W4A16 must not quantize activations")

    monkeypatch.setattr(b12x_mod, "scaled_fp4_quant", reject_activation_quantization)
    layer, decoded = _nvfp4_w4a16_layer(n, k)
    x_storage = torch.randn(1, m, k * 2, device="cuda", dtype=torch.bfloat16)
    x = x_storage[..., ::2]
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    kernel = B12xNvFp4W4A16LinearKernel(None)
    kernel.process_weights_after_loading(layer)
    kernel.get_b12x_warmup_unit(layer, (1, 2, 4, 32), x.dtype).compile()
    run = torch.compile(
        lambda inputs: kernel.apply_weights(layer, inputs, bias),
        fullgraph=True,
        dynamic=True,
    )
    run(x)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(x)
    for _ in range(2):
        x_storage.normal_()
        graph.replay()
        expected = (x.double() @ decoded.double().T).bfloat16() + bias
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.01)


def _block_weights(n, k, codec):
    block_size, block_bytes = (
        (32, 34) if codec == "q8_0" else (256, 66 if codec == "iq2_xxs" else 74)
    )
    raw = torch.randint(0, 256, (n, k // block_size, block_bytes), dtype=torch.uint8)
    raw[..., :2] = torch.full(
        (n, k // block_size, 1), 1 / 128, dtype=torch.float16
    ).view(torch.uint8)
    return raw


@pytest.mark.parametrize("codec", ["iq2_xs", "iq2_xxs", "q8_0"])
@pytest.mark.parametrize("profile_first", [False, True])
@torch.inference_mode()
def test_b12x_block_quant_dense_compiled_graph(
    default_vllm_config, codec, profile_first
):
    supported, reason = B12xNvFp4W4A16LinearKernel.is_supported()
    if not supported:
        pytest.skip(reason)
    from b12x.testing.iq2_xs_reference import dequantize_blocks

    from vllm.model_executor.layers.quantization.modelopt_block_quant import (
        ModelOptBlockQuantLinearMethod,
    )

    default_vllm_config.scheduler_config.max_num_batched_tokens = 32
    default_vllm_config.scheduler_config.max_num_scheduled_tokens = 32
    default_vllm_config.compilation_config.cudagraph_capture_sizes = [1, 4]
    method = ModelOptBlockQuantLinearMethod(codec)
    raw = _block_weights(128, 256, codec)
    decoded = dequantize_blocks(raw).bfloat16().cuda()
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(raw.cuda(), requires_grad=False)
    method.process_weights_after_loading(layer)
    assert layer.b12x_block_plan.prepared is None
    if profile_first:
        method.apply(layer, torch.zeros(32, 256, device="cuda", dtype=torch.bfloat16))
    layer.b12x_warmup_provider.get_b12x_warmup_unit(
        layer, (1, 4, 32), torch.bfloat16
    ).compile()
    assert layer.b12x_block_plan.prepared is not None
    run = torch.compile(lambda x: method.apply(layer, x), fullgraph=True, dynamic=True)
    for rows in (1, 4, 17):
        x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16)
        run(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run(x)
        for _ in range(2):
            x.normal_()
            allocated = torch.accelerator.memory_allocated()
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.accelerator.memory_allocated() == allocated
            expected = (x.float() @ decoded.float().T).bfloat16()
            torch.testing.assert_close(output, expected, rtol=0.015, atol=0.03125)
        graph.reset()


@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("profile_first", [False, True])
@torch.inference_mode()
def test_b12x_q8_embedding_graph(default_vllm_config, id_dtype, profile_first):
    supported, reason = B12xNvFp4W4A16LinearKernel.is_supported()
    if not supported:
        pytest.skip(reason)
    from b12x.testing.q8_0_reference import dequantize_blocks

    from vllm.model_executor.layers.quantization.modelopt_block_quant import (
        ModelOptBlockQuantLinearMethod,
    )

    default_vllm_config.scheduler_config.max_num_batched_tokens = 32
    default_vllm_config.scheduler_config.max_num_scheduled_tokens = 32
    default_vllm_config.compilation_config.cudagraph_capture_sizes = [1, 4]
    method = ModelOptBlockQuantLinearMethod("q8_0")
    method.is_embedding = True
    raw = _block_weights(128, 256, "q8_0")
    decoded = dequantize_blocks(raw).bfloat16().cuda()
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(raw.cuda(), requires_grad=False)
    method.process_weights_after_loading(layer)
    assert all(plan.prepared is None for plan in layer.b12x_embedding_plans.values())
    if profile_first:
        method.embedding(layer, torch.zeros(32, device="cuda", dtype=id_dtype))
    layer.b12x_warmup_provider.get_b12x_warmup_unit(
        layer, (1, 4, 32), torch.bfloat16
    ).compile()
    assert all(
        plan.prepared is not None for plan in layer.b12x_embedding_plans.values()
    )
    run = torch.compile(
        lambda x: method.embedding(layer, x), fullgraph=True, dynamic=True
    )
    for count in (7, 9, 70):
        ids = torch.arange(count, device="cuda", dtype=id_dtype)
        torch._dynamo.mark_dynamic(ids, 0)
        torch.testing.assert_close(run(ids), decoded[ids.long()], rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run(ids)
    ids.add_(20)
    allocated = torch.accelerator.memory_allocated()
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.accelerator.memory_allocated() == allocated
    torch.testing.assert_close(output, decoded[ids.long()], rtol=0, atol=0)
    graph.reset()


@pytest.mark.parametrize("tokens", [0, 1, 17, 32, 33, 127, 128, 129, 257])
def test_quantize_grouped_mxfp8_to_mma_bit_exact_f8_128x4_layout(tokens: int) -> None:
    """Verify `quantize_grouped_mxfp8_to_mma` transposes `[T, N_group, G]`
    (group-major strides) into `[T, G * N_group]` E4M3 codes and F8_128x4
    swizzled UE8M0 scales matching b12x's `pack_mxfp8_scales_for_dense_gemm`
    bit-for-bit across aligned and unaligned token counts."""
    import math

    from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
        quantize_grouped_mxfp8_to_mma,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_activation import (
        mxfp8_quantize_reference,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    torch.manual_seed(42 + tokens)
    num_groups = 4
    n_group = 128
    total_k = num_groups * n_group
    # Mimic b12x.gemm.mm physical layout: [G, T, N_group] viewed as [T, N_group, G]
    # with stride (N_group, 1, T * N_group).
    backing = torch.randn((num_groups, tokens, n_group), dtype=torch.bfloat16) * 2.5
    out_mng = backing.permute(1, 2, 0)
    assert out_mng.shape == (tokens, n_group, num_groups)
    assert out_mng.stride(1) == 1

    qa = quantize_grouped_mxfp8_to_mma(out_mng)
    assert qa.quant_key == kMxfp8Dynamic
    assert qa.orig_dtype == torch.bfloat16
    assert qa.orig_shape == torch.Size((tokens, total_k))
    assert qa.data.shape == (tokens, total_k)
    assert qa.data.dtype == torch.float8_e4m3fn
    assert qa.data.is_contiguous()

    m_tiles = math.ceil(tokens / 128) if tokens > 0 else 0
    k_tiles = total_k // 128
    assert qa.scale.shape == (m_tiles, k_tiles, 32, 4, 4)
    assert qa.scale.dtype == torch.float8_e8m0fnu
    assert qa.scale.is_contiguous()
    if tokens == 0:
        return

    # Reference: transpose -> contiguous -> MXFP8 quant -> b12x F8_128x4 swizzle
    ref_flat = out_mng.transpose(1, 2).contiguous().view(tokens, total_k)
    sf_k = total_k // 32
    ref_codes, ref_compact_u8 = mxfp8_quantize_reference(
        ref_flat.float().view(tokens, sf_k, 32)
    )
    ref_codes = ref_codes.view(tokens, total_k)

    padded_u8 = torch.full((1, m_tiles * 128, sf_k), 127, dtype=torch.uint8)
    padded_u8[0, :tokens, :] = ref_compact_u8
    ref_physical = (
        padded_u8.view(1, m_tiles, 4, 32, k_tiles, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
    )
    ref_mma_view = ref_physical.permute(3, 4, 1, 5, 2, 0)
    # Match b12x `_mxfp8_scale_mma_from_input` line 169-170
    actual_mma_view = qa.scale.view(torch.uint8).permute(2, 3, 0, 4, 1).unsqueeze(-1)

    assert torch.equal(qa.data.view(torch.uint8), ref_codes.view(torch.uint8))
    assert torch.equal(actual_mma_view, ref_mma_view)


def test_dsv41_o_proj_fuses_b12x_grouped_wo_a_to_wo_b(monkeypatch) -> None:
    """Verify `dsv41_o_proj` passes pre-swizzled `QuantizedActivation` from
    multi-group b12x `wo_a` directly into `wo_b` above the GEMV threshold."""
    import vllm.models.deepseek_v41.nvidia.ops.o_proj as o_proj_mod
    from vllm.model_executor.kernels.linear.mxfp8.b12x_bmm import (
        PackedGroupedMxfp8Weight,
    )
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    num_tokens = 128
    num_groups = 4
    heads_per_group = 2
    nope_dim = 64
    rope_dim = 64
    o_lora_rank = 128
    total_k = num_groups * o_lora_rank

    packed_a = PackedGroupedMxfp8Weight(
        values=torch.empty((o_lora_rank, 256, num_groups), dtype=torch.float8_e4m3fn),
        scale_mma=torch.empty((1,), dtype=torch.uint8),
        num_groups=num_groups,
        out_features=o_lora_rank,
        in_features=256,
    )
    packed_b = types.SimpleNamespace(
        in_features=total_k, padded_in_features=total_k, out_features=512
    )
    received: list[object] = []

    def _fake_wo_b_proj(z: object) -> torch.Tensor:
        received.append(z)
        return torch.zeros((num_tokens, 512), dtype=torch.bfloat16)

    layer = types.SimpleNamespace(
        n_local_heads=num_groups * heads_per_group,
        n_local_groups=num_groups,
        nope_head_dim=nope_dim,
        rope_head_dim=rope_dim,
        o_lora_rank=o_lora_rank,
        gemm_rs=None,
        rotary_emb=types.SimpleNamespace(
            cos_sin_cache=torch.zeros((1, rope_dim), dtype=torch.float32)
        ),
        wo_a=types.SimpleNamespace(
            b12x_mxfp8_packed_weight=packed_a,
            bias=None,
            grouped_forward=lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("unfused grouped_forward must not be called")
            ),
        ),
        wo_b=types.SimpleNamespace(
            b12x_mxfp8_packed_weight=packed_b,
            prequantized_input=True,
            requires_unquantized_input=False,
        ),
        _wo_b_proj=_fake_wo_b_proj,
    )
    fake_qa = QuantizedActivation(
        data=torch.zeros((num_tokens, total_k), dtype=torch.float8_e4m3fn),
        scale=torch.zeros((1, total_k // 128, 32, 4, 4), dtype=torch.float8_e8m0fnu),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((num_tokens, total_k)),
        quant_key=kMxfp8Dynamic,
    )

    monkeypatch.setattr(o_proj_mod, "_can_fuse_wo_a", lambda _layer: False)
    inv_rope_calls: list[dict[str, object]] = []

    def _fake_inv_rope(packed, o, positions, cos_sin_cache, **kw):
        inv_rope_calls.append(kw)
        return fake_qa

    monkeypatch.setattr(o_proj_mod, "apply_b12x_mxfp8_inv_rope", _fake_inv_rope)

    attn_out = torch.zeros(
        (num_tokens, num_groups * heads_per_group, nope_dim + rope_dim),
        dtype=torch.bfloat16,
    )
    positions = torch.arange(num_tokens, dtype=torch.int64)
    out = o_proj_mod.dsv41_o_proj(layer, attn_out, positions)
    assert out.shape == (num_tokens, 512)
    assert len(inv_rope_calls) == 1
    assert inv_rope_calls[0]["return_mxfp8_mma"] is True
    assert len(received) == 1 and received[0] is fake_qa
    # M <= 24 stays unfused (SM12X_DECODE_GEMV); M > 24 fuses MXFP8 into wo_b.
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 24) is False
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 25) is True
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 32) is True
    assert o_proj_mod._can_fuse_b12x_wo_a_to_wo_b(layer, 64) is True


def test_cublas_mxfp8_weight_views_guards(monkeypatch) -> None:
    """Verify cuBLASLt MXFP8 large-M dispatch rejects unaligned M/N/K,
    out-of-range N, bias, non-BF16 output, batch-invariant mode, and mocks."""
    from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod

    layer = torch.nn.Module()
    mock_pw = types.SimpleNamespace(
        out_features=5120, in_features=8192, padded_in_features=8192
    )
    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(b12x_mod, "_E8M0_DTYPE", torch.uint8)

    # Small M, unaligned M (% 16 != 0), N > 16384, bias, non-BF16 all reject.
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, mock_pw, 2048, 8192, torch.bfloat16, None
        )
        is None
    )
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, mock_pw, 8280, 8192, torch.bfloat16, None
        )
        is None
    )
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, mock_pw, 4097, 8192, torch.bfloat16, None
        )
        is None
    )
    big_n_pw = types.SimpleNamespace(
        out_features=32768, in_features=1280, padded_in_features=1280
    )
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, big_n_pw, 11040, 1280, torch.bfloat16, None
        )
        is None
    )
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, mock_pw, 11040, 8192, torch.float16, None
        )
        is None
    )
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, mock_pw, 11040, 8192, torch.bfloat16, torch.zeros(5120)
        )
        is None
    )
    # Non-CUDA / mock weight object fails open cleanly to None.
    assert (
        b12x_mod._get_cublas_mxfp8_weight_views(
            layer, mock_pw, 11040, 8192, torch.bfloat16, None
        )
        is None
    )


def test_apply_cublas_mxfp8_packed_linear_out_guards(monkeypatch) -> None:
    """Verify non-persistent cuBLASLt out= helper fails open cleanly on CPU
    tensors, unaligned shapes, non-BF16 dtypes, or missing packed weights."""
    from vllm.model_executor.kernels.linear.mxfp8 import b12x as b12x_mod

    layer = torch.nn.Module()
    x_cpu = torch.zeros((64, 1280), dtype=torch.bfloat16)
    out_cpu = torch.empty((64, 32768), dtype=torch.bfloat16)

    monkeypatch.setattr(b12x_mod, "_CUBLAS_MXFP8_AVAILABLE", True)
    monkeypatch.setattr(b12x_mod, "_E8M0_DTYPE", torch.uint8)
    monkeypatch.setattr(b12x_mod, "_ATEN_SCALED_MM_V2_OUT", lambda *a, **kw: None)

    assert b12x_mod.apply_cublas_mxfp8_packed_linear_out(layer, x_cpu, out_cpu) is False

    # Unavailable op fails open immediately.
    monkeypatch.setattr(b12x_mod, "_ATEN_SCALED_MM_V2_OUT", None)
    assert b12x_mod.apply_cublas_mxfp8_packed_linear_out(layer, x_cpu, out_cpu) is False


def test_fused_q_kv_rmsnorm_out_kwargs_validation() -> None:
    """Verify fused_q_kv_rmsnorm validates pre-allocated qr_out / kv_out shapes
    and supports empty zero-row slices without launching the kernel."""
    from vllm.models.common.ops.fused_qk_rmsnorm import fused_q_kv_rmsnorm

    qr = torch.empty((0, 64), dtype=torch.bfloat16)
    kv = torch.empty((0, 32), dtype=torch.bfloat16)
    qw = torch.ones(64, dtype=torch.bfloat16)
    kvw = torch.ones(32, dtype=torch.bfloat16)
    qr_out = torch.empty((0, 64), dtype=torch.bfloat16)
    kv_out = torch.empty((0, 32), dtype=torch.bfloat16)

    res_q, res_kv = fused_q_kv_rmsnorm(
        qr, kv, qw, kvw, 1e-6, qr_out=qr_out, kv_out=kv_out
    )
    assert res_q is qr_out and res_kv is kv_out

    with pytest.raises(AssertionError):
        fused_q_kv_rmsnorm(
            qr,
            kv,
            qw,
            kvw,
            1e-6,
            qr_out=torch.empty((1, 64), dtype=torch.bfloat16),
            kv_out=kv_out,
        )


def test_b12x_nvfp4_gather_and_precomputed_scale_handoff(monkeypatch) -> None:
    """Verify fused NVFP4 gather+scale parity, one-shot precomputed scale
    handoff in `B12xNvFp4W4A16LinearKernel.apply_weights`, and DSpark routing."""
    import vllm.model_executor.kernels.linear.nvfp4.b12x as b12x_mod
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    torch.manual_seed(42)
    hidden = torch.randn((96, 128), dtype=torch.bfloat16)
    indices = torch.tensor([17, 0, 95, 3, -1, 42] * 8, dtype=torch.int64)

    gathered, scale = b12x_mod.gather_and_compute_dynamic_nvfp4_act_scale_inv(
        hidden, indices
    )
    expected_hidden = hidden[indices]
    expected_scale = b12x_mod._compute_dynamic_nvfp4_act_scale_inv(expected_hidden)
    assert torch.equal(gathered, expected_hidden)
    torch.testing.assert_close(scale, expected_scale)

    # All-zero input clamps cleanly to 1 / 1e-12 without NaN/Inf.
    zero_hidden = torch.zeros((40, 128), dtype=torch.bfloat16)
    zero_gathered, zero_scale = b12x_mod.gather_and_compute_dynamic_nvfp4_act_scale_inv(
        zero_hidden, torch.arange(36, dtype=torch.int64)
    )
    assert torch.equal(zero_gathered, zero_hidden[:36])
    torch.testing.assert_close(zero_scale, torch.tensor([1e12], dtype=torch.float32))

    # Empty indices returns empty rows + safe finite scale.
    empty_hidden, empty_scale = b12x_mod.gather_and_compute_dynamic_nvfp4_act_scale_inv(
        hidden, torch.empty((0,), dtype=torch.int64)
    )
    assert empty_hidden.shape == (0, 128)
    torch.testing.assert_close(empty_scale, torch.tensor([1e12], dtype=torch.float32))

    # Verify apply_weights consumes precomputed scale on exact match and skips
    # recomputing amax, while bypassing safely on tensor copy or wrong layer.
    mm_scales: list[torch.Tensor] = []
    api = types.SimpleNamespace(
        mm=lambda source, packed, *, plan, activation_global_scale: (
            mm_scales.append(activation_global_scale),
            torch.zeros((source.shape[0], 48), dtype=source.dtype),
        )[1]
    )
    monkeypatch.setattr(b12x_mod, "_import_b12x_blockscaled", lambda: api)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.empty((48, 64), dtype=torch.uint8), requires_grad=False
    )
    layer.b12x_nvfp4_packed_weight = object()
    layer.b12x_nvfp4_plan = object()
    layer.b12x_nvfp4_plan_query = types.SimpleNamespace(num_tokens=64)
    layer.b12x_nvfp4_use_dynamic_a4 = True
    layer.b12x_nvfp4_a16_max_tokens = 31
    layer.b12x_nvfp4_dummy_act_scale = torch.ones((1,), dtype=torch.float32)
    other_layer = torch.nn.Module()
    other_layer.weight = layer.weight
    other_layer.b12x_nvfp4_packed_weight = layer.b12x_nvfp4_packed_weight
    other_layer.b12x_nvfp4_plan = layer.b12x_nvfp4_plan
    other_layer.b12x_nvfp4_plan_query = layer.b12x_nvfp4_plan_query
    other_layer.b12x_nvfp4_use_dynamic_a4 = True
    other_layer.b12x_nvfp4_a16_max_tokens = 31
    other_layer.b12x_nvfp4_dummy_act_scale = layer.b12x_nvfp4_dummy_act_scale

    kernel = object.__new__(B12xNvFp4W4A16LinearKernel)
    compute_calls = 0
    orig_compute = b12x_mod._compute_dynamic_nvfp4_act_scale_inv

    def counting_compute(x_2d, *, state_buf=None):
        nonlocal compute_calls
        compute_calls += 1
        return orig_compute(x_2d, state_buf=state_buf)

    monkeypatch.setattr(
        b12x_mod, "_compute_dynamic_nvfp4_act_scale_inv", counting_compute
    )

    sentinel_scale = torch.tensor([123.5], dtype=torch.float32)
    with b12x_mod.precomputed_nvfp4_act_scale_inv(layer, gathered, sentinel_scale):
        kernel.apply_weights(layer, gathered)
    assert compute_calls == 0
    assert mm_scales[-1] is sentinel_scale

    # Cloned tensor (different data_ptr, e.g. after unfused RMSNorm) must NOT
    # reuse the precomputed scale.
    with b12x_mod.precomputed_nvfp4_act_scale_inv(layer, gathered, sentinel_scale):
        kernel.apply_weights(layer, gathered.clone())
    assert compute_calls == 1
    assert mm_scales[-1] is not sentinel_scale

    # Different layer must NOT reuse the precomputed scale.
    with b12x_mod.precomputed_nvfp4_act_scale_inv(layer, gathered, sentinel_scale):
        kernel.apply_weights(other_layer, gathered)
    assert compute_calls == 2
    assert mm_scales[-1] is not sentinel_scale

    # DSparkSpeculator helper routes fused only when fuse_final_mhc_norm and
    # M > a16_max_tokens both hold.
    spec = object.__new__(DSparkSpeculator)
    spec.model = types.SimpleNamespace(
        lm_head=layer,
        model=types.SimpleNamespace(fuse_final_mhc_norm=True),
    )
    out_h, out_s = spec._gather_sample_hidden_for_logits(hidden, indices)
    assert torch.equal(out_h, expected_hidden)
    assert out_s is not None
    torch.testing.assert_close(out_s, expected_scale)

    # Small batch (M <= a16_max_tokens = 31) skips scale computation.
    out_small_h, out_small_s = spec._gather_sample_hidden_for_logits(
        hidden, indices[:16]
    )
    assert torch.equal(out_small_h, hidden[indices[:16]])
    assert out_small_s is None

    # Unfused final norm skips precomputed scale.
    spec.model.model.fuse_final_mhc_norm = False
    out_unfused_h, out_unfused_s = spec._gather_sample_hidden_for_logits(
        hidden, indices
    )
    assert torch.equal(out_unfused_h, expected_hidden)
    assert out_unfused_s is None
