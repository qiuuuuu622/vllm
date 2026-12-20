# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MXFP8 linear kernel selection logic (CPU-only)

Run `pytest tests/kernels/quantization/test_mxfp8_kernel_selection.py`.
"""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.model_executor.kernels.linear import (
    AiterFlyDSLMxfp8LinearKernel,
    AiterTritonMxfp8LinearKernel,
    EmulationMxfp8LinearKernel,
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
    FlashInferTrtllmMxfp8LinearKernel,
    HummingMxfp8LinearKernel,
    MarlinMxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
    RocmDotScaledMxfp8LinearKernel,
    TorchMxFp8LinearKernel,
    init_mxfp8_linear_kernel,
)
from vllm.model_executor.layers.quantization.quark.schemes.quark_ocp_mx import (
    QuarkOCP_MX,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.platforms import PlatformEnum
from vllm.platforms.interface import DeviceCapability

pytestmark = pytest.mark.cpu_test

# Kernels backed by FlashInfer mm_mxfp8, which requires N, K >= 128 and
# K % 32 == 0.
_MM_MXFP8_KERNELS = [
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
]

_SUPPORTED_SHAPE = (4096, 4096)
# (N, K): N < 128, K < 128, K % 32 != 0.
_UNSUPPORTED_SHAPES = [(64, 4096), (4096, 64), (4096, 4112)]

# (N, K) with N < 128 or K < 128, which only Marlin runs.
_MARLIN_ONLY_SHAPES = [(32, 256), (64, 256), (96, 256), (256, 64)]
# (N, K): N <= 0, K <= 0, K % 32 != 0.
_MARLIN_UNSUPPORTED_SHAPES = [(0, 256), (256, 0), (256, 100)]

_SELECTION_CASES = [
    (100, (128, 128), FlashInferCutedslMxfp8LinearKernel),
    (100, (130, 256), FlashInferCutedslMxfp8LinearKernel),
    (103, (128, 128), FlashInferCutedslMxfp8LinearKernel),
    (103, (130, 256), FlashInferCutedslMxfp8LinearKernel),
    (120, (128, 128), FlashInferCutlassMxfp8LinearKernel),
    (120, (130, 256), MarlinMxfp8LinearKernel),
    (121, (128, 128), FlashInferCutlassMxfp8LinearKernel),
    (121, (130, 256), MarlinMxfp8LinearKernel),
    *[
        (capability, shape, MarlinMxfp8LinearKernel)
        for capability in (100, 103, 120, 121)
        for shape in _MARLIN_ONLY_SHAPES
    ],
]


@pytest.mark.parametrize("kernel_cls", _MM_MXFP8_KERNELS)
def test_mm_mxfp8_kernels_accept_supported_shape(kernel_cls):
    config = Mxfp8LinearLayerConfig(weight_shape=_SUPPORTED_SHAPE)
    can_implement, reason = kernel_cls.can_implement(config)
    assert can_implement, reason


@pytest.mark.parametrize("kernel_cls", _MM_MXFP8_KERNELS)
@pytest.mark.parametrize("weight_shape", _UNSUPPORTED_SHAPES)
def test_mm_mxfp8_kernels_reject_unsupported_shape(kernel_cls, weight_shape):
    config = Mxfp8LinearLayerConfig(weight_shape=weight_shape)
    can_implement, reason = kernel_cls.can_implement(config)
    assert not can_implement
    assert reason


@pytest.mark.parametrize("weight_shape", _MARLIN_UNSUPPORTED_SHAPES)
def test_marlin_mxfp8_rejects_unsupported_shape(weight_shape):
    config = Mxfp8LinearLayerConfig(weight_shape=weight_shape)
    can_implement, reason = MarlinMxfp8LinearKernel.can_implement(config)
    assert not can_implement
    assert reason


@contextmanager
def _patch_cuda_platform(capability: int):
    """Patch the platform so kernel selection runs as on a CUDA GPU with the
    given compute capability. The FlashInfer and Marlin kernels report as
    supported, CuTe-DSL only on SM100/103."""
    with (
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.platforms.current_platform.get_device_capability",
            return_value=DeviceCapability(capability // 10, capability % 10),
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.current_platform."
            "is_device_capability_family",
            side_effect=lambda cap, device_id=0: cap // 10 == capability // 10,
        ),
        patch.object(
            FlashInferCutedslMxfp8LinearKernel,
            "is_supported",
            return_value=(capability in (100, 103), None),
        ),
        patch.object(
            FlashInferCutlassMxfp8LinearKernel,
            "is_supported",
            return_value=(True, None),
        ),
        patch.object(
            MarlinMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
    ):
        platform._enum = PlatformEnum.CUDA
        yield


@pytest.mark.parametrize(
    ("capability", "expected"),
    [(100, True), (103, True), (120, False), (121, False)],
)
def test_cutlass_mxfp8_requires_aligned_n_only_on_sm12x(capability, expected):
    """(130, 256) passes the generic mm_mxfp8 limits. Only the SM12x CUTLASS
    backend needs N % 32 == 0, so SM100/103 must keep accepting it."""
    config = Mxfp8LinearLayerConfig(weight_shape=(130, 256))
    with _patch_cuda_platform(capability):
        can_implement, _ = FlashInferCutlassMxfp8LinearKernel.can_implement(config)
    assert can_implement == expected


@pytest.mark.parametrize(
    ("capability", "weight_shape", "expected_kernel_cls"), _SELECTION_CASES
)
def test_init_mxfp8_linear_kernel(capability, weight_shape, expected_kernel_cls):
    """A layer that mm_mxfp8 cannot handle must fall through to the next
    kernel in the CUDA priority list instead of being selected and failing
    in apply_weights."""
    with _patch_cuda_platform(capability):
        kernel = init_mxfp8_linear_kernel(weight_shape=weight_shape)

    assert isinstance(kernel, expected_kernel_cls)
    assert kernel.config == Mxfp8LinearLayerConfig(weight_shape=weight_shape)


@pytest.mark.parametrize(
    ("capability", "linear_backend", "expected_kernel_cls"),
    [
        (80, "auto", EmulationMxfp8LinearKernel),
        (90, "auto", HummingMxfp8LinearKernel),
        (100, "auto", EmulationMxfp8LinearKernel),
        (100, "flashinfer_cutedsl", EmulationMxfp8LinearKernel),
    ],
)
def test_batch_invariance_selects_batch_invariant_kernel(
    monkeypatch, capability, linear_backend, expected_kernel_cls
):
    """Marlin (SM80 default) and FlashInfer (SM100 default) tile by row count,
    so VLLM_BATCH_INVARIANT must not select them, even when requested. SM90
    must keep Humming, its default, instead of falling to Emulation."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with (
        _patch_cuda_platform(capability),
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value=linear_backend,
        ),
        patch(
            "vllm.model_executor.layers.quantization.utils.humming.priority."
            "prefers_humming",
            return_value=capability == 90,
        ),
        patch.object(
            HummingMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
        # The real one probes the device through the Humming library.
        patch.object(
            HummingMxfp8LinearKernel, "executed_activation_key", return_value=None
        ),
    ):
        kernel = init_mxfp8_linear_kernel(weight_shape=_SUPPORTED_SHAPE)

    assert type(kernel) is expected_kernel_cls


# (N, K) that the patched AITER config lookup reports as tuned.
_AITER_TUNED_SHAPE = (1536, 6144)


@contextmanager
def _patch_rocm_platform(linear_backend: str = "auto"):
    """Patch the platform so kernel selection runs as on a CDNA4 GPU under
    `linear_backend`. AITER Triton and the native MXFP8 kernel report as
    supported, AITER FlyDSL as not; AITER has tuned configs only for
    _AITER_TUNED_SHAPE."""
    with (
        patch("vllm.model_executor.kernels.linear.current_platform") as platform,
        patch(
            "vllm.model_executor.kernels.linear._get_linear_backend",
            return_value=linear_backend,
        ),
        patch.object(
            AiterFlyDSLMxfp8LinearKernel, "is_supported", return_value=(False, "")
        ),
        patch.object(
            AiterTritonMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch.object(
            RocmDotScaledMxfp8LinearKernel, "is_supported", return_value=(True, None)
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.aiter.rocm_aiter_ops."
            "is_triton_gemm_afp8wfp8_tuned",
            side_effect=lambda n, k: (n, k) == _AITER_TUNED_SHAPE,
        ),
    ):
        platform._enum = PlatformEnum.ROCM
        yield


@pytest.mark.parametrize(
    ("weight_shape", "expected_kernel_cls"),
    [
        (_AITER_TUNED_SHAPE, AiterTritonMxfp8LinearKernel),
        ((1056, 4128), RocmDotScaledMxfp8LinearKernel),
    ],
)
def test_init_mxfp8_linear_kernel_rocm(weight_shape, expected_kernel_cls):
    """AITER is preferred on ROCm only for the (N, K) it has tuned configs for;
    every other shape falls through to the native dot_scaled kernel."""
    with _patch_rocm_platform():
        kernel = init_mxfp8_linear_kernel(weight_shape=weight_shape)

    assert isinstance(kernel, expected_kernel_cls)


def test_init_mxfp8_linear_kernel_rocm_monokernel():
    """--monokernel reads the checkpoint's 32x32 block scales, so a tuned shape
    stays on the native kernel, which keeps them."""
    with (
        _patch_rocm_platform(),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.aiter._monokernel_enabled",
            return_value=True,
        ),
    ):
        kernel = init_mxfp8_linear_kernel(weight_shape=_AITER_TUNED_SHAPE)

    assert isinstance(kernel, RocmDotScaledMxfp8LinearKernel)


def test_aiter_mxfp8_not_supported_when_batch_invariant():
    """The tuned decode configs split K, so batch-invariant runs must use a
    different kernel."""
    with (
        patch("vllm.model_executor.kernels.linear.mxfp8.aiter.current_platform") as p,
        patch("vllm.model_executor.kernels.linear.mxfp8.aiter.envs") as envs,
    ):
        p.is_rocm.return_value = True
        p.supports_mx.return_value = True
        envs.VLLM_BATCH_INVARIANT = True
        is_supported, reason = AiterTritonMxfp8LinearKernel.is_supported()
    assert not is_supported
    assert reason is not None and "batch invariant" in reason


_AITER_FLYDSL_TUNED_SHAPE = (2560, 6144)
_AITER_FLYDSL_UNTUNED_SHAPE = (4992, 6144)


@contextmanager
def _patch_rocm_gfx950(linear_backend: str = "auto"):
    """Patch the platform so kernel selection runs as on gfx950 with AITER
    linear enabled and AITER MXFP8 configs tuned for `_AITER_FLYDSL_TUNED_SHAPE`."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear import (
        AiterFlyDSLMxfp8LinearKernel,
        RocmDotScaledMxfp8LinearKernel,
    )

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (
            patch("vllm.model_executor.kernels.linear.current_platform") as platform,
            patch(
                "vllm.model_executor.kernels.linear._get_linear_backend",
                return_value=linear_backend,
            ),
            patch(
                "vllm.model_executor.kernels.linear.mxfp8.aiter.current_platform"
            ) as aiter_platform,
            patch.object(rocm_aiter_ops, "is_linear_enabled", return_value=True),
            patch.object(
                rocm_aiter_ops,
                "is_mxfp8_bpreshuffle_gemm_tuned",
                side_effect=lambda n, k: (n, k) == _AITER_FLYDSL_TUNED_SHAPE,
            ),
            patch.object(
                RocmDotScaledMxfp8LinearKernel,
                "is_supported",
                return_value=(True, None),
            ),
            patch.object(
                AiterTritonMxfp8LinearKernel, "is_supported", return_value=(True, None)
            ),
            patch.object(
                rocm_aiter_ops, "is_triton_gemm_afp8wfp8_tuned", return_value=False
            ),
        ):
            platform._enum = PlatformEnum.ROCM
            aiter_platform.is_rocm.return_value = True
            aiter_platform.supports_mx.return_value = True
            yield AiterFlyDSLMxfp8LinearKernel, RocmDotScaledMxfp8LinearKernel
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.parametrize(
    ("linear_backend", "untuned_cls"),
    [("auto", RocmDotScaledMxfp8LinearKernel), ("aiter", AiterTritonMxfp8LinearKernel)],
)
def test_rocm_mxfp8_aiter_flydsl_claims_only_tuned_shapes(
    monkeypatch, linear_backend, untuned_cls
):
    """AITER FlyDSL takes the tuned (N, K); an untuned one falls through to the
    native kernel, or to AITER Triton under --linear-backend=aiter."""
    with _patch_rocm_gfx950(linear_backend) as (aiter_cls, triton_cls):
        tuned = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_TUNED_SHAPE)
        untuned = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_UNTUNED_SHAPE)
    assert type(tuned) is aiter_cls
    assert type(untuned) is untuned_cls


def test_rocm_mxfp8_aiter_flydsl_off_under_batch_invariance(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with _patch_rocm_gfx950() as (_, triton_cls):
        kernel = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_TUNED_SHAPE)
    assert type(kernel) is triton_cls


def test_rocm_mxfp8_aiter_flydsl_rejects_non_bf16_and_bmm(monkeypatch):
    with _patch_rocm_gfx950() as (aiter_cls, triton_cls):
        bmm = Mxfp8LinearLayerConfig(
            weight_shape=_AITER_FLYDSL_TUNED_SHAPE, bmm_batch_size=2
        )
        assert not aiter_cls.can_implement(bmm)[0]
        torch.set_default_dtype(torch.float16)
        kernel = init_mxfp8_linear_kernel(weight_shape=_AITER_FLYDSL_TUNED_SHAPE)
    assert type(kernel) is triton_cls


def test_rocm_mxfp8_aiter_flydsl_tuned_lookup_failure_is_untuned():
    """A failing AITER tuned-config lookup reports the shape as untuned
    instead of failing kernel selection."""
    import sys

    from vllm._aiter_ops import rocm_aiter_ops

    fake = MagicMock()
    fake.get_mxscale_bpreshuffle_config.side_effect = KeyError("gfx")
    lookup = rocm_aiter_ops.is_mxfp8_bpreshuffle_gemm_tuned.__wrapped__
    with (
        patch.dict(sys.modules, {"aiter.ops.gemm_op_a8w8": fake}),
        patch("vllm._aiter_ops.current_platform") as platform,
    ):
        platform.is_rocm.return_value = True
        assert lookup(*_AITER_FLYDSL_TUNED_SHAPE) is False


@pytest.mark.parametrize("activation_key", [None, kMxfp8Dynamic])
def test_quark_mxfp8_preserves_activation_precision(activation_key, dist_init):
    """A weight-only Quark layer must not acquire FP8 activations on SM100."""
    scheme = QuarkOCP_MX(kMxfp8Static, activation_key)
    layer = torch.nn.Module()
    with _patch_cuda_platform(100):
        scheme.create_weights(
            layer,
            output_partition_sizes=[128],
            input_size_per_partition=128,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )
    expected = (
        MarlinMxfp8LinearKernel
        if activation_key is None
        else FlashInferCutedslMxfp8LinearKernel
    )
    assert isinstance(scheme.ocp_mx_linear, expected)


@pytest.mark.parametrize("capability", [100, 103, 120, 121])
def test_mxfp8_weight_only_skips_activation_quantization(capability):
    with _patch_cuda_platform(capability):
        kernel = init_mxfp8_linear_kernel(
            weight_shape=(128, 128), activation_quant_key=None
        )
    assert isinstance(kernel, MarlinMxfp8LinearKernel)


def test_mxfp8_weight_only_emulation_fallback(monkeypatch):
    monkeypatch.setenv(
        "VLLM_DISABLED_KERNELS",
        "MarlinMxfp8LinearKernel,FlashInferCutedslMxfp8LinearKernel,"
        "FlashInferCutlassMxfp8LinearKernel,B12xMxfp8LinearKernel",
    )
    with _patch_cuda_platform(100):
        kernel = init_mxfp8_linear_kernel(
            weight_shape=(128, 128), activation_quant_key=None
        )
    assert isinstance(kernel, EmulationMxfp8LinearKernel)


@pytest.mark.parametrize(
    ("backend", "kernel_cls"),
    [
        ("flashinfer_cutlass", FlashInferCutlassMxfp8LinearKernel),
        ("flashinfer_cutedsl", FlashInferCutedslMxfp8LinearKernel),
        ("flashinfer_trtllm", FlashInferTrtllmMxfp8LinearKernel),
        ("humming", HummingMxfp8LinearKernel),
        ("torch", TorchMxFp8LinearKernel),
    ],
)
def test_mxfp8_weight_only_rejects_forced_w8a8_backend(backend, kernel_cls):
    config = VllmConfig(kernel_config=KernelConfig(linear_backend=backend))
    with (
        set_current_vllm_config(config),
        _patch_cuda_platform(100),
        patch.object(kernel_cls, "is_supported", return_value=(True, None)),
        pytest.raises(ValueError, match="quantization scheme"),
    ):
        init_mxfp8_linear_kernel(weight_shape=(128, 128), activation_quant_key=None)


def test_sm120_mxfp8_b12x_hybrid_opt_in_and_guards(monkeypatch):
    """VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID defaults OFF and only activates
    on SM12x with K % 128 == 0, non-batch-invariant, and FlashInfer support."""
    # Default OFF -> stays on "cutlass" even on SM120.
    monkeypatch.delenv("VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    with (
        _patch_cuda_platform(120),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.current_platform."
            "is_cuda",
            return_value=True,
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer."
            "has_flashinfer_b12x_mxfp8_hybrid",
            return_value=True,
        ),
    ):
        k_off = FlashInferCutlassMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(12288, 7168))
        )
        assert k_off._mm_backend == "cutlass"

    # Opt-in ON on SM120 with K % 128 == 0 -> selects "b12x_cutlass".
    monkeypatch.setenv("VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID", "1")
    with (
        _patch_cuda_platform(120),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.current_platform."
            "is_cuda",
            return_value=True,
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer."
            "has_flashinfer_b12x_mxfp8_hybrid",
            return_value=True,
        ),
    ):
        k_on = FlashInferCutlassMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(12288, 7168))
        )
        assert k_on._mm_backend == "b12x_cutlass"
        # K % 128 != 0 falls back to "cutlass".
        k_unaligned = FlashInferCutlassMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(256, 160))
        )
        assert k_unaligned._mm_backend == "cutlass"

    # SM100 stays on "cutlass" even with env var enabled.
    with (
        _patch_cuda_platform(100),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.current_platform."
            "is_cuda",
            return_value=True,
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer."
            "has_flashinfer_b12x_mxfp8_hybrid",
            return_value=True,
        ),
    ):
        k_sm100 = FlashInferCutlassMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(12288, 7168))
        )
        assert k_sm100._mm_backend == "cutlass"

    # Older FlashInfer lacking b12x_cutlass falls back safely to "cutlass".
    with (
        _patch_cuda_platform(120),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.current_platform."
            "is_cuda",
            return_value=True,
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer."
            "has_flashinfer_b12x_mxfp8_hybrid",
            return_value=False,
        ),
    ):
        k_fallback = FlashInferCutlassMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(12288, 7168))
        )
        assert k_fallback._mm_backend == "cutlass"

    # Batch-invariant mode stays on "cutlass".
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    with (
        _patch_cuda_platform(120),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.current_platform."
            "is_cuda",
            return_value=True,
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer."
            "has_flashinfer_b12x_mxfp8_hybrid",
            return_value=True,
        ),
    ):
        k_bi = FlashInferCutlassMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(12288, 7168))
        )
        assert k_bi._mm_backend == "cutlass"

    # apply_weights forwards backend="b12x_cutlass" to vllm_flashinfer.mm_mxfp8.
    seen_backends: list[str] = []

    def _fake_mm_mxfp8(a, b, a_sf, b_sf, *, out_dtype, backend):
        seen_backends.append(backend)
        return torch.zeros((a.shape[0], b.shape[1]), dtype=out_dtype)

    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.output_size_per_partition = 128
    layer.weight = torch.nn.Parameter(
        torch.zeros((128, 256), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.zeros((128 * 8,), dtype=torch.uint8), requires_grad=False
    )
    x = torch.zeros((16, 256), dtype=torch.bfloat16)
    with (
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.mxfp8_e4m3_quantize",
            return_value=(
                torch.zeros((16, 256), dtype=torch.float8_e4m3fn),
                torch.zeros((128 * 8,), dtype=torch.uint8),
            ),
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer.mm_mxfp8",
            side_effect=_fake_mm_mxfp8,
        ),
    ):
        out = k_on.apply_weights(layer, x)
    assert out.shape == (16, 128)
    assert seen_backends == ["b12x_cutlass"]


def test_flashinfer_cutlass_apply_weights_out_direct_and_fallbacks(monkeypatch):
    """FlashInferCutlassMxfp8LinearKernel.apply_weights supports optional out=:
    - padded_n == N, bias is None, contiguous out -> zero-copy mm_mxfp8_out
    - padded_n != N, bias != None, or non-contiguous out -> mm_mxfp8 + copy
    - supports pre-quantized QuantizedActivation(kMxfp8Dynamic) without requant."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

    monkeypatch.delenv("VLLM_SM120_MXFP8_FLASHINFER_B12X_HYBRID", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    with _patch_cuda_platform(120):
        kernel = FlashInferCutlassMxfp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=(128, 256))
        )

    def _make_layer(n_logical: int, n_padded: int, k: int = 256):
        layer = torch.nn.Module()
        layer.params_dtype = torch.bfloat16
        layer.output_size_per_partition = n_logical
        layer.weight = torch.nn.Parameter(
            torch.zeros((n_padded, k), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        m_tiles = (n_padded + 127) // 128
        k_tiles = k // 128
        layer.weight_scale = torch.nn.Parameter(
            torch.zeros((m_tiles * k_tiles * 512,), dtype=torch.uint8),
            requires_grad=False,
        )
        return layer

    calls: list[tuple[str, tuple[int, ...], str]] = []

    def _fake_mm_mxfp8(a, b, a_sf, b_sf, *, out_dtype, backend):
        calls.append(("mm_mxfp8", (a.shape[0], b.shape[1]), backend))
        vals = torch.arange(
            a.shape[0] * b.shape[1], dtype=torch.float32
        ).reshape(a.shape[0], b.shape[1])
        return vals.to(out_dtype)

    def _fake_mm_mxfp8_out(a, b, a_sf, b_sf, out, *, out_dtype, backend):
        calls.append(("mm_mxfp8_out", tuple(out.shape), backend))
        vals = (
            torch.arange(out.numel(), dtype=torch.float32).reshape(out.shape) + 7.0
        )
        out.copy_(vals.to(out_dtype))

    qa = QuantizedActivation(
        data=torch.zeros((16, 256), dtype=torch.float8_e4m3fn),
        scale=torch.zeros((1 * 2 * 512,), dtype=torch.uint8),
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((16, 256)),
        quant_key=kMxfp8Dynamic,
    )

    with (
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.mxfp8_e4m3_quantize",
            side_effect=AssertionError("must not requantize prequantized QA"),
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer."
            "mm_mxfp8",
            side_effect=_fake_mm_mxfp8,
            create=True,
        ),
        patch(
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer.vllm_flashinfer."
            "mm_mxfp8_out",
            side_effect=_fake_mm_mxfp8_out,
            create=True,
        ),
    ):
        # 1. Direct zero-copy into contiguous out when padded_n == N and bias is None.
        layer_aligned = _make_layer(128, 128)
        dst = torch.empty((16, 128), dtype=torch.bfloat16)
        ret = kernel.apply_weights(layer_aligned, qa, bias=None, out=dst)
        assert ret is dst
        assert calls[-1] == ("mm_mxfp8_out", (16, 128), "cutlass")
        expected_direct = (
            torch.arange(16 * 128, dtype=torch.float32).reshape(16, 128) + 7.0
        ).to(torch.bfloat16)
        assert torch.equal(dst, expected_direct)

        # 2. padded_n != N (e.g. N=144 -> padded_n=160) falls back cleanly.
        layer_padded = _make_layer(144, 160)
        dst_pad = torch.empty((16, 144), dtype=torch.bfloat16)
        ret_pad = kernel.apply_weights(layer_padded, qa, bias=None, out=dst_pad)
        assert ret_pad is dst_pad
        assert calls[-1] == ("mm_mxfp8", (16, 160), "cutlass")
        expected_pad = (
            torch.arange(16 * 160, dtype=torch.float32).reshape(16, 160)[:, :144]
        ).to(torch.bfloat16)
        assert torch.equal(dst_pad, expected_pad)

        # 3. bias != None falls back cleanly and adds bias into out.
        bias = torch.ones((128,), dtype=torch.bfloat16)
        dst_bias = torch.empty((16, 128), dtype=torch.bfloat16)
        ret_bias = kernel.apply_weights(layer_aligned, qa, bias=bias, out=dst_bias)
        assert ret_bias is dst_bias
        assert calls[-1] == ("mm_mxfp8", (16, 128), "cutlass")
        expected_bias = (
            torch.arange(16 * 128, dtype=torch.float32)
            .reshape(16, 128)
            .to(torch.bfloat16)
            + bias
        )
        assert torch.equal(dst_bias, expected_bias)

        # 4. Non-contiguous out falls back cleanly.
        dst_nc = torch.empty((16, 256), dtype=torch.bfloat16)[:, :128]
        assert not dst_nc.is_contiguous()
        ret_nc = kernel.apply_weights(layer_aligned, qa, bias=None, out=dst_nc)
        assert ret_nc is dst_nc
        assert calls[-1] == ("mm_mxfp8", (16, 128), "cutlass")

        # 5. Shape / dtype mismatch fails loudly.
        with pytest.raises(AssertionError, match="out shape"):
            kernel.apply_weights(
                layer_aligned, qa, out=torch.empty((16, 64), dtype=torch.bfloat16)
            )
        with pytest.raises(AssertionError, match="out dtype"):
            kernel.apply_weights(
                layer_aligned, qa, out=torch.empty((16, 128), dtype=torch.float32)
            )
