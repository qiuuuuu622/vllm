# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only PTPC occupancy decisions and resource bounds."""

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear.cost_model import DeviceSpec
from vllm.model_executor.kernels.linear.cute_dsl import (
    fp8_ptpc_gemm as ptpc_mod,
)
from vllm.model_executor.kernels.linear.cute_dsl._fp8_ptpc_config import (
    max_rows_for_shape,
    select_config,
)
from vllm.model_executor.kernels.linear.cute_dsl._fp8_ptpc_layout import (
    PtpcConfig,
    PtpcLayout,
)
from vllm.model_executor.kernels.linear.scaled_mm import cutlass as cutlass_mod
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
    CutlassFP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import (  # noqa: E501
    CompressedTensorsW8A8Fp8,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.modelopt import (
    CkptCtx,
    ModelOptLinearMethod,
    QuantSpec,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerTensorOnlineLinearMethod,
    Fp8PtpcOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kFp8StaticTokenSym,
)
from vllm.model_executor.utils import weights_already_processed

# RTX 6000D: SM120 with 156 SMs.
RTX_6000D = DeviceSpec(156, 102400, 101376, 65536, 1536, 128 << 20, 1.792e12, 2.43e9)


@pytest.mark.parametrize(
    "n,k,tiles,expected",
    [
        (2624, 6144, 1, PtpcConfig(1, 4, 4, b_tiles_n=2)),
        (4096, 2048, 6, PtpcConfig(1, 4, 1)),
        (16384, 2048, 8, PtpcConfig(2, 2, 1, b_tiles_n=2)),
        (6144, 12288, 4, PtpcConfig(2, 2, 3, b_tiles_n=2)),
        (4098, 2048, 1, None),
        (4096, 100, 1, None),
    ],
)
def test_occupancy_policy_preserves_6000d_configurations(n, k, tiles, expected):
    config = select_config(n, k, tiles, RTX_6000D)
    assert config == expected
    if config is not None:
        layout = PtpcLayout(n, k, tiles, config)
        assert layout.smem_bytes() <= 101376
        assert 128 <= layout.threads <= 256
        assert k % (layout.splits * layout.cta_k) == 0


def test_insufficient_shared_memory_has_no_eligible_config():
    tiny = replace(RTX_6000D, smem_per_sm=2048, smem_per_block=1024)
    assert select_config(4096, 2048, 1, tiny) is None


@pytest.mark.parametrize(
    "n,k,rows", [(4096, 6144, 32), (4096, 2048, 48), (8192, 512, 64)]
)
def test_warmup_covers_the_dispatch_row_limit(n, k, rows):
    assert max_rows_for_shape(n, k) == rows
    assert select_config(n, k, rows // 8, RTX_6000D) is not None


class _FakeCudaTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        device_index: int = 0,
        dtype: torch.dtype = torch.float8_e4m3fn,
    ) -> None:
        self.shape = shape
        self.is_cuda = True
        self.device = torch.device("cuda", device_index)
        self.dtype = dtype


@pytest.fixture
def fake_sm120_ptpc(monkeypatch: pytest.MonkeyPatch):
    """Simulate SM120 CUDA support on CPU and capture PTPC warmup registrations."""
    monkeypatch.setattr(cutlass_mod, "cutlass_fp8_supported", lambda: True)
    monkeypatch.setattr(ptpc_mod.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        ptpc_mod.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    monkeypatch.setattr(ptpc_mod.current_platform, "is_arch_support_pdl", lambda: True)
    ptpc_mod.is_fp8_ptpc_gemm_supported.cache_clear()
    ptpc_mod._is_pdl_supported.cache_clear()

    real_zeros = torch.zeros
    counter_allocs: list[tuple[tuple[int, ...], torch.dtype, torch.device]] = []

    def _fake_zeros(*size, dtype=None, device=None, **kwargs):
        if isinstance(device, torch.device) and device.type == "cuda":
            shape = size[0] if len(size) == 1 and isinstance(size[0], tuple) else size
            counter_allocs.append((tuple(shape), dtype, device))
            return real_zeros(*size, dtype=dtype, device="cpu", **kwargs)
        return real_zeros(*size, dtype=dtype, device=device, **kwargs)

    monkeypatch.setattr(cutlass_mod.torch, "zeros", _fake_zeros)

    registrations: list[dict[str, object]] = []
    monkeypatch.setattr(
        ptpc_mod.fp8_ptpc_kernel,
        "register_warmup",
        lambda **kwargs: registrations.append(kwargs),
    )
    yield registrations, counter_allocs
    ptpc_mod.is_fp8_ptpc_gemm_supported.cache_clear()
    ptpc_mod._is_pdl_supported.cache_clear()


def _make_cutlass_fp8_kernel(
    *,
    logical_n: int,
    logical_k: int,
    weight_key=kFp8StaticChannelSym,
    act_key=kFp8DynamicTokenSym,
    out_dtype: torch.dtype = torch.bfloat16,
) -> CutlassFP8ScaledMMLinearKernel:
    cfg = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=weight_key,
        activation_quant_key=act_key,
        weight_shape=(logical_n, logical_k),
        input_dtype=out_dtype,
        out_dtype=out_dtype,
    )
    with set_current_vllm_config(VllmConfig()):
        return CutlassFP8ScaledMMLinearKernel(
            cfg, ("weight", "weight_scale", "input_scale", "input_scale_ub")
        )


@pytest.mark.parametrize("with_bias", [False, True])
def test_preprocessed_cutlass_fp8_registers_warmup_and_inits_counters(
    fake_sm120_ptpc, with_bias: bool
):
    """Weight-cache loads (`weights_already_processed`) must register PTPC
    warmup keys using the post-processed `(K_pad, N_pad)` shape and initialize
    `_ptpc_counters` without mutating weights or overwriting logical width."""
    registrations, counter_allocs = fake_sm120_ptpc
    # Logical N=2626 was padded on the daemon to 2640; weight is already (K, N_pad).
    kernel = _make_cutlass_fp8_kernel(logical_n=2626, logical_k=6144)
    weight = _FakeCudaTensor((6144, 2640), device_index=2)
    layer = SimpleNamespace(weight=weight, weight_scale=torch.ones(2640))
    if with_bias:
        layer.bias = torch.zeros(2626, dtype=torch.bfloat16)

    with weights_already_processed():
        kernel.process_weights_after_loading(layer)

    assert layer.weight is weight
    assert kernel.logical_output_size == 2626
    assert kernel._ptpc_counters is not None
    assert kernel._ptpc_counters.numel() == (2640 + 15) // 16
    assert counter_allocs == [((165,), torch.int32, torch.device("cuda", 2))]
    expected_biases = [False, True] if with_bias else [False]
    assert registrations == [
        {
            "device_index": 2,
            "n": 2640,
            "k": 6144,
            "out_dtype": torch.bfloat16,
            "has_bias": has_bias,
        }
        for has_bias in expected_biases
    ]


@pytest.mark.parametrize(
    "weight_key,act_key",
    [
        (kFp8StaticTokenSym, kFp8DynamicTokenSym),
        (kFp8StaticTensorSym, kFp8StaticTensorSym),
    ],
)
def test_preprocessed_modelopt_fp8_registers_ptpc_warmup_and_counters(
    fake_sm120_ptpc, weight_key, act_key
):
    registrations, _ = fake_sm120_ptpc
    method = ModelOptLinearMethod(QuantSpec(weight_key, act_key), CkptCtx())
    method.kernel = _make_cutlass_fp8_kernel(
        logical_n=2624, logical_k=6144, weight_key=weight_key, act_key=act_key
    )
    weight = _FakeCudaTensor((6144, 2624), device_index=1)
    layer = SimpleNamespace(
        weight=weight,
        weight_scale=torch.ones(2624),
        bias=torch.zeros(2624, dtype=torch.bfloat16),
    )

    with weights_already_processed():
        method.process_weights_after_loading(layer)

    assert layer.weight is weight
    assert layer.processed_weight_dims == (0, 1)
    assert method.kernel._ptpc_counters is not None
    assert method.kernel._ptpc_counters.numel() == 2624 // 16
    assert registrations == [
        {
            "device_index": 1,
            "n": 2624,
            "k": 6144,
            "out_dtype": torch.bfloat16,
            "has_bias": False,
        },
        {
            "device_index": 1,
            "n": 2624,
            "k": 6144,
            "out_dtype": torch.bfloat16,
            "has_bias": True,
        },
    ]


def test_preprocessed_fp8_methods_register_ptpc_warmup_and_counters(fake_sm120_ptpc):
    registrations, _ = fake_sm120_ptpc

    fp8_method = object.__new__(Fp8LinearMethod)
    fp8_method.act_q_static = False
    fp8_method.fp8_linear = _make_cutlass_fp8_kernel(
        logical_n=4096, logical_k=2048, weight_key=kFp8StaticTensorSym
    )

    ct_scheme = object.__new__(CompressedTensorsW8A8Fp8)
    ct_scheme.weight_block_size = None
    ct_scheme.is_static_input_scheme = False
    ct_scheme.fp8_linear = _make_cutlass_fp8_kernel(logical_n=4096, logical_k=2048)

    online_pt = object.__new__(Fp8PerTensorOnlineLinearMethod)
    online_pt.requantization_source = None
    online_pt.fp8_linear = _make_cutlass_fp8_kernel(
        logical_n=4096, logical_k=2048, weight_key=kFp8StaticTensorSym
    )

    online_ptpc = object.__new__(Fp8PtpcOnlineLinearMethod)
    online_ptpc.requantization_source = None
    online_ptpc.fp8_linear = _make_cutlass_fp8_kernel(logical_n=4096, logical_k=2048)

    for method in (fp8_method, ct_scheme, online_pt, online_ptpc):
        registrations.clear()
        weight = _FakeCudaTensor((2048, 4096), device_index=0)
        layer = SimpleNamespace(weight=weight, weight_scale=torch.ones(4096))
        with weights_already_processed():
            method.process_weights_after_loading(layer)
        assert layer.weight is weight
        assert layer.input_scale is None
        assert isinstance(method.fp8_linear, CutlassFP8ScaledMMLinearKernel)
        assert method.fp8_linear._ptpc_counters is not None
        assert method.fp8_linear._ptpc_counters.numel() == 4096 // 16
        assert registrations == [
            {
                "device_index": 0,
                "n": 4096,
                "k": 2048,
                "out_dtype": torch.bfloat16,
                "has_bias": False,
            }
        ]


def test_cutlass_fp8_padding_sets_weight_scale_loader(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cutlass_mod, "cutlass_fp8_supported", lambda: True)
    kernel = _make_cutlass_fp8_kernel(logical_n=18, logical_k=32)
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(torch.zeros((32, 18), dtype=torch.float8_e4m3fn), False),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(torch.ones((18,), dtype=torch.float32), False),
    )

    kernel.process_weights_after_loading(layer)

    assert layer.weight.shape == (32, 32)
    assert layer.weight_scale.shape == (32,)
    assert layer.weight.weight_loader == kernel.padded_weight_loader
    assert layer.weight_scale.weight_loader == kernel.padded_weight_loader


def test_ptpc_support_and_pdl_checks_are_cached(monkeypatch: pytest.MonkeyPatch):
    calls = {"cuda": 0, "cap": 0, "pdl": 0}

    def _is_cuda() -> bool:
        calls["cuda"] += 1
        return True

    def _is_cap(family: int) -> bool:
        calls["cap"] += 1
        return family == 120

    def _is_pdl() -> bool:
        calls["pdl"] += 1
        return True

    monkeypatch.setattr(ptpc_mod.current_platform, "is_cuda", _is_cuda)
    monkeypatch.setattr(
        ptpc_mod.current_platform, "is_device_capability_family", _is_cap
    )
    monkeypatch.setattr(ptpc_mod.current_platform, "is_arch_support_pdl", _is_pdl)
    ptpc_mod.is_fp8_ptpc_gemm_supported.cache_clear()
    ptpc_mod._is_pdl_supported.cache_clear()
    try:
        assert ptpc_mod.is_fp8_ptpc_gemm_supported() is True
        assert ptpc_mod.is_fp8_ptpc_gemm_supported() is True
        assert ptpc_mod._is_pdl_supported() is True
        assert ptpc_mod._is_pdl_supported() is True
        assert calls == {"cuda": 1, "cap": 1, "pdl": 1}
    finally:
        ptpc_mod.is_fp8_ptpc_gemm_supported.cache_clear()
        ptpc_mod._is_pdl_supported.cache_clear()


def test_ptpc_kernel_run_uses_flat_dispatch_cache_and_lazy_launch(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = PtpcConfig(1, 4, 4, b_tiles_n=2)
    counts = {"default_config": 0, "dispatch": 0, "compile": 0, "launch": 0}
    compiled_sentinel = object()

    def _fake_default_config(n, k, x_tiles, dev_idx):
        counts["default_config"] += 1
        return cfg

    def _fake_launch(
        compiled,
        dev_idx,
        n,
        x_tiles,
        launch_cfg,
        a,
        b,
        scale_a,
        scale_b,
        out_dtype,
        bias,
        counters,
    ):
        counts["launch"] += 1
        assert compiled is compiled_sentinel
        assert launch_cfg == cfg
        assert dev_idx == 0
        assert n == 2624
        assert x_tiles == 1
        return torch.empty((a.shape[0], n), dtype=out_dtype)

    def _fake_compile_kernel(key):
        counts["compile"] += 1
        return compiled_sentinel

    runtime_mod = ModuleType(
        "vllm.model_executor.kernels.linear.cute_dsl._fp8_ptpc_runtime"
    )
    runtime_mod.launch = _fake_launch  # type: ignore[attr-defined]
    runtime_mod.compile_kernel = _fake_compile_kernel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, runtime_mod.__name__, runtime_mod)
    monkeypatch.setattr(ptpc_mod, "default_config", _fake_default_config)
    monkeypatch.setattr(ptpc_mod, "_is_pdl_supported", lambda: True)

    kernel = ptpc_mod.Fp8PtpcKernel()
    orig_dispatch = kernel.dispatch

    def _counted_dispatch(**kwargs):
        counts["dispatch"] += 1
        return orig_dispatch(**kwargs)

    monkeypatch.setattr(kernel, "dispatch", _counted_dispatch)

    a1 = _FakeCudaTensor((1, 6144), device_index=0)
    a2 = _FakeCudaTensor((8, 6144), device_index=0)  # same x_tiles=1
    b = _FakeCudaTensor((6144, 2624), device_index=0)
    sa = torch.ones((1, 1))
    sb = torch.ones((1, 2624))

    out1 = kernel.run(a1, b, sa, sb, torch.bfloat16, None, None)
    out2 = kernel.run(a2, b, sa, sb, torch.bfloat16, None, None)
    assert out1.shape == (1, 2624)
    assert out2.shape == (8, 2624)
    assert kernel._launch is _fake_launch
    assert counts == {
        "default_config": 1,
        "dispatch": 1,
        "compile": 1,
        "launch": 2,
    }

    # Changing bias or out_dtype misses the flat dispatch cache cleanly.
    bias = torch.zeros(2624, dtype=torch.bfloat16)
    kernel.run(a1, b, sa, sb, torch.bfloat16, bias, None)
    kernel.run(a1, b, sa, sb, torch.float16, None, None)
    assert counts["default_config"] == 3
    assert counts["dispatch"] == 3
    assert counts["compile"] == 3
    assert counts["launch"] == 4
