# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for DeepSeek-V4.1 SM120 pre-processed weight cache contracts."""

from __future__ import annotations

import enum
import sys
import types
from dataclasses import dataclass
from typing import Any, cast

import pytest
import torch
from torch import nn

from vllm.model_executor.kernels.linear.decode_gemv import (
    DecodeGemvPolicy,
    pair_gate_up,
    restore_decode_gemv,
)
from vllm.model_executor.kernels.linear.mxfp8.b12x import (
    _B12X_PACKED_META_BUFFER,
    B12xMxfp8BmmLinearKernel,
    B12xMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.emulation import (
    EmulationMxfp8LinearKernel,
)
from vllm.model_executor.layers.attention.b12x_mla_bmm import (
    B12xMxfp8BmmWeight,
    pack_and_store_mla_mxfp8_weight,
    restore_mla_mxfp8_weight,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.humming import (
    HummingLayerQuantizationConfig,
    HummingLinearMethod,
    HummingMoEMethod,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptLinearMethod,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader.utils import _register_processed_tensors
from vllm.model_executor.model_loader.weight_snapshot_state import collect_state
from vllm.model_executor.utils import (
    get_live_param,
    kernel_parameters,
    weights_already_processed,
)
from vllm.preload.utils import collect_tensors
from vllm.preload.weight_seed.utils import build_manifest, rebuild_tensors


@dataclass(frozen=True, slots=True)
class _FakeInnerPacked:
    values: torch.Tensor
    scales: torch.Tensor
    block_size: int = 32


@dataclass(frozen=True, slots=True)
class _FakeOuterPacked:
    weight: _FakeInnerPacked
    in_features: int
    padded_in_features: int
    out_features: int


def _roundtrip_via_manifest(
    producer: nn.Module, consumer: nn.Module
) -> dict[str, torch.Tensor]:
    tensors, kinds, aliases = collect_tensors(producer)
    manifest, storages = build_manifest(tensors, kinds)
    buffers = [
        torch.empty(0, dtype=torch.uint8, device=s.device).set_(s).clone()
        for s in storages
    ]
    rebuilt = rebuild_tensors(manifest, buffers)
    _register_processed_tensors(consumer, rebuilt, manifest, aliases)
    return rebuilt


def test_unquantized_and_emulation_pre_processed_flags() -> None:
    assert UnquantizedLinearMethod.supports_pre_processed_weights is True
    assert UnquantizedEmbeddingMethod.supports_pre_processed_weights is True
    assert EmulationMxfp8LinearKernel.supports_pre_processed_weights is True
    assert B12xMxfp8LinearKernel.supports_pre_processed_weights is True
    assert B12xMxfp8BmmLinearKernel.supports_pre_processed_weights is True
    assert HummingLinearMethod.supports_pre_processed_weights is True
    assert HummingMoEMethod.supports_pre_processed_weights is True


def test_b12x_mxfp8_and_decode_gemv_zero_copy_roundtrip(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.decode_gemv as gemv_mod
    import vllm.model_executor.kernels.linear.mxfp8.b12x as b12x_mod

    pack_calls: list[tuple[int, int]] = []
    mm_calls: list[tuple[torch.Tensor, _FakeOuterPacked]] = []

    def fake_pack(weight: torch.Tensor, scale: torch.Tensor) -> _FakeOuterPacked:
        pack_calls.append(tuple(weight.shape))
        out_f, in_f = weight.shape
        return _FakeOuterPacked(
            weight=_FakeInnerPacked(
                values=weight.clone(),
                scales=scale.clone(),
                block_size=32,
            ),
            in_features=in_f,
            padded_in_features=in_f,
            out_features=out_f,
        )

    def fake_mm(x: torch.Tensor, packed: _FakeOuterPacked, **kwargs: Any):
        mm_calls.append((x, packed))
        return torch.full((x.shape[0], packed.out_features), 3.0, dtype=x.dtype)

    fake_mxfp8 = types.SimpleNamespace(pack_weight=fake_pack, mm=fake_mm)
    monkeypatch.setattr(b12x_mod, "_import_b12x_mxfp8", lambda: fake_mxfp8)

    # Simulate decode_gemv attachment on CPU by injecting fake packed tensors.
    def fake_attach(layer, weight, scales, policy, fallback):
        blocks = torch.arange(64, dtype=torch.uint8).view(2, 32)
        bscales = torch.arange(8, dtype=torch.int32).view(2, 4)
        gemv_mod._register_decode_gemv(layer, blocks, bscales, policy, fallback)

    monkeypatch.setattr(b12x_mod, "attach_decode_gemv", fake_attach)

    producer = nn.Module()
    producer.weight = nn.Parameter(
        torch.ones((64, 128), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    producer.weight_scale = nn.Parameter(
        torch.full((64, 4), 127, dtype=torch.uint8), requires_grad=False
    )
    kernel = object.__new__(B12xMxfp8LinearKernel)
    kernel.process_weights_after_loading(producer)

    assert len(pack_calls) == 1
    assert producer.weight.numel() == 0
    assert producer.weight_scale.numel() == 0
    assert _B12X_PACKED_META_BUFFER in producer._buffers
    assert "_decode_gemv_blocks" in producer._buffers
    assert "_decode_gemv_scales" in producer._buffers

    # weight_snapshot_state ignores non-pinned CPU meta buffer and keeps
    # distinct memory spans without duplicating shared buffers.
    snap = collect_state(producer)
    assert all(_B12X_PACKED_META_BUFFER not in k for k in snap.tensors)

    # Consumer starts on meta and receives exported tensors from daemon.
    consumer = nn.Module()
    consumer.weight = nn.Parameter(
        torch.empty((64, 128), dtype=torch.float8_e4m3fn, device="meta"),
        requires_grad=False,
    )
    consumer.weight_scale = nn.Parameter(
        torch.empty((64, 4), dtype=torch.uint8, device="meta"),
        requires_grad=False,
    )
    rebuilt = _roundtrip_via_manifest(producer, consumer)

    pack_calls.clear()
    consumer_kernel = object.__new__(B12xMxfp8LinearKernel)
    with weights_already_processed():
        consumer_kernel.process_weights_after_loading(consumer)

    # Only one template probe (128x128) is made for this mxfp8 module; a second
    # consumer layer reuses the cached template with zero pack_weight calls.
    assert pack_calls == [(128, 128)]
    assert isinstance(consumer.b12x_mxfp8_packed_weight, _FakeOuterPacked)
    assert isinstance(consumer.b12x_mxfp8_packed_weight.weight, _FakeInnerPacked)
    assert consumer.b12x_mxfp8_packed_weight.in_features == 128
    assert consumer.b12x_mxfp8_packed_weight.padded_in_features == 128
    assert consumer.b12x_mxfp8_packed_weight.out_features == 64
    assert consumer.b12x_mxfp8_packed_weight.weight.block_size == 32
    # Zero-copy: packed tensors point directly to the imported buffers.
    assert (
        consumer.b12x_mxfp8_packed_weight.weight.values.data_ptr()
        == rebuilt["_b12x_mxfp8_packed_weight__values"].data_ptr()
    )
    assert (
        consumer.b12x_mxfp8_packed_weight.weight.scales.data_ptr()
        == rebuilt["_b12x_mxfp8_packed_weight__scales"].data_ptr()
    )
    assert consumer.b12x_warmup_provider is consumer_kernel
    # decode_gemv restored zero-copy with process-local ticket counters.
    assert (
        consumer.decode_gemv.blocks.data_ptr()
        == rebuilt["_decode_gemv_blocks"].data_ptr()
    )
    assert (
        consumer.decode_gemv.scales.data_ptr()
        == rebuilt["_decode_gemv_scales"].data_ptr()
    )
    assert (
        consumer.decode_gemv.counters.data_ptr()
        != producer.decode_gemv.counters.data_ptr()
    )
    assert torch.equal(consumer.decode_gemv.counters, torch.zeros(2, dtype=torch.int32))

    # Second layer uses cached template: zero pack_weight calls.
    consumer2 = nn.Module()
    _roundtrip_via_manifest(producer, consumer2)
    pack_calls.clear()
    with weights_already_processed():
        consumer_kernel.process_weights_after_loading(consumer2)
    assert pack_calls == []

    # apply_weights dispatches cleanly to mxfp8.mm when bias is provided.
    x = torch.randn((4, 128), dtype=torch.bfloat16)
    out = consumer_kernel.apply_weights(
        consumer, x, bias=torch.zeros(64, dtype=torch.bfloat16)
    )
    assert out.shape == (4, 64)
    assert len(mm_calls) == 1
    assert mm_calls[0][1] is consumer.b12x_mxfp8_packed_weight


def test_decode_gemv_pair_gate_up_does_not_double_pair_when_pre_processed(
    monkeypatch,
) -> None:
    pair_calls = 0

    def fake_pair_rows(blocks: torch.Tensor, scales: torch.Tensor):
        nonlocal pair_calls
        pair_calls += 1
        return blocks.flip(0), scales.flip(0)

    fake_fp8_gemv = types.ModuleType(
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv"
    )
    fake_fp8_gemv.GROUP = 32  # type: ignore[attr-defined]
    fake_fp8_gemv.TILE_ROWS = 32  # type: ignore[attr-defined]
    fake_fp8_gemv.pair_rows = fake_pair_rows  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.kernels.linear.cute_dsl.fp8_gemv",
        fake_fp8_gemv,
    )

    policy = DecodeGemvPolicy(max_rows=24)
    fallback = lambda layer, x, bias: x

    producer = nn.Module()
    # TILE_ROWS=32 -> 2 tiles = 64 out_features, divisible by 2*GROUP (64).
    blocks = torch.arange(64, dtype=torch.uint8).view(2, 32)
    scales = torch.arange(8, dtype=torch.int32).view(2, 4)
    from vllm.model_executor.kernels.linear.decode_gemv import _register_decode_gemv

    _register_decode_gemv(producer, blocks, scales, policy, fallback)
    assert pair_gate_up(producer) is True
    assert pair_calls == 1
    assert producer.decode_gemv.pairs is True
    paired_blocks = producer.decode_gemv.blocks.clone()

    consumer = nn.Module()
    _roundtrip_via_manifest(producer, consumer)
    assert restore_decode_gemv(consumer, policy, fallback) is True
    assert consumer.decode_gemv.pairs is False

    with weights_already_processed():
        assert pair_gate_up(consumer) is True

    assert pair_calls == 1  # Not called a second time!
    assert consumer.decode_gemv.pairs is True
    assert torch.equal(consumer.decode_gemv.blocks, paired_blocks)


def test_modelopt_bmm_pre_processed_handles_empty_1d_weight(monkeypatch) -> None:
    import vllm.model_executor.layers.quantization.modelopt as modelopt_mod

    recorded: dict[str, Any] = {}

    class _FakeBmmKernel(B12xMxfp8BmmLinearKernel):
        def __init__(self, config):
            self.config = config
            self.restored = False

        def restore_pre_processed_weights(self, layer: nn.Module) -> None:
            self.restored = True
            recorded["restored_layer"] = layer

    def fake_init_mxfp8_linear_kernel(
        *, weight_shape, bmm_batch_size, activation_quant_key
    ):
        recorded["weight_shape"] = weight_shape
        recorded["bmm_batch_size"] = bmm_batch_size
        return _FakeBmmKernel(
            types.SimpleNamespace(
                weight_shape=weight_shape,
                bmm_batch_size=bmm_batch_size,
                activation_quant_key=activation_quant_key,
            )
        )

    monkeypatch.setattr(
        modelopt_mod, "init_mxfp8_linear_kernel", fake_init_mxfp8_linear_kernel
    )

    method = object.__new__(ModelOptLinearMethod)
    method.spec = types.SimpleNamespace(weight=kMxfp8Static, activation=kMxfp8Dynamic)
    method.kernel = None

    layer = nn.Module()
    layer.is_bmm = True
    layer.bmm_batch_size = 1
    layer.output_size_per_partition = 512
    layer.input_size_per_partition = 1024
    # Producer replaced layer.weight with a 0-element 1D tensor after packing.
    layer.weight = nn.Parameter(
        torch.empty((0,), dtype=torch.float8_e4m3fn), requires_grad=False
    )

    with weights_already_processed():
        method.process_weights_after_loading(layer)

    assert recorded["weight_shape"] == (512, 1024)
    assert recorded["bmm_batch_size"] == 1
    assert recorded["restored_layer"] is layer
    assert method.kernel.restored is True


def test_decode_gemv_mxfp8_emulation_pre_processed_skips_dequant(monkeypatch) -> None:
    import vllm.model_executor.kernels.linear.mxfp8.emulation as emu_mod
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.models.deepseek_v41.nvidia.quantization import (
        bf16_mxfp8_linear_method_cls,
    )

    dequant_called = False

    def fail_dequant(*args, **kwargs):
        nonlocal dequant_called
        dequant_called = True
        raise AssertionError("dequant_mxfp8_to_bf16 should not run when pre-processed")

    monkeypatch.setattr(emu_mod, "dequant_mxfp8_to_bf16", fail_dequant)

    method_cls = bf16_mxfp8_linear_method_cls()
    # Instantiate inner DecodeGemvMxfp8LinearKernel via method_cls closure.
    layer = nn.Module()
    layer.weight = nn.Parameter(
        torch.ones((32, 64), dtype=torch.bfloat16), requires_grad=False
    )
    layer.weight_scale = nn.Parameter(
        torch.full((32, 2), 127, dtype=torch.uint8), requires_grad=False
    )
    layer.register_buffer(
        "_decode_gemv_blocks", torch.zeros((1, 32), dtype=torch.uint8), persistent=False
    )
    layer.register_buffer(
        "_decode_gemv_scales", torch.zeros((1, 4), dtype=torch.int32), persistent=False
    )

    # Retrieve kernel class from BF16Mxfp8LinearMethod.create_weights closure.
    closure = method_cls.create_weights.__closure__
    assert closure is not None
    kernel_cls = next(
        c.cell_contents
        for c in closure
        if isinstance(c.cell_contents, type)
        and issubclass(c.cell_contents, EmulationMxfp8LinearKernel)
    )
    kernel = kernel_cls(Mxfp8LinearLayerConfig(weight_shape=(32, 64)))

    with weights_already_processed():
        kernel.process_weights_after_loading(layer)

    assert not dequant_called
    assert hasattr(layer, "decode_gemv")
    assert layer.decode_gemv.blocks is layer._decode_gemv_blocks


def test_humming_linear_pre_processed_rebuilds_config_and_retires_unused(
    monkeypatch,
) -> None:
    import vllm.model_executor.layers.quantization.humming as humming_mod

    prepare_calls: list[dict[str, Any]] = []
    forward_calls: list[dict[str, Any]] = []
    fake_layer_config = types.SimpleNamespace(weight_scale_2_type=None, name="cfg")

    class _FakeWeightSchema:
        has_zero_point = False
        hadamard_block_size = 1

        def to_humming_schema(self, dtype):
            return self

        def convert_humming(self, **kwargs):
            raise AssertionError("convert_humming must not run when pre-processed")

    class _FakeInputSchema:
        static_tensor_scale_name = None

        def to_humming_schema(self, dtype):
            return self

    def fake_prepare_layer_config(**kwargs):
        prepare_calls.append(kwargs)
        return fake_layer_config

    def fake_humming_forward(layer_config, **kwargs):
        forward_calls.append({"layer_config": layer_config, **kwargs})
        return torch.zeros((kwargs["inputs"].shape[0], 64), dtype=torch.bfloat16)

    fake_hm = types.SimpleNamespace(
        prepare_layer_config=fake_prepare_layer_config,
        create_humming_locks=lambda device: torch.zeros(
            8, dtype=torch.int32, device=device
        ),
        humming_forward=fake_humming_forward,
        HummingInputSchema=_FakeInputSchema,
        HummingWeightSchema=_FakeWeightSchema,
    )
    monkeypatch.setattr(humming_mod, "_hm", fake_hm)
    monkeypatch.setattr(
        humming_mod,
        "check_and_fallback_input_schema",
        lambda **kwargs: kwargs["input_schema"],
    )

    qcfg = HummingLayerQuantizationConfig(
        weight_schema=_FakeWeightSchema(),
        input_schema=_FakeInputSchema(),
    )
    method = HummingLinearMethod(qcfg)
    layer = nn.Module()
    layer.is_fallback = False
    layer.param_dtype = torch.bfloat16
    layer.output_partition_sizes_sum = 64
    layer.input_size_per_partition = 128
    layer.has_bias = False
    layer.weight = nn.Parameter(
        torch.zeros((64, 16), dtype=torch.int32), requires_grad=False
    )
    layer.weight_scale = nn.Parameter(
        torch.ones((64, 4), dtype=torch.uint8), requires_grad=False
    )
    # Leftover parameters exported without `.retired = True`
    layer.input_scale = nn.Parameter(torch.ones(1), requires_grad=False)
    layer.zero_point = nn.Parameter(
        torch.zeros((64, 1), dtype=torch.int32), requires_grad=False
    )
    layer.weight_scale_2 = nn.Parameter(torch.ones(1), requires_grad=False)

    with weights_already_processed():
        method.process_weights_after_loading(layer)

    assert len(prepare_calls) == 1
    assert method.layer_config is fake_layer_config
    assert get_live_param(layer, "weight_scale") is layer.weight_scale
    assert get_live_param(layer, "input_scale") is None
    assert get_live_param(layer, "zero_point") is None
    assert get_live_param(layer, "weight_scale_2") is None

    out = method.apply(layer, torch.randn(3, 128, dtype=torch.bfloat16))
    assert out.shape == (3, 64)
    assert forward_calls[0]["weight_scale"] is layer.weight_scale
    assert forward_calls[0]["zero_point"] is None
    assert forward_calls[0]["input_scale"] is None


def test_humming_linear_pre_processed_fallback_to_unquantized() -> None:
    qcfg = HummingLayerQuantizationConfig(
        weight_schema=types.SimpleNamespace(),
        input_schema=types.SimpleNamespace(),
    )
    method = HummingLinearMethod(qcfg)
    layer = nn.Module()
    layer.is_fallback = False
    layer.weight = nn.Parameter(
        torch.randn((16, 32), dtype=torch.bfloat16), requires_grad=False
    )

    with weights_already_processed():
        method.process_weights_after_loading(layer)

    assert layer.is_fallback is True
    assert isinstance(method, UnquantizedLinearMethod)


def test_humming_moe_and_humming_mxfp4_pre_processed(monkeypatch) -> None:
    import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as oracle_mxfp4
    import vllm.model_executor.layers.quantization.humming as humming_mod
    import vllm.model_executor.layers.quantization.mxfp4 as mxfp4_mod
    import vllm.model_executor.layers.quantization.utils.humming.moe as hmoe_mod
    from vllm.models.deepseek_v41.nvidia.quantization import (
        DeferringHummingExperts,
        HummingMxfp4MoEMethod,
    )

    # Verify backend-scoped supports_pre_processed_weights on Mxfp4MoEMethod.
    m_humming = object.__new__(Mxfp4MoEMethod)
    m_humming.mxfp4_backend = Mxfp4MoeBackend.HUMMING
    assert m_humming.supports_pre_processed_weights is True

    m_trtllm = object.__new__(Mxfp4MoEMethod)
    m_trtllm.mxfp4_backend = Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8
    assert m_trtllm.supports_pre_processed_weights is True

    m_marlin = object.__new__(Mxfp4MoEMethod)
    m_marlin.mxfp4_backend = Mxfp4MoeBackend.MARLIN
    assert m_marlin.supports_pre_processed_weights is False

    # Stub humming helpers so CPU test runs without humming installed.
    class _FakeWeightSchema:
        b_dtype = "float4e2m1"
        has_zero_point = False
        hadamard_block_size = 1
        weight_scale_group_size = 32
        weight_scale_group_size_n = 1

        def to_humming_schema(self, dtype):
            return self

    class _FakeInputSchema:
        a_dtype = None
        input_scale_group_size = 0
        input_quant_mode = None
        static_tensor_scale_name = None

        def to_humming_schema(self, dtype):
            return self

    prepare_calls: list[dict[str, Any]] = []

    def fake_prepare_layer_config(**kwargs):
        prepare_calls.append(kwargs)
        return types.SimpleNamespace(
            shape_n=kwargs["shape_n"],
            shape_k=kwargs["shape_k"],
            num_experts=kwargs["num_experts"],
            weight_scale_2_type=None,
        )

    import vllm.utils.humming as hm_facade

    monkeypatch.setitem(
        hm_facade.__dict__,
        "BaseWeightSchema",
        types.SimpleNamespace(from_config=lambda cfg: _FakeWeightSchema()),
    )
    monkeypatch.setitem(hm_facade.__dict__, "HummingInputSchema", _FakeInputSchema)
    monkeypatch.setitem(
        hm_facade.__dict__, "prepare_layer_config", fake_prepare_layer_config
    )
    monkeypatch.setattr(
        hmoe_mod.humming_schema,
        "check_and_fallback_input_schema",
        lambda **kwargs: kwargs["input_schema"],
    )
    monkeypatch.setattr(hmoe_mod, "_pad_multiples", lambda schema: (256, 128))
    monkeypatch.setattr(
        oracle_mxfp4, "_humming_input_schema", lambda key: _FakeInputSchema()
    )

    # Test HummingMxfp4MoEMethod -> DeferringHummingExperts route_index rebuild.
    built_experts: list[Any] = []

    class _FakeDeferringExperts(DeferringHummingExperts):
        def __init__(self, moe_config):
            self.moe_config = moe_config
            self.route_index = None
            self.kept_constants = False

        def keep_constants(self, layer: Any, prefix: str = "") -> None:
            self.kept_constants = True

    def fake_make_mxfp4_moe_kernel(
        *, moe_quant_config, moe_config, mxfp4_backend, experts_cls, routing_tables
    ):
        experts = _FakeDeferringExperts(moe_config)
        built_experts.append((experts_cls, moe_quant_config, experts))
        return types.SimpleNamespace(fused_experts=experts)

    monkeypatch.setattr(mxfp4_mod, "make_mxfp4_moe_kernel", fake_make_mxfp4_moe_kernel)
    monkeypatch.setattr(
        mxfp4_mod,
        "make_mxfp4_moe_quant_config",
        lambda **kwargs: hmoe_mod.get_humming_moe_quant_config(kwargs["layer"]),
    )

    moe_config = types.SimpleNamespace(
        has_bias=False,
        num_local_experts=4,
        intermediate_size_per_partition=256,
        hidden_dim=512,
        activation=types.SimpleNamespace(is_gated=True),
        use_deferred_moe_finalize=True,
        defer_moe_finalize_max_num_tokens=16,
        experts_per_token=6,
        device=torch.device("cpu"),
    )
    method = object.__new__(HummingMxfp4MoEMethod)
    method.moe = moe_config
    method.mxfp4_backend = Mxfp4MoeBackend.HUMMING
    method.experts_cls = DeferringHummingExperts
    method.activation_key = None

    layer = nn.Module()
    layer.moe_config = moe_config
    layer.params_dtype = torch.bfloat16
    layer.layer_name = "model.layers.0.ffn.experts"
    layer._expert_routing_tables = lambda: None
    layer.w13_weight = nn.Parameter(
        torch.zeros((4, 512, 256), dtype=torch.uint8), requires_grad=False
    )
    layer.w13_weight_scale = nn.Parameter(
        torch.zeros((4, 512, 16), dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight = nn.Parameter(
        torch.zeros((4, 512, 128), dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight_scale = nn.Parameter(
        torch.zeros((4, 512, 8), dtype=torch.uint8), requires_grad=False
    )

    # Ensure weight conversion is NOT called.
    monkeypatch.setattr(
        mxfp4_mod,
        "convert_weight_to_mxfp4_moe_kernel_format",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("conversion must be skipped when pre-processed")
        ),
    )

    with weights_already_processed():
        method.process_weights_after_loading(layer)

    assert len(prepare_calls) == 2  # w13 and w2
    assert set(layer.humming_configs) == {"w13", "w2"}
    assert len(built_experts) == 1
    experts_cls, qcfg, experts = built_experts[0]
    assert experts_cls is DeferringHummingExperts
    assert qcfg.w1_humming_config is layer.humming_configs["w13"]
    assert qcfg.w2_humming_config is layer.humming_configs["w2"]
    assert experts.kept_constants is True
    assert experts.route_index is not None
    assert experts.route_index.shape == (16 * 6,)
    assert torch.equal(experts.route_index, torch.arange(96, dtype=torch.int32))

    # Also test HummingMoEMethod skips conversion and builds moe_kernel.
    hmoe_method = object.__new__(HummingMoEMethod)
    hmoe_method.moe = moe_config
    hmoe_method.quant_config = types.SimpleNamespace(allow_input_schema_fallback=True)
    hmoe_method.weight_schema = _FakeWeightSchema()
    hmoe_method.input_schema = _FakeInputSchema()
    hmoe_method.force_weight_schema = None
    hmoe_method.experts_cls = object
    monkeypatch.setattr(
        humming_mod,
        "convert_to_humming_moe_kernel_format",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("convert_to_humming_moe_kernel_format must not run")
        ),
    )
    monkeypatch.setattr(
        humming_mod,
        "make_humming_moe_kernel",
        lambda qcfg, moe, cls, routing_tables=None: types.SimpleNamespace(
            qcfg=qcfg, cls=cls
        ),
    )
    layer.sublayer_configs = {
        "w13": {"shape_n": 512, "shape_k": 512},
        "w2": {"shape_n": 512, "shape_k": 256},
    }
    with weights_already_processed():
        hmoe_method.process_weights_after_loading(layer)
    assert hmoe_method.moe_kernel is not None
    assert (
        cast(Any, hmoe_method.moe_kernel).qcfg.w1_humming_config
        is hmoe_method.humming_configs["w13"]
    )


class _WeightScale2Type(enum.Enum):
    NONE = "none"
    TENSOR = "tensor"
    CHANNEL = "channel"


class _GemmType(enum.Enum):
    INDEXED = "indexed"
    GROUPED_MASKED = "grouped_masked"
    GROUPED_CONTIGUOUS = "grouped_contiguous"


@dataclass(frozen=True)
class _FakeDType:
    name: str
    num_bits: int

    def __str__(self) -> str:
        return self.name


_FAKE_DTYPES = types.SimpleNamespace(
    **{
        name: _FakeDType(name, bits)
        for name, bits in (
            ("float16", 16),
            ("bfloat16", 16),
            ("float32", 32),
            ("float8e3m4", 8),
            ("float8e4m3", 8),
            ("float8e5m2", 8),
            ("int8", 8),
            ("int4", 4),
            ("float4e0m3", 4),
            ("float4e2m1", 4),
        )
    }
)


@dataclass(frozen=True)
class _FakeHummingWeightSchema:
    b_dtype: _FakeDType = _FAKE_DTYPES.float4e2m1
    weight_scale_group_size: int = 16
    weight_scale_group_size_n: int = 0
    weight_scale_2_type: _WeightScale2Type = _WeightScale2Type.TENSOR
    has_zero_point: bool = False
    hadamard_block_size: int = 0


class _FakeModeloptNvfp4WeightSchema:
    """Converts like Humming's `ModeloptNvfp4WeightSchema`: one global scale
    per expert, or one per output channel when stacked shards' scales differ."""

    def to_humming_schema(self, param_dtype):
        return _FakeHummingWeightSchema()

    def convert_humming(
        self, tensors, shape_n_stacks, shape_k_stacks, param_dtype, num_experts
    ):
        scale_2 = tensors["weight_scale_2"].view(num_experts, -1)
        out = {
            "weight": tensors["weight"].view(torch.int32),
            "weight_scale": tensors["weight_scale"],
        }
        if bool((scale_2 == scale_2[:, :1]).all()):
            out["weight_scale_2"] = scale_2[:, 0].float()
            return _FakeHummingWeightSchema(), out
        stacks = torch.tensor(shape_n_stacks)
        out["weight_scale_2"] = scale_2.repeat_interleave(stacks, 1).to(param_dtype)
        channel = _WeightScale2Type.CHANNEL
        return _FakeHummingWeightSchema(weight_scale_2_type=channel), out


class _FakeMxfp4WeightSchema:
    """Converts like Humming's `Mxfp4WeightSchema`: group-32 E8M0 scales."""

    def to_humming_schema(self, param_dtype):
        none = _WeightScale2Type.NONE
        return _FakeHummingWeightSchema(
            weight_scale_group_size=32, weight_scale_2_type=none
        )

    def convert_humming(
        self, tensors, shape_n_stacks, shape_k_stacks, param_dtype, num_experts
    ):
        out = {"weight": tensors["weight"].view(torch.int32)}
        out["weight_scale"] = tensors["weight_scale"]
        return self.to_humming_schema(param_dtype), out


@dataclass(frozen=True)
class _FakeHummingInputSchema:
    """BF16 activations."""

    a_dtype: _FakeDType | None = None
    static_tensor_scale_name: str | None = None

    def convert_humming(
        self, tensors, shape_n_stacks, shape_k_stacks, param_dtype, num_experts
    ):
        return self, {}


@dataclass(frozen=True)
class _FakeInputQuantMode:
    has_group_scale: bool = False


@dataclass(frozen=True)
class _FakeLayerConfig:
    shape_n: int
    shape_k: int
    pad_shape_n: int
    pad_shape_k: int
    num_experts: int
    has_bias: bool
    a_dtype: _FakeDType
    b_dtype: _FakeDType
    c_dtype: _FakeDType
    weight_scale_2_type: _WeightScale2Type
    device_type: str
    input_quant_mode: _FakeInputQuantMode = _FakeInputQuantMode()


@pytest.fixture
def fake_humming(monkeypatch) -> dict[str, int]:
    """A CPU stand-in for the `humming` package that keeps what the weight
    cache relies on: conversion picks the secondary-scale type from the data,
    the transform repacks to other shapes, and the kernel plan depends on the
    `LayerConfig` alone. Counts the transforms."""
    import vllm.model_executor.layers.fused_moe.experts.fused_humming_moe as hexp
    import vllm.model_executor.layers.quantization.utils.humming.moe as hmoe_mod
    import vllm.utils.humming as hm

    calls = {"transform": 0}

    def prepare_layer_config(
        *,
        shape_n,
        shape_k,
        pad_n_to_multiple,
        pad_k_to_multiple,
        input_schema,
        weight_schema,
        has_bias,
        num_experts,
        device,
        **_,
    ):
        padded_n = -(-shape_n // pad_n_to_multiple) * pad_n_to_multiple
        padded_k = -(-shape_k // pad_k_to_multiple) * pad_k_to_multiple
        return _FakeLayerConfig(
            shape_n=padded_n,
            shape_k=padded_k,
            pad_shape_n=padded_n - shape_n,
            pad_shape_k=padded_k - shape_k,
            num_experts=num_experts,
            has_bias=has_bias,
            a_dtype=input_schema.a_dtype or _FAKE_DTYPES.bfloat16,
            b_dtype=weight_schema.b_dtype,
            c_dtype=_FAKE_DTYPES.bfloat16,
            weight_scale_2_type=weight_schema.weight_scale_2_type,
            device_type=torch.device(device).type,
        )

    def prepare_and_transform_humming_tensors(*, tensors, **kwargs):
        calls["transform"] += 1
        config = prepare_layer_config(**kwargs)
        pad_n, pad_k = config.pad_shape_n, config.pad_shape_k

        def repack(t: torch.Tensor, k_per_column: int) -> torch.Tensor:
            raw = t.view(torch.uint8) if t.element_size() == 1 else t
            padded = torch.nn.functional.pad(raw, (0, pad_k // k_per_column, 0, pad_n))
            return padded.transpose(1, 2).contiguous().view(t.dtype)

        group = kwargs["weight_schema"].weight_scale_group_size
        out = {
            "weight": repack(tensors["weight"], 8),
            "weight_scale": repack(tensors["weight_scale"], group),
        }
        if (scale_2 := tensors.get("weight_scale_2")) is not None:
            if scale_2.dim() > 1:
                scale_2 = torch.nn.functional.pad(scale_2, (0, pad_n))
            out["weight_scale_2"] = scale_2.clone()
        return config, out

    def get_heuristics_config(*, layer_config, **_):
        block_m = 16 if layer_config.weight_scale_2_type.value == "channel" else 8
        return [[0, 1 << 30, {"block_shape": [block_m, 128], "c": repr(layer_config)}]]

    fakes = {
        "dtypes": _FAKE_DTYPES,
        "GemmType": _GemmType,
        "WeightScale2Type": _WeightScale2Type,
        "BaseWeightSchema": types.SimpleNamespace(
            from_config=lambda cfg: (
                _FakeMxfp4WeightSchema()
                if cfg["quant_method"] == "mxfp4"
                else _FakeModeloptNvfp4WeightSchema()
            )
        ),
        "HummingInputSchema": _FakeHummingInputSchema,
        "HummingWeightSchema": _FakeHummingWeightSchema,
        "prepare_layer_config": prepare_layer_config,
        "prepare_and_transform_humming_tensors": prepare_and_transform_humming_tensors,
        "get_heuristics_config": get_heuristics_config,
    }
    for name, value in fakes.items():
        monkeypatch.setitem(hm.__dict__, name, value)
    monkeypatch.setattr(
        hmoe_mod.humming_schema,
        "check_and_fallback_input_schema",
        lambda **kwargs: kwargs["input_schema"],
    )
    monkeypatch.setattr(
        hexp, "create_humming_locks", lambda device: torch.zeros(8, dtype=torch.int32)
    )
    # MXFP4 checks the selected experts against the device; this one is CUDA.
    monkeypatch.setattr(
        hexp.HummingExpertsBase, "_supports_current_device", staticmethod(lambda: True)
    )
    return calls


def _humming_routed_experts(method_cls: type, monkeypatch, backend: Any = None) -> Any:
    """Routed experts of an NVFP4 (ModelOpt) or MXFP4 checkpoint whose
    `method_cls` method runs Humming, or `backend` for NVFP4, as the
    platform's backend selection would pick it."""
    import vllm.model_executor.layers.quantization.modelopt as modelopt_mod
    import vllm.model_executor.layers.quantization.mxfp4 as mxfp4_mod
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        ExpertMapManager,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend

    quant_config: Any
    if issubclass(method_cls, mxfp4_mod.Mxfp4MoEMethod):
        monkeypatch.setattr(
            mxfp4_mod,
            "select_deepseek_v4_mxfp4_moe_backend",
            lambda moe, activation_key=None: (
                Mxfp4MoeBackend.HUMMING,
                HummingIndexedExperts,
            ),
        )
        config_cls = type(
            "Mxfp4Config",
            (mxfp4_mod.Mxfp4Config,),
            {"_make_moe_method": lambda self, moe: method_cls(moe)},
        )
        quant_config = config_cls()
    else:
        selected = backend or NvFp4MoeBackend.HUMMING
        monkeypatch.setattr(
            modelopt_mod,
            "select_nvfp4_moe_backend",
            lambda **kwargs: (selected, HummingIndexedExperts),
        )
        config_cls = type(
            "NvFp4Config",
            (modelopt_mod.ModelOptNvFp4Config,),
            {"FusedMoEMethodCls": method_cls},
        )
        quant_config = config_cls(is_checkpoint_nvfp4_serialized=True)
    parallel = FusedMoEParallelConfig.make_no_parallel()
    return RoutedExperts(
        layer_name="model.layers.0.ffn.experts",
        params_dtype=torch.bfloat16,
        moe_config=FusedMoEConfig(
            num_experts=4,
            experts_per_token=2,
            hidden_dim=256,
            intermediate_size=96,
            num_local_experts=4,
            num_logical_experts=4,
            activation=MoEActivation.SILU,
            device="cpu",
            routing_method=RoutingMethodType.TopK,
            moe_parallel_config=parallel,
            in_dtype=torch.bfloat16,
            max_num_tokens=16,
            moe_backend="humming",
        ),
        quant_config=quant_config,
        expert_map_manager=ExpertMapManager(
            max_num_batched_tokens=16,
            top_k=2,
            global_num_experts=4,
            num_redundant_experts=0,
            num_expert_group=None,
            moe_parallel_config=parallel,
            placement_strategy="linear",
            enable_eplb=False,
        ),
    )


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(-1).view(torch.uint8)


@pytest.mark.parametrize(
    ("method", "gate_up_scales_differ"),
    [
        ("nvfp4", False),
        ("nvfp4", True),
        ("nvfp4_dsv41_sm12x", False),
        ("nvfp4_dsv41_sm12x", True),
        ("mxfp4", False),
        ("mxfp4_dsv41_sm12x", False),
    ],
)
def test_humming_moe_adopts_pre_processed_weights(
    dist_init, fake_humming, monkeypatch, method: str, gate_up_scales_differ: bool
) -> None:
    """Humming experts processed once, exported through the weight cache and
    mapped into a meta-built layer keep the exported tensors, convert nothing
    again, and resolve the same layer configs and kernel plans, including the
    per-channel global scale NVFP4 gate/up scales that differ convert to."""
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
    )
    from vllm.models.deepseek_v41.nvidia.quantization import (
        DeferringHummingExperts,
        HummingModelOptNvFp4MoEMethod,
        HummingMxfp4MoEMethod,
    )

    method_cls = {
        "nvfp4": ModelOptNvFp4FusedMoE,
        "nvfp4_dsv41_sm12x": HummingModelOptNvFp4MoEMethod,
        "mxfp4": Mxfp4MoEMethod,
        "mxfp4_dsv41_sm12x": HummingMxfp4MoEMethod,
    }[method]
    nvfp4 = method.startswith("nvfp4")
    # The producer returns the repacked weights' old storage to the allocator.
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    producer = _humming_routed_experts(method_cls, monkeypatch)
    torch.manual_seed(0)
    with torch.no_grad():
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            param = getattr(producer, name)
            if param.dtype == torch.uint8:
                param.copy_(torch.randint(0, 256, param.shape, dtype=torch.uint8))
            else:
                param.copy_(torch.rand(param.shape) + 0.5)
        if nvfp4:
            gate = torch.tensor([0.5, 0.25, 0.125, 0.0625])
            producer.w13_weight_scale_2.copy_(torch.stack([gate, gate], dim=1))
            if gate_up_scales_differ:
                producer.w13_weight_scale_2[1, 1] = 0.375
            producer.w2_weight_scale_2.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
            producer.w13_input_scale.fill_(0.5)
            producer.w2_input_scale.fill_(0.5)
    producer.quant_method.process_weights_after_loading(producer)
    assert fake_humming["transform"] == 2

    with torch.device("meta"):
        consumer = _humming_routed_experts(method_cls, monkeypatch)
    rebuilt = _roundtrip_via_manifest(producer, consumer)
    with weights_already_processed():
        consumer.quant_method.process_weights_after_loading(consumer)

    assert fake_humming["transform"] == 2
    live = kernel_parameters(consumer)
    assert live.keys() == kernel_parameters(producer).keys()
    assert not live.keys() & {"w13_input_scale", "w2_input_scale"}
    for name, tensor in live.items():
        assert tensor.data_ptr() == rebuilt[name].data_ptr(), name
        assert tensor.dtype == getattr(producer, name).dtype, name
        assert torch.equal(_as_bytes(tensor), _as_bytes(getattr(producer, name)))

    assert consumer.weight_schemas == producer.weight_schemas
    assert consumer.input_schemas == producer.input_schemas
    assert consumer.humming_configs == producer.humming_configs
    if nvfp4:
        w13_scale_2 = "channel" if gate_up_scales_differ else "tensor"
        configs = consumer.humming_configs
        assert configs["w13"].weight_scale_2_type.value == w13_scale_2
        assert configs["w2"].weight_scale_2_type.value == "tensor"

    experts = consumer.quant_method.moe_kernel.fused_experts
    producer_experts = producer.quant_method.moe_kernel.fused_experts
    assert type(experts) is type(producer_experts)
    if method.endswith("dsv41_sm12x"):
        assert type(experts) is DeferringHummingExperts
    for plan in ("compute_config_str", "w13_tuning_config_str", "w2_tuning_config_str"):
        assert getattr(experts, plan) == getattr(producer_experts, plan)
    assert experts.quant_config.w1_humming_config is consumer.humming_configs["w13"]
    assert experts.quant_config.w1_input_scale is None


def test_nvfp4_moe_declares_pre_processed_support_per_backend(
    dist_init, monkeypatch
) -> None:
    """The weight cache daemon checks the declaration before it loads any
    weights, so it holds for exactly the backends that restore them."""
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4FusedMoE,
    )
    from vllm.preload.protocol import (
        UnsupportedQuantForIPCError,
        check_ipc_quant_support,
    )

    restorable = {
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        NvFp4MoeBackend.VLLM_CUTLASS,
        NvFp4MoeBackend.HUMMING,
    }
    for backend in NvFp4MoeBackend:
        with torch.device("meta"):
            layer = _humming_routed_experts(ModelOptNvFp4FusedMoE, monkeypatch, backend)
        supported = backend in restorable
        assert layer.quant_method.supports_pre_processed_weights is supported
        if supported:
            check_ipc_quant_support(layer)
        else:
            with pytest.raises(UnsupportedQuantForIPCError):
                check_ipc_quant_support(layer)


def test_b12x_mla_bmm_weight_zero_copy_export_and_restore(monkeypatch) -> None:
    import vllm.model_executor.layers.attention.b12x_mla_bmm as mla_bmm_mod

    quant_calls = 0

    def fake_quantize(weight_bf16: torch.Tensor, *, b_major: str):
        nonlocal quant_calls
        quant_calls += 1
        h, k, n = weight_bf16.shape
        return (
            torch.ones((h, k, n), dtype=torch.float8_e4m3fn),
            torch.full((h, k, n // 32), 127, dtype=torch.uint8),
        )

    def fake_prepare_bmm(*, batch, in_features, out_features, b_major, device):
        return types.SimpleNamespace(
            batch=batch,
            in_features=in_features,
            out_features=out_features,
            b_major=b_major,
        )

    monkeypatch.setattr(
        mla_bmm_mod,
        "get_b12x_gemm",
        lambda: types.SimpleNamespace(
            quantize_bmm_mxfp8_weight=fake_quantize,
            prepare_bmm=fake_prepare_bmm,
        ),
    )
    monkeypatch.setattr(mla_bmm_mod, "_normalize_device", lambda d: (d, 0))
    mla_bmm_mod._BMM_PREPARED_CACHE.clear()

    producer = nn.Module()
    pack_and_store_mla_mxfp8_weight(
        producer,
        local_attr="W_UK_T_mxfp8",
        dcp_attr="W_UK_T_dcp_qrep_mxfp8",
        weight_bf16=torch.randn((4, 64, 128), dtype=torch.bfloat16),
        b_major="n",
        dcp_group=None,
    )
    assert quant_calls == 1
    assert "_W_UK_T_mxfp8_values" in producer._buffers
    assert "_W_UK_T_mxfp8_scales" in producer._buffers

    consumer = nn.Module()
    rebuilt = _roundtrip_via_manifest(producer, consumer)
    assert (
        restore_mla_mxfp8_weight(
            consumer,
            local_attr="W_UK_T_mxfp8",
            dcp_attr="W_UK_T_dcp_qrep_mxfp8",
            batch=4,
            in_features=64,
            out_features=128,
            b_major="n",
            dcp_group=None,
        )
        is True
    )
    assert quant_calls == 1  # No re-quantization on consumer.
    assert isinstance(consumer.W_UK_T_mxfp8, B12xMxfp8BmmWeight)
    assert (
        consumer.W_UK_T_mxfp8.values.data_ptr()
        == rebuilt["_W_UK_T_mxfp8_values"].data_ptr()
    )
    assert (
        consumer.W_UK_T_mxfp8.scales.data_ptr()
        == rebuilt["_W_UK_T_mxfp8_scales"].data_ptr()
    )
    assert consumer.W_UK_T_mxfp8.shape == (4, 64, 128)
    assert consumer.W_UK_T_dcp_qrep_mxfp8 is None


def test_deepseek_v41_runtime_state_materialization_and_hooks(monkeypatch) -> None:
    from vllm.models.deepseek_v41.nvidia.model import (
        DeepseekV4DecoderLayer,
        DeepseekV4Model,
        DeepseekV41LLMForCausalLM,
    )

    # 1. DeepseekV4DecoderLayer: runs take_mxfp8_rows, skips boundary weight copy.
    layer = object.__new__(DeepseekV4DecoderLayer)
    nn.Module.__init__(layer)
    layer.token_parallel = True
    took_rows = False

    def take_rows():
        nonlocal took_rows
        took_rows = True

    layer.ffn = types.SimpleNamespace(take_mxfp8_rows=take_rows)
    original_boundary = torch.arange(16, dtype=torch.int32)
    layer.register_buffer(
        "hc_attn_boundary_weight", original_boundary.clone(), persistent=False
    )
    layer.register_buffer(
        "hc_ffn_boundary_weight", original_boundary.clone(), persistent=False
    )

    with weights_already_processed():
        layer.process_weights_after_loading()

    assert took_rows is True
    assert torch.equal(layer.hc_attn_boundary_weight, original_boundary)

    # 2. DeepseekV4Model: materializes meta plain tensor buffers in place via
    # swap_tensors so references held by layers are updated.
    model = object.__new__(DeepseekV4Model)
    nn.Module.__init__(model)
    model.dummy_param = nn.Parameter(torch.zeros(4), requires_grad=False)
    model.topk_indices_buffer = torch.empty((8, 4), dtype=torch.int32, device="meta")
    model.candidate_block_buffer = torch.empty((8, 2), dtype=torch.int32, device="meta")
    model._mtp_hidden_buffer = torch.empty((8, 16), dtype=torch.bfloat16, device="meta")
    model.engram_batch = None
    # Simulate decoder layer holding the exact buffer reference.
    shared_topk_ref = model.topk_indices_buffer
    shared_cand_ref = model.candidate_block_buffer

    model.process_weights_after_loading()

    assert not model.topk_indices_buffer.is_meta
    assert not shared_topk_ref.is_meta
    assert shared_topk_ref is model.topk_indices_buffer
    assert not shared_cand_ref.is_meta
    assert not model._mtp_hidden_buffer.is_meta

    # 3. DeepseekV41LLMForCausalLM: runs finalize_mhc_broadcast_weights, skips
    # drop_checkpoint_cache and collapse_huge_pages when pre-processed.
    lm = object.__new__(DeepseekV41LLMForCausalLM)
    nn.Module.__init__(lm)
    finalized = False

    def finalize_mhc():
        nonlocal finalized
        finalized = True

    lm.model = types.SimpleNamespace(
        finalize_mhc_broadcast_weights=finalize_mhc,
        vllm_config=types.SimpleNamespace(
            engram_config=types.SimpleNamespace(use_thp=True)
        ),
    )
    with weights_already_processed():
        lm.process_weights_after_loading()
    assert finalized is True


def test_engram_pre_processed_thp_and_staging_materialization(monkeypatch) -> None:
    import vllm.models.deepseek_v41.common.engram as engram_mod
    from vllm.models.deepseek_v41.common.engram import (
        Engram,
        ParallelEngramEmbedding,
    )

    # 1. ParallelEngramEmbedding validates pinned storage and probes THP pages.
    emb = object.__new__(ParallelEngramEmbedding)
    nn.Module.__init__(emb)
    emb.cpu_offload = True
    emb.peer_rows = 0
    emb.use_thp = True
    emb._shared_memory = None
    emb._packed = None
    emb._small_host_pages = False
    packed_backing = torch.zeros(4096, dtype=torch.uint8)
    emb.weight = nn.Parameter(packed_backing[:2048].view(16, 128), requires_grad=False)
    emb.weight_scale_inv = nn.Parameter(
        packed_backing[2048:2112].view(16, 4), requires_grad=False
    )

    # Unpinned tensor fails closed.
    with weights_already_processed(), pytest.raises(ValueError, match="pinned"):
        emb.process_weights_after_loading()

    # Pinned tensor with >=90% huge-page coverage reports _uses_small_host_pages=False.
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(engram_mod, "huge_page_bytes", lambda: 2 << 20)
    monkeypatch.setattr(
        engram_mod, "collapse_huge_pages", lambda addr, nbytes: (nbytes, nbytes)
    )
    with weights_already_processed():
        emb.process_weights_after_loading()

    assert emb._packed is not None
    assert emb._packed.data_ptr() == packed_backing.data_ptr()
    assert emb._small_host_pages is False
    assert emb._uses_small_host_pages is False

    # Low huge-page coverage reports _uses_small_host_pages=True.
    monkeypatch.setattr(
        engram_mod, "collapse_huge_pages", lambda addr, nbytes: (0, nbytes)
    )
    with weights_already_processed():
        emb.process_weights_after_loading()
    assert emb._small_host_pages is True
    assert emb._uses_small_host_pages is True

    # 2. Engram._init_staging on meta device does not crash and materializes later.
    engram = object.__new__(Engram)
    nn.Module.__init__(engram)
    engram._prefetch_stream = None
    engram.embed_tokens = types.SimpleNamespace(
        dp_size=1, part_n_hash_cols=2, cpu_offload=True
    )
    with torch.device("meta"):
        engram._init_staging(max_tokens=8, head_dim=32)
    assert engram.staged_rows.is_meta
    assert engram._prefetch_stream is None

    engram.q_weight = nn.Parameter(torch.zeros((4, 32), dtype=torch.bfloat16))
    engram.process_weights_after_loading()
    assert not engram.staged_rows.is_meta
    assert engram.staged_rows.shape == (8, 2, 32)


def test_b12x_grouped_mxfp8_bmm_roundtrip(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8 import b12x_bmm
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )

    num_groups, out_per_group, in_features = 4, 128, 128
    fake_wo = types.SimpleNamespace(
        pack_mxfp8_scales_for_dense_gemm=lambda s, m, k, num_groups: s.clone()
    )
    monkeypatch.setattr(b12x_bmm, "get_b12x_wo_mxfp8", lambda: fake_wo)
    monkeypatch.setattr(b12x_bmm, "is_grouped_b12x_mxfp8_supported", lambda: True)

    cfg = Mxfp8LinearLayerConfig(
        bmm_batch_size=num_groups,
        weight_shape=(num_groups * out_per_group, in_features),
    )
    kernel = object.__new__(b12x_bmm.B12xMxfp8BmmLinearKernel)
    kernel.config = cfg

    producer = nn.Module()
    producer.weight = nn.Parameter(
        torch.zeros(
            (num_groups * out_per_group, in_features),
            dtype=torch.float8_e4m3fn,
        ),
        requires_grad=False,
    )
    producer.weight_scale = nn.Parameter(
        torch.ones(
            (num_groups * out_per_group, in_features // 32),
            dtype=torch.uint8,
        ),
        requires_grad=False,
    )
    kernel.process_weights_after_loading(producer)

    assert hasattr(producer, "_b12x_grouped_mxfp8_values")
    assert hasattr(producer, "_b12x_grouped_mxfp8_scale_mma")
    assert producer.weight.numel() == 0

    consumer = nn.Module()
    consumer.register_buffer(
        "_b12x_grouped_mxfp8_values",
        producer._b12x_grouped_mxfp8_values,
        persistent=False,
    )
    consumer.register_buffer(
        "_b12x_grouped_mxfp8_scale_mma",
        producer._b12x_grouped_mxfp8_scale_mma,
        persistent=False,
    )
    kernel.restore_pre_processed_weights(consumer)

    packed = consumer.b12x_mxfp8_packed_weight
    assert isinstance(packed, b12x_bmm.PackedGroupedMxfp8Weight)
    assert packed.values.data_ptr() == producer._b12x_grouped_mxfp8_values.data_ptr()
    assert (
        packed.scale_mma.data_ptr() == producer._b12x_grouped_mxfp8_scale_mma.data_ptr()
    )
    assert (packed.num_groups, packed.out_features, packed.in_features) == (
        num_groups,
        out_per_group,
        in_features,
    )
    assert consumer.b12x_warmup_provider is kernel
