# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of `flashinfer_moe_ep_nosync` (FlashInfer's SM120 nosync MegaMoE
for small DP+EP calls) with a mocked FlashInfer: the kernel config, which
deployments and layers take the kernel, the transport and traffic-class
handling, the rank-uniform choice per call and the layer FlashInfer is given.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from vllm.config import KernelConfig
from vllm.model_executor.layers.fused_moe import flashinfer_moe_ep_nosync as nosync
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.model_executor.utils import weights_already_processed

AUTO = nosync.NosyncSettings(transport="auto", max_tokens_per_rank=224)
P2P = nosync.NosyncSettings(transport="p2p", max_tokens_per_rank=224)


def _moe(ep_size: int = 16, dp_size: int = 16, **overrides: Any) -> FusedMoEConfig:
    """A DeepSeek-V4.1-Flash routed-experts config under DP+EP, TP=1."""
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="flashinfer_rdma",
        enable_eplb=overrides.pop("enable_eplb", False),
    )
    num_experts = overrides.pop("num_experts", 384)
    fields: dict[str, Any] = dict(
        num_experts=num_experts,
        experts_per_token=6,
        hidden_dim=5120,
        intermediate_size=2304,
        num_local_experts=num_experts // ep_size,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.DeepseekV4,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
        max_num_tokens=8192,
        swiglu_limit=10.0,
    )
    fields.update(overrides)
    return FusedMoEConfig(**fields)


def test_kernel_config_fields():
    default = KernelConfig()
    assert not default.flashinfer_moe_ep_nosync
    assert default.flashinfer_moe_ep_nosync_transport == "auto"
    assert default.flashinfer_moe_ep_nosync_max_tokens == 224
    config = KernelConfig(
        flashinfer_moe_ep_nosync=True,
        flashinfer_moe_ep_nosync_transport=" NIC ",
        flashinfer_moe_ep_nosync_max_tokens=192,
    )
    assert config.flashinfer_moe_ep_nosync_transport == "nic"
    for bad in (
        {"flashinfer_moe_ep_nosync_max_tokens": 0},
        {"flashinfer_moe_ep_nosync_max_tokens": 225},
        {"flashinfer_moe_ep_nosync_transport": "lsa"},
    ):
        with pytest.raises(ValidationError):
            KernelConfig(**bad)

    parallel = SimpleNamespace(use_ubatching=True, enable_elastic_ep=False)
    vllm_config = SimpleNamespace(kernel_config=config, parallel_config=parallel)
    assert nosync.nosync_settings(vllm_config) == nosync.NosyncSettings(
        transport="nic", max_tokens_per_rank=192, microbatching=True
    )
    vllm_config.kernel_config = default
    assert nosync.nosync_settings(vllm_config) is None


@pytest.mark.parametrize(
    ("moe_kwargs", "settings", "spans_hosts"),
    [
        ({}, AUTO, True),  # DP16 x EP16 over two hosts
        ({"ep_size": 8, "dp_size": 8}, P2P, False),  # EP8 on one host
        ({"ep_size": 32, "dp_size": 32}, nosync.NosyncSettings("nic", 224), True),
    ],
)
def test_dsv41_deployments_run_nosync(moe_kwargs, settings, spans_hosts):
    reasons = nosync.deployment_unsupported_reasons(
        _moe(**moe_kwargs), settings, capability=(12, 0), spans_hosts=spans_hosts
    )
    assert reasons == ()


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"capability": (10, 3)}, "compute capability 10.3, needs 12.0"),
        ({"capability": (12, 1)}, "compute capability 12.1, needs 12.0"),
        ({"capability": None}, "compute capability unknown"),
        ({"moe": {"dp_size": 1}}, "no expert-parallel all2all"),
        ({"moe": {"ep_size": 64, "dp_size": 64}}, "64 EP ranks, at most 32"),
        ({"moe": {"enable_eplb": True}}, "EPLB"),
        ({"moe": {"num_logical_experts": 368}}, "EPLB"),
        ({"settings": {"microbatching": True}}, "microbatching (DBO)"),
        ({"settings": {"elastic_ep": True}}, "elastic EP"),
        ({"moe": {"is_lora_enabled": True}}, "LoRA"),
        ({"moe": {"activation": MoEActivation.GELU}}, "gelu activation"),
        ({"moe": {"swiglu_alpha": 1.702}}, "SwiGLU alpha or beta"),
        ({"moe": {"has_bias": True}}, "expert bias"),
        ({"moe": {"in_dtype": torch.float16}}, "needs bfloat16"),
        ({"moe": {"experts_per_token": 9}}, "top-9 routing"),
        ({"moe": {"hidden_dim": 5000}}, "hidden size 5000"),
        ({"moe": {"hidden_dim": 8192}}, "hidden size 8192"),
        ({"moe": {"intermediate_size": 2400}}, "intermediate size 2400"),
        ({"moe": {"num_experts": 392}}, "392 experts over 16 EP ranks"),
        ({"moe": {"num_experts": 1056}}, "66 experts per rank, at most 64"),
        ({"settings": {"transport": "p2p"}}, "transport 'p2p' across hosts"),
    ],
)
def test_unsupported_deployments_keep_the_configured_path(change, expected):
    moe = _moe(**change.get("moe", {}))
    settings = dataclasses.replace(AUTO, **change.get("settings", {}))
    reasons = nosync.deployment_unsupported_reasons(
        moe, settings, capability=change.get("capability", (12, 0)), spans_hosts=True
    )
    assert len(reasons) == 1 and expected in reasons[0], reasons


@pytest.mark.parametrize(
    ("settings", "api", "nccl", "comm_ptr", "expected"),
    [
        (AUTO, True, 23007, True, ()),
        (P2P, True, 22803, False, ()),  # no GIN, no NCCL Device API needed
        (P2P, False, 23007, True, ("FlashInfer without",)),
        (AUTO, True, 22803, True, ("NCCL 2.28.3, GIN needs 2.30.7",)),
        (AUTO, True, None, True, ("NCCL unknown",)),
        (AUTO, True, 23007, False, ("without _comm_ptr",)),
    ],
)
def test_runtime_prerequisites(monkeypatch, settings, api, nccl, comm_ptr, expected):
    monkeypatch.setattr(nosync, "has_flashinfer_moe_ep_nosync", lambda: api)
    monkeypatch.setattr(nosync, "_get_runtime_nccl_version", lambda: nccl)
    process_group = type(
        "ProcessGroupNCCL", (), {"_comm_ptr": None} if comm_ptr else {}
    )
    monkeypatch.setattr(
        torch.distributed, "ProcessGroupNCCL", process_group, raising=False
    )
    reasons = nosync.runtime_unsupported_reasons(settings)
    assert len(reasons) == len(expected)
    assert all(want in got for want, got in zip(expected, reasons)), reasons


def test_layer_and_fallback_requirements():
    layer = SimpleNamespace(
        expert_placement_strategy="linear", apply_router_weight_on_input=False
    )
    assert nosync.layer_unsupported_reasons(layer) == ()
    with weights_already_processed():
        assert "pre-processed" in nosync.layer_unsupported_reasons(layer)[0]
    layer.expert_placement_strategy = "round_robin"
    layer.apply_router_weight_on_input = True
    assert len(nosync.layer_unsupported_reasons(layer)) == 2

    class FlashInferRdmaPrepareAndFinalize:
        pass

    kernel = SimpleNamespace(
        is_monolithic=False,
        output_is_reduced=lambda: True,
        input_quant_key=lambda: None,
        prepare_finalize=FlashInferRdmaPrepareAndFinalize(),
    )
    assert nosync.fallback_unsupported_reasons(kernel) == ()
    assert nosync.fallback_unsupported_reasons(None)
    kernel.output_is_reduced = lambda: False
    assert (
        "FlashInferRdmaPrepareAndFinalize leaves the routed output"
        in (nosync.fallback_unsupported_reasons(kernel)[0])
    )
    kernel.is_monolithic = True
    assert nosync.fallback_unsupported_reasons(kernel) == (
        "no modular MoE kernel to fall back to",
    )


@pytest.mark.parametrize(
    ("transport", "env", "warns"),
    [
        ("auto", {}, True),
        ("nic", {}, True),
        ("auto", {"NCCL_IB_TC": "162"}, False),
        ("nic", {"NCCL_GIN_IB_TC": "162"}, False),
        ("p2p", {}, False),
    ],
)
def test_gin_traffic_class_warning(monkeypatch, transport, env, warns):
    for name in ("NCCL_GIN_IB_TC", "NCCL_IB_TC"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    warnings: list[tuple] = []
    monkeypatch.setattr(
        nosync, "logger", SimpleNamespace(warning_once=lambda *a: warnings.append(a))
    )
    nosync.warn_if_gin_traffic_class_unset(
        dataclasses.replace(AUTO, transport=transport)
    )
    assert bool(warnings) == warns


def test_p2p_checks_whether_the_ep_group_spans_hosts(monkeypatch):
    monkeypatch.setattr(nosync, "device_capability", lambda: (12, 0))
    monkeypatch.setattr(nosync, "runtime_unsupported_reasons", lambda s: ())
    asked: list[bool] = []

    def spans_hosts() -> bool:
        asked.append(True)
        return True

    monkeypatch.setattr(nosync, "ep_group_spans_hosts", spans_hosts)
    layer = SimpleNamespace(
        moe_config=_moe(),
        expert_placement_strategy="linear",
        apply_router_weight_on_input=False,
    )
    assert nosync.unsupported_reasons(layer, AUTO) == ()
    assert not asked  # GIN reaches other hosts
    assert "across hosts" in nosync.unsupported_reasons(layer, P2P)[0]


def test_ep_group_spans_hosts_as_its_all2all_manager_found(monkeypatch):
    group = SimpleNamespace(device_communicator=None)
    monkeypatch.setattr(nosync, "get_ep_group", lambda: group)
    assert nosync.ep_group_spans_hosts()  # unknown: assume it does
    group.device_communicator = SimpleNamespace(
        all2all_manager=SimpleNamespace(internode=False)
    )
    assert not nosync.ep_group_spans_hosts()


def test_rank_uniform_token_bound(monkeypatch):
    context = SimpleNamespace(dp_metadata=None)
    monkeypatch.setattr(nosync, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(nosync, "get_forward_context", lambda: context)
    capturing = [False]
    monkeypatch.setattr(
        nosync,
        "current_platform",
        SimpleNamespace(is_current_stream_capturing=lambda: capturing[0]),
    )
    reduced: list[Any] = []

    def all_reduce(tensor, op, group):
        reduced.append((op, group))
        tensor.fill_(300)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    # DP steps: the largest DP rank decides, whatever this rank holds.
    context.dp_metadata = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor([3, 224, 17], dtype=torch.int32)
    )
    assert nosync.max_rank_tokens(3, "cpu", 16) == 224
    # A captured graph keeps the choice for its padded size.
    context.dp_metadata = None
    capturing[0] = True
    assert nosync.max_rank_tokens(192, "cpu", 16) == 192
    assert not reduced
    # Other eager calls ask the EP group.
    capturing[0] = False
    assert nosync.max_rank_tokens(5, "cpu", 16) == 300
    assert reduced == [(torch.distributed.ReduceOp.MAX, "cpu")]


class _FakeFlashInfer:
    """`flashinfer.moe_ep` as far as the adapter uses it."""

    def __init__(self) -> None:
        self.layers: list[Any] = []
        self.preprocessed: list[Any] = []
        outer = self

        class MoEEpMegaLayer:
            def __init__(self, bootstrap, fleet_params, weights, backend):
                self.args = (bootstrap, fleet_params, weights, backend)
                self.calls: list[Any] = []
                self.warmed_up = False
                outer.layers.append(self)

            def warmup(self):
                self.warmed_up = True

            def forward(self, tensors, **kwargs):
                self.calls.append((tensors, kwargs))
                return torch.ones_like(tensors.hidden_states)

        @dataclasses.dataclass(frozen=True)
        class NosyncMegaWeights:
            w13: torch.Tensor
            w2: torch.Tensor
            w13_scale: torch.Tensor
            w2_scale: torch.Tensor

        def preprocess(weights, *, hidden_size, intermediate_size):
            outer.preprocessed.append((weights, hidden_size, intermediate_size))
            return NosyncMegaWeights(
                weights.w13.clone(),
                weights.w2.contiguous(),  # FlashInfer keeps a contiguous w2
                weights.w13_scale.clone(),
                weights.w2_scale.clone(),
            )

        record = lambda **kwargs: SimpleNamespace(**kwargs)  # noqa: E731
        self.module = types.ModuleType("flashinfer.moe_ep")
        self.module.__dict__.update(
            BootstrapConfig=record,
            FleetParams=record,
            MegaConfig=record,
            MoEEpTensors=record,
            PrequantizedMoEWeights=record,
            Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig=record,
            MoEEpMegaLayer=MoEEpMegaLayer,
            preprocess_sm120_mxfp4_mxfp8_nosync_mega_weights=preprocess,
        )


@pytest.fixture
def flashinfer(monkeypatch) -> _FakeFlashInfer:
    fake = _FakeFlashInfer()
    package = types.ModuleType("flashinfer")
    package.__dict__["moe_ep"] = fake.module
    monkeypatch.setitem(sys.modules, "flashinfer", package)
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake.module)
    group = SimpleNamespace(
        world_size=4, rank_in_group=1, device_group="nccl", cpu_group="gloo"
    )
    monkeypatch.setattr(nosync, "get_ep_group", lambda: group)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)
    return fake


def _expert_weights(experts=2, hidden=512, intermediate=256):
    return (
        torch.randint(
            0, 255, (experts, 2 * intermediate, hidden // 2), dtype=torch.uint8
        ),
        torch.randint(0, 255, (experts, hidden, intermediate // 2), dtype=torch.uint8),
        torch.randint(
            0, 255, (experts, 2 * intermediate, hidden // 32), dtype=torch.uint8
        ),
        torch.randint(0, 255, (experts, hidden, intermediate // 32), dtype=torch.uint8),
    )


def test_expert_weights_never_alias_the_layer(flashinfer):
    w13, w2, s13, s2 = _expert_weights()
    weights = nosync.nosync_expert_weights(w13, w2, s13, s2)
    assert flashinfer.preprocessed[0][1:] == (512, 256)
    assert torch.equal(weights.w2, w2)
    assert weights.w2.untyped_storage().data_ptr() != w2.untyped_storage().data_ptr()


@pytest.mark.parametrize(
    ("swiglu_limit", "max_tokens", "max_num_tokens", "capacity"),
    [(10.0, 224, 8192, 224), (None, 128, 8192, 128), (10.0, 224, 200, 200)],
)
def test_flashinfer_layer_and_calls(
    monkeypatch, flashinfer, swiglu_limit, max_tokens, max_num_tokens, capacity
):
    moe = _moe(
        ep_size=4,
        dp_size=4,
        num_experts=8,
        hidden_dim=512,
        intermediate_size=256,
        swiglu_limit=swiglu_limit,
        max_num_tokens=max_num_tokens,
    )
    settings = nosync.NosyncSettings("nic", max_tokens)
    weights = nosync.nosync_expert_weights(*_expert_weights())
    layer = nosync.FlashInferNosyncMoE(moe, settings, weights)
    bootstrap, fleet, pack, backend = flashinfer.layers[0].args
    assert (bootstrap.world_size, bootstrap.rank, bootstrap.device) == (4, 1, 1)
    assert bootstrap.process_group == "nccl"
    assert (fleet.num_experts, fleet.token_hidden_size) == (8, 512)
    assert fleet.max_tokens_per_rank == layer.capacity == capacity
    assert pack is None and backend.transformed_weights is weights
    assert backend.quantize_input and not backend.preprocess_weights
    kernel = backend.megakernel
    assert (kernel.intermediate_size, kernel.top_k, kernel.transport) == (256, 6, "nic")
    assert kernel.swiglu_limit == (math.inf if swiglu_limit is None else 10.0)

    events: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group: events.append(("barrier", group))
    )
    layer.warmup()
    assert events == ["sync", ("barrier", "gloo")] and flashinfer.layers[0].warmed_up

    shared_calls: list[Any] = []
    shared = lambda x, order: shared_calls.append((x, order))  # noqa: E731
    x = torch.randn(5, 512, dtype=torch.bfloat16)
    ids = torch.randint(0, 8, (5, 6), dtype=torch.int32)
    weights_in = torch.rand(5, 6, dtype=torch.bfloat16)
    out = layer.apply(x, weights_in, ids, shared, "shared input")
    tensors, kwargs = flashinfer.layers[0].calls[0]
    assert tensors.hidden_states is x and not kwargs  # an owned output
    assert tensors.topk_ids.dtype == torch.int64 and torch.equal(tensors.topk_ids, ids)
    assert tensors.topk_weights.dtype == torch.float32
    assert torch.equal(out, torch.ones_like(x))
    assert shared_calls == [("shared input", SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)]
    with pytest.raises(RuntimeError, match="exceed the nosync MegaMoE workspace"):
        layer.apply(
            torch.zeros(capacity + 1, 512, dtype=torch.bfloat16),
            weights_in,
            ids,
            None,
            None,
        )

    bounds = iter([capacity, capacity + 1])
    monkeypatch.setattr(nosync, "max_rank_tokens", lambda *args: next(bounds))
    assert layer.runs(1)
    assert not layer.runs(1)
