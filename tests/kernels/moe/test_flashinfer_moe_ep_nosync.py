# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of `flashinfer_moe_ep_nosync` (FlashInfer's SM120 nosync MegaMoE
as the routed experts of DP+EP decode instances) with a mocked FlashInfer: the
kernel config and the decode-role gate, which deployments and layers take the
kernel, the transport and traffic-class handling, the single copy of the
experts, the rank-uniform chunks and the layer FlashInfer is given.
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
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.config import KernelConfig, KVTransferConfig
from vllm.model_executor.layers.fused_moe import flashinfer_moe_ep_nosync as nosync
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)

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
    assert default.flashinfer_moe_ep_nosync_activation == "mxfp8"
    config = KernelConfig(
        flashinfer_moe_ep_nosync=True,
        flashinfer_moe_ep_nosync_transport=" NIC ",
        flashinfer_moe_ep_nosync_max_tokens=192,
        flashinfer_moe_ep_nosync_activation=" MXFP4 ",
    )
    assert config.flashinfer_moe_ep_nosync_transport == "nic"
    assert config.flashinfer_moe_ep_nosync_activation == "mxfp4"
    for bad in (
        {"flashinfer_moe_ep_nosync_max_tokens": 0},
        {"flashinfer_moe_ep_nosync_max_tokens": 225},
        {"flashinfer_moe_ep_nosync_transport": "lsa"},
        {"flashinfer_moe_ep_nosync_activation": "nvfp4"},
        {"flashinfer_moe_ep_nosync_activation": "fp8"},
    ):
        with pytest.raises(ValidationError):
            KernelConfig(**bad)

    parallel = SimpleNamespace(use_ubatching=True, enable_elastic_ep=False)
    vllm_config = SimpleNamespace(
        kernel_config=config,
        parallel_config=parallel,
        kv_transfer_config=_kv("NixlConnector", "kv_consumer"),
    )
    assert nosync.nosync_settings(vllm_config) == nosync.NosyncSettings(
        transport="nic",
        max_tokens_per_rank=192,
        activation="mxfp4",
        microbatching=True,
    )
    vllm_config.kernel_config = default
    assert nosync.nosync_settings(vllm_config) is None


def _kv(connector: str, role: str, *children: str) -> KVTransferConfig:
    extra = {
        "connectors": [
            {"kv_connector": "NixlConnector", "kv_role": child} for child in children
        ]
    }
    return KVTransferConfig(
        kv_connector=connector,
        kv_role=role,
        kv_connector_extra_config=extra if children else {},
    )


@pytest.mark.parametrize(
    ("kv_transfer_config", "role"),
    [
        (_kv("NixlConnector", "kv_consumer"), None),
        (_kv("MultiConnector", "kv_consumer", "kv_consumer", "kv_consumer"), None),
        (_kv("NixlConnector", "kv_producer"), "a KV producer"),
        (_kv("NixlConnector", "kv_both"), "a KV producer"),
        (_kv("MultiConnector", "kv_consumer", "kv_consumer", "kv_both"), "a KV prod"),
        (None, "no KV transfer"),
    ],
)
def test_only_decode_instances_run_nosync(monkeypatch, kv_transfer_config, role):
    """Decode instances (KV consumers only) run the kernel; prefill instances,
    mixed roles and instances without P/D keep the configured path."""
    warnings: list[tuple] = []
    monkeypatch.setattr(
        nosync, "logger", SimpleNamespace(warning_once=lambda *a: warnings.append(a))
    )
    vllm_config = SimpleNamespace(
        kernel_config=KernelConfig(flashinfer_moe_ep_nosync=True),
        parallel_config=SimpleNamespace(use_ubatching=False, enable_elastic_ep=False),
        kv_transfer_config=kv_transfer_config,
    )
    settings = nosync.nosync_settings(vllm_config)
    assert (settings is None) == (role is not None)
    assert len(warnings) == (role is not None)
    if role is not None:
        assert role in warnings[0][1]


@pytest.mark.parametrize(
    ("moe_kwargs", "settings", "spans_hosts"),
    [
        ({}, AUTO, True),  # DP16 x EP16 over two hosts
        ({"ep_size": 8, "dp_size": 8}, P2P, False),  # EP8 on one host
        (
            {"ep_size": 24, "dp_size": 24},
            nosync.NosyncSettings("auto", 224, activation="mxfp4"),
            True,
        ),  # DP24 x EP24 (16 local experts/rank) W4A4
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
    ("settings", "api", "act_api", "nccl", "comm_ptr", "expected"),
    [
        (AUTO, True, False, 23007, True, ()),
        (
            dataclasses.replace(AUTO, activation="mxfp4"),
            True,
            True,
            23007,
            True,
            (),
        ),
        (
            dataclasses.replace(AUTO, activation="mxfp4"),
            True,
            False,
            23007,
            True,
            ("activation='mxfp4'",),
        ),
        (P2P, True, False, 22803, False, ()),  # no GIN, no NCCL Device API needed
        (P2P, False, False, 23007, True, ("FlashInfer without",)),
        (AUTO, True, True, 22803, True, ("NCCL 2.28.3, GIN needs 2.30.7",)),
        (AUTO, True, True, None, True, ("NCCL unknown",)),
        (AUTO, True, True, 23007, False, ("without _comm_ptr",)),
    ],
)
def test_runtime_prerequisites(
    monkeypatch, settings, api, act_api, nccl, comm_ptr, expected
):
    monkeypatch.setattr(nosync, "has_flashinfer_moe_ep_nosync", lambda: api)
    monkeypatch.setattr(
        nosync, "has_flashinfer_moe_ep_nosync_activation", lambda: act_api
    )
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


def test_layer_requirements():
    layer = SimpleNamespace(
        expert_placement_strategy="linear", apply_router_weight_on_input=False
    )
    assert nosync.layer_unsupported_reasons(layer) == ()
    layer.expert_placement_strategy = "round_robin"
    layer.apply_router_weight_on_input = True
    assert nosync.layer_unsupported_reasons(layer) == (
        "round_robin expert placement",
        "router weights applied to the input",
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
                # The kernel's stand-in: twice the input, into the caller's rows.
                self.calls.append((tensors, kwargs))
                tensors.output.copy_(tensors.hidden_states * 2)
                return tensors.output

        @dataclasses.dataclass(frozen=True)
        class NosyncMegaWeights:
            w13: torch.Tensor
            w2: torch.Tensor
            w13_scale: torch.Tensor
            w2_scale: torch.Tensor

        def preprocess(weights, *, hidden_size, intermediate_size):
            # Like FlashInfer, keep no reference to the input tensors.
            outer.preprocessed.append((hidden_size, intermediate_size))
            return NosyncMegaWeights(
                weights.w13.clone(),
                weights.w2.contiguous(),  # FlashInfer keeps a contiguous w2
                weights.w13_scale.clone(),
                weights.w2_scale.clone(),
            )

        @dataclasses.dataclass(frozen=True)
        class TransformedCakeMegaWeights:
            w1_fp4: torch.Tensor
            w1_sfb: torch.Tensor
            w2_fp4: torch.Tensor
            w2_sfb: torch.Tensor
            w1_b8: torch.Tensor
            w2_b8: torch.Tensor

        class FakeNosyncSublayer:
            def __init__(self, limit: int) -> None:
                self.limit = limit
                self.warmed_up = False
                self.calls: list[Any] = []
                self._staged: Any = None

            def warmup(self) -> None:
                self.warmed_up = True

            def stage_inputs(self, tensors, *, compile_tokens_per_rank=None):
                self._staged = tensors
                self.calls.append((tensors, compile_tokens_per_rank))

            def compute_staged(self, *, output):
                output.copy_(self._staged.hidden_states * 3)
                return output

        class FakeCakeBase:
            def __init__(self, transformed: TransformedCakeMegaWeights) -> None:
                self._transformed = transformed
                self.warmed_up = False
                self.calls: list[Any] = []
                self._staged: Any = None

            def get_transformed_weights(self) -> TransformedCakeMegaWeights:
                return self._transformed

            def warmup(self) -> None:
                self.warmed_up = True

            def stage_inputs(
                self,
                tensors,
                *,
                compile_tokens_per_rank=None,
                rows_by_rank=None,
            ):
                self._staged = tensors
                self.calls.append((tensors, compile_tokens_per_rank, rows_by_rank))

            def compute_staged(self, *, output):
                output.copy_(self._staged.hidden_states * 5)
                return output

        class MoEEpNosyncLayer:
            def __init__(
                self, bootstrap, fleet_params, weights, backend, nosync_options
            ):
                self.args = (bootstrap, fleet_params, weights, backend, nosync_options)
                self._transformed = TransformedCakeMegaWeights(
                    w1_fp4=weights.w13.clone(),
                    w1_sfb=weights.w13_scale.clone(),
                    w2_fp4=weights.w2.clone(),
                    w2_sfb=weights.w2_scale.clone(),
                    w1_b8=torch.empty(0, dtype=torch.uint8),
                    w2_b8=torch.empty(0, dtype=torch.uint8),
                )
                self.base = FakeCakeBase(self._transformed)
                self.nosync: FakeNosyncSublayer | None = None
                self._limit = nosync_options.max_tokens_per_rank
                self._staged: Any = None
                self.warmed_up = False
                self.disable_nosync_on_warmup = False
                outer.layers.append(self)

            def warmup(self) -> None:
                self.warmed_up = True
                self.base.warmup()
                if not self.disable_nosync_on_warmup:
                    self.nosync = FakeNosyncSublayer(self._limit)

            def stage_inputs(
                self,
                tensors,
                *,
                compile_tokens_per_rank=None,
                rows_by_rank=None,
            ) -> None:
                use_nosync = (
                    self.nosync is not None
                    and compile_tokens_per_rank is not None
                    and compile_tokens_per_rank <= self._limit
                )
                if use_nosync:
                    self._staged = self.nosync
                    self.nosync.stage_inputs(
                        tensors, compile_tokens_per_rank=compile_tokens_per_rank
                    )
                else:
                    self._staged = self.base
                    self.base.stage_inputs(
                        tensors,
                        compile_tokens_per_rank=compile_tokens_per_rank,
                        rows_by_rank=rows_by_rank,
                    )

            def compute_staged(self, *, output):
                return self._staged.compute_staged(output=output)

        def moe_ep_layer(bootstrap, fleet_params, weights, *, backend, nosync=None):
            assert nosync is not None
            return MoEEpNosyncLayer(bootstrap, fleet_params, weights, backend, nosync)

        record = lambda **kwargs: SimpleNamespace(**kwargs)  # noqa: E731
        self.module = types.ModuleType("flashinfer.moe_ep")
        self.module.__dict__.update(
            BootstrapConfig=record,
            FleetParams=record,
            MegaConfig=record,
            MoEEpTensors=record,
            NosyncOptions=record,
            PrequantizedMoEWeights=record,
            Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig=record,
            Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig=record,
            MoEEpLayer=moe_ep_layer,
            MoEEpMegaLayer=MoEEpMegaLayer,
            MoEEpNosyncLayer=MoEEpNosyncLayer,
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


def _expert_layer(experts=2, hidden=512, intermediate=256) -> torch.nn.Module:
    """A layer with MXFP4 expert parameters in the checkpoint layout."""
    layer = torch.nn.Module()
    for name, shape in (
        ("w13_weight", (experts, 2 * intermediate, hidden // 2)),
        ("w2_weight", (experts, hidden, intermediate // 2)),
        ("w13_weight_scale", (experts, 2 * intermediate, hidden // 32)),
        ("w2_weight_scale", (experts, hidden, intermediate // 32)),
    ):
        data = torch.randint(0, 255, shape, dtype=torch.uint8)
        layer.register_parameter(name, torch.nn.Parameter(data, requires_grad=False))
    return layer


def test_layer_holds_one_copy_of_its_experts(flashinfer):
    """The kernel's layout replaces the checkpoint's in the parameters: the
    rearranged tensors become the parameters, the checkpoint storage they
    replace is released, and `w2`, whose layout the kernel shares, keeps it."""
    layer = _expert_layer()
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    checkpoint = {n: StorageWeakRef(getattr(layer, n).untyped_storage()) for n in names}
    weights = nosync.nosync_expert_weights(layer)
    assert flashinfer.preprocessed == [(512, 256)]
    nosync.bind_expert_weights(layer, weights)
    kernel = (weights.w13, weights.w2, weights.w13_scale, weights.w2_scale)
    for name, tensor in zip(names, kernel):
        assert getattr(layer, name).data_ptr() == tensor.data_ptr()
    del weights, kernel
    assert [checkpoint[n].expired() for n in names] == [True, False, True, True]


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
    weights = nosync.nosync_expert_weights(_expert_layer())
    layer = nosync.FlashInferNosyncMoE(moe, settings, weights)
    bootstrap, fleet, pack, backend = flashinfer.layers[0].args
    assert (bootstrap.world_size, bootstrap.rank, bootstrap.device) == (4, 1, 1)
    assert bootstrap.process_group == "nccl"
    assert (fleet.num_experts, fleet.token_hidden_size) == (8, 512)
    assert fleet.max_tokens_per_rank == layer.capacity == capacity
    assert pack is None and backend.transformed_weights is weights
    assert backend.quantize_input and not backend.preprocess_weights
    kernel = backend.megakernel
    assert (
        kernel.intermediate_size,
        kernel.top_k,
        kernel.transport,
        kernel.activation,
    ) == (256, 6, "nic", "mxfp8")
    assert kernel.swiglu_limit == (math.inf if swiglu_limit is None else 10.0)

    events: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group: events.append(("barrier", group))
    )
    layer.warmup()
    assert events == ["sync", ("barrier", "gloo")] and flashinfer.layers[0].warmed_up

    monkeypatch.setattr(nosync, "max_rank_tokens", lambda num_tokens, *_: num_tokens)
    x = torch.randn(5, 512, dtype=torch.bfloat16)
    ids = torch.randint(0, 8, (5, 6), dtype=torch.int32)
    weights_in = torch.rand(5, 6, dtype=torch.bfloat16)
    out = layer.apply(x, weights_in, ids)
    (tensors, kwargs), *rest = flashinfer.layers[0].calls
    assert not rest and not kwargs
    assert torch.equal(tensors.hidden_states, x)
    assert tensors.output.data_ptr() == out.data_ptr()  # written in place
    assert tensors.topk_ids.dtype == torch.int64 and torch.equal(tensors.topk_ids, ids)
    assert tensors.topk_weights.dtype == torch.float32
    assert torch.equal(out, x * 2)


@pytest.mark.parametrize(
    ("bound", "rows", "chunk_rows"),
    [
        (300, 300, [224, 76]),  # the busiest rank
        (300, 5, [5, 0]),  # a quieter rank makes the same calls
        (300, 0, [0, 0]),  # an idle rank too
        (224, 224, [224]),
        (1, 1, [1]),
        (0, 0, [0]),  # every rank idle: still one call
        (900, 450, [224, 224, 2, 0, 0]),
    ],
)
def test_calls_run_in_rank_uniform_chunks(
    monkeypatch, flashinfer, bound, rows, chunk_rows
):
    """Every rank makes `ceil(max_rank_tokens / capacity)` calls, passing short
    or empty chunks, and the output comes back in token order."""
    moe = _moe(ep_size=4, dp_size=4, num_experts=8, hidden_dim=512)
    weights = nosync.nosync_expert_weights(_expert_layer())
    layer = nosync.FlashInferNosyncMoE(moe, nosync.NosyncSettings("auto", 224), weights)
    monkeypatch.setattr(nosync, "max_rank_tokens", lambda *_: bound)
    assert layer.num_chunks(rows) == len(chunk_rows)
    x = torch.randn(rows, 512, dtype=torch.bfloat16)
    ids = torch.randint(0, 8, (rows, 6), dtype=torch.int64)
    out = layer.apply(x, torch.rand(rows, 6), ids)
    calls = flashinfer.layers[0].calls
    assert [t.hidden_states.shape[0] for t, _ in calls] == chunk_rows
    assert [t.topk_ids.shape[0] for t, _ in calls] == chunk_rows
    assert torch.equal(out, x * 2)


def test_rows_beyond_the_agreed_calls_fail_loudly(monkeypatch, flashinfer):
    moe = _moe(ep_size=4, dp_size=4, num_experts=8, hidden_dim=512)
    weights = nosync.nosync_expert_weights(_expert_layer())
    layer = nosync.FlashInferNosyncMoE(moe, nosync.NosyncSettings("auto", 224), weights)
    monkeypatch.setattr(nosync, "max_rank_tokens", lambda *_: 100)
    x = torch.zeros(225, 512, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="its peers agreed on"):
        layer.apply(x, torch.rand(225, 6), torch.zeros(225, 6, dtype=torch.int64))
    assert not flashinfer.layers[0].calls


def test_ep24_mxfp4_activation_eligibility_and_forwarding(monkeypatch, flashinfer):
    """Non-power-of-2 EP=24 (384 experts -> 16 local experts/rank) with opt-in
    W4A4 (`activation="mxfp4"`) passes eligibility checks and forwards both
    `world_size=24` and `activation="mxfp4"` to FlashInfer."""
    moe = _moe(
        ep_size=24,
        dp_size=24,
        num_experts=384,
        hidden_dim=5120,
        intermediate_size=2304,
    )
    assert moe.num_local_experts == 16
    settings = nosync.NosyncSettings(
        transport="auto", max_tokens_per_rank=224, activation="mxfp4"
    )
    assert (
        nosync.deployment_unsupported_reasons(
            moe, settings, capability=(12, 0), spans_hosts=True
        )
        == ()
    )
    monkeypatch.setattr(nosync, "has_flashinfer_moe_ep_nosync", lambda: True)
    monkeypatch.setattr(nosync, "has_flashinfer_moe_ep_nosync_activation", lambda: True)
    monkeypatch.setattr(nosync, "_get_runtime_nccl_version", lambda: 23007)
    monkeypatch.setattr(
        torch.distributed,
        "ProcessGroupNCCL",
        type("ProcessGroupNCCL", (), {"_comm_ptr": None}),
        raising=False,
    )
    assert nosync.runtime_unsupported_reasons(settings) == ()

    ep24_group = SimpleNamespace(
        world_size=24, rank_in_group=17, device_group="nccl", cpu_group="gloo"
    )
    monkeypatch.setattr(nosync, "get_ep_group", lambda: ep24_group)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)

    weights = nosync.nosync_expert_weights(
        _expert_layer(experts=16, hidden=5120, intermediate=2304)
    )
    layer = nosync.FlashInferNosyncMoE(moe, settings, weights)
    bootstrap, fleet, pack, backend = flashinfer.layers[0].args
    assert (bootstrap.world_size, bootstrap.rank) == (24, 17)
    assert (
        fleet.num_experts,
        fleet.max_tokens_per_rank,
        fleet.token_hidden_size,
    ) == (384, 224, 5120)
    assert pack is None and backend.quantize_input and not backend.preprocess_weights
    kernel = backend.megakernel
    assert kernel.intermediate_size == 2304
    assert kernel.top_k == 6
    assert kernel.transport == "auto"
    assert kernel.activation == "mxfp4"

    monkeypatch.setattr(nosync, "max_rank_tokens", lambda num_tokens, *_: num_tokens)
    x = torch.randn(4, 5120, dtype=torch.bfloat16)
    ids = torch.randint(0, 384, (4, 6), dtype=torch.int32)
    out = layer.apply(x, torch.rand(4, 6, dtype=torch.bfloat16), ids)
    assert torch.equal(out, x * 2)


def test_legacy_megakernel_config_without_activation_param(flashinfer):
    """Older FlashInfer builds without `activation` on the megakernel config
    still run the default `"mxfp8"` path without passing `activation=`."""

    @dataclasses.dataclass
    class LegacyConfig:
        intermediate_size: int
        top_k: int
        swiglu_limit: float = 10.0
        transport: str = "p2p"

    flashinfer.module.__dict__["Sm120_Mxfp4_Mxfp8_Bf16_Nosync_MegaMoeConfig"] = (
        LegacyConfig
    )
    moe = _moe(ep_size=4, dp_size=4, num_experts=8, hidden_dim=512)
    weights = nosync.nosync_expert_weights(_expert_layer())
    nosync.FlashInferNosyncMoE(moe, nosync.NosyncSettings("auto", 224), weights)
    kernel = flashinfer.layers[0].args[3].megakernel
    assert isinstance(kernel, LegacyConfig)
    assert kernel.transport == "auto"


def test_unified_hybrid_env_unlocks_non_pd_instances(monkeypatch):
    """`VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED=1` unlocks unified (non-P/D)
    instances without requiring CLI `--kernel-config`, while `=0` keeps the
    existing P/D decode-only gate intact."""
    parallel = SimpleNamespace(use_ubatching=False, enable_elastic_ep=False)
    vllm_config = SimpleNamespace(
        kernel_config=KernelConfig(),
        parallel_config=parallel,
        kv_transfer_config=None,
    )
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED", "0")
    assert nosync.nosync_settings(vllm_config) is None

    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_UNIFIED", "1")
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_MAX_ROWS", raising=False)
    monkeypatch.delenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_RETURN_CODEC", raising=False)
    monkeypatch.delenv(
        "VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_TRANSPORT_TABLE", raising=False
    )
    settings = nosync.nosync_settings(vllm_config)
    assert settings == nosync.NosyncSettings(
        transport="auto",
        max_tokens_per_rank=64,
        activation="mxfp8",
        unified_hybrid=True,
        cake_max_rows=512,
        cake_return_codec="bf16",
        cake_transport_table="",
    )
    assert settings.resolved_cake_transport_table == "auto"
    assert settings.uses_gin

    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_MAX_TOKENS", "512")
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_MAX_ROWS", "1536")
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_RETURN_CODEC", "int8")
    monkeypatch.setenv("VLLM_FLASHINFER_MOE_EP_NOSYNC_CAKE_TRANSPORT_TABLE", "all_lsa")
    vllm_config.kernel_config = KernelConfig(
        flashinfer_moe_ep_nosync=True,
        flashinfer_moe_ep_nosync_transport="nic",
        flashinfer_moe_ep_nosync_activation="mxfp4",
    )
    settings = nosync.nosync_settings(vllm_config)
    assert settings is not None
    assert settings.max_tokens_per_rank == 224  # clamped to nosync limit
    assert settings.cake_max_rows == 1536
    assert settings.cake_return_codec == "int8"
    assert settings.resolved_cake_transport_table == "all_lsa"
    assert settings.activation == "mxfp4"
    assert not settings.uses_gin


@pytest.mark.parametrize(
    ("moe_kwargs", "settings_kwargs", "spans_hosts", "expected"),
    [
        # Valid SM120 single-node EP8 DSv4.1-Flash unified deployments
        ({"ep_size": 8, "dp_size": 8, "intermediate_size": 1536}, {}, False, None),
        ({"ep_size": 8, "dp_size": 8, "swiglu_limit": None}, {}, False, None),
        (
            {"ep_size": 8, "dp_size": 8},
            {"cake_max_rows": 1536, "cake_return_codec": "int8"},
            False,
            None,
        ),
        # Cake geometry & config rejections
        (
            {"ep_size": 1, "dp_size": 2, "num_experts": 64},
            {},
            False,
            "at least 2",
        ),
        (
            {"ep_size": 8, "dp_size": 8, "hidden_dim": 5376},
            {},
            False,
            "multiple of 512",
        ),
        (
            {"ep_size": 8, "dp_size": 8, "hidden_dim": 7936},
            {},
            False,
            "up to 7680",
        ),
        (
            {"ep_size": 8, "dp_size": 8, "num_experts": 1088},
            {},
            False,
            "at most 1024",
        ),
        (
            {"ep_size": 4, "dp_size": 4, "num_experts": 544},
            {},
            False,
            "at most 128",
        ),
        (
            {"ep_size": 8, "dp_size": 8, "swiglu_limit": 10.5},
            {},
            False,
            "non-negative integer",
        ),
        (
            {"ep_size": 8, "dp_size": 8},
            {"cake_return_codec": "fp8"},
            False,
            "return_codec",
        ),
        (
            {"ep_size": 8, "dp_size": 8},
            {"cake_transport_table": "bogus"},
            False,
            "transport_table",
        ),
        (
            {"ep_size": 8, "dp_size": 8},
            {"cake_transport_table": "all_lsa"},
            True,
            "across hosts",
        ),
    ],
)
def test_unified_hybrid_deployment_checks(
    moe_kwargs, settings_kwargs, spans_hosts, expected
):
    moe = _moe(**moe_kwargs)
    settings = nosync.NosyncSettings(
        transport="auto",
        max_tokens_per_rank=64,
        unified_hybrid=True,
        **settings_kwargs,
    )
    reasons = nosync.deployment_unsupported_reasons(
        moe, settings, capability=(12, 0), spans_hosts=spans_hosts
    )
    if expected is None:
        assert reasons == ()
    else:
        assert len(reasons) == 1 and expected in reasons[0], reasons


def test_unified_hybrid_runtime_prerequisites(monkeypatch):
    hybrid = nosync.NosyncSettings(
        transport="auto", max_tokens_per_rank=64, unified_hybrid=True
    )
    hybrid_lsa = dataclasses.replace(hybrid, cake_transport_table="all_lsa")
    monkeypatch.setattr(nosync, "has_flashinfer_moe_ep_nosync_hybrid", lambda: False)
    monkeypatch.setattr(nosync, "_get_runtime_nccl_version", lambda: 23007)
    monkeypatch.setattr(
        torch.distributed,
        "ProcessGroupNCCL",
        type("ProcessGroupNCCL", (), {"_comm_ptr": None}),
        raising=False,
    )
    assert "MoEEpNosyncLayer" in nosync.runtime_unsupported_reasons(hybrid)[0]

    monkeypatch.setattr(nosync, "has_flashinfer_moe_ep_nosync_hybrid", lambda: True)
    assert nosync.runtime_unsupported_reasons(hybrid) == ()
    # all_lsa does not require GIN / NCCL Device API
    monkeypatch.setattr(nosync, "_get_runtime_nccl_version", lambda: 22803)
    assert nosync.runtime_unsupported_reasons(hybrid_lsa) == ()


def test_unified_hybrid_construction_binding_warmup_and_dispatch(
    monkeypatch, flashinfer
):
    """Unified hybrid builds `MoEEpLayer(cake + NosyncOptions)` with raw
    `PrequantizedMoEWeights`, rebinds `TransformedCakeMegaWeights` releasing
    checkpoint storage, warms both cake and nosync sublayers, and dispatches
    via `stage_inputs(..., compile_tokens_per_rank=..., rows_by_rank=...)` +
    `compute_staged(output=...)` for both FULL Decode CG (`nosync`) and
    Piecewise Prefill CG / eager (`cake` + tail `nosync`)."""
    moe = _moe(
        ep_size=4,
        dp_size=4,
        num_experts=8,
        hidden_dim=512,
        intermediate_size=256,
        swiglu_limit=10.0,
        max_num_tokens=1536,
    )
    settings = nosync.NosyncSettings(
        transport="auto",
        max_tokens_per_rank=64,
        unified_hybrid=True,
        cake_max_rows=512,
        cake_return_codec="bf16",
    )
    param_layer = _expert_layer(experts=2, hidden=512, intermediate=256)
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    checkpoint = {
        n: StorageWeakRef(getattr(param_layer, n).untyped_storage()) for n in names
    }
    raw_pack = nosync.prequantized_expert_weights(param_layer)
    hybrid = nosync.FlashInferNosyncMoE(moe, settings, raw_pack)
    assert flashinfer.preprocessed == []  # no standalone nosync preprocessing
    assert hybrid.capacity == 512 and hybrid.nosync_capacity == 64

    fi_layer = flashinfer.layers[0]
    bootstrap, fleet, pack, backend, nosync_opts = fi_layer.args
    assert (bootstrap.world_size, bootstrap.rank, bootstrap.device) == (4, 1, 1)
    assert (
        fleet.num_experts,
        fleet.max_tokens_per_rank,
        fleet.token_hidden_size,
    ) == (8, 512, 512)
    assert pack is raw_pack and backend.quantize_input
    assert backend.megakernel.intermediate_size == 256
    assert backend.megakernel.top_k == 6
    assert backend.megakernel.swiglu_limit == 10
    assert backend.megakernel.transport_table == "auto"
    assert backend.megakernel.return_codec == "bf16"
    assert nosync_opts.max_tokens_per_rank == 64
    assert nosync_opts.transport is None
    assert nosync_opts.activation == "mxfp8"

    # Rebind transformed cake weights -> checkpoint storage is released.
    tw = hybrid.transformed_weights()
    assert nosync.expert_weight_bytes(tw) == sum(
        t.nbytes for t in (tw.w1_fp4, tw.w2_fp4, tw.w1_sfb, tw.w2_sfb)
    )
    nosync.bind_expert_weights(param_layer, tw)
    del raw_pack, pack, tw
    fi_layer.args = ()
    assert [checkpoint[n].expired() for n in names] == [True, True, True, True]

    # Warmup syncs/barriers and warms BOTH base (cake) and nosync sublayer.
    events: list[Any] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(
        torch.distributed, "barrier", lambda group: events.append(("barrier", group))
    )
    hybrid.warmup()
    assert events == ["sync", ("barrier", "gloo"), "sync", ("barrier", "gloo")]
    assert fi_layer.warmed_up and fi_layer.base.warmed_up
    assert fi_layer.nosync is not None and fi_layer.nosync.warmed_up

    # 1) FULL Decode CUDA Graph capture: M=48 <= 64 -> nosync, rows_by_rank=None.
    capturing = [True]
    context = SimpleNamespace(dp_metadata=None)
    monkeypatch.setattr(
        nosync,
        "current_platform",
        SimpleNamespace(is_current_stream_capturing=lambda: capturing[0]),
    )
    monkeypatch.setattr(nosync, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(nosync, "get_forward_context", lambda: context)

    x_dec = torch.randn(48, 512, dtype=torch.bfloat16)
    ids_dec = torch.randint(0, 8, (48, 6), dtype=torch.int32)
    w_dec = torch.rand(48, 6, dtype=torch.bfloat16)
    out_dec = hybrid.apply(x_dec, w_dec, ids_dec)
    assert torch.equal(out_dec, x_dec * 3)  # nosync sublayer multiplier = 3
    assert len(fi_layer.nosync.calls) == 1
    assert fi_layer.nosync.calls[0][1] == 48
    assert len(fi_layer.base.calls) == 0

    # 2) Piecewise Prefill CG capture: M=1536, cake_max_rows=512 -> 3 cake chunks.
    fi_layer.nosync.calls.clear()
    x_pre = torch.randn(1536, 512, dtype=torch.bfloat16)
    out_pre = hybrid.apply(
        x_pre,
        torch.rand(1536, 6, dtype=torch.bfloat16),
        torch.randint(0, 8, (1536, 6), dtype=torch.int32),
    )
    assert torch.equal(out_pre, x_pre * 5)  # cake base multiplier = 5
    assert [(t.hidden_states.shape[0], b, r) for t, b, r in fi_layer.base.calls] == [
        (512, 512, None),
        (512, 512, None),
        (512, 512, None),
    ]
    assert len(fi_layer.nosync.calls) == 0

    # 3) Eager uneven DP step: dp=[544, 10, 0, 0] -> chunk 0 (512 -> cake),
    # chunk 1 (32 -> nosync) on EVERY rank with identical bounds & hints.
    capturing[0] = False
    context.dp_metadata = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor([544, 10, 0, 0], dtype=torch.int32)
    )
    for rank_rows in (544, 10, 0):
        fi_layer.base.calls.clear()
        fi_layer.nosync.calls.clear()
        x = torch.randn(rank_rows, 512, dtype=torch.bfloat16)
        out = hybrid.apply(
            x,
            torch.rand(rank_rows, 6, dtype=torch.bfloat16),
            torch.randint(0, 8, (rank_rows, 6), dtype=torch.int64),
        )
        assert len(fi_layer.base.calls) == 1
        assert fi_layer.base.calls[0][1:] == (512, [512, 10, 0, 0])
        assert len(fi_layer.nosync.calls) == 1
        assert fi_layer.nosync.calls[0][1] == 32
        first = min(rank_rows, 512)
        assert torch.equal(out[:first], x[:first] * 5)
        assert torch.equal(out[first:], x[first:] * 3)

    # 4) All-idle eager step: dp=[0, 0, 0, 0] -> 1 nosync call with bound=0.
    fi_layer.base.calls.clear()
    fi_layer.nosync.calls.clear()
    context.dp_metadata = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor([0, 0, 0, 0], dtype=torch.int32)
    )
    x_empty = torch.empty(0, 512, dtype=torch.bfloat16)
    out_empty = hybrid.apply(
        x_empty,
        torch.empty(0, 6, dtype=torch.float32),
        torch.empty(0, 6, dtype=torch.int64),
    )
    assert out_empty.shape == (0, 512)
    assert len(fi_layer.nosync.calls) == 1 and fi_layer.nosync.calls[0][1] == 0

    # 5) Corrupted rank rows > agreed bound fails loudly before launching.
    fi_layer.base.calls.clear()
    fi_layer.nosync.calls.clear()
    context.dp_metadata = SimpleNamespace(
        num_tokens_across_dp_cpu=torch.tensor([16, 16, 16, 16], dtype=torch.int32)
    )
    with pytest.raises(RuntimeError, match="its peers agreed on"):
        hybrid.apply(
            torch.zeros(32, 512, dtype=torch.bfloat16),
            torch.rand(32, 6),
            torch.zeros(32, 6, dtype=torch.int64),
        )
    assert not fi_layer.base.calls and not fi_layer.nosync.calls


def test_unified_hybrid_warns_when_nosync_sublayer_disabled(monkeypatch, flashinfer):
    moe = _moe(ep_size=4, dp_size=4, num_experts=8, hidden_dim=512, swiglu_limit=None)
    settings = nosync.NosyncSettings(
        transport="auto", max_tokens_per_rank=64, unified_hybrid=True
    )
    hybrid = nosync.FlashInferNosyncMoE(
        moe, settings, nosync.prequantized_expert_weights(_expert_layer())
    )
    fi_layer = flashinfer.layers[0]
    assert fi_layer.args[3].megakernel.swiglu_limit == 0  # None -> unclamped 0
    fi_layer.disable_nosync_on_warmup = True
    warnings: list[tuple] = []
    monkeypatch.setattr(
        nosync, "logger", SimpleNamespace(warning_once=lambda *a: warnings.append(a))
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group: None)
    hybrid.warmup()
    assert len(warnings) == 1 and "cake only" in warnings[0][0]
