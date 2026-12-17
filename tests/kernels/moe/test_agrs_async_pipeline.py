# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Track C (`allgather_reducescatter`) async comm-stream
overlap and 2-chunk token pipeline (`VLLM_AGRS_ASYNC_PIPELINE`)."""

from __future__ import annotations

import base64
import contextlib
import importlib.machinery
import sys
import types
from dataclasses import dataclass
from typing import Any
from unittest import mock

import pytest
import torch


def _install_optional_cpu_test_stubs() -> None:
    """Stub optional host-only runtime packages absent in minimal CPU venvs.

    No-op when all packages are installed (standard Linux CI / GPU envs).
    """

    class _StubType(type):
        def __getattr__(cls, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return _StubType(name, (), {})

    class _StubBase(metaclass=_StubType):
        def __init_subclass__(cls, **kwargs: Any) -> None:
            pass

        def __new__(cls, *args: Any, **kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __class_getitem__(cls, item: Any) -> Any:
            return cls

    def _make_stub(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

        def _ga(attr: str) -> Any:
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _StubType(attr, (_StubBase,), {})

        mod.__getattr__ = _ga  # type: ignore[attr-defined]
        return mod

    for _ in range(40):
        try:
            from vllm.model_executor.layers.fused_moe.prepare_finalize import (
                agrs_async_pipeline as _agrs,  # noqa: F401
            )

            return
        except ModuleNotFoundError as exc:
            missing = exc.name
            if not missing or missing.startswith("vllm"):
                raise
            parts = missing.split(".")
            for i in range(1, len(parts) + 1):
                sub = ".".join(parts[:i])
                if sub not in sys.modules:
                    sys.modules[sub] = base64 if sub == "pybase64" else _make_stub(sub)


_install_optional_cpu_test_stubs()

import vllm.envs as envs  # noqa: E402
import vllm.envs_compile_factors as envs_cf  # noqa: E402
import vllm.model_executor.layers.fused_moe.modular_kernel as mk  # noqa: E402
from vllm.distributed.device_communicators.pcie_dma_ring import (  # noqa: E402
    PcieDmaRing,
)
from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline import (  # noqa: E402, E501
    plan_agrs_token_chunks,
    run_agrs_async_pipeline,
    should_use_agrs_comm_stream,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.flashinfer_rdma import (  # noqa: E402, E501
    flush_pending_chunk_combine,
    has_pending_chunk_combine,
    pop_pending_chunk_combine,
    wait_pending_chunk_combine,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (  # noqa: E402, E501
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (  # noqa: E402
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (  # noqa: E402
    TopKWeightAndReduceNoOP,
)

pytestmark = pytest.mark.cpu_test


def _tensor_range(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return (0, 0)
    base = t.data_ptr()
    return (base, base + t.numel() * t.element_size())


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    if a[0] == a[1] or b[0] == b[1]:
        return False
    return a[0] < b[1] and b[0] < a[1]


class _FakeEvent:
    def __init__(self, timeline: list[tuple[str, ...]], name: str) -> None:
        self.timeline = timeline
        self.name = name
        self.recorded_on: str | None = None
        self.waited_count = 0

    def record(self, stream: _FakeStream) -> None:
        self.recorded_on = stream.name
        self.timeline.append(("record", self.name, stream.name))

    def wait(self) -> None:
        self.waited_count += 1
        self.timeline.append(("event_wait", self.name))


class _FakeStream:
    def __init__(
        self,
        name: str,
        timeline: list[tuple[str, ...]],
        active_box: list[str],
    ) -> None:
        self.name = name
        self.timeline = timeline
        self._active_box = active_box

    def wait_event(self, event: _FakeEvent) -> None:
        assert event.recorded_on is not None, (
            f"wait_event on unrecorded event {event.name}"
        )
        event.waited_count += 1
        self.timeline.append(("wait_event", self.name, event.name))

    @contextlib.contextmanager
    def context(self):
        prev = self._active_box[0]
        self._active_box[0] = self.name
        try:
            yield
        finally:
            self._active_box[0] = prev


class _FakeCommGroup:
    """CPU multi-rank simulator for DP AG/RS collectives with timeline capture."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        all_rank_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        timeline: list[tuple[str, ...]],
        active_stream_box: list[str],
    ) -> None:
        self.rank_in_group = rank
        self.world_size = world_size
        self._all_rank_inputs = all_rank_inputs
        self._timeline = timeline
        self._active_stream_box = active_stream_box
        self._ag_offsets = [0] * world_size
        self.ag_sizes_log: list[list[int]] = []
        self.rs_sizes_log: list[list[int]] = []
        self.device_communicator = None

    def all_gatherv(
        self,
        inputs: list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ) -> list[torch.Tensor]:
        assert dim == 0 and sizes is not None
        assert len(sizes) == self.world_size
        assert inputs[0].shape[0] == sizes[self.rank_in_group]
        self.ag_sizes_log.append(list(sizes))
        self._timeline.append(("ag", self._active_stream_box[0], tuple(sizes)))

        gathered_a1 = []
        gathered_tw = []
        gathered_tid = []
        gathered_extras: list[list[torch.Tensor]] = [
            [] for _ in range(max(0, len(inputs) - 3))
        ]
        for r, sz in enumerate(sizes):
            off = self._ag_offsets[r]
            if r == self.rank_in_group:
                a_r, tw_r, tid_r = inputs[0], inputs[1], inputs[2]
                for i, extra in enumerate(inputs[3:]):
                    gathered_extras[i].append(extra)
            else:
                entry = self._all_rank_inputs[r]
                a_r = entry[0][off : off + sz]
                tw_r = entry[1][off : off + sz]
                tid_r = entry[2][off : off + sz]
                for i in range(len(gathered_extras)):
                    if len(entry) > 3 + i:
                        gathered_extras[i].append(entry[3 + i][off : off + sz])
                    else:
                        ex = inputs[3 + i]
                        gathered_extras[i].append(
                            torch.zeros(
                                (sz, *ex.shape[1:]), dtype=ex.dtype, device=ex.device
                            )
                        )
            gathered_a1.append(a_r)
            gathered_tw.append(tw_r)
            gathered_tid.append(tid_r)
            self._ag_offsets[r] = off + sz

        out = [
            torch.cat(gathered_a1, dim=0),
            torch.cat(gathered_tw, dim=0),
            torch.cat(gathered_tid, dim=0),
        ]
        for parts in gathered_extras:
            out.append(torch.cat(parts, dim=0))
        return out

    def reduce_scatterv_into_output(
        self,
        inp: torch.Tensor,
        output: torch.Tensor,
        dim: int = 0,
        sizes: list[int] | None = None,
    ) -> torch.Tensor:
        assert dim == 0 and sizes is not None
        assert len(sizes) == self.world_size
        assert inp.shape[0] == sum(sizes)
        self.rs_sizes_log.append(list(sizes))
        self._timeline.append(("rs", self._active_stream_box[0], tuple(sizes)))

        start = sum(sizes[: self.rank_in_group])
        end = start + sizes[self.rank_in_group]
        if end > start:
            output.copy_(inp[start:end] * float(self.world_size))
        return output


class _FakeAll2AllManager:
    def __init__(self, comm_group: _FakeCommGroup, sizes: list[int]) -> None:
        self._comm_group = comm_group
        self._sizes = list(sizes)

    def get_comm_group_and_sizes(
        self, num_local_tokens: int, is_sequence_parallel: bool = False
    ) -> tuple[_FakeCommGroup, list[int]]:
        assert self._sizes[self._comm_group.rank_in_group] == num_local_tokens
        return self._comm_group, list(self._sizes)


@dataclass
class _FakeEpGroup:
    device_communicator: Any

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ):
        a2a = self.device_communicator.all2all_manager
        cg, sizes = a2a.get_comm_group_and_sizes(
            hidden_states.shape[0], is_sequence_parallel
        )
        tensors = [hidden_states, topk_weights, topk_ids]
        if extra_tensors is not None:
            tensors.extend(extra_tensors)
        res = cg.all_gatherv(tensors, dim=0, sizes=sizes)
        if extra_tensors is None:
            return res[0], res[1], res[2]
        return res[0], res[1], res[2], res[3:]

    def allocate_combine_input(self, *args: Any, **kwargs: Any) -> None:
        return None

    def combine_into_output(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        is_sequence_parallel: bool = False,
    ) -> torch.Tensor:
        a2a = self.device_communicator.all2all_manager
        cg, sizes = a2a.get_comm_group_and_sizes(output.shape[0], is_sequence_parallel)
        return cg.reduce_scatterv_into_output(hidden_states, output, dim=0, sizes=sizes)


class _FakeFusedExperts(mk.FusedMoEExpertsModular):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        timeline: list[tuple[str, ...]],
        active_stream_box: list[str],
    ) -> None:
        super().__init__(moe_config, quant_config)
        self.timeline = timeline
        self._active_stream_box = active_stream_box
        self.fused_out_ranges: list[tuple[int, int]] = []
        self.call_row_counts: list[int] = []

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(*args, **kwargs) -> bool:
        return True

    @staticmethod
    def _supports_activation(*args, **kwargs) -> bool:
        return True

    @staticmethod
    def _supports_parallel_config(*args, **kwargs) -> bool:
        return True

    def supports_chunking(self) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return ((M, K), (M, K), (M, K))

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        self.timeline.append(
            ("moe", self._active_stream_box[0], int(hidden_states.shape[0]))
        )
        self.fused_out_ranges.append(_tensor_range(output))
        self.call_row_counts.append(int(hidden_states.shape[0]))
        scale = topk_weights.sum(dim=-1, keepdim=True).to(output.dtype)
        output.copy_(hidden_states.to(output.dtype) * scale * 0.25)


class _SplittableSharedMLP(torch.nn.Module):
    def __init__(
        self,
        hidden: int,
        timeline: list[tuple[str, ...]],
        active_stream_box: list[str],
    ) -> None:
        super().__init__()
        self.w13 = torch.nn.Parameter(
            torch.eye(hidden, dtype=torch.bfloat16) * 0.5, requires_grad=False
        )
        self.w2 = torch.nn.Parameter(
            torch.eye(hidden, dtype=torch.bfloat16) * 0.75, requires_grad=False
        )
        self.timeline = timeline
        self._active_stream_box = active_stream_box

    def supports_split_forward(self) -> bool:
        return True

    def forward_gate_up_act(self, x: torch.Tensor) -> torch.Tensor:
        self.timeline.append(
            ("shared_w13", self._active_stream_box[0], int(x.shape[0]))
        )
        return x @ self.w13

    def forward_down_proj(self, mid: torch.Tensor) -> torch.Tensor:
        self.timeline.append(
            ("shared_w2", self._active_stream_box[0], int(mid.shape[0]))
        )
        return mid @ self.w2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.timeline.append(
            ("shared_full", self._active_stream_box[0], int(x.shape[0]))
        )
        return (x @ self.w13) @ self.w2


def _make_moe_config(hidden: int, dp_size: int) -> FusedMoEConfig:
    parallel = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        pcp_size=1,
        pcp_rank=0,
        dp_size=dp_size,
        dp_rank=0,
        ep_size=dp_size,
        ep_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=hidden,
        num_local_experts=8 // dp_size,
        num_logical_experts=8,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=parallel,
        in_dtype=torch.bfloat16,
    )


def _reference_output(
    a1: torch.Tensor,
    tw: torch.Tensor,
    shared_mlp: _SplittableSharedMLP | None,
    world_size: int,
) -> torch.Tensor:
    scale = tw.sum(dim=-1, keepdim=True).to(a1.dtype)
    routed = a1 * scale * 0.25 * float(world_size)
    if shared_mlp is None or a1.shape[0] == 0:
        return routed
    return routed + (a1 @ shared_mlp.w13) @ shared_mlp.w2


def test_env_defaults_and_compile_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VLLM_AGRS_ASYNC_PIPELINE", raising=False)
    monkeypatch.delenv("VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", raising=False)
    assert envs.VLLM_AGRS_ASYNC_PIPELINE is False
    assert envs.VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS == 6144
    assert envs.VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED == "auto"

    monkeypatch.setenv("VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", "1")
    assert envs.VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED == "always"
    monkeypatch.setenv("VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", "0")
    assert envs.VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED == "off"
    monkeypatch.setenv("VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", "auto")
    assert envs.VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED == "auto"

    for name in (
        "VLLM_AGRS_ASYNC_PIPELINE",
        "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS",
        "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED",
    ):
        assert name in envs_cf.COMPILE_FACTORS


def test_plan_agrs_token_chunks_uniform_ragged_and_alignment() -> None:
    assert plan_agrs_token_chunks([64] * 8, min_split_tokens=4096) == ([64] * 8,)
    assert plan_agrs_token_chunks([1536] * 8, min_split_tokens=0) == ([1536] * 8,)

    for m in (512, 768, 1024, 1408, 1536, 2048):
        chunks = plan_agrs_token_chunks([m] * 8, min_split_tokens=4096)
        assert len(chunks) == 2
        c0, c1 = chunks
        assert len(set(c0)) == 1 and len(set(c1)) == 1
        assert c0[0] % 128 == 0 and c0[0] >= 128 and c1[0] >= 128
        assert [a + b for a, b in zip(c0, c1)] == [m] * 8

    skewed = [2048, 1400, 48, 16, 1, 0, 256, 384]
    c0, c1 = plan_agrs_token_chunks(skewed, min_split_tokens=2048)
    assert [a + b for a, b in zip(c0, c1)] == skewed
    assert c0[0] == 1024 and c1[0] == 1024
    assert c0[1] % 128 == 0 and c0[1] >= 128 and c1[1] >= 128
    assert c0[4] == 1 and c1[4] == 0
    assert c0[5] == 0 and c1[5] == 0
    assert c0[6] == 128 and c1[6] == 128
    assert c0[7] == 128 and c1[7] == 256

    c0_a, c1_a = plan_agrs_token_chunks(
        [100, 12, 4, 0], min_split_tokens=64, min_row_align=4
    )
    assert [a + b for a, b in zip(c0_a, c1_a)] == [100, 12, 4, 0]
    assert all(x % 4 == 0 for x in c0_a)
    assert all(x % 4 == 0 for x in c1_a)


def test_should_use_agrs_comm_stream_ipc_and_capture_gates() -> None:
    dummy_stream = object()

    class _Ring:
        disabled = False
        sharded_min_bytes = 1 << 20

    class _Pcie:
        def __init__(self, has_ipc: bool, ring: Any) -> None:
            self.has_ipc = has_ipc
            self.dma_ring = ring

    class _Group:
        def __init__(self, has_ipc: bool, ring: Any) -> None:
            self.device_communicator = type("C", (), {"pcie": _Pcie(has_ipc, ring)})()

    assert not should_use_agrs_comm_stream(
        _Group(False, None), [64] * 8, 5328, capturing=False, comm_stream=None
    )
    assert should_use_agrs_comm_stream(
        _Group(False, _Ring()), [8] * 8, 5328, capturing=False, comm_stream=dummy_stream
    )
    assert not should_use_agrs_comm_stream(
        _Group(True, _Ring()), [8] * 8, 5328, capturing=False, comm_stream=dummy_stream
    )
    assert should_use_agrs_comm_stream(
        _Group(True, _Ring()),
        [64] * 8,
        5328,
        capturing=False,
        comm_stream=dummy_stream,
    )
    assert should_use_agrs_comm_stream(
        _Group(True, _Ring()), [8] * 8, 5328, capturing=True, comm_stream=dummy_stream
    )

    # SM-wait guard: B12X_PCIE_DMA_STREAM_MEMOPS=write or "" uses SM
    # BinaryWaitClear / _FlagLaunch kernels; block 1-chunk DMA comm-stream
    # overlap (C=80/96 decode) while preserving low-C non-DMA PCIe IPC and
    # allowing full hardware PBDMA waits ("full") or 2-chunk prefill.
    class _RingWithMemops:
        disabled = False
        sharded_min_bytes = 1 << 20

        def __init__(self, mode: str) -> None:
            self.runtime = type("RT", (), {"_stream_memops_mode": mode})()

    # C=96 decode (36 tok/rank * 8 = 288 -> AG=1.54MB, RS=2.95MB >= 1MiB):
    for bad_mode in ("write", ""):
        assert not should_use_agrs_comm_stream(
            _Group(True, _RingWithMemops(bad_mode)),
            [36] * 8,
            5344,
            rs_row_bytes=10240,
            capturing=True,
            comm_stream=dummy_stream,
            will_split=False,
        )
        # C=1/4/8 decode (6 tok/rank * 8 = 48 -> AG=256KB, RS=491KB < 1MiB):
        # stays on PCIe IPC (non-DMA), so comm_stream overlap remains enabled!
        assert should_use_agrs_comm_stream(
            _Group(True, _RingWithMemops(bad_mode)),
            [6] * 8,
            5344,
            rs_row_bytes=10240,
            capturing=True,
            comm_stream=dummy_stream,
            will_split=False,
        )
        # 2-chunk prefill stays enabled when will_split=True.
        assert should_use_agrs_comm_stream(
            _Group(True, _RingWithMemops(bad_mode)),
            [1536] * 8,
            5344,
            rs_row_bytes=10240,
            capturing=False,
            comm_stream=dummy_stream,
            will_split=True,
        )

    # Full hardware PBDMA ("full" = B12X_PCIE_DMA_STREAM_MEMOPS=1) allows
    # C=96 decode comm_stream overlap cleanly.
    assert should_use_agrs_comm_stream(
        _Group(True, _RingWithMemops("full")),
        [36] * 8,
        5344,
        rs_row_bytes=10240,
        capturing=True,
        comm_stream=dummy_stream,
        will_split=False,
    )


def test_single_chunk_split_shared_overlap_and_decode_defer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flush_pending_chunk_combine()
    world_size = 4
    hidden = 128
    sizes = [32, 32, 32, 32]
    torch.manual_seed(7)
    all_inputs = [
        (
            torch.randn((s, hidden), dtype=torch.bfloat16),
            torch.softmax(torch.randn((s, 2), dtype=torch.float32), dim=-1),
            torch.randint(0, 8, (s, 2), dtype=torch.int32),
        )
        for s in sizes
    ]

    timeline: list[tuple[str, ...]] = []
    active_stream = ["compute"]
    compute_stream = _FakeStream("compute", timeline, active_stream)
    comm_stream = _FakeStream("comm", timeline, active_stream)
    ev_counter = [0]

    def _make_event() -> _FakeEvent:
        ev_counter[0] += 1
        return _FakeEvent(timeline, f"ev{ev_counter[0]}")

    comm_group = _FakeCommGroup(
        rank=0,
        world_size=world_size,
        all_rank_inputs=all_inputs,
        timeline=timeline,
        active_stream_box=active_stream,
    )
    ep_group = _FakeEpGroup(
        device_communicator=type(
            "DC", (), {"all2all_manager": _FakeAll2AllManager(comm_group, sizes)}
        )()
    )

    moe_cfg = _make_moe_config(hidden, world_size)
    experts = _FakeFusedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, timeline, active_stream
    )
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=world_size
    )
    shared_mlp = _SplittableSharedMLP(hidden, timeline, active_stream)
    shared = SharedExperts(
        shared_mlp,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
    )

    a1, tw, tid = all_inputs[0]
    w1 = torch.empty((2, hidden * 2, hidden), dtype=torch.bfloat16)
    w2 = torch.empty((2, hidden, hidden), dtype=torch.bfloat16)
    output = torch.empty_like(a1)

    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", 4096)
    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", True)
    monkeypatch.setattr(envs, "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", 2)
    monkeypatch.setattr(envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 0)

    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline.get_ep_group",
        return_value=ep_group,
    ):
        res = run_agrs_async_pipeline(
            pf,
            output=output,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=tw,
            topk_ids=tid,
            activation=MoEActivation.SILU,
            global_num_experts=8,
            local_num_experts=2,
            expert_map=None,
            fused_experts=experts,
            shared_experts=shared,
            shared_experts_input=a1,
            combine_shared_output=True,
            defer_last_combine=True,
            comm_stream_override=comm_stream,
            compute_stream_override=compute_stream,
            event_factory=_make_event,
        )

    assert res is output
    assert experts.call_row_counts == [sum(sizes)]
    assert comm_group.ag_sizes_log == [sizes]
    assert comm_group.rs_sizes_log == [sizes]

    # AG(comm) -> shared_w13(compute) -> MoE(compute) -> RS(comm) -> shared_w2(compute).
    idx_ag = next(i for i, e in enumerate(timeline) if e[0] == "ag")
    idx_w13 = next(i for i, e in enumerate(timeline) if e[0] == "shared_w13")
    idx_moe = next(i for i, e in enumerate(timeline) if e[0] == "moe")
    idx_rs = next(i for i, e in enumerate(timeline) if e[0] == "rs")
    idx_w2 = next(i for i, e in enumerate(timeline) if e[0] == "shared_w2")
    assert timeline[idx_ag][1] == "comm"
    assert timeline[idx_w13][1] == "compute"
    assert timeline[idx_moe][1] == "compute"
    assert timeline[idx_rs][1] == "comm"
    assert timeline[idx_w2][1] == "compute"
    assert idx_ag < idx_w13 < idx_moe < idx_rs < idx_w2

    assert has_pending_chunk_combine()
    assert shared.pop_ready_output() is None
    pending = pop_pending_chunk_combine(output)
    assert pending is not None
    assert pending.ready_rows == 0
    assert pending.tensor_data_ptr == output.data_ptr()
    wait_pending_chunk_combine(pending)
    assert not has_pending_chunk_combine()

    ref = _reference_output(a1, tw, shared_mlp, world_size)
    assert torch.equal(output, ref)


@pytest.mark.parametrize(
    ("sizes", "rank", "expected_ready_rows"),
    [
        ([512, 512, 512, 512], 0, 256),
        ([512, 64, 1, 0], 0, 256),
        ([512, 64, 1, 0], 3, None),
    ],
)
def test_two_chunk_pipeline_uniform_and_ragged_overlap_and_qkv_defer(
    monkeypatch: pytest.MonkeyPatch,
    sizes: list[int],
    rank: int,
    expected_ready_rows: int | None,
) -> None:
    flush_pending_chunk_combine()
    world_size = len(sizes)
    hidden = 128
    torch.manual_seed(17 + rank)
    all_inputs = [
        (
            torch.randn((s, hidden), dtype=torch.bfloat16),
            torch.softmax(torch.randn((s, 2), dtype=torch.float32), dim=-1)
            if s > 0
            else torch.empty((0, 2), dtype=torch.float32),
            torch.randint(0, 8, (s, 2), dtype=torch.int32)
            if s > 0
            else torch.empty((0, 2), dtype=torch.int32),
        )
        for s in sizes
    ]

    timeline: list[tuple[str, ...]] = []
    active_stream = ["compute"]
    compute_stream = _FakeStream("compute", timeline, active_stream)
    comm_stream = _FakeStream("comm", timeline, active_stream)
    ev_counter = [0]

    def _make_event() -> _FakeEvent:
        ev_counter[0] += 1
        return _FakeEvent(timeline, f"ev{ev_counter[0]}")

    comm_group = _FakeCommGroup(
        rank=rank,
        world_size=world_size,
        all_rank_inputs=all_inputs,
        timeline=timeline,
        active_stream_box=active_stream,
    )
    ep_group = _FakeEpGroup(
        device_communicator=type(
            "DC", (), {"all2all_manager": _FakeAll2AllManager(comm_group, sizes)}
        )()
    )

    moe_cfg = _make_moe_config(hidden, world_size)
    experts = _FakeFusedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, timeline, active_stream
    )
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=world_size
    )
    shared_mlp = _SplittableSharedMLP(hidden, timeline, active_stream)
    shared = SharedExperts(
        shared_mlp,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
    )

    a1, tw, tid = all_inputs[rank]
    w1 = torch.empty((2, hidden * 2, hidden), dtype=torch.bfloat16)
    w2 = torch.empty((2, hidden, hidden), dtype=torch.bfloat16)
    output = torch.empty_like(a1)

    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", 512)
    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", True)
    monkeypatch.setattr(envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)
    monkeypatch.setattr(envs, "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", 0)

    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline.get_ep_group",
        return_value=ep_group,
    ):
        res = run_agrs_async_pipeline(
            pf,
            output=output,
            a1=a1,
            w1=w1,
            w2=w2,
            topk_weights=tw,
            topk_ids=tid,
            activation=MoEActivation.SILU,
            global_num_experts=8,
            local_num_experts=2,
            expert_map=None,
            fused_experts=experts,
            shared_experts=shared,
            shared_experts_input=a1,
            combine_shared_output=True,
            defer_last_combine=True,
            comm_stream_override=comm_stream,
            compute_stream_override=compute_stream,
            event_factory=_make_event,
        )

    assert res is output
    assert len(comm_group.ag_sizes_log) == 2
    assert len(comm_group.rs_sizes_log) == 2
    assert [
        a + b for a, b in zip(comm_group.ag_sizes_log[0], comm_group.ag_sizes_log[1])
    ] == sizes
    assert [
        a + b for a, b in zip(comm_group.rs_sizes_log[0], comm_group.rs_sizes_log[1])
    ] == sizes
    assert sum(experts.call_row_counts) == sum(sizes)

    assert len(experts.fused_out_ranges) == 2
    assert not _ranges_overlap(experts.fused_out_ranges[0], experts.fused_out_ranges[1])

    ag_indices = [i for i, e in enumerate(timeline) if e[0] == "ag"]
    moe_indices = [i for i, e in enumerate(timeline) if e[0] == "moe"]
    rs_indices = [i for i, e in enumerate(timeline) if e[0] == "rs"]
    assert ag_indices[0] < ag_indices[1] < moe_indices[0] < rs_indices[0]
    assert rs_indices[0] < moe_indices[1] < rs_indices[1]

    ref = _reference_output(a1, tw, shared_mlp, world_size)
    if expected_ready_rows is not None:
        assert has_pending_chunk_combine()
        assert torch.equal(output[:expected_ready_rows], ref[:expected_ready_rows])
        pending = pop_pending_chunk_combine(output)
        assert pending is not None
        assert pending.ready_rows == expected_ready_rows
        wait_pending_chunk_combine(pending)
        assert torch.equal(output, ref)
    else:
        assert not has_pending_chunk_combine()
        assert output.shape == (0, hidden)


def test_piecewise_cg_and_unsplit_shared_and_no_combine_shared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flush_pending_chunk_combine()
    world_size = 4
    hidden = 128
    sizes = [256, 256, 256, 256]
    torch.manual_seed(29)
    all_inputs = [
        (
            torch.randn((s, hidden), dtype=torch.bfloat16),
            torch.softmax(torch.randn((s, 2), dtype=torch.float32), dim=-1),
            torch.randint(0, 8, (s, 2), dtype=torch.int32),
        )
        for s in sizes
    ]

    for piecewise, split_shared, combine_shared in (
        (True, True, True),
        (False, False, True),
        (False, True, False),
    ):
        timeline: list[tuple[str, ...]] = []
        active_stream = ["compute"]
        compute_stream = _FakeStream("compute", timeline, active_stream)
        comm_stream = _FakeStream("comm", timeline, active_stream)
        ev_counter = [0]

        def _make_event(tl=timeline, cnt=ev_counter) -> _FakeEvent:
            cnt[0] += 1
            return _FakeEvent(tl, f"ev{cnt[0]}")

        comm_group = _FakeCommGroup(
            rank=0,
            world_size=world_size,
            all_rank_inputs=all_inputs,
            timeline=timeline,
            active_stream_box=active_stream,
        )
        ep_group = _FakeEpGroup(
            device_communicator=type(
                "DC", (), {"all2all_manager": _FakeAll2AllManager(comm_group, sizes)}
            )()
        )
        moe_cfg = _make_moe_config(hidden, world_size)
        experts = _FakeFusedExperts(
            moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, timeline, active_stream
        )
        pf = MoEPrepareAndFinalizeNaiveDPEPModular(
            is_sequence_parallel=False, num_dispatchers=world_size
        )
        shared_mlp = _SplittableSharedMLP(hidden, timeline, active_stream)
        shared = SharedExperts(
            shared_mlp,
            moe_config=moe_cfg,
            enable_dbo=False,
            mk_can_overlap_shared_experts=lambda: True,
        )
        a1, tw, tid = all_inputs[0]
        w1 = torch.empty((2, hidden * 2, hidden), dtype=torch.bfloat16)
        w2 = torch.empty((2, hidden, hidden), dtype=torch.bfloat16)
        output = torch.empty_like(a1)

        monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
        monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", 512)
        monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", split_shared)
        monkeypatch.setattr(envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)
        monkeypatch.setattr(envs, "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", 2)

        with (
            mock.patch(
                "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline.get_ep_group",
                return_value=ep_group,
            ),
            mock.patch(
                "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline.in_piecewise_cudagraph",
                return_value=piecewise,
            ),
        ):
            run_agrs_async_pipeline(
                pf,
                output=output,
                a1=a1,
                w1=w1,
                w2=w2,
                topk_weights=tw,
                topk_ids=tid,
                activation=MoEActivation.SILU,
                global_num_experts=8,
                local_num_experts=2,
                expert_map=None,
                fused_experts=experts,
                shared_experts=shared,
                shared_experts_input=a1,
                combine_shared_output=combine_shared,
                defer_last_combine=True,
                comm_stream_override=comm_stream,
                compute_stream_override=compute_stream,
                event_factory=_make_event,
            )

        ref = _reference_output(a1, tw, shared_mlp, world_size)
        if piecewise:
            assert not has_pending_chunk_combine()
            assert torch.equal(output, ref)
        elif not combine_shared:
            assert not has_pending_chunk_combine()
            s_out = shared.pop_ready_output()
            assert s_out is not None
            assert torch.equal(output + s_out, ref)
        else:
            assert any(e[0] == "shared_full" for e in timeline)
            assert not any(e[0] == "shared_w13" for e in timeline)
            assert has_pending_chunk_combine()
            flush_pending_chunk_combine()
            assert torch.equal(output, ref)


def test_modular_kernel_dispatch_and_sync_fallback_shared_experts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flush_pending_chunk_combine()
    world_size = 4
    hidden = 128
    sizes = [16, 16, 16, 16]
    torch.manual_seed(41)
    all_inputs = [
        (
            torch.randn((s, hidden), dtype=torch.bfloat16),
            torch.softmax(torch.randn((s, 1), dtype=torch.float32), dim=-1),
            torch.randint(0, 8, (s, 1), dtype=torch.int32),
        )
        for s in sizes
    ]
    timeline: list[tuple[str, ...]] = []
    active_stream = ["compute"]
    comm_group = _FakeCommGroup(
        rank=0,
        world_size=world_size,
        all_rank_inputs=all_inputs,
        timeline=timeline,
        active_stream_box=active_stream,
    )
    ep_group = _FakeEpGroup(
        device_communicator=type(
            "DC", (), {"all2all_manager": _FakeAll2AllManager(comm_group, sizes)}
        )()
    )

    moe_cfg = _make_moe_config(hidden, world_size)
    experts = _FakeFusedExperts(
        moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, timeline, active_stream
    )
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=world_size
    )
    kernel = mk.FusedMoEKernel(pf, experts)
    shared_mlp = _SplittableSharedMLP(hidden, timeline, active_stream)
    shared = SharedExperts(
        shared_mlp,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: kernel.can_overlap_shared_experts,
    )

    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
    a1, tw, tid = all_inputs[0]
    w1 = torch.empty((2, hidden * 2, hidden), dtype=torch.bfloat16)
    w2 = torch.empty((2, hidden, hidden), dtype=torch.bfloat16)

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.current_platform.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.get_ep_group",
            return_value=ep_group,
        ),
    ):
        assert kernel.can_overlap_shared_experts
        # Fallback to _run_chunk (apply_router_weight_on_input=True) must still
        # run shared_experts when MK_INTERNAL_OVERLAPPED was chosen.
        out = kernel.apply(
            hidden_states=a1,
            w1=w1,
            w2=w2,
            topk_weights=tw,
            topk_ids=tid,
            activation=MoEActivation.SILU,
            global_num_experts=8,
            expert_map=None,
            apply_router_weight_on_input=True,
            shared_experts=shared,
            shared_experts_input=a1,
        )
        assert isinstance(out, torch.Tensor)
        s_out = shared.pop_ready_output()
        assert s_out is not None
        assert torch.equal(s_out, (a1 @ shared_mlp.w13) @ shared_mlp.w2)


def test_supports_agrs_pipeline_gates_and_pcie_dma_self_stream_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=8
    )
    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", False)
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.current_platform.is_cuda",
        return_value=True,
    ):
        assert not pf.supports_agrs_pipeline()

    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.current_platform.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.dbo_enabled",
            return_value=False,
        ),
    ):
        assert pf.supports_agrs_pipeline()
        pf.set_lora_context(object())
        assert not pf.supports_agrs_pipeline()
        pf.set_lora_context(None)
        assert pf.supports_agrs_pipeline()

    pf_sp = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=True, num_dispatchers=8
    )
    pf_single = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=1
    )
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.current_platform.is_cuda",
        return_value=True,
    ):
        assert not pf_sp.supports_agrs_pipeline()
        assert not pf_single.supports_agrs_pipeline()

    # Verify PcieDmaRing._run_ragged_sharded skips wait_stream when
    # current_stream is already ring.stream during capture.
    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.device = torch.device("cpu")
    wait_calls: list[Any] = []

    class _DummyStream:
        def wait_stream(self, other: Any) -> None:
            wait_calls.append(other)

    stream = _DummyStream()
    ring.stream = stream
    invoked = [0]
    inp = torch.empty((16,), dtype=torch.bfloat16)
    out = torch.empty((16,), dtype=torch.bfloat16)
    with (
        mock.patch(
            "vllm.distributed.device_communicators.pcie_dma_ring._is_stream_capturing",
            return_value=True,
        ),
        mock.patch(
            "torch.accelerator.current_stream",
            return_value=stream,
        ),
    ):
        ring._run_ragged_sharded(
            lambda: invoked.__setitem__(0, invoked[0] + 1), inp, out
        )
    assert invoked == [1]
    assert wait_calls == []


def test_prequantized_mxfp8_two_chunk_ragged_and_zero_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate pre-quantized MXFP8 (a1 + compact a1_scale + in_dtype=bf16)
    through the 2-chunk ragged pipeline including a 0-row rank."""
    flush_pending_chunk_combine()
    sizes = [512, 64, 0, 128]
    world_size = len(sizes)
    hidden = 128
    groups = hidden // 32
    torch.manual_seed(73)
    all_inputs = [
        (
            torch.randn((s, hidden), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
            if s > 0
            else torch.empty((0, hidden), dtype=torch.float8_e4m3fn),
            torch.softmax(torch.randn((s, 2), dtype=torch.float32), dim=-1)
            if s > 0
            else torch.empty((0, 2), dtype=torch.float32),
            torch.randint(0, 8, (s, 2), dtype=torch.int32)
            if s > 0
            else torch.empty((0, 2), dtype=torch.int32),
            torch.randint(1, 5, (s, groups), dtype=torch.uint8)
            if s > 0
            else torch.empty((0, groups), dtype=torch.uint8),
        )
        for s in sizes
    ]

    for rank in (0, 2):
        timeline: list[tuple[str, ...]] = []
        active_stream = ["compute"]
        compute_stream = _FakeStream("compute", timeline, active_stream)
        comm_stream = _FakeStream("comm", timeline, active_stream)
        ev_counter = [0]

        def _make_event(tl=timeline, cnt=ev_counter) -> _FakeEvent:
            cnt[0] += 1
            return _FakeEvent(tl, f"ev{cnt[0]}")

        comm_group = _FakeCommGroup(
            rank=rank,
            world_size=world_size,
            all_rank_inputs=all_inputs,
            timeline=timeline,
            active_stream_box=active_stream,
        )
        ep_group = _FakeEpGroup(
            device_communicator=type(
                "DC", (), {"all2all_manager": _FakeAll2AllManager(comm_group, sizes)}
            )()
        )
        moe_cfg = _make_moe_config(hidden, world_size)
        experts = _FakeFusedExperts(
            moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, timeline, active_stream
        )
        pf = MoEPrepareAndFinalizeNaiveDPEPModular(
            is_sequence_parallel=False, num_dispatchers=world_size
        )

        a1_fp8, tw, tid, a1_scale = all_inputs[rank]
        out = torch.empty((sizes[rank], hidden), dtype=torch.bfloat16)

        monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
        monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", 512)
        monkeypatch.setattr(envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)
        monkeypatch.setattr(envs, "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", 0)

        with mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline.get_ep_group",
            return_value=ep_group,
        ):
            res = run_agrs_async_pipeline(
                pf,
                output=out,
                a1=a1_fp8,
                w1=torch.empty((2, hidden * 2, hidden)),
                w2=torch.empty((2, hidden, hidden)),
                topk_weights=tw,
                topk_ids=tid,
                activation=MoEActivation.SILU,
                global_num_experts=8,
                local_num_experts=2,
                expert_map=None,
                fused_experts=experts,
                shared_experts=None,
                shared_experts_input=None,
                combine_shared_output=True,
                defer_last_combine=True,
                a1_scale=a1_scale,
                in_dtype=torch.bfloat16,
                comm_stream_override=comm_stream,
                compute_stream_override=compute_stream,
                event_factory=_make_event,
            )

        assert res is out
        assert comm_group.ag_sizes_log == [[256, 32, 0, 64], [256, 32, 0, 64]]
        assert comm_group.rs_sizes_log == [[256, 32, 0, 64], [256, 32, 0, 64]]
        if rank == 0:
            pending = pop_pending_chunk_combine(out)
            assert pending is not None and pending.ready_rows == 256
            wait_pending_chunk_combine(pending)
            expected = (
                a1_fp8.to(torch.bfloat16)
                * tw.sum(dim=-1, keepdim=True).to(torch.bfloat16)
                * 0.25
                * float(world_size)
            )
            torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
        else:
            assert pop_pending_chunk_combine(out) is None
        flush_pending_chunk_combine()


def test_moe_runner_supports_agrs_pipeline_combine_shared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    pf = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=8
    )
    moe_cfg = _make_moe_config(128, 8)
    experts = _FakeFusedExperts(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, [], ["compute"])
    kernel = mk.FusedMoEKernel(pf, experts)

    runner = MoERunner.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner._shared_experts = object()
    qm = type(
        "QM",
        (),
        {"is_monolithic": False, "moe_kernel": kernel, "supports_internal_mk": True},
    )()
    runner.routed_experts = type("RE", (), {"quant_method": qm})()
    runner.moe_config = moe_cfg
    runner.routed_scaling_factor = 1.0
    runner.routed_output_transform = None
    runner.router = object()

    with (
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.current_platform.is_cuda",
            return_value=True,
        ),
        mock.patch(
            "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep.dbo_enabled",
            return_value=False,
        ),
    ):
        monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", False)
        assert not runner._supports_agrs_pipeline_combine_shared()

        monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
        assert runner._supports_agrs_pipeline_combine_shared()

        runner.routed_scaling_factor = 2.0
        assert not runner._supports_agrs_pipeline_combine_shared()
        runner.routed_scaling_factor = 1.0

        runner._shared_experts = None
        assert not runner._supports_agrs_pipeline_combine_shared()


def test_dma_rs_auto_unsplit_shared_and_no_decode_defer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When RS runs on PcieDmaRing (e.g. C=80/96 decode with memops='full'),
    SPLIT_SHARED='auto' must run full shared_experts during AG(0) and skip
    decode whole-RS defer so i8_ring RS SM kernels run 100% uncontended,
    while 2-chunk prefill still defers RS(1) for next-layer mHC/QKV overlap."""
    flush_pending_chunk_combine()
    world_size = 4
    hidden = 128

    class _DmaRing:
        disabled = False
        sharded_min_bytes = 4096  # Triggers DMA for sizes=[32]*4 (RS=32KB)
        runtime = type("RT", (), {"_stream_memops_mode": "full"})()

    class _Pcie:
        has_ipc = True
        dma_ring = _DmaRing()

    # Case 1: 1-chunk DMA decode (C=80/96 analog): full shared || AG(0),
    # NO shared_down during RS(0), and NO PendingChunkCombine decode defer.
    sizes_dec = [32] * world_size
    torch.manual_seed(91)
    all_dec = [
        (
            torch.randn((s, hidden), dtype=torch.bfloat16),
            torch.softmax(torch.randn((s, 2), dtype=torch.float32), dim=-1),
            torch.randint(0, 8, (s, 2), dtype=torch.int32),
        )
        for s in sizes_dec
    ]
    tl_dec: list[tuple[str, ...]] = []
    act_dec = ["compute"]
    c_stream = _FakeStream("compute", tl_dec, act_dec)
    k_stream = _FakeStream("comm", tl_dec, act_dec)
    cnt_dec = [0]

    def _ev_dec() -> _FakeEvent:
        cnt_dec[0] += 1
        return _FakeEvent(tl_dec, f"ev{cnt_dec[0]}")

    comm_dec = _FakeCommGroup(
        rank=0,
        world_size=world_size,
        all_rank_inputs=all_dec,
        timeline=tl_dec,
        active_stream_box=act_dec,
    )
    comm_dec.device_communicator = type("C", (), {"pcie": _Pcie()})()
    ep_dec = _FakeEpGroup(
        device_communicator=type(
            "DC", (), {"all2all_manager": _FakeAll2AllManager(comm_dec, sizes_dec)}
        )()
    )
    moe_cfg = _make_moe_config(hidden, world_size)
    experts = _FakeFusedExperts(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, tl_dec, act_dec)
    shared_mlp = _SplittableSharedMLP(hidden, tl_dec, act_dec)
    shared = SharedExperts(
        shared_mlp,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
    )
    pf = MoEPrepareAndFinalizeNaiveDPEPModular(
        is_sequence_parallel=False, num_dispatchers=world_size
    )

    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE", True)
    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_MIN_SPLIT_TOKENS", 512)
    monkeypatch.setattr(envs, "VLLM_AGRS_ASYNC_PIPELINE_SPLIT_SHARED", "auto")
    monkeypatch.setattr(envs, "VLLM_DSV41_DECODE_OVERLAP_QKV_COMBINE", 2)
    monkeypatch.setattr(envs, "VLLM_DSV41_OVERLAP_QKV_COMBINE", 2)

    a1, tw, tid = all_dec[0]
    out_dec = torch.empty_like(a1)
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline.get_ep_group",
        return_value=ep_dec,
    ):
        run_agrs_async_pipeline(
            pf,
            output=out_dec,
            a1=a1,
            w1=torch.empty((2, hidden * 2, hidden)),
            w2=torch.empty((2, hidden, hidden)),
            topk_weights=tw,
            topk_ids=tid,
            activation=MoEActivation.SILU,
            global_num_experts=8,
            local_num_experts=2,
            expert_map=None,
            fused_experts=experts,
            shared_experts=shared,
            shared_experts_input=a1,
            combine_shared_output=True,
            defer_last_combine=True,
            comm_stream_override=k_stream,
            compute_stream_override=c_stream,
            event_factory=_ev_dec,
        )

    assert not any(ev[0] == "shared_down" for ev in tl_dec)
    assert any(ev[0] == "shared_full" for ev in tl_dec)
    # Full shared runs between AG(0) enqueue and MoE(0) — RS(0) runs clean.
    idx_ag = next(i for i, ev in enumerate(tl_dec) if ev[0] == "ag")
    idx_sf = next(i for i, ev in enumerate(tl_dec) if ev[0] == "shared_full")
    idx_moe = next(i for i, ev in enumerate(tl_dec) if ev[0] == "moe")
    assert idx_ag < idx_sf < idx_moe
    # RS(0) must NOT be deferred behind L2Prefetch bucket-1 on DMA decode.
    assert pop_pending_chunk_combine(out_dec) is None
    torch.testing.assert_close(
        out_dec, _reference_output(a1, tw, shared_mlp, world_size), rtol=1e-2, atol=1e-2
    )

    # Case 2: 2-chunk DMA prefill still runs full shared || AG(0) under "auto"
    # AND still defers RS(1) with ready_rows=256 for next-layer mHC/QKV overlap.
    sizes_pf = [512] * world_size
    all_pf = [
        (
            torch.randn((s, hidden), dtype=torch.bfloat16),
            torch.softmax(torch.randn((s, 2), dtype=torch.float32), dim=-1),
            torch.randint(0, 8, (s, 2), dtype=torch.int32),
        )
        for s in sizes_pf
    ]
    tl_pf: list[tuple[str, ...]] = []
    act_pf = ["compute"]
    c_pf = _FakeStream("compute", tl_pf, act_pf)
    k_pf = _FakeStream("comm", tl_pf, act_pf)
    cnt_pf = [0]

    def _ev_pf() -> _FakeEvent:
        cnt_pf[0] += 1
        return _FakeEvent(tl_pf, f"ev{cnt_pf[0]}")

    comm_pf = _FakeCommGroup(
        rank=0,
        world_size=world_size,
        all_rank_inputs=all_pf,
        timeline=tl_pf,
        active_stream_box=act_pf,
    )
    comm_pf.device_communicator = type("C", (), {"pcie": _Pcie()})()
    ep_pf = _FakeEpGroup(
        device_communicator=type(
            "DC", (), {"all2all_manager": _FakeAll2AllManager(comm_pf, sizes_pf)}
        )()
    )
    experts_pf = _FakeFusedExperts(moe_cfg, FUSED_MOE_UNQUANTIZED_CONFIG, tl_pf, act_pf)
    shared_mlp_pf = _SplittableSharedMLP(hidden, tl_pf, act_pf)
    shared_pf = SharedExperts(
        shared_mlp_pf,
        moe_config=moe_cfg,
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: True,
    )
    a1_pf, tw_pf, tid_pf = all_pf[0]
    out_pf = torch.empty_like(a1_pf)
    with mock.patch(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.agrs_async_pipeline.get_ep_group",
        return_value=ep_pf,
    ):
        run_agrs_async_pipeline(
            pf,
            output=out_pf,
            a1=a1_pf,
            w1=torch.empty((2, hidden * 2, hidden)),
            w2=torch.empty((2, hidden, hidden)),
            topk_weights=tw_pf,
            topk_ids=tid_pf,
            activation=MoEActivation.SILU,
            global_num_experts=8,
            local_num_experts=2,
            expert_map=None,
            fused_experts=experts_pf,
            shared_experts=shared_pf,
            shared_experts_input=a1_pf,
            combine_shared_output=True,
            defer_last_combine=True,
            comm_stream_override=k_pf,
            compute_stream_override=c_pf,
            event_factory=_ev_pf,
        )

    assert not any(ev[0] == "shared_down" for ev in tl_pf)
    assert any(ev[0] == "shared_full" for ev in tl_pf)
    pending_pf = pop_pending_chunk_combine(out_pf)
    assert pending_pf is not None and pending_pf.ready_rows == 256
    wait_pending_chunk_combine(pending_pf)
    torch.testing.assert_close(
        out_pf,
        _reference_output(a1_pf, tw_pf, shared_mlp_pf, world_size),
        rtol=1e-2,
        atol=1e-2,
    )
    flush_pending_chunk_combine()
