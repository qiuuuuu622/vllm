# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for topology-aware DBO PCIe comm serialization and TPC DMA sharing.

Verifies the 2-resource DBO pipeline invariant `I(u_0) ∩ I(u_1) = ∅`:
1. On shared-bus topologies (e.g. PCIe without NVLink), all collectives across
   microbatches serialize onto the shared DBO comm stream with monotonic CUDA
   event ordering (DAG monotonicity -> deadlock-freedom).
2. Token-parallel (`tpc`) communicators share TP's PCIe DMA ring without
   allocating duplicate slabs or breaking ownership.
3. DSv4.1 token-parallel attention hands off its KV/latent gather inside a
   `dbo_handoff_slot` after `wq_b` and `compressor` state writes, before KV
   cache insertion, without touching `aux_streams[0]`.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm.distributed.parallel_state as parallel_state
import vllm.envs as envs
import vllm.v1.worker.gpu.ubatch_utils as gpu_ubatch_utils
import vllm.v1.worker.ubatching as ubatching
from vllm.distributed.device_communicators import cuda_communicator, pcie_dma_ring
from vllm.distributed.device_communicators.pcie_dma_ring import PcieDmaRing
from vllm.distributed.device_communicators.pcie_transport import PcieCollectiveRouter
from vllm.models.deepseek_v41 import attention as attn_mod
from vllm.platforms import current_platform


class _EventTimeline:
    """Tracks stream ops and event record/wait sequence numbers to verify DAG
    monotonicity (`record_seq < wait_seq`) and mutual exclusion on `comm_stream`."""

    def __init__(self) -> None:
        self._seq = 0
        self.ops: list[tuple[int, str, str, str]] = []
        self.edges: list[tuple[int, int, str, str]] = []

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq


class _FakeEvent:
    def __init__(self, timeline: _EventTimeline, name: str = "ev") -> None:
        self.timeline = timeline
        self.name = name
        self.last_record_seq: int | None = None
        self.last_record_stream: str | None = None

    def record(self, stream: _FakeStream) -> None:
        seq = self.timeline.next_seq()
        self.last_record_seq = seq
        self.last_record_stream = stream.name
        self.timeline.ops.append((seq, stream.name, "record", self.name))


class _FakeStream:
    def __init__(self, timeline: _EventTimeline, name: str) -> None:
        self.timeline = timeline
        self.name = name

    def wait_event(self, event: _FakeEvent) -> None:
        assert event.last_record_seq is not None, (
            f"waited on unrecorded event {event.name} from stream {self.name}"
        )
        seq = self.timeline.next_seq()
        assert event.last_record_seq < seq, "non-monotonic event ordering (cycle)"
        assert event.last_record_stream is not None
        self.timeline.edges.append(
            (event.last_record_seq, seq, event.last_record_stream, self.name)
        )
        self.timeline.ops.append((seq, self.name, "wait", event.name))

    def wait_stream(self, other: _FakeStream) -> None:
        seq = self.timeline.next_seq()
        self.timeline.ops.append((seq, self.name, "wait_stream", other.name))


class _FakeStreamRuntime:
    """Thread-local fake current stream compatible with `ubatching`."""

    def __init__(self, default_stream: _FakeStream) -> None:
        self._default = default_stream
        self._tls = threading.local()

    def current(self) -> _FakeStream:
        return getattr(self._tls, "stream", self._default)

    def set(self, stream: _FakeStream) -> None:
        self._tls.stream = stream


def _install_fake_streams(
    monkeypatch: pytest.MonkeyPatch, timeline: _EventTimeline
) -> tuple[_FakeStream, _FakeStream, _FakeStream, _FakeStreamRuntime]:
    compute = _FakeStream(timeline, "compute")
    comm = _FakeStream(timeline, "comm")
    aux = _FakeStream(timeline, "aux")
    runtime = _FakeStreamRuntime(compute)

    ev_counter = [0]

    def _new_event() -> _FakeEvent:
        ev_counter[0] += 1
        return _FakeEvent(timeline, f"ev{ev_counter[0]}")

    monkeypatch.setattr(ubatching, "current_stream", runtime.current)
    monkeypatch.setattr(torch.cuda, "set_stream", runtime.set)
    monkeypatch.setattr(torch, "Event", _new_event)
    return compute, comm, aux, runtime


def _make_group(
    device_comm: object, unique_name: str = "tpc:0"
) -> parallel_state.GroupCoordinator:
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.unique_name = unique_name
    group.world_size = 8
    group.rank_in_group = 0
    group.ranks = list(range(8))
    group.device_group = object()
    group.use_custom_op_call = False
    group.device_communicator = device_comm  # type: ignore[assignment]
    return group


def test_dbo_serialize_on_comm_stream_aux_stream_reentrant_and_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify event bracketing, aux-stream safety (no yield across aux stream),
    re-entrancy on comm_stream, exception stream restoration, and NVLink no-op."""
    timeline = _EventTimeline()
    compute, comm, aux, runtime = _install_fake_streams(monkeypatch, timeline)
    ctx = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute,  # type: ignore[arg-type]
        comm_stream=comm,  # type: ignore[arg-type]
        forward_contexts=[SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
        ready_barrier=threading.Barrier(3),
        schedule="all-reduce-overlap",
        serialize_comm=True,
    )[0]
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {threading.get_ident(): 0})
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [ctx, None])

    # 1. From compute_stream outside a slot: runs on comm_stream with monotonic
    #    caller->comm and comm->caller events, no CPU yield.
    runtime.set(compute)
    seen_streams: list[str] = []

    def _op(x: torch.Tensor) -> torch.Tensor:
        seen_streams.append(runtime.current().name)
        return x + 1

    out = ubatching.dbo_serialize_on_comm_stream(_op, torch.ones(4))
    assert torch.equal(out, torch.full((4,), 2.0))
    assert seen_streams == ["comm"]
    assert runtime.current() is compute
    assert ctx.num_yields == 0
    assert [(s, kind) for _, s, kind, _ in timeline.ops] == [
        ("compute", "record"),
        ("comm", "wait"),
        ("comm", "record"),
        ("compute", "wait"),
    ]

    # 2. Re-entrant call when already on comm_stream: zero extra events.
    ops_before = len(timeline.ops)
    runtime.set(comm)
    seen_streams.clear()
    out = ubatching.dbo_serialize_on_comm_stream(_op, torch.ones(2))
    assert seen_streams == ["comm"]
    assert len(timeline.ops) == ops_before
    assert runtime.current() is comm

    # 3. Aux-stream call inside a dbo_handoff_slot must NOT yield across aux
    #    stream; it brackets on comm_stream and restores aux stream.
    runtime.set(aux)
    ctx.handoff_taken = False
    seen_streams.clear()
    out = ubatching.dbo_serialize_on_comm_stream(
        _op, torch.ones(2), allow_slot_handoff=True
    )
    assert seen_streams == ["comm"]
    assert runtime.current() is aux
    assert ctx.handoff_taken is False
    assert ctx.num_yields == 0
    ctx.handoff_taken = None

    # 4. Exception inside collective still restores caller stream.
    runtime.set(aux)

    def _boom() -> None:
        assert runtime.current() is comm
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        ubatching.dbo_serialize_on_comm_stream(_boom)
    assert runtime.current() is aux

    # 5. Non-shared-bus (NVLink: serialize_comm=False) leaves non-TP inline.
    ctx.serialize_comm = False
    runtime.set(compute)
    tpc_comm = SimpleNamespace(all_gather=lambda x, dim: _op(x))
    tpc_group = _make_group(tpc_comm, "tpc:0")
    monkeypatch.setattr(parallel_state, "_TP", _make_group(object(), "tp:0"))
    seen_streams.clear()
    tpc_group.all_gather(torch.ones(4), dim=0)
    assert seen_streams == ["compute"]


def test_group_coordinator_all_collectives_serialize_on_shared_bus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every GroupCoordinator collective method runs on comm_stream when
    `serialize_comm=True`, enforcing `I(u_0) ∩ I(u_1) = ∅` across groups."""
    timeline = _EventTimeline()
    compute, comm, _, runtime = _install_fake_streams(monkeypatch, timeline)
    ctx = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute,  # type: ignore[arg-type]
        comm_stream=comm,  # type: ignore[arg-type]
        forward_contexts=[SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
        ready_barrier=threading.Barrier(3),
        schedule="all-reduce-overlap",
        serialize_comm=True,
    )[0]
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {threading.get_ident(): 0})
    monkeypatch.setattr(ubatching, "_CURRENT_CONTEXTS", [ctx, None])
    runtime.set(compute)

    recorded: list[tuple[str, str]] = []

    def _rec(name: str):
        def _fn(*args, **kwargs):
            recorded.append((name, runtime.current().name))
            return args[0]

        return _fn

    dev_comm = SimpleNamespace(
        all_reduce=_rec("all_reduce"),
        all_gather=_rec("all_gather"),
        reduce_scatter=_rec("reduce_scatter"),
        all_gather_into=_rec("all_gather_into"),
        all_gatherv=_rec("all_gatherv"),
        reduce_scatterv=_rec("reduce_scatterv"),
        reduce_scatterv_into_output=_rec("reduce_scatterv_into_output"),
        all_to_all_single=_rec("all_to_all_single"),
        gather=_rec("gather"),
    )
    tpc = _make_group(dev_comm, "tpc:0")
    tp = _make_group(dev_comm, "tp:0")
    monkeypatch.setattr(parallel_state, "_TP", tp)
    monkeypatch.setattr(
        torch.distributed,
        "broadcast",
        lambda tensor, src, group: recorded.append(
            ("broadcast", runtime.current().name)
        ),
    )

    x = torch.ones(4, 4)
    out = torch.empty_like(x)
    tpc.all_reduce(x)
    tpc.all_gather(x, dim=0)
    tpc.reduce_scatter(x, dim=0)
    tpc.all_gather_into(out, x)
    tpc.all_gatherv(x, dim=0)
    tpc.reduce_scatterv(x, dim=0)
    tpc.reduce_scatterv_into_output(x, out, dim=0)
    tpc.all_to_all_single(x)
    tpc.gather(x, dst=0, dim=0)
    tpc.broadcast(x, src=0)
    # Non-handoff TP methods also serialize onto comm_stream without yielding.
    tp.all_gatherv(x, dim=0)
    tp.all_gather_into(out, x)

    assert len(recorded) == 12
    assert all(stream_name == "comm" for _, stream_name in recorded), recorded
    assert runtime.current() is compute
    assert ctx.num_yields == 0


def test_two_ubatch_lockstep_serializes_tp_and_tpc_on_comm_stream_dag_monotonic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real 2-thread DBO execution simulating 3 DSv4.1 token-parallel layers:
    - Every TP (b12x DMA) and TPC (attention/compressor) collective executes on
      the single shared `comm_stream` (`I(u_0) ∩ I(u_1) = ∅`).
    - Every CUDA event wait strictly follows its record (DAG monotonicity).
    - Both microbatches finish in lockstep with zero deadlock."""
    timeline = _EventTimeline()
    compute, comm, _, runtime = _install_fake_streams(monkeypatch, timeline)
    ready_barrier = threading.Barrier(3)
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute,  # type: ignore[arg-type]
        comm_stream=comm,  # type: ignore[arg-type]
        forward_contexts=[SimpleNamespace(id=0), SimpleNamespace(id=1)],  # type: ignore[list-item]
        ready_barrier=ready_barrier,
        schedule="all-reduce-overlap",
        serialize_comm=True,
    )

    comm_trace: list[tuple[int, str, str]] = []

    def _make_comm(label: str):
        def _collect(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            seq = timeline.next_seq()
            s = runtime.current().name
            uid = ubatching.dbo_current_ubatch_id()
            timeline.ops.append((seq, s, label, f"u{uid}"))
            comm_trace.append((uid, label, s))
            return x

        return SimpleNamespace(
            all_gather=_collect,
            reduce_scatter=_collect,
            all_reduce=_collect,
        )

    tp_group = _make_group(_make_comm("tp_dma"), "tp:0")
    tpc_group = _make_group(_make_comm("tpc_ag"), "tpc:0")
    monkeypatch.setattr(parallel_state, "_TP", tp_group)

    errors: list[BaseException] = []

    def _worker(ctx: ubatching.UBatchContext) -> None:
        try:
            x = torch.ones(4, 4)
            with ctx:
                for layer in range(3):
                    # Ratio-2 compressor inline gather outside slot (no yield).
                    if layer == 0:
                        tpc_group.all_gather(x, dim=0)
                    # Attention KV+latent gather inside dbo_handoff_slot (1 yield).
                    with ubatching.dbo_handoff_slot():
                        tpc_group.all_gather(x, dim=0)
                    # MoE input sp_all_gather and output sp_reduce_scatter on TP.
                    tp_group.all_gather(x, dim=0)
                    tp_group.reduce_scatter(x, dim=0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(c,)) for c in ctxs]
    for t in threads:
        t.start()
    ready_barrier.wait(timeout=5.0)
    ctxs[0].cpu_wait_event.set()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "DBO microbatch deadlocked!"

    assert not errors, errors
    # 2 ubatches * (1 compressor + 3 attn + 3 moe_ag + 3 moe_rs) = 20 collectives.
    assert len(comm_trace) == 20
    # Formal invariant: every single collective executed on comm_stream.
    assert all(stream == "comm" for _, _, stream in comm_trace), comm_trace
    # Both microbatches took the exact same 9 handoff yields (3 layers * 3).
    assert ctxs[0].num_yields == ctxs[1].num_yields == 9
    # Verify interleaving: u0 and u1 alternate on comm_stream across handoffs.
    u0_positions = [i for i, (uid, _, _) in enumerate(comm_trace) if uid == 0]
    u1_positions = [i for i, (uid, _, _) in enumerate(comm_trace) if uid == 1]
    assert u0_positions[0] < u1_positions[0] < u0_positions[-1] < u1_positions[-1]


def test_two_ubatch_asymmetric_tpc_collectives_zero_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asymmetric microbatch paths (different inline or in-slot TPC gather counts)
    never deadlock because inline serialization does not yield and
    `dbo_handoff_slot` normalizes in-slot counts to exactly 1 yield."""
    timeline = _EventTimeline()
    compute, comm, _, runtime = _install_fake_streams(monkeypatch, timeline)
    ready_barrier = threading.Barrier(3)
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute,  # type: ignore[arg-type]
        comm_stream=comm,  # type: ignore[arg-type]
        forward_contexts=[SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
        ready_barrier=ready_barrier,
        schedule="all-reduce-overlap",
        serialize_comm=True,
    )

    seen: list[tuple[int, str]] = []

    def _ag(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
        seen.append((ubatching.dbo_current_ubatch_id(), runtime.current().name))
        return x

    tp_group = _make_group(SimpleNamespace(all_gather=_ag, reduce_scatter=_ag), "tp:0")
    tpc_group = _make_group(SimpleNamespace(all_gather=_ag), "tpc:0")
    monkeypatch.setattr(parallel_state, "_TP", tp_group)

    errors: list[BaseException] = []

    def _worker(ctx: ubatching.UBatchContext) -> None:
        try:
            x = torch.ones(2, 2)
            with ctx:
                if ctx.id == 0:
                    # 2 inline gathers outside slot (u1 runs 0).
                    tpc_group.all_gather(x, dim=0)
                    tpc_group.all_gather(x, dim=0)
                with ubatching.dbo_handoff_slot():
                    if ctx.id == 0:
                        # 2 gathers inside slot (u1 runs 0 -> empty handoff).
                        tpc_group.all_gather(x, dim=0)
                        tpc_group.all_gather(x, dim=0)
                tp_group.reduce_scatter(x, dim=0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(c,)) for c in ctxs]
    for t in threads:
        t.start()
    ready_barrier.wait(timeout=5.0)
    ctxs[0].cpu_wait_event.set()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "Asymmetric DBO microbatches deadlocked!"

    assert not errors, errors
    assert all(s == "comm" for _, s in seen), seen
    assert ctxs[0].num_yields == ctxs[1].num_yields == 2


@pytest.mark.parametrize(
    (
        "world_size",
        "pcie_enabled",
        "same_node",
        "fully_connected",
        "cross_nvlink",
        "expected",
    ),
    [
        (1, False, True, False, False, False),
        (8, True, True, True, True, True),  # PCIe transport active -> fast path
        (8, False, True, False, False, True),  # Single-node PCIe (no NVLink)
        (8, False, True, True, False, False),  # Single-node NVLink
        (8, False, False, False, False, True),  # Multi-node without cross-NVLink
        (8, False, False, False, True, False),  # Multi-node NVLink fabric
    ],
)
def test_should_serialize_dbo_comm_topology_matrix(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    pcie_enabled: bool,
    same_node: bool,
    fully_connected: bool,
    cross_nvlink: bool,
    expected: bool,
) -> None:
    tp_group = SimpleNamespace(
        world_size=world_size,
        cpu_group=object(),
        device_communicator=SimpleNamespace(pcie=SimpleNamespace(enabled=pcie_enabled)),
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "visible_device_id_to_physical_device_id", lambda d: d
    )
    monkeypatch.setattr(
        current_platform, "is_fully_connected", lambda ids: fully_connected
    )
    monkeypatch.setattr(
        gpu_ubatch_utils,
        "in_the_same_node_as",
        lambda cpu_group, source_rank=0: [same_node] * world_size,
    )
    monkeypatch.setattr(
        gpu_ubatch_utils,
        "has_cross_node_nvlink",
        lambda cpu_group: cross_nvlink,
    )

    def _fake_all_gather_obj(out_list, obj, group=None):
        for i in range(len(out_list)):
            out_list[i] = i

    monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_all_gather_obj)

    actual = gpu_ubatch_utils._should_serialize_dbo_comm(
        tp_group, torch.device("cuda:0")
    )
    assert actual is expected


@pytest.mark.parametrize(
    ("same_node", "failing"),
    [
        (True, "in_the_same_node_as"),
        (True, "visible_device_id_to_physical_device_id"),
        (True, "all_gather_object"),
        (True, "is_fully_connected"),
        (False, "has_cross_node_nvlink"),
    ],
)
def test_should_serialize_dbo_comm_propagates_a_failing_rank(
    monkeypatch: pytest.MonkeyPatch, same_node: bool, failing: str
) -> None:
    """A rank whose topology probe fails raises instead of answering on its
    own: skipping the rest of the probe would leave its peers blocked in the
    collectives it skipped, and they would bind other streams."""
    world_size = 4
    tp_group = SimpleNamespace(
        world_size=world_size,
        cpu_group=object(),
        device_communicator=SimpleNamespace(pcie=SimpleNamespace(enabled=False)),
    )

    def all_gather_object(out_list, obj, group=None):
        out_list[:] = range(len(out_list))

    probes = {
        (current_platform, "is_cuda"): lambda: True,
        (current_platform, "visible_device_id_to_physical_device_id"): lambda d: d,
        (current_platform, "is_fully_connected"): lambda ids: True,
        (gpu_ubatch_utils, "in_the_same_node_as"): (
            lambda cpu_group, source_rank=0: [same_node] * world_size
        ),
        (gpu_ubatch_utils, "has_cross_node_nvlink"): lambda cpu_group: True,
        (torch.distributed, "all_gather_object"): all_gather_object,
    }
    error = RuntimeError(f"{failing} failed on this rank")

    def fail(*args, **kwargs):
        raise error

    for (owner, name), probe in probes.items():
        monkeypatch.setattr(owner, name, fail if name == failing else probe)

    with pytest.raises(RuntimeError) as raised:
        gpu_ubatch_utils._should_serialize_dbo_comm(tp_group, torch.device("cuda:1"))
    assert raised.value is error


@pytest.mark.parametrize("tp_has_ring", [True, False])
def test_tpc_group_shares_tp_pcie_dma_ring_without_duplicate(
    monkeypatch: pytest.MonkeyPatch, tp_has_ring: bool
) -> None:
    """`tpc` shares TP's `PcieDmaRing` and wires `VLLM_AG_PCIE_DMA_DBO_MIN_KB`,
    never allocating a duplicate ring when TP has none and never destroying TP's
    ring on teardown."""
    tp_ring = (
        SimpleNamespace(
            disabled=False,
            sharded_min_bytes=2 << 20,
            all_reduce_min_bytes=0,
            destroy=Mock(),
        )
        if tp_has_ring
        else None
    )
    tp_comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    tp_comm.unique_name = "tp:0"
    tp_comm.ranks = list(range(8))
    tp_comm.rank_in_group = 0
    tp_comm.device = torch.device("cuda:0")
    tp_comm.pcie_dma_ring = tp_ring  # type: ignore[assignment]
    tp_comm._owns_pcie_dma_ring = tp_has_ring
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(device_communicator=tp_comm, ranks=tp_comm.ranks),
    )

    monkeypatch.setattr(envs, "VLLM_ALLREDUCE_INT8_MIN_MB", 0)
    monkeypatch.setattr(envs, "VLLM_AG_RS_PCIE_DMA_MIN_MB", 2)
    monkeypatch.setattr(envs, "VLLM_AG_PCIE_DMA_DBO_MIN_KB", 256)
    monkeypatch.setattr(envs, "VLLM_RS_PCIE_DMA_CODEC", "")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        cuda_communicator, "get_current_vllm_config_or_none", lambda: None
    )

    def _fake_base_init(
        self, cpu_group, device, device_group, unique_name, *args, **kwargs
    ):
        self.cpu_group = cpu_group
        self.device_group = device_group
        self.device = device
        self.unique_name = unique_name
        self.ranks = list(range(8))
        self.world_size = 8
        self.rank_in_group = 0
        self.use_all2all = False
        self.all2all_manager = None

    monkeypatch.setattr(
        cuda_communicator.DeviceCommunicatorBase, "__init__", _fake_base_init
    )
    monkeypatch.setattr(
        "vllm.distributed.device_communicators.pynccl.PyNcclCommunicator",
        Mock(return_value=Mock(disabled=False)),
    )
    ring_ctor = Mock()
    monkeypatch.setattr(pcie_dma_ring, "PcieDmaRing", ring_ctor)

    tpc = cuda_communicator.CudaCommunicator(
        cpu_group=object(),
        device=torch.device("cuda:0"),
        device_group=object(),
        unique_name="tpc:0",
    )
    ring_ctor.assert_not_called()
    assert tpc._owns_pcie_dma_ring is False
    assert tpc.pcie.dbo_ag_subfloor_bytes == 256 << 10
    if tp_has_ring:
        assert tpc.pcie_dma_ring is tp_ring
        assert tpc.pcie.dma_ring is tp_ring
        tpc.destroy()
        assert tpc.pcie_dma_ring is None
        assert tp_ring is not None
        tp_ring.destroy.assert_not_called()
    else:
        assert tpc.pcie_dma_ring is None


def test_cuda_communicator_dim_nonzero_all_gather_uses_pcie_dma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`CudaCommunicator.all_gather(..., dim=-1)` routes eligible tensors
    through `PcieDmaRing` and preserves exact NCCL rank-major layout."""
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    world = 4
    shards = [
        torch.full((64, 512), float(r + 1), dtype=torch.bfloat16) for r in range(world)
    ]

    ring = PcieDmaRing.__new__(PcieDmaRing)
    ring.disabled = False
    ring.world_size = world
    ring.device = torch.device("cpu")
    ring.sharded_min_bytes = 64 << 10
    ring.all_reduce_min_bytes = 0
    ring.max_numel = 16 << 20
    ring.alignment = world * 128
    ring.curves = {}
    dma_called = []

    def _dma_ag(inp: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        assert out is not None
        dma_called.append(inp.nbytes * world)
        packed = torch.cat([s.reshape(-1) for s in shards])
        out.copy_(packed)
        return out

    ring.all_gather = _dma_ag  # type: ignore[method-assign]

    comm = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    comm.world_size = world
    comm.pcie_dma_ring = ring
    comm.pynccl_comm = Mock(disabled=False)
    comm.pcie = PcieCollectiveRouter(world, ring)

    out = comm.all_gather(shards[0], dim=-1)
    assert len(dma_called) == 1
    comm.pynccl_comm.all_gather.assert_not_called()
    torch.testing.assert_close(out, torch.cat(shards, dim=-1), rtol=0, atol=0)


class _StubAttention(attn_mod.DeepseekV4Attention):
    def _o_proj(self, *args, **kwargs):
        raise NotImplementedError

    def forward_mqa(self, *args, **kwargs):
        raise NotImplementedError

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads


@pytest.mark.parametrize("has_compressor", [True, False])
@pytest.mark.parametrize("with_window_rows", [True, False])
def test_dsv41_attention_shared_bus_dbo_orders_wq_b_compressor_handoff_kv_insert(
    monkeypatch: pytest.MonkeyPatch,
    has_compressor: bool,
    with_window_rows: bool,
) -> None:
    """Under shared-bus DBO, `_prepare_and_attn` runs `wq_b` -> `compressor`
    (completing state_cache write) -> `dbo_handoff_slot` gather on compute
    stream (never aux_streams[0]) -> KV insert -> sparse attn."""
    ws = 4
    kv_local = torch.randn((16, 64), dtype=torch.bfloat16)
    latent_local = torch.randn((16, 64), dtype=torch.bfloat16)
    export_rows = torch.tensor([0, 3, 7, 15], dtype=torch.int64)
    cache_positions = torch.arange(16 * ws, dtype=torch.int64)
    events: list[str] = []

    class _FakeGroup:
        world_size = ws

        def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            assert dim == 0
            events.append("cp_all_gather")
            return x.repeat(ws, *[1] * (x.dim() - 1))

    @contextmanager
    def _track_slot(enabled: bool = True, schedule: str = "all-reduce-overlap"):
        if enabled:
            events.append("enter_slot")
        try:
            yield
        finally:
            if enabled:
                events.append("exit_slot")

    attn = object.__new__(_StubAttention)
    attn.use_pcp = True
    attn.cp_group = _FakeGroup()  # type: ignore[assignment]
    # Poison aux_stream_list: touching it under shared-bus DBO would fail!
    attn.aux_stream_list = [object()]  # type: ignore[list-item]
    attn.ln_events = [None] * 4  # type: ignore[list-item]
    attn.n_local_heads = 2
    attn.head_dim = 64
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((128, 32)))
    attn.indexer_rotary_emb = attn.rotary_emb
    attn.swa_cache_layer = SimpleNamespace(prefix="swa")

    def _wq_b(qr, qr_scale):
        events.append("wq_b")
        return torch.zeros((16, 128), dtype=torch.bfloat16)

    def _insert(q, kv, positions, attn_metadata, window_kv=None, cache_kv=None):
        events.append("kv_insert")
        if with_window_rows:
            assert window_kv is not None and cache_kv is None
        else:
            assert cache_kv is not None and window_kv is None
        return q

    def _sparse_attn(*args):
        events.append("sparse_attn")

    attn._wq_b_proj = _wq_b  # type: ignore[method-assign]
    attn._fused_qnorm_rope_kv_insert = _insert  # type: ignore[method-assign]
    attn._sparse_indexer_and_attn = _sparse_attn  # type: ignore[method-assign]

    if has_compressor:

        class _FakeCompressor:
            def __call__(self, kv_score, positions):
                events.append("compressor")
                return latent_local

            def insert_cache(self, latent, positions, rotary_emb):
                events.append("comp_insert")
                assert latent is not None

        attn.compressor = _FakeCompressor()  # type: ignore[assignment]
    else:
        attn.compressor = None
    attn.indexer = None

    swa_meta = SimpleNamespace(
        cache_positions=cache_positions,
        token_parallel_rows=(export_rows, None, None) if with_window_rows else None,
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"swa": swa_meta}),
    )
    monkeypatch.setattr(attn_mod, "dbo_should_serialize_comm", lambda: True)
    monkeypatch.setattr(attn_mod, "dbo_in_handoff_slot", lambda: False)
    monkeypatch.setattr(attn_mod, "dbo_handoff_slot", _track_slot)

    attn._prepare_and_attn(
        torch.zeros((16, 64), dtype=torch.bfloat16),
        torch.zeros((16, 64), dtype=torch.bfloat16),
        kv_local,
        None,
        torch.zeros((16, 64), dtype=torch.bfloat16),
        torch.zeros((16, 4), dtype=torch.bfloat16),
        torch.arange(16, dtype=torch.int64),
        torch.zeros((16, 2, 64), dtype=torch.bfloat16),
    )

    expected = ["wq_b"]
    if has_compressor:
        expected.append("compressor")
    expected += ["enter_slot", "cp_all_gather", "exit_slot", "kv_insert"]
    if has_compressor:
        expected.append("comp_insert")
    expected.append("sparse_attn")
    assert events == expected


@pytest.mark.parametrize("serialize_comm", [True, False])
def test_ubatch_runner_binds_tpc_pynccl_only_on_shared_bus(
    monkeypatch: pytest.MonkeyPatch, serialize_comm: bool
) -> None:
    """`UBatchRunner` binds `_TPC` `pynccl_comm` to `comm_stream` on shared-bus
    topologies so serialized `_TPC` collectives get a dedicated stream comm."""
    tp_pynccl = Mock()
    tpc_pynccl = Mock()
    tp_group = SimpleNamespace(
        ranks=[0, 1, 2, 3],
        world_size=4,
        device_communicator=SimpleNamespace(pynccl_comm=tp_pynccl),
    )
    tpc_group = SimpleNamespace(
        ranks=[0, 1, 2, 3],
        world_size=4,
        device_communicator=SimpleNamespace(pynccl_comm=tpc_pynccl),
    )
    monkeypatch.setattr(gpu_ubatch_utils, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(parallel_state, "_TPC", tpc_group)
    monkeypatch.setattr(parallel_state, "_ETP", tp_group)
    monkeypatch.setattr(
        gpu_ubatch_utils, "_should_serialize_dbo_comm", lambda g, d: serialize_comm
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        gpu_ubatch_utils, "create_sm_control_context", lambda pc: Mock()
    )
    monkeypatch.setattr(gpu_ubatch_utils, "current_stream", lambda: SimpleNamespace())
    monkeypatch.setattr(
        current_platform, "prepare_ubatch_streams", lambda *a, **kw: None
    )

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            num_ubatches=2,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
            dbo_schedule="all-reduce-overlap",
        )
    )
    runner = gpu_ubatch_utils.UBatchRunner(
        vllm_config=vllm_config,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        model_state=SimpleNamespace(),  # type: ignore[arg-type]
        attn_groups=[],
        kv_cache_config=SimpleNamespace(),  # type: ignore[arg-type]
        max_num_reqs=4,
    )
    assert runner.serialize_dbo_comm is serialize_comm
    tp_pynccl.bind_stream.assert_called_once_with(runner.comm_stream)
    if serialize_comm:
        tpc_pynccl.bind_stream.assert_called_once_with(runner.comm_stream)
    else:
        tpc_pynccl.bind_stream.assert_not_called()


def test_dsv41_attention_skips_nested_handoff_slot_when_already_in_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When already inside an outer `dbo_handoff_slot`, `_prepare_and_attn`
    does not open a nested slot."""
    ws = 4
    kv_local = torch.randn((16, 64), dtype=torch.bfloat16)
    attn = object.__new__(_StubAttention)
    attn.use_pcp = True
    attn.cp_group = SimpleNamespace(
        world_size=ws,
        all_gather=lambda x, dim=0: x.repeat(ws, *[1] * (x.dim() - 1)),
    )  # type: ignore[assignment]
    attn.aux_stream_list = None
    attn.ln_events = [None] * 4  # type: ignore[list-item]
    attn.n_local_heads = 2
    attn.head_dim = 64
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((128, 32)))
    attn.indexer_rotary_emb = attn.rotary_emb
    attn.swa_cache_layer = SimpleNamespace(prefix="swa")
    attn.compressor = None
    attn.indexer = None

    def _wq_b_stub(qr: object, qr_scale: object) -> torch.Tensor:
        return torch.zeros((16, 128), dtype=torch.bfloat16)

    def _insert_stub(q: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
        return q

    def _sparse_stub(*a: object) -> None:
        return None

    attn._wq_b_proj = _wq_b_stub  # type: ignore[method-assign]
    attn._fused_qnorm_rope_kv_insert = _insert_stub  # type: ignore[method-assign]
    attn._sparse_indexer_and_attn = _sparse_stub  # type: ignore[method-assign]

    swa_meta = SimpleNamespace(
        cache_positions=torch.arange(16 * ws, dtype=torch.int64),
        token_parallel_rows=None,
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"swa": swa_meta}),
    )
    monkeypatch.setattr(attn_mod, "dbo_should_serialize_comm", lambda: True)
    monkeypatch.setattr(attn_mod, "dbo_in_handoff_slot", lambda: True)
    slot_mock = Mock()
    monkeypatch.setattr(attn_mod, "dbo_handoff_slot", slot_mock)

    attn._prepare_and_attn(
        torch.zeros((16, 64), dtype=torch.bfloat16),
        torch.zeros((16, 64), dtype=torch.bfloat16),
        kv_local,
        None,
        torch.zeros((16, 64), dtype=torch.bfloat16),
        torch.zeros((16, 4), dtype=torch.bfloat16),
        torch.arange(16, dtype=torch.int64),
        torch.zeros((16, 2, 64), dtype=torch.bfloat16),
    )
    slot_mock.assert_not_called()


def test_dsv41_attention_shared_bus_dbo_hands_off_stateful_compressor_prev_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On ratio-2 compressor layers (`state_cache is not None`) under shared-bus
    DBO, `_prepare_and_attn` hands off `compressor.gather_prev_rows` in its own
    `dbo_handoff_slot` before local compression and the KV/latent gather."""
    ws = 4
    kv_local = torch.randn((16, 64), dtype=torch.bfloat16)
    latent_local = torch.randn((16, 64), dtype=torch.bfloat16)
    prev_rows_sentinel = torch.randn((4, 128), dtype=torch.float32)
    cache_positions = torch.arange(16 * ws, dtype=torch.int64)
    events: list[str] = []

    class _FakeGroup:
        world_size = ws

        def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
            events.append("cp_all_gather")
            return x.repeat(ws, *[1] * (x.dim() - 1))

    @contextmanager
    def _track_slot(enabled: bool = True, schedule: str = "all-reduce-overlap"):
        if enabled:
            events.append("enter_slot")
        try:
            yield
        finally:
            if enabled:
                events.append("exit_slot")

    class _StatefulCompressor:
        state_cache = SimpleNamespace(prefix="comp_state")

        def gather_prev_rows(self, kv_score: torch.Tensor) -> torch.Tensor:
            events.append("gather_prev_rows")
            return prev_rows_sentinel

        def __call__(self, kv_score, positions, prev_rows=None):
            assert prev_rows is prev_rows_sentinel
            events.append("compressor_local")
            return latent_local

        def insert_cache(self, latent, positions, rotary_emb):
            events.append("comp_insert")

    attn = object.__new__(_StubAttention)
    attn.use_pcp = True
    attn.cp_group = _FakeGroup()  # type: ignore[assignment]
    attn.aux_stream_list = [object()]  # type: ignore[list-item]
    attn.ln_events = [None] * 4  # type: ignore[list-item]
    attn.n_local_heads = 2
    attn.head_dim = 64
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=torch.ones((128, 32)))
    attn.indexer_rotary_emb = attn.rotary_emb
    attn.swa_cache_layer = SimpleNamespace(prefix="swa")
    attn.compressor = _StatefulCompressor()  # type: ignore[assignment]
    attn.indexer = None

    def _wq_b(qr, qr_scale):
        events.append("wq_b")
        return torch.zeros((16, 128), dtype=torch.bfloat16)

    def _insert(q, kv, positions, attn_metadata, window_kv=None, cache_kv=None):
        events.append("kv_insert")
        return q

    def _sparse_attn(*args):
        events.append("sparse_attn")

    attn._wq_b_proj = _wq_b  # type: ignore[method-assign]
    attn._fused_qnorm_rope_kv_insert = _insert  # type: ignore[method-assign]
    attn._sparse_indexer_and_attn = _sparse_attn  # type: ignore[method-assign]

    swa_meta = SimpleNamespace(
        cache_positions=cache_positions, token_parallel_rows=None
    )
    monkeypatch.setattr(
        attn_mod,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"swa": swa_meta}),
    )
    monkeypatch.setattr(attn_mod, "dbo_should_serialize_comm", lambda: True)
    monkeypatch.setattr(attn_mod, "dbo_in_handoff_slot", lambda: False)
    monkeypatch.setattr(attn_mod, "dbo_handoff_slot", _track_slot)

    attn._prepare_and_attn(
        torch.zeros((16, 64), dtype=torch.bfloat16),
        torch.zeros((16, 64), dtype=torch.bfloat16),
        kv_local,
        None,
        torch.zeros((16, 128), dtype=torch.float32),
        torch.zeros((16, 4), dtype=torch.bfloat16),
        torch.arange(16, dtype=torch.int64),
        torch.zeros((16, 2, 64), dtype=torch.bfloat16),
    )

    assert events == [
        "wq_b",
        "enter_slot",
        "gather_prev_rows",
        "exit_slot",
        "compressor_local",
        "enter_slot",
        "cp_all_gather",
        "exit_slot",
        "kv_insert",
        "comp_insert",
        "sparse_attn",
    ]


@pytest.mark.parametrize("asymmetric_shard_write", [False, True])
def test_replay_token_parallel_shared_bus_dbo_hands_off_write_kv_in_lockstep(
    monkeypatch: pytest.MonkeyPatch,
    asymmetric_shard_write: bool,
) -> None:
    """Two-thread DBO lockstep for `_replay_token_parallel`: `write_kv`'s
    shared-bus KV/latent gather yields in a `dbo_handoff_slot`, and a peer
    taking the non-`shard_write` branch stays in exact lockstep without deadlock."""
    from vllm.models.deepseek_v41.decoder_replay_layers import (
        DecoderReplayLayers,
        ReplayBatch,
    )
    from vllm.models.deepseek_v41.nvidia import model as dsv41_model

    timeline = _EventTimeline()
    compute, comm, _, runtime = _install_fake_streams(monkeypatch, timeline)
    ready_barrier = threading.Barrier(3)
    ctxs = ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=compute,  # type: ignore[arg-type]
        comm_stream=comm,  # type: ignore[arg-type]
        forward_contexts=[SimpleNamespace(id=0), SimpleNamespace(id=1)],  # type: ignore[list-item]
        ready_barrier=ready_barrier,
        schedule="all-reduce-overlap",
        serialize_comm=True,
    )

    comm_trace: list[tuple[int, str, str]] = []

    def _rec_comm(label: str):
        def _fn(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            uid = ubatching.dbo_current_ubatch_id()
            s = runtime.current().name
            timeline.ops.append((timeline.next_seq(), s, label, f"u{uid}"))
            comm_trace.append((uid, label, s))
            return x

        return _fn

    tp_group = _make_group(
        SimpleNamespace(
            all_gather=_rec_comm("tp_ag"),
            reduce_scatter=_rec_comm("tp_rs"),
            all_reduce=_rec_comm("tp_ar"),
            pynccl_comm=SimpleNamespace(all_reduce=_rec_comm("pynccl_ar")),
        ),
        "tp:0",
    )
    tpc_group = _make_group(SimpleNamespace(all_gather=_rec_comm("tpc_ag")), "tpc:0")
    monkeypatch.setattr(parallel_state, "_TP", tp_group)
    monkeypatch.setattr(dsv41_model, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(dsv41_model, "get_token_parallel_group", lambda: tpc_group)
    monkeypatch.setattr(
        dsv41_model, "sp_all_gather", lambda t: tp_group.all_gather(t, dim=0)
    )
    monkeypatch.setattr(dsv41_model, "sp_shard", lambda t: t[:4])

    def _write_kv(hidden, positions, input_ids, pre, post, res_m, resid, group=None):
        if group is not None:
            group.all_gather(hidden, dim=0)

    replay = DecoderReplayLayers(
        4,
        lambda *args: (args[0],),
        _write_kv,
        set(),
        "swa",
    )
    replay.set_replay_batch(
        ReplayBatch(
            rows=torch.tensor([0, 1], dtype=torch.int64),
            forward_context=SimpleNamespace(),  # type: ignore[arg-type]
            shard_write=True,
        ),
        ubatch_idx=0,
    )
    replay.set_replay_batch(
        ReplayBatch(
            rows=torch.tensor([0, 1], dtype=torch.int64),
            forward_context=SimpleNamespace(),  # type: ignore[arg-type]
            shard_write=not asymmetric_shard_write,
        ),
        ubatch_idx=1,
    )

    model = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    model.decoder_replay_layers = replay
    model.decoder_replay_start = 0
    model.layers = [SimpleNamespace(write_kv=_write_kv)]  # type: ignore[assignment]

    errors: list[BaseException] = []

    def _worker(ctx: ubatching.UBatchContext) -> None:
        try:
            with ctx:
                model._replay_token_parallel(
                    torch.ones(4, 4, dtype=torch.bfloat16),
                    torch.arange(4, dtype=torch.int64),
                    None,
                    torch.ones(4, 2, dtype=torch.float32),
                    torch.ones(4, 2, dtype=torch.float32),
                    torch.ones(4, 2, 2, dtype=torch.float32),
                    torch.ones(4, 2, 4, dtype=torch.bfloat16),
                )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(c,)) for c in ctxs]
    for t in threads:
        t.start()
    ready_barrier.wait(timeout=5.0)
    ctxs[0].cpu_wait_event.set()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "DBO _replay_token_parallel deadlocked!"

    assert not errors, errors
    # Every collective executed on comm_stream, and both microbatches took the
    # exact same 4 yields (1 write_kv slot + 2 per-dtype gathers + 1 replay).
    assert all(stream == "comm" for _, _, stream in comm_trace), comm_trace
    assert ctxs[0].num_yields == ctxs[1].num_yields == 4
    assert any(uid == 0 and label == "tpc_ag" for uid, label, _ in comm_trace)
